"""
基于自注意力的全局模型（Global Teacher Model）

作为联邦学习中的"知识吸收器"，吸收各客户端的集体智慧，
再通过知识蒸馏指导客户端训练，缓解客户端漂移问题。

核心模块：
1. 特征提取模块：多模态特征提取
2. 自注意力融合模块：捕捉模态间交互关系
3. 特征融合模块：残差连接 + MLP 输出
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel


class SelfAttentionFusion(nn.Module):
    """
    自注意力融合模块

    对拼接后的多模态特征进行线性变换，得到 Q、K、V，
    通过注意力机制动态关注不同模态之间的相关性。
    """
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        """
        Args:
            embed_dim: 每个模态的嵌入维度
            num_heads: 注意力头数
            dropout: dropout 比率
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # 多头自注意力（batch_first=True 方便处理）
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 层归一化
        self.layer_norm = nn.LayerNorm(embed_dim)

        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

        self.ff_norm = nn.LayerNorm(embed_dim)

    def forward(self, modal_features):
        """
        Args:
            modal_features: [B, num_modals, embed_dim] 多模态特征堆叠

        Returns:
            fused_features: [B, num_modals, embed_dim] 融合后的特征
            attention_weights: [B, num_modals, num_modals] 注意力权重矩阵
        """
        # 自注意力
        attn_output, attention_weights = self.attention(
            query=modal_features,
            key=modal_features,
            value=modal_features,
            need_weights=True,
            average_attn_weights=False
        )

        # 残差连接 + 层归一化
        out = self.layer_norm(modal_features + attn_output)

        # 前馈网络 + 残差连接
        out = self.ff_norm(out + self.feed_forward(out))

        return out, attention_weights


class GlobalTeacherModel(nn.Module):
    """
    全局教师模型

    作为服务器端的"知识吸收器"，通过拟合客户端上传的聚合 logits
    来吸收各客户端任务的特征，再通过蒸馏指导客户端训练。

    架构：
    1. 特征提取：复用 CLIP 预训练编码器（冻结）
    2. 自注意力融合：动态捕捉模态间交互
    3. 特征融合：残差连接保留原始信息 + MLP 输出
    """
    def __init__(
        self,
        model_name="openai/clip-vit-base-patch32",
        num_classes=6,
        embed_dim=512,
        num_heads=8,
        dropout=0.1,
        freeze_encoder=True
    ):
        """
        Args:
            model_name: CLIP 模型名称
            num_classes: 分类类别数
            embed_dim: 嵌入维度（CLIP 输出维度）
            num_heads: 注意力头数
            dropout: dropout 比率
            freeze_encoder: 是否冻结 CLIP 编码器
        """
        super().__init__()

        print(f"[GlobalModel] Loading CLIP: {model_name}...")
        self.clip_model = CLIPModel.from_pretrained(model_name)

        # 冻结或解冻 CLIP 编码器
        if freeze_encoder:
            for param in self.clip_model.parameters():
                param.requires_grad = False
            self.clip_model.eval()
            print("[GlobalModel] CLIP encoder frozen")
        else:
            print("[GlobalModel] CLIP encoder trainable")

        # ========== 自注意力融合模块 ==========
        print(f"[GlobalModel] Creating self-attention fusion (heads={num_heads})...")
        self.attention_fusion = SelfAttentionFusion(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # ========== 特征融合模块 ==========
        # 输入：attention 输出 (2*embed_dim) + 原始特征 (2*embed_dim) = 4*embed_dim
        # 输出：num_classes
        print(f"[GlobalModel] Creating fusion MLP (input_dim={embed_dim * 4})...")
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 4, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )

        # 初始化权重
        self._init_weights()

        # 统计参数
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        print(f"[GlobalModel] Trainable: {trainable_params:,} params")
        print(f"[GlobalModel] Total: {total_params:,} params")

        self.num_classes = num_classes
        self.embed_dim = embed_dim

    def _init_weights(self):
        """初始化 MLP 权重"""
        for module in self.fusion_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def extract_features(self, images=None, text_ids=None):
        """
        提取多模态特征

        Args:
            images: [B, 3, H, W] 图像批次
            text_ids: [B, seq_len] 文本 token IDs

        Returns:
            img_feat: [B, embed_dim] 图像特征
            txt_feat: [B, embed_dim] 文本特征
        """
        img_feat = None
        txt_feat = None

        # 图像特征提取
        if images is not None:
            if self.clip_model.training:
                vision_outputs = self.clip_model.vision_model(pixel_values=images)
                img_feat = vision_outputs.pooler_output  # [B, 768]
                # 投影到 embed_dim
                img_feat = self.clip_model.visual_projection(img_feat)  # [B, 512]
            else:
                with torch.no_grad():
                    vision_outputs = self.clip_model.vision_model(pixel_values=images)
                    img_feat = vision_outputs.pooler_output
                    img_feat = self.clip_model.visual_projection(img_feat)

        # 文本特征提取
        if text_ids is not None:
            if self.clip_model.training:
                text_outputs = self.clip_model.get_text_features(input_ids=text_ids)
                txt_feat = text_outputs  # [B, 512]
            else:
                with torch.no_grad():
                    text_outputs = self.clip_model.get_text_features(input_ids=text_ids)
                    txt_feat = text_outputs

        return img_feat, txt_feat

    def forward(self, images=None, text_ids=None, return_attention=False):
        """
        前向传播

        Args:
            images: [B, 3, H, W] 图像批次
            text_ids: [B, seq_len] 文本 token IDs
            return_attention: 是否返回注意力权重

        Returns:
            image_feat: [B, embed_dim] 图像特征（L2 归一化）
            text_feat: [B, embed_dim] 文本特征（L2 归一化）
            logits: [B, num_classes] 分类 logits
            attention_weights: [B, 2, 2] 注意力权重（仅当 return_attention=True）
        """
        # 1. 提取多模态特征
        img_feat, txt_feat = self.extract_features(images, text_ids)

        # 确保至少有一个模态的特征
        if img_feat is None and txt_feat is None:
            raise ValueError("至少需要提供 images 或 text_ids 之一")

        # 如果只有一个模态，复制一份作为伪双模态
        if img_feat is None:
            img_feat = txt_feat
        if txt_feat is None:
            txt_feat = img_feat

        # 保存归一化前的特征用于自注意力融合（保持模型输入分布稳定）
        img_feat_raw = img_feat
        txt_feat_raw = txt_feat

        # L2 归一化（仅用于返回和对比损失计算）
        img_feat_norm = F.normalize(img_feat, p=2, dim=1)
        txt_feat_norm = F.normalize(txt_feat, p=2, dim=1)

        # 2. 堆叠为 [B, 2, embed_dim]（用归一化前的特征）
        combined_features = torch.stack([img_feat_raw, txt_feat_raw], dim=1)  # [B, 2, 512]

        # 3. 自注意力融合
        attn_output, attention_weights = self.attention_fusion(combined_features)

        # 4. 特征融合：attention 输出 + 原始特征（残差连接）
        fused = torch.cat([
            attn_output.flatten(1),      # [B, 1024]
            combined_features.flatten(1)  # [B, 1024]
        ], dim=-1)  # [B, 2048]

        # 5. MLP 输出分类 logits
        logits = self.fusion_mlp(fused)  # [B, num_classes]

        if return_attention:
            return img_feat_norm, txt_feat_norm, logits, attention_weights
        return img_feat_norm, txt_feat_norm, logits


class GlobalTeacherModelWithResidual(nn.Module):
    """
    带残差连接的增强版全局模型

    在基础版上增加：
    1. 原始单模态特征的残差连接（防止信息丢失）
    2. 多尺度特征融合
    """
    def __init__(
        self,
        model_name="openai/clip-vit-base-patch32",
        num_classes=6,
        embed_dim=512,
        num_heads=8,
        dropout=0.1
    ):
        super().__init__()

        print(f"[GlobalModel-Res] Loading CLIP: {model_name}...")
        self.clip_model = CLIPModel.from_pretrained(model_name)

        # 冻结 CLIP
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_model.eval()

        # ========== 自注意力融合模块 ==========
        self.attention_fusion = SelfAttentionFusion(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # ========== 增强特征融合模块 ==========
        # 输入：attn 输出 (2*embed) + 原始特征 (2*embed) + 单模态特征 (2*embed) = 6*embed
        self.enhanced_fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 6, embed_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )

        self._init_weights()

        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[GlobalModel-Res] Trainable: {trainable_params:,} params")

    def _init_weights(self):
        for module in self.enhanced_fusion_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, images=None, text_ids=None):
        """
        前向传播（带残差连接）
        """
        # 1. 提取多模态特征
        img_feat, txt_feat = None, None

        with torch.no_grad():
            if images is not None:
                vision_outputs = self.clip_model.vision_model(pixel_values=images)
                img_feat = self.clip_model.visual_projection(vision_outputs.pooler_output)
            if text_ids is not None:
                txt_feat = self.clip_model.get_text_features(input_ids=text_ids)

        if img_feat is None and txt_feat is None:
            raise ValueError("至少需要提供 images 或 text_ids 之一")

        if img_feat is None:
            img_feat = txt_feat
        if txt_feat is None:
            txt_feat = img_feat

        # 2. 自注意力融合
        combined = torch.stack([img_feat, txt_feat], dim=1)  # [B, 2, 512]
        attn_output, _ = self.attention_fusion(combined)

        # 3. 增强融合：attn 输出 + 原始特征 + 单模态特征（残差）
        enhanced_fused = torch.cat([
            attn_output.flatten(1),        # [B, 1024] - 融合特征
            combined.flatten(1),           # [B, 1024] - 原始双模态特征
            img_feat,                      # [B, 512] - 图像残差
            txt_feat                       # [B, 512] - 文本残差
        ], dim=-1)  # [B, 3072]

        # 4. MLP 输出
        logits = self.enhanced_fusion_mlp(enhanced_fused)

        return logits
