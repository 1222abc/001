"""
学生模型（轻量级）
与服务器模型架构相同，用于客户端本地训练
"""
import os
# 必须在导入 transformers 之前设置环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torchvision.models as models
from transformers import CLIPModel

class MedicalStudent(nn.Module):
    """
    Student 模型：基于 ResNet-18 的轻量级双分支特征提取网络 + 多标签分类头
    视觉分支使用 ResNet-18（ImageNet 预训练），文本分支复用 CLIP 词嵌入 + 轻量 Transformer
    分类头：从图像特征预测 14 种胸部疾病的概率
    """
    def __init__(self, feature_dim=512, vision_backbone="resnet18",
                 clip_model_name="openai/clip-vit-base-patch32", num_classes=6):
        """
        Args:
            feature_dim: 特征投影维度（默认 512，与 CLIP 教师对齐）
            vision_backbone: 视觉骨干网络（默认 resnet18）
            clip_model_name: CLIP 模型名称（用于文本嵌入复用）
            num_classes: 分类类别数（默认 14 种胸部疾病）
        """
        super(MedicalStudent, self).__init__()

        # ========== 视觉分支：ResNet-18（ImageNet 预训练）==========
        print(f"[Student] Loading ResNet-18 with ImageNet weights...")
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # 移除最后的全连接层和池化，保留到 global average pooling
        self.vision_encoder = nn.Sequential(*list(resnet.children())[:-1])  # 输出 [B, 512, 1, 1]

        # 投影层：512 -> 512（与 CLIP 教师同一空间）
        # 使用 Xavier 初始化学习从 ImageNet 特征到 CLIP 特征的映射
        self.vision_proj = nn.Linear(512, feature_dim)
        nn.init.xavier_uniform_(self.vision_proj.weight)
        nn.init.zeros_(self.vision_proj.bias)

        print(f"[Student] ResNet-18 loaded (feature dim: 512 → {feature_dim})")

        # ========== 文本分支：复用 CLIP 词嵌入 ==========
        print(f"[Student] Loading CLIP text embeddings from {clip_model_name}...")
        clip_model = CLIPModel.from_pretrained(clip_model_name)

        # 复用 CLIP 的词嵌入层（冻结）
        self.text_embedding = clip_model.text_model.embeddings.token_embedding
        # 复用位置编码（冻结）
        self.text_position = clip_model.text_model.embeddings.position_embedding

        # 冻结 CLIP 嵌入参数
        for param in self.text_embedding.parameters():
            param.requires_grad = False
        for param in self.text_position.parameters():
            param.requires_grad = False

        # 轻量级 Transformer 编码器（2 层）- 替换 CLIP 的完整编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            dim_feedforward=2048,
            batch_first=True,
            dropout=0.1
        )
        self.text_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # 文本特征投影（保持与视觉特征同一空间）
        self.text_proj = nn.Linear(512, feature_dim)

        # ========== 多标签分类头 ==========
        # 从图像特征预测 14 种胸部疾病的概率
        self.classifier = nn.Linear(512, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        print(f"[Student] Classification head added (num_classes: {num_classes})")
        print(f"[Student] CLIP text embeddings loaded (frozen)")

    def forward(self, images=None, text_ids=None):
        """
        输入：
          - images: [B, 3, H, W] 图像批次（可选）
          - text_ids: [B, seq_len] 文本 token ID（可选）

        返回：
          - image_feat: [B, 512] 图像特征（L2 归一化）
          - text_feat: [B, 512] 文本特征（L2 归一化）
          - logits: [B, num_classes] 分类 logits（仅当 images 不为 None 时）
        """
        image_feat = None
        text_feat = None
        logits = None

        # 视觉编码（ResNet-18）
        if images is not None:
            # ResNet 特征提取：[B, 3, H, W] -> [B, 512, 1, 1]
            x = self.vision_encoder(images)
            # Global average pooling: [B, 512, 1, 1] -> [B, 512]
            clip_img_feat = x.squeeze(-1).squeeze(-1)
            # 投影
            image_feat = self.vision_proj(clip_img_feat)
            # L2 归一化（与教师模型输出对齐）
            image_feat = image_feat / (image_feat.norm(p=2, dim=-1, keepdim=True) + 1e-8)
            # 分类 logits
            logits = self.classifier(image_feat)

        # 文本编码
        if text_ids is not None:
            batch_size, seq_len = text_ids.shape
            # Embedding + 位置编码
            positions = torch.arange(seq_len, device=text_ids.device).unsqueeze(0)
            txt_feat = self.text_embedding(text_ids) + self.text_position(positions)
            # Transformer 编码
            txt_feat = self.text_transformer(txt_feat)
            # 池化：取第一个位置的特征（类似 [CLS]）
            txt_feat = txt_feat[:, 0, :]
            # 投影 + 归一化
            text_feat = self.text_proj(txt_feat)
            text_feat = text_feat / (text_feat.norm(p=2, dim=-1, keepdim=True) + 1e-8)

        return image_feat, text_feat, logits
