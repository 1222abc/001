"""
服务器模型（全局模型）
与客户端学生模型架构相同，但在服务器端更新
"""
import os
# 必须在导入 transformers 之前设置环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torchvision.models as models
from transformers import CLIPModel


class ServerModel(nn.Module):
    """
    服务器模型 f₀：与 Student 同架构的轻量级双分支网络
    在公共数据集 D₀ 上通过聚合客户端预测进行更新
    """
    def __init__(self, feature_dim=512, vision_backbone="resnet18",
                 clip_model_name="openai/clip-vit-base-patch32", num_classes=6):
        super(ServerModel, self).__init__()

        # ========== 视觉分支：ResNet-18（ImageNet 预训练）==========
        print(f"[Server] Loading ResNet-18 with ImageNet weights...")
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        self.vision_encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.vision_proj = nn.Linear(512, feature_dim)
        nn.init.xavier_uniform_(self.vision_proj.weight)
        nn.init.zeros_(self.vision_proj.bias)

        print(f"[Server] ResNet-18 loaded (feature dim: 512 → {feature_dim})")

        # ========== 文本分支：复用 CLIP 词嵌入 ==========
        print(f"[Server] Loading CLIP text embeddings from {clip_model_name}...")
        clip_model = CLIPModel.from_pretrained(clip_model_name)

        self.text_embedding = clip_model.text_model.embeddings.token_embedding
        self.text_position = clip_model.text_model.embeddings.position_embedding

        # 冻结 CLIP 嵌入参数
        for param in self.text_embedding.parameters():
            param.requires_grad = False
        for param in self.text_position.parameters():
            param.requires_grad = False

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            dim_feedforward=2048,
            batch_first=True,
            dropout=0.1
        )
        self.text_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.text_proj = nn.Linear(512, feature_dim)

        # ========== 多标签分类头 ==========
        self.classifier = nn.Linear(512, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        print(f"[Server] Classification head added (num_classes: {num_classes})")

    def forward(self, images=None, text_ids=None):
        """
        返回：
          - image_feat: [B, 512] 图像特征（L2 归一化）
          - text_feat: [B, 512] 文本特征（L2 归一化）
          - logits: [B, num_classes] 分类 logits
        """
        image_feat = None
        text_feat = None
        logits = None

        if images is not None:
            x = self.vision_encoder(images)
            clip_img_feat = x.squeeze(-1).squeeze(-1)
            image_feat = self.vision_proj(clip_img_feat)
            image_feat = image_feat / (image_feat.norm(p=2, dim=-1, keepdim=True) + 1e-8)
            logits = self.classifier(image_feat)

        if text_ids is not None:
            batch_size, seq_len = text_ids.shape
            positions = torch.arange(seq_len, device=text_ids.device).unsqueeze(0)
            txt_feat = self.text_embedding(text_ids) + self.text_position(positions)
            txt_feat = self.text_transformer(txt_feat)
            txt_feat = txt_feat[:, 0, :]
            text_feat = self.text_proj(txt_feat)
            text_feat = text_feat / (text_feat.norm(p=2, dim=-1, keepdim=True) + 1e-8)

        return image_feat, text_feat, logits


class FrozenTeacher(nn.Module):
    """
    冻结的教师模型 f_teacher：CLIP ViT-B/32
    用于提供知识蒸馏的软标签
    """
    def __init__(self, model_name="openai/clip-vit-base-patch32", num_classes=6):
        super(FrozenTeacher, self).__init__()
        print(f"[Teacher] Loading frozen CLIP teacher: {model_name}...")
        self.model = CLIPModel.from_pretrained(model_name)

        # 冻结所有参数
        for param in self.parameters():
            param.requires_grad = False

        self.eval()

        # 预计算疾病 prompt 特征（用于分类）
        self.num_classes = num_classes
        self.disease_prompts = [
            "Pneumonia", "Edema", "Atelectasis",
            "Cardiomegaly", "Pleural Effusion", "No Finding"
        ][:num_classes]

        # 注册 buffer（不视为模型参数）
        self.register_buffer('prompt_features', self._compute_prompt_features())

        print(f"[Teacher] CLIP teacher loaded and frozen (num_classes={num_classes})")

    def _compute_prompt_features(self):
        """预计算疾病 prompt 特征"""
        prompts = [f"A chest X-ray showing {disease}" for disease in self.disease_prompts]
        text_inputs = self.model.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors='pt'
        )
        with torch.no_grad():
            text_outputs = self.model.get_text_features(**text_inputs)
            prompt_features = text_outputs / text_outputs.norm(p=2, dim=-1, keepdim=True)
        return prompt_features  # [num_classes, 512]

    def forward(self, images=None, text_ids=None):
        """
        返回：
          - image_feat: [B, 512] 图像特征（L2 归一化）
          - text_feat: [B, 512] 文本特征（L2 归一化）
          - logits: [B, num_classes] 分类 logits（零样本）
        """
        image_feat = None
        text_feat = None
        logits = None

        if images is not None:
            with torch.no_grad():
                vision_outputs = self.model.vision_model(pixel_values=images)
                image_feat = vision_outputs.pooler_output
                image_feat = image_feat / (image_feat.norm(p=2, dim=-1, keepdim=True) + 1e-8)

                # 计算分类 logits
                logits = 100.0 * (image_feat @ self.prompt_features.T)

        if text_ids is not None:
            with torch.no_grad():
                text_outputs = self.model.text_model(input_ids=text_ids)
                text_feat = text_outputs.pooler_output
                text_feat = text_feat / (text_feat.norm(p=2, dim=-1, keepdim=True) + 1e-8)

        return image_feat, text_feat, logits
