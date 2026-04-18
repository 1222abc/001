"""
基于大小模型协同蒸馏的联邦多模态模型联合建模
教师模型：CLIP + LoRA 微调 + 可训练分类头

CLIP 主体冻结，通过 LoRA 适配器实现参数高效微调
"""
import os
# 必须在导入 transformers 之前设置环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "T"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPTokenizer

print("Loading MedicalTeacher:", __file__)

# 6 种胸部疾病的文本 prompt 模板
DISEASE_PROMPTS = [
    "Pneumonia",         # 肺炎
    "Edema",             # 水肿
    "Atelectasis",       # 肺不张
    "Cardiomegaly",      # 心脏肥大
    "Pleural Effusion",  # 胸腔积液
    "No Finding",        # 无异常
]


class LoRALinear(nn.Module):
    """
    LoRA 适配器：为预训练线性层添加低秩分解增量更新

    原理：
    - 原始权重 W 冻结
    - 增量更新：ΔW = B × A，其中 A∈R^(d×r), B∈R^(r×k)
    - 输出：Wx + BAx
    - 仅 A, B 可训练，参数量从 d×k 降至 r×(d+k)

    默认 rank=8，缩放因子 alpha=16（缩放比例 = alpha/rank = 2）
    """
    def __init__(self, linear: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.1):
        super(LoRALinear, self).__init__()
        self.linear = linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # LoRA 矩阵 A（Xavier 初始化）和 B（零初始化）
        # A: [in_features, rank], B: [rank, out_features]
        self.lora_A = nn.Linear(linear.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, linear.out_features, bias=False)

        #  dropout 防止过拟合
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # 初始化
        nn.init.xavier_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始输出 + LoRA 增量（缩放后）
        base_output = self.linear(x)
        lora_output = self.dropout(self.lora_A(x))
        lora_output = self.lora_B(lora_output) * self.scaling
        return base_output + lora_output

    def merge_weights(self):
        """合并 LoRA 权重到原始线性层（用于推理加速）"""
        with torch.no_grad():
            delta_W = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
            self.linear.weight.data.add_(delta_W)
            # 合并后可以移除 LoRA 参数
            self.lora_A = None
            self.lora_B = None


def apply_lora_to_clip_vision(clip_vision_encoder, rank=8, alpha=16.0, dropout=0.1, target_modules=None):
    """
    对 CLIP Vision Encoder 应用 LoRA 适配器

    仅对 Attention 的 Q/V 投影层应用 LoRA（最高效）

    Args:
        clip_vision_encoder: CLIP vision_model
        rank: LoRA 秩（默认 8）
        alpha: LoRA 缩放因子（默认 16）
        dropout: dropout 率（默认 0.1）
        target_modules: 要应用 LoRA 的模块名列表（默认 ["q_proj", "v_proj"]）

    Returns:
        lora_modules: 可训练的 LoRA 模块列表
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    lora_modules = []

    for name, module in clip_vision_encoder.named_modules():
        # 匹配目标层（CLIP ViT 的 Attention 投影）
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                # 替换为 LoRALinear
                parent_name = name.rsplit('.', 1)[0]
                module_name = name.rsplit('.', 1)[1]
                parent = dict(clip_vision_encoder.named_modules())[parent_name] if parent_name else clip_vision_encoder

                lora_layer = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent, module_name, lora_layer)
                lora_modules.append(lora_layer)

    return lora_modules


class MedicalTeacher(nn.Module):
    """
    Teacher 模型：CLIP + LoRA 微调 + 可训练分类头
    - CLIP 主体：冻结，提供图文双模态特征
    - LoRA 适配器：可训练 (~1-2M 参数)，参数高效微调
    - 分类头：可训练 (~3K 参数)，适配医学领域
    """
    def __init__(self, model_name="openai/clip-vit-base-patch32", num_classes=6,
                 use_lora=True, lora_rank=8, lora_alpha=16.0, lora_dropout=0.1):
        super(MedicalTeacher, self).__init__()

        # ========== CLIP 主体（冻结）==========
        print(f"[Teacher] Loading CLIP: {model_name}...")
        self.model = CLIPModel.from_pretrained(model_name)

        # 冻结 CLIP 全部参数
        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()

        # 初始化 tokenizer
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)

        # ========== LoRA 适配器（可选）==========
        self.use_lora = use_lora
        self.lora_modules = []

        if use_lora:
            print(f"[Teacher] Applying LoRA to vision encoder (rank={lora_rank}, alpha={lora_alpha})...")
            self.lora_modules = apply_lora_to_clip_vision(
                self.model.vision_model,
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target_modules=["q_proj", "v_proj"]
            )

            # 解冻 LoRA 参数
            for lora_module in self.lora_modules:
                for param in lora_module.parameters():
                    param.requires_grad = True

            lora_params = sum(p.numel() for m in self.lora_modules for p in m.parameters())
            print(f"[Teacher] LoRA: {lora_params:,} trainable params (rank={lora_rank})")

        # ========== 可训练分类头（~3K 参数）==========
        print(f"[Teacher] Adding trainable classifier (num_classes={num_classes})...")
        # CLIP ViT-B/32 的输出维度是 768，需要投影到 512 与学生模型对齐
        self.feature_proj = nn.Linear(768, 512, bias=False)
        nn.init.xavier_uniform_(self.feature_proj.weight)
        # 确保 feature_proj 可训练
        for param in self.feature_proj.parameters():
            param.requires_grad = True

        # 分类头使用投影后的 512 维特征
        self.classifier = nn.Linear(512, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        # 统计参数
        classifier_params = sum(p.numel() for p in self.classifier.parameters())  # 512 * 6 + 6 = 3078
        proj_params = sum(p.numel() for p in self.feature_proj.parameters())  # 768 * 512 = 393216
        lora_params = sum(p.numel() for m in self.lora_modules for p in m.parameters()) if use_lora else 0
        frozen_params = sum(p.numel() for p in self.model.parameters())

        total_trainable = classifier_params + proj_params + lora_params
        print(f"[Teacher] Trainable: {total_trainable:,} params (classifier={classifier_params:,}, proj={proj_params:,}, LoRA={lora_params:,})")
        print(f"[Teacher] Frozen: {frozen_params:,} params (CLIP backbone)")

        # 预计算疾病 prompt 特征（用于零样本分类，可选）
        self.num_classes = num_classes
        self.register_buffer('disease_prompt_features', self._compute_disease_prompts())

    def _compute_disease_prompts(self):
        """预计算疾病 prompt 的文本特征（作为零样本分类权重）"""
        prompts = [f"A chest X-ray showing {disease}" for disease in DISEASE_PROMPTS[:self.num_classes]]
        text_inputs = self.tokenizer(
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
        输入：
          - images: [B, 3, H, W] 图像批次
          - text_ids: [B, seq_len] 文本 token ID

        返回：
          - image_feat: [B, 512] 图像特征（L2 归一化，LoRA 微调）
          - text_feat: [B, 512] 文本特征（L2 归一化，冻结）
          - logits: [B, num_classes] 分类 logits（通过可训练分类头 + LoRA）
        """
        image_feat = None
        text_feat = None
        logits = None

        # 图像编码（LoRA 微调模式下需要启用梯度）
        if images is not None:
            if self.use_lora and self.training:
                # LoRA 微调：需要计算梯度，直接从 vision_model 获取 768 维原始特征
                vision_outputs = self.model.vision_model(pixel_values=images)
                image_features = vision_outputs.pooler_output  # [B, 768]
            else:
                # 冻结模式/eval：不计算梯度，同样获取 768 维原始特征
                # 注意：不能用 get_image_features()，因为它返回已投影的 512 维
                with torch.no_grad():
                    vision_outputs = self.model.vision_model(pixel_values=images)
                    image_features = vision_outputs.pooler_output  # [B, 768]

            # 统一投影到 512 维（与学生模型对齐）
            image_feat = self.feature_proj(image_features)
            image_feat = image_feat / image_feat.norm(p=2, dim=-1, keepdim=True)

            # 分类头（可训练）
            logits = self.classifier(image_feat)

        # 文本编码（冻结）
        if text_ids is not None:
            with torch.no_grad():
                outputs = self.model.get_text_features(input_ids=text_ids)
                if isinstance(outputs, torch.Tensor):
                    text_features = outputs
                elif hasattr(outputs, "pooler_output"):
                    text_features = outputs.pooler_output
                else:
                    text_features = outputs[0]
                text_feat = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

        return image_feat, text_feat, logits
