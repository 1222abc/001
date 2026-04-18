"""
Ablation-only global model variants.

These classes are added as new files so the original model implementation
remains untouched.
"""
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel


class GlobalTeacherModelNoAttention(nn.Module):
    """
    Global model variant without self-attention fusion.

    It keeps the CLIP dual-encoder backbone but directly concatenates
    image/text features before the MLP classifier.
    """

    def __init__(
        self,
        model_name="openai/clip-vit-base-patch32",
        num_classes=6,
        embed_dim=512,
        dropout=0.1,
        freeze_encoder=True,
    ):
        super().__init__()

        print(f"[GlobalModel-NoAttn] Loading CLIP: {model_name}...")
        self.clip_model = CLIPModel.from_pretrained(model_name)

        if freeze_encoder:
            for param in self.clip_model.parameters():
                param.requires_grad = False
            self.clip_model.eval()
            print("[GlobalModel-NoAttn] CLIP encoder frozen")
        else:
            print("[GlobalModel-NoAttn] CLIP encoder trainable")

        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

        self._init_weights()
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        print(f"[GlobalModel-NoAttn] Trainable: {trainable_params:,} params")
        print(f"[GlobalModel-NoAttn] Total: {total_params:,} params")

    def _init_weights(self):
        for module in self.fusion_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def extract_features(self, images=None, text_ids=None):
        img_feat = None
        txt_feat = None

        if images is not None:
            if self.clip_model.training:
                vision_outputs = self.clip_model.vision_model(pixel_values=images)
                img_feat = self.clip_model.visual_projection(vision_outputs.pooler_output)
            else:
                with torch.no_grad():
                    vision_outputs = self.clip_model.vision_model(pixel_values=images)
                    img_feat = self.clip_model.visual_projection(vision_outputs.pooler_output)

        if text_ids is not None:
            if self.clip_model.training:
                txt_feat = self.clip_model.get_text_features(input_ids=text_ids)
            else:
                with torch.no_grad():
                    txt_feat = self.clip_model.get_text_features(input_ids=text_ids)

        return img_feat, txt_feat

    def forward(self, images=None, text_ids=None):
        img_feat, txt_feat = self.extract_features(images, text_ids)

        if img_feat is None and txt_feat is None:
            raise ValueError("至少需要提供 images 或 text_ids 之一")

        if img_feat is None:
            img_feat = txt_feat
        if txt_feat is None:
            txt_feat = img_feat

        img_feat_norm = F.normalize(img_feat, p=2, dim=1)
        txt_feat_norm = F.normalize(txt_feat, p=2, dim=1)

        fused = torch.cat([img_feat, txt_feat], dim=-1)
        logits = self.fusion_mlp(fused)

        return img_feat_norm, txt_feat_norm, logits

