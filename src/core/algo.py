"""
核心算法模块 - 损失函数（极简版）

用于大小模型协同蒸馏的联邦多模态学习：

保留的核心损失函数（4 个）：
- bce_classification_loss: 多标签分类损失（主任务）
- logit_distillation_loss: Logit 蒸馏损失（知识蒸馏核心）
- image_text_alignment_loss: 多模态对齐损失（模态对齐核心）
- global_model_learning_loss: 全局模型反向学习损失（双向蒸馏）

工具函数：
- compute_client_drift: 客户端漂移监控（非损失）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def bce_classification_loss(logits, labels):
    """
    多标签分类损失（BCEWithLogitsLoss）

    用于从图像特征预测胸部疾病的概率。

    Args:
        logits: [B, num_classes] 分类 logits
        labels: [B, num_classes] 多标签 Ground Truth

    Returns:
        loss: BCE 损失值
    """
    return F.binary_cross_entropy_with_logits(logits, labels)


def logit_distillation_loss(student_logits, teacher_logits, temperature=2.0):
    """
    Logit 蒸馏损失（Knowledge Distillation）

    将教师模型的知识蒸馏到学生模型的核心机制。

    原理：
    - 使用温度参数软化概率分布
    - 学生模型的软概率逼近教师模型（KL 散度）

    Args:
        student_logits: [B, num_classes] 学生 logits
        teacher_logits: [B, num_classes] 教师 logits（冻结）
        temperature: 蒸馏温度，默认 2.0

    Returns:
        loss: 标量，Logit 蒸馏损失值
    """
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()
    kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
    return kl_loss * (temperature ** 2)


def image_text_alignment_loss(
    student_img_feat, student_txt_feat,
    teacher_img_feat, teacher_txt_feat,
    temperature=0.07
):
    """
    统一的多模态对齐损失

    整合三类对齐：
    1. 同模态对齐：student_img → teacher_img, student_txt → teacher_txt
    2. 跨模态对齐：student_img → teacher_txt, student_txt → teacher_img
    3. 学生内部对齐：student_img ↔ student_txt

    权重：同模态 40% + 跨模态 40% + 内部 20%

    Args:
        student_img_feat: [B, 512] 学生图像特征（L2 归一化）
        student_txt_feat: [B, 512] 学生文本特征（L2 归一化）
        teacher_img_feat: [B, 512] 教师图像特征（L2 归一化）
        teacher_txt_feat: [B, 512] 教师文本特征（L2 归一化）
        temperature: 温度参数，默认 0.07

    Returns:
        loss: 标量，统一对齐损失值
        loss_dict: 分项损失字典
    """
    batch_size = student_img_feat.shape[0]
    labels = torch.arange(batch_size, device=student_img_feat.device)

    # 同模态对齐
    logits_img_img = torch.matmul(student_img_feat, teacher_img_feat.T) / temperature
    intra_img_loss = F.cross_entropy(logits_img_img, labels)
    logits_txt_txt = torch.matmul(student_txt_feat, teacher_txt_feat.T) / temperature
    intra_txt_loss = F.cross_entropy(logits_txt_txt, labels)
    intra_modal_loss = (intra_img_loss + intra_txt_loss) / 2

    # 跨模态对齐
    logits_simg_ttxt = torch.matmul(student_img_feat, teacher_txt_feat.T) / temperature
    cross_img2txt_loss = F.cross_entropy(logits_simg_ttxt, labels)
    logits_stxt_timg = torch.matmul(student_txt_feat, teacher_img_feat.T) / temperature
    cross_txt2img_loss = F.cross_entropy(logits_stxt_timg, labels)
    cross_modal_loss = (cross_img2txt_loss + cross_txt2img_loss) / 2

    # 学生内部对齐
    logits_internal = student_img_feat @ student_txt_feat.T / temperature
    internal_loss = F.cross_entropy(logits_internal, labels)

    # 加权总损失
    total_loss = 0.4 * intra_modal_loss + 0.4 * cross_modal_loss + 0.2 * internal_loss

    return total_loss, {
        'intra_modal': intra_modal_loss.item(),
        'cross_modal': cross_modal_loss.item(),
        'internal_align': internal_loss.item()
    }


def global_model_learning_loss(
    global_logits,
    aggregated_client_logits,
    real_labels=None,
    beta=0.5
):
    """
    全局模型的反向学习损失

    全局模型拟合客户端聚合 logits（吸收集体智慧）+ 真实标签（防止偏离）。

    Args:
        global_logits: [B, num_classes] 全局模型 logits
        aggregated_client_logits: [B, num_classes] 客户端聚合 logits
        real_labels: [B, num_classes] 真实标签（可选）
        beta: 权重参数 (0~1)，默认 0.5

    Returns:
        total_loss: 总损失
        loss_dict: {'absorb': ..., 'ce': ...}
    """
    absorb_loss = F.mse_loss(global_logits, aggregated_client_logits.detach())

    if real_labels is not None:
        ce_loss = bce_classification_loss(global_logits, real_labels)
    else:
        ce_loss = torch.tensor(0.0, device=global_logits.device)

    total_loss = beta * absorb_loss + (1 - beta) * ce_loss

    return total_loss, {
        'absorb': absorb_loss.item(),
        'ce': ce_loss.item() if isinstance(ce_loss, torch.Tensor) else ce_loss
    }


def compute_client_drift(client_predictions_list):
    """
    计算客户端漂移程度（监控指标，非损失函数）

    通过计算各客户端预测概率的标准差衡量漂移。
    使用概率空间而非原始 logits，可以避免模型置信度上升时
    仅因数值尺度变大而放大“假漂移”。

    Args:
        client_predictions_list: list of [N, num_classes] tensors

    Returns:
        drift_value: 漂移值（标量）
        drift_per_class: [num_classes] 每类漂移值
    """
    if len(client_predictions_list) < 2:
        return 0.0, torch.zeros(1)

    probs = torch.stack([torch.sigmoid(p) for p in client_predictions_list], dim=0)
    std_per_sample_class = probs.std(dim=0, unbiased=False)
    drift_value = std_per_sample_class.mean().item()
    drift_per_class = std_per_sample_class.mean(dim=0)

    return drift_value, drift_per_class
