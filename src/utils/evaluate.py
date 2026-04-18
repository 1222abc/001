import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score


def evaluate_classification(all_logits, all_labels, num_classes=6):
    """
    多标签分类评估函数（医学影像 - 胸部疾病）

    计算宏平均 AUC 和 mAP 两个核心指标。

    参数说明：
    - all_logits: [N, num_classes] 模型预测的 logits（未经过激活）
    - all_labels: [N, num_classes] 真实的疾病标签（0 或 1）
    - num_classes: 疾病类别数，默认 6

    为什么需要 Sigmoid 和 NumPy 转换？

    1. Sigmoid 激活的必要性：
       - 模型输出的 logits 是任意实数，范围 (-∞, +∞)
       - AUC 和 AP 需要的是"概率"或"置信度"，范围 [0, 1]
       - Sigmoid 将 logits 映射到 (0, 1)，解释为"患病概率"
       - 注意：这里不用 Softmax，因为是多标签任务（每个类别独立）

    2. NumPy 转换的必要性：
       - scikit-learn 的 roc_auc_score 和 average_precision_score 只接受 NumPy 数组
       - 必须先调用 .cpu() 将 Tensor 从 GPU 移到 CPU，再转换为 NumPy
       - 如果 Tensor 在 GPU 上直接 .numpy() 会报错

    返回：
    - metrics: dict，包含 macro_auc 和 mAP
    """
    # ========== 1. Sigmoid 激活：logits → 概率 ==========
    # 多标签任务：每个类别独立，使用 Sigmoid 而非 Softmax
    probs = torch.sigmoid(all_logits)

    # ========== 2. 转换到 CPU 并转为 NumPy ==========
    # scikit-learn 只接受 NumPy 数组，且数据必须在 CPU 上
    probs_np = probs.cpu().numpy()  # [N, num_classes]
    labels_np = all_labels.cpu().numpy()  # [N, num_classes]

    # ========== 3. 计算 Macro-AUC ==========
    # AUC (Area Under ROC Curve)：衡量模型区分正负样本的能力
    # Macro 平均：对每个类别分别计算 AUC，然后取算术平均
    # 特点：对罕见病（如气胸）更敏感，适合类别不平衡场景
    auc_scores = []
    for c in range(num_classes):
        try:
            # 检查该类别是否只有一个类别（无法计算 AUC）
            if len(np.unique(labels_np[:, c])) < 2:
                auc_scores.append(0.5)  # 随机猜测水平
            else:
                auc = roc_auc_score(labels_np[:, c], probs_np[:, c])
                auc_scores.append(auc)
        except ValueError:
            auc_scores.append(0.5)
    macro_auc = np.mean(auc_scores)

    # ========== 4. 计算 mAP (mean Average Precision) ==========
    # AP (Average Precision)：PR 曲线下面积，综合考虑精确率和召回率
    # mAP：对每个类别分别计算 AP，然后取算术平均
    # 特点：医学诊断常用指标，更关注阳性样本的检索质量
    ap_scores = []
    for c in range(num_classes):
        try:
            ap = average_precision_score(labels_np[:, c], probs_np[:, c])
            ap_scores.append(ap)
        except ValueError:
            ap_scores.append(0.0)
    mAP = np.mean(ap_scores)

    # ========== 5. 打印并返回结果 ==========
    print("\n" + "=" * 50)
    print(f"多标签分类评估结果 ({num_classes}种胸部疾病)")
    print("=" * 50)
    print(f"  宏平均 AUC: {macro_auc:.4f}")
    print(f"  mAP:        {mAP:.4f}")
    print("=" * 50)

    return {
        'macro_auc': macro_auc,
        'mAP': mAP
    }


def evaluate_classification_model(student_model, teacher_model, test_loader, device, num_classes=6, compute_loss=False):
    """
    多标签分类模型评估主函数

    流程：
    1. 遍历测试集，收集学生模型的所有 logits 和真实标签
    2. 调用 evaluate_classification 计算 AUC 和 mAP
    3. 可选：计算验证集损失（用于过拟合监控）

    参数：
    - student_model: 学生模型（待评估）
    - teacher_model: 教师模型（保留参数，用于兼容）
    - test_loader: 测试集 DataLoader
    - device: 计算设备
    - num_classes: 疾病类别数，默认 6
    - compute_loss: 是否计算验证集损失，默认 False

    返回：
    - results: dict，包含 macro_auc、mAP、loss（如果 compute_loss=True）
    """
    student_model.eval()

    all_logits = []
    all_labels = []
    total_loss = 0.0
    batch_count = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)  # [N, num_classes] 多标签 Ground Truth

            # 学生模型：提取 logits
            _, _, logits = student_model(images=images, text_ids=input_ids)
            all_logits.append(logits)
            all_labels.append(labels)

            # 计算验证集损失（可选）
            if compute_loss:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
                total_loss += loss.item()
                batch_count += 1

    # 拼接所有批次的数据
    logits = torch.cat(all_logits, dim=0)  # [N, num_classes]
    labels = torch.cat(all_labels, dim=0)  # [N, num_classes]

    print(f"\n评估样本数：{logits.shape[0]}")

    # 计算多标签分类指标（AUC, mAP）
    cls_results = evaluate_classification(logits, labels, num_classes=num_classes)

    # 恢复学生模型训练模式
    student_model.train()

    results = {
        'macro_auc': cls_results['macro_auc'],
        'mAP': cls_results['mAP']
    }

    # 添加验证集损失（如果计算了）
    if compute_loss and batch_count > 0:
        results['loss'] = total_loss / batch_count
        print(f"  评估 Loss: {results['loss']:.4f}")

    return results
