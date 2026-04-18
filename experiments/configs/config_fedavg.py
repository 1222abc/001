"""
FedAvg 基线实验配置

与主实验 (Ours) 的区别:
- FedAvg: 标准联邦平均算法（无蒸馏）
- Ours: 双向蒸馏 + 反向学习

为确保公平对比，除蒸馏机制外其他配置完全一致。
"""
import sys
sys.path.insert(0, '..')

import config as cfg

# ========== 实验标识 ==========
EXPERIMENT_NAME = "fedavg_baseline"
LOG_DIR = "./results_fedavg/logs"
CHECKPOINT_DIR = "./results_fedavg/checkpoints"

# ========== 联邦学习配置 ==========
FEDAVG_ROUNDS = 25  # 与主实验一致

# ========== 训练配置 ==========
# 与主实验保持一致
LEARNING_RATE = cfg.LEARNING_RATE
LOCAL_EPOCHS = cfg.LOCAL_EPOCHS
BATCH_SIZE = cfg.BATCH_SIZE
GRADIENT_MASK_RATIO = 0.0

# ========== 损失权重 (FedAvg 无蒸馏，只用任务损失) ==========
# 公共数据 D0: 只用任务损失
TASK_WEIGHT_PUBLIC = 1.0
LOGIT_DISTILL_WEIGHT_PUBLIC = 0.0   # ← FedAvg 无蒸馏
IMG_TEXT_ALIGN_WEIGHT_PUBLIC = 0.0  # ← FedAvg 无蒸馏

# 私有数据 Dk: 只用任务损失
TASK_WEIGHT_PRIVATE = 1.0
LOGIT_DISTILL_WEIGHT_PRIVATE = 0.0  # ← FedAvg 无蒸馏
IMG_TEXT_ALIGN_WEIGHT_PRIVATE = 0.0 # ← FedAvg 无蒸馏

# ========== FedAvg 特有配置 ==========
USE_BIDIRECTIONAL_DISTILL = False  # 不启用双向蒸馏

print(f"[FedAvg Config] Experiment: {EXPERIMENT_NAME}")
print(f"[FedAvg Config] 蒸馏权重已关闭 (纯 FedAvg)")
