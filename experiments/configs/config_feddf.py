"""
FedDF 基线实验配置

FedDF (Federated Distillation and Fusion):
1. 客户端本地训练（无蒸馏）
2. 服务器聚合客户端 logits
3. 服务器用聚合 logits 蒸馏训练全局模型

与 FedAvg 的区别:
- FedAvg: 聚合后直接下发，无额外训练
- FedDF: 聚合后用公共数据蒸馏训练全局模型

与 Ours 的区别:
- FedDF: 单向蒸馏（服务器学习客户端）
- Ours: 双向蒸馏（服务器↔客户端互相学习）
"""
import sys
sys.path.insert(0, '..')

import config as cfg

# ========== 实验标识 ==========
EXPERIMENT_NAME = "feddf_baseline"
LOG_DIR = "./logs_feddf"
CHECKPOINT_DIR = "./checkpoints_feddf"

# ========== 联邦学习配置 ==========
FEDDF_ROUNDS = 30  # 与主实验一致

# ========== 训练配置 ==========
# 与主实验一致
LEARNING_RATE = cfg.LEARNING_RATE
LOCAL_EPOCHS = cfg.LOCAL_EPOCHS
BATCH_SIZE = cfg.BATCH_SIZE

# ========== 损失权重 ==========
# 公共数据 D0: 蒸馏 + CE 联合训练
TASK_WEIGHT_PUBLIC = 0.5       # CE 损失权重（与蒸馏平衡）
LOGIT_DISTILL_WEIGHT_PUBLIC = 0.5   # 蒸馏损失权重
IMG_TEXT_ALIGN_WEIGHT_PUBLIC = 0.0  # 不用多模态对齐

# 私有数据 Dk: 只用任务损失（客户端无蒸馏）
TASK_WEIGHT_PRIVATE = 1.0
LOGIT_DISTILL_WEIGHT_PRIVATE = 0.0  # 客户端无蒸馏
IMG_TEXT_ALIGN_WEIGHT_PRIVATE = 0.0

# ========== FedDF 特有配置 ==========
# 蒸馏温度（软化 logits）
DISTILL_TEMPERATURE = 2.0

# FedDF 损失权重（蒸馏 vs CE）
FEDDF_ALPHA = 0.5  # 蒸馏损失占比，0.5=蒸馏和 CE 各半

print(f"[FedDF Config] Experiment: {EXPERIMENT_NAME}")
print(f"[FedDF Config] 服务器端使用 logits 蒸馏")
print(f"[FedDF Config] 蒸馏权重 alpha={FEDDF_ALPHA}, 温度 T={DISTILL_TEMPERATURE}")
print(f"[FedDF Config] 每轮下发全局模型到客户端")
