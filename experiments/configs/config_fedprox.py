"""
FedProx 基线实验配置

FedProx (Federated Learning with Proximal Term):
在 FedAvg 基础上添加近端正则项，限制客户端偏离全局模型太远

核心公式:
loss = 任务损失 + μ * ||w - w_global||²

与 FedAvg 的区别:
- FedAvg: 纯本地训练，无约束
- FedProx: 添加近端正则，客户端保持在全局模型附近

与 Ours 的区别:
- FedProx: 通过正则项限制漂移
- Ours: 通过双向蒸馏锚定客户端
"""
import sys
sys.path.insert(0, '..')

import config as cfg

# ========== 实验标识 ==========
EXPERIMENT_NAME = "fedprox_baseline"
LOG_DIR = "./results_fedprox/logs"
CHECKPOINT_DIR = "./results_fedprox/checkpoints"

# ========== 联邦学习配置 ==========
FEDPROX_ROUNDS =25 # 与主实验一致

# ========== 训练配置 ==========
LEARNING_RATE = cfg.LEARNING_RATE
LOCAL_EPOCHS = cfg.LOCAL_EPOCHS
BATCH_SIZE = cfg.BATCH_SIZE
GRADIENT_MASK_RATIO = 0.0

# ========== FedProx 特有配置 ==========
# 近端正则强度 μ
# μ = 0: 退化为 FedAvg
# μ = 0.001: 推荐值（当 Proximal Loss 很大时）
# μ = 0.01: 标准值（Li et al., 2020）
# μ = 0.1: 强正则，客户端更接近全局模型
PROXIMAL_MU = 0.01  # FedProx 论文标准值 (Li et al., 2020)，有效约束客户端漂移

# ========== 损失权重 (FedProx 无蒸馏，只用任务损失 + 近端正则) ==========
# 公共数据 D0: 只用任务损失
TASK_WEIGHT_PUBLIC = 1.0
LOGIT_DISTILL_WEIGHT_PUBLIC = 0.0   # FedProx 无蒸馏
IMG_TEXT_ALIGN_WEIGHT_PUBLIC = 0.0  # FedProx 无蒸馏

# 私有数据 Dk: 只用任务损失 + 近端正则
TASK_WEIGHT_PRIVATE = 1.0
LOGIT_DISTILL_WEIGHT_PRIVATE = 0.0  # FedProx 无蒸馏
IMG_TEXT_ALIGN_WEIGHT_PRIVATE = 0.0 # FedProx 无蒸馏

print(f"[FedProx Config] Experiment: {EXPERIMENT_NAME}")
print(f"[FedProx Config] 近端正则强度 μ = {PROXIMAL_MU}")
print(f"[FedProx Config] 每轮聚合后下发全局模型到客户端")
