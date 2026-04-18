"""
实验配置文件
统一管理的超参数和路径配置
"""
import os

# ============ Hugging Face 镜像配置（中国内地访问优化） ============
# 必须在导入 transformers 之前设置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "0"  # 0=启用在线下载，1=离线模式
# 如果已下载模型到本地，设为 "1" 启用离线模式，避免网络请求

# ============ 路径配置 ============
# MIMIC-CXR 联邦数据集配置
# 注意：image_path 是 files/p10/...，所以 DATA_ROOT 要指向 data 目录
DATA_ROOT = r"/root/autodl-tmp/project/data" # Linux 服务器路径
FEDERATED_DATA_DIR = r"./data/federated_data_splits"  # 联邦数据划分目录

# 客户端训练数据
CLIENT_TRAIN_CSVS = [
    os.path.join(FEDERATED_DATA_DIR, "client_1_train.csv"),
    os.path.join(FEDERATED_DATA_DIR, "client_2_train.csv"),
    os.path.join(FEDERATED_DATA_DIR, "client_3_train.csv"),
]

# 公共数据集 D₀（用于联邦蒸馏）
PUBLIC_DATA_CSV = os.path.join(FEDERATED_DATA_DIR, "public_data.csv")

# 全局验证/测试集
GLOBAL_VAL_CSV = os.path.join(FEDERATED_DATA_DIR, "global_val.csv")
GLOBAL_TEST_CSV = os.path.join(FEDERATED_DATA_DIR, "global_test.csv")

# 旧配置（保留用于兼容）
# IMAGE_PATH = r"./images_normalized"
# PROJ_CSV = r"./data/X-rays/indiana_projections.csv"
# REPO_CSV = r"./data/X-rays/indiana_reports.csv"

# ============ 设备配置 ============
DEVICE = "cuda"  # 服务器 GPU
TORCH_THREADS = 8  # 服务器增加线程数

# ============ Tokenizer 配置 ============
# 使用 CLIP tokenizer（与教师模型对齐）
TOKENIZER_NAME = "openai/clip-vit-base-patch32"
TEXT_MAX_LENGTH = 77  # CLIP 文本编码器默认最大长度

# ============ 联邦学习配置 ============
# 客户端数量由 CSV 文件数量自动决定
# Dirichlet α参数：0.3=强异构（模拟专科/全科医院差异），0.5=中等异构，1.0=弱异构
DIRICHLET_ALPHA = 0.3  # α=0.3：强异构场景，充分体现蒸馏算法优势
FEDAVG_ROUNDS = 25          # 联邦平均轮数

# ============ 数据加载配置 ============
BATCH_SIZE = 64  # Batch 越大负样本越多，InfoNCE 效果越好
NUM_WORKERS = 4  # Windows 上设为 4 以启用多进程数据加载
TEST_RATIO = 0.2  # 测试集比例（已预先划分好 CSV，此配置保留）

# ============ 模型配置 ============
FEATURE_DIM = 512  # 特征维度
TEACHER_MODEL = "openai/clip-vit-base-patch32"  # 教师模型
NUM_CLASSES = 6  # 分类类别数（根据实际数据：6 种胸部疾病）

# ============ LoRA 微调配置（参数高效微调） ============
USE_LORA = True  # 是否启用 LoRA 微调
LORA_RANK = 8  # LoRA 秩（默认 8，越低参数越少）
LORA_ALPHA = 16.0  # LoRA 缩放因子（默认 16，缩放比例 = alpha/rank）
LORA_DROPOUT = 0.1  # LoRA dropout（防止过拟合）
LORA_TARGET_MODULES = ["q_proj", "v_proj"]  # 应用 LoRA 的目标模块（Attention 的 Q/V 投影）

# ============ 训练配置 ============
LEARNING_RATE = 0.00005     # 降低学习率，让训练更稳定
LOCAL_EPOCHS = 1            # 减少本地 epoch，降低过拟合风险
GRADIENT_MASK_RATIO = 0.3   # 梯度掩码比例（30% 梯度置零，保护隐私 + 压缩通信）

# InfoNCE 温度参数
TEMPERATURE = 0.07          # 模态内/模态间对比损失温度（与 CLIP 对齐）
STUDENT_TEMPERATURE = 0.07  # 学生内部对比损失温度

# 损失权重（大小模型协同蒸馏）
# 公共数据 D₀：蒸馏主导（强知识迁移）
# 优化：降低 Align 权重，提升 Logit 蒸馏权重，防止损失失衡
TASK_WEIGHT_PUBLIC = 0.6      # 主任务损失
LOGIT_DISTILL_WEIGHT_PUBLIC = 5.0   # Logit 蒸馏（核心）↑ 1.0 → 5.0
IMG_TEXT_ALIGN_WEIGHT_PUBLIC = 0.1  # 多模态对齐 ↓ 0.5 → 0.1

# 私有数据 Dₖ：任务主导（强监督信号）+ 蒸馏正则化
TASK_WEIGHT_PRIVATE = 0.8     # 主任务损失
LOGIT_DISTILL_WEIGHT_PRIVATE = 0.5  # 蒸馏作为正则化
IMG_TEXT_ALIGN_WEIGHT_PRIVATE = 0.3 # 对齐作为正则化

# 保留旧配置名用于兼容
TASK_WEIGHT = TASK_WEIGHT_PUBLIC
CONTRAST_WEIGHT = 0.3         # 学生内部图文对比（辅助）
FEAT_DISTILL_WEIGHT_PUBLIC = 0.0    # 已废弃：功能并入 img_text_align
FEAT_DISTILL_WEIGHT_PRIVATE = 0.0   # 已废弃
FEAT_DISTILL_WEIGHT = 0.0           # 已废弃
CROSS_MODAL_WEIGHT = 0.0      # 已废弃：功能并入 img_text_align
IMG_TEXT_ALIGN_WEIGHT = IMG_TEXT_ALIGN_WEIGHT_PUBLIC

# ============ 评估配置 ============
EVAL_EVERY_ROUND = True  # 是否每轮都评估（True=每轮评估，False=每 3 轮）
EVAL_ON_VAL = True       # True=使用验证集评估，False=使用测试集评估
SAVE_CHECKPOINT_EVERY = 5  # 每多少轮保存一次 checkpoint
CHECKPOINT_DIR = "./results/checkpoints"  # checkpoint 保存目录

# ============ 可视化配置 ============
PLOT_LOSS_CURVE = True  # 绘制 Loss 曲线
PLOT_TSNE = True  # 绘制 t-SNE 图
PLOT_HEATMAP = True  # 绘制相似度热力图
RETRIEVAL_TOP_K = 5  # 检索结果展示数量

# ============ 实验记录 ============
EXPERIMENT_NAME = "fed_multimodal_distill"
LOG_DIR = "./results/logs"

# ============ W&B 配置 (可选) ============
USE_WANDB = False  # 是否启用 W&B 跟踪
WANDB_PROJECT = "federated-multimodal"
WANDB_RUN_NAME = None  # 自动生成

# ============ 旧配置（已废弃，保留兼容） ============
# DISTILL_WEIGHT = 0.95  # 已废弃，改用 INTRA_WEIGHT:INTER_WEIGHT:STUDENT_WEIGHT = 1:1:1
# CONTRAST_WEIGHT = 0.05  # 已废弃

# ============ 辅助函数 ============
def get_config_summary():
    """返回配置摘要"""
    import torch
    num_clients = len(CLIENT_TRAIN_CSVS)
    return f"""
实验配置摘要 (联邦多模态双向蒸馏 - 极简损失函数):
  设备：{DEVICE} ({'GPU' if DEVICE == 'cuda' else 'CPU'})
  GPU: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' and torch.cuda.is_available() else 'N/A'}
  客户端数：{num_clients}
  联邦轮数：{FEDAVG_ROUNDS}
  Batch Size: {BATCH_SIZE}
  学习率：{LEARNING_RATE}
  本地 epoch 数：{LOCAL_EPOCHS}
  梯度掩码率：{GRADIENT_MASK_RATIO} (30% 梯度置零)
  分类类别数：{NUM_CLASSES} 种胸部疾病

  模型架构:
    - 全局模型：CLIP + 自注意力融合 + MLP (可训练)
    - 学生模型：ResNet-18 + Text Transformer (客户端，可训练 ~25M)

  损失函数 (极简版 - 4 个核心):
    1. bce_classification_loss - 多标签分类损失 (主任务)
    2. logit_distillation_loss - Logit 蒸馏损失 (知识蒸馏核心)
    3. image_text_alignment_loss - 多模态对齐损失 (模态对齐核心)
    4. global_model_learning_loss - 全局模型反向学习损失 (双向蒸馏)

  损失权重 (精简版):
    公共数据 D₀ (蒸馏主导):
      - task:           {TASK_WEIGHT_PUBLIC} (BCE 分类)
      - logit_distill:  {LOGIT_DISTILL_WEIGHT_PUBLIC} (Logit 蒸馏，核心)
      - img_text_align: {IMG_TEXT_ALIGN_WEIGHT_PUBLIC} (多模态对齐)

    私有数据 Dₖ (任务 + 正则化):
      - task:           {TASK_WEIGHT_PRIVATE} (BCE 分类)
      - logit_distill:  {LOGIT_DISTILL_WEIGHT_PRIVATE} (蒸馏作为正则化)
      - img_text_align: {IMG_TEXT_ALIGN_WEIGHT_PRIVATE} (对齐作为正则化)

    已废弃：feat_distill (功能并入 img_text_align)

  训练机制:
    - 正向蒸馏：全局模型 (教师) → 客户端学生
    - 反向学习：客户端 logits → 全局模型 (吸收集体智慧)
    - 漂移监控：compute_client_drift

  温度参数:
    - Logit 蒸馏：2.0 (软化概率分布)
    - InfoNCE:     {TEMPERATURE}

  🎯 优化目标：mAP↑ Macro AUC↑ (多标签分类 + 图文对齐)
"""
