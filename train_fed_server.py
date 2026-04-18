"""
基于自注意力全局模型的联邦多模态双向蒸馏训练

双向蒸馏架构：
┌─────────────────────────────────────────────────────────────────────────┐
│                         中央服务器（云端）                               │
│  ┌─────────────────────────────────────────────────────────┐           │
│  │   全局模型 f₀ (CLIP + 自注意力融合 + MLP)                 │           │
│  │   - CLIP 主体：冻结或部分冻结                            │           │
│  │   - 自注意力模块：可训练                                 │           │
│  │   - 融合 MLP: 可训练                                     │           │
│  │   通过反向学习拟合客户端聚合 logits 吸收集体智慧            │           │
│  └─────────────────────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────────────────────┘
                             ↑↓ 双向蒸馏
┌─────────────────────────────────────────────────────────────────────────┐
│                         客户端（本地）                                   │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐     │
│  │   Client 1      │    │   Client 2      │    │   Client 3      │     │
│  │   学生模型 f₁    │    │   学生模型 f₂    │    │   学生模型 f₃    │     │
│  │   ResNet-18     │    │   ResNet-18     │    │   ResNet-18     │     │
│  │   + 私有数据 D₁ │    │   + 私有数据 D₂ │    │   + 私有数据 D₃ │     │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘     │
└─────────────────────────────────────────────────────────────────────────┘

训练流程 (每轮):
1. 正向蒸馏：全局模型 (教师) -> 客户端学生 (公共数据 D₀)
2. 客户端私有数据训练 (Dₖ，带蒸馏正则化)
3. 客户端预测公共数据并上传 logits
4. 服务器聚合客户端 logits，全局模型反向学习拟合聚合 logits + 真实标签
5. 更新后的全局模型用于下一轮蒸馏

核心优势：
- 全局模型作为"知识吸收器"缓解客户端漂移
- 自注意力机制捕捉多模态交互
- 双向蒸馏形成知识闭环
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import warnings
from datetime import datetime
warnings.filterwarnings("ignore")

# TensorBoard 支持
from torch.utils.tensorboard import SummaryWriter

import config as cfg
from src.utils.preprocess import prepare_federated_data, get_tokenizer
from src.models.global_model import GlobalTeacherModel  # 自注意力全局模型
from src.models.student_model import MedicalStudent
from src.federated.client import LocalClient
from src.federated.server import ServerAggregator
from src.utils.evaluate import evaluate_classification_model

torch.set_num_threads(cfg.TORCH_THREADS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")


def export_training_results(metrics_history, cfg):
    """
    导出训练配置和每轮结果到 CSV 文件（用于超参数对比实验）
    每一轮评估都会输出一行，便于观察训练动态
    """
    import csv
    import os
    from datetime import datetime

    # 生成唯一实验 ID
    experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # CSV 文件路径
    csv_path = f"{cfg.LOG_DIR}/training_results.csv"

    # 检查文件是否存在
    file_exists = os.path.exists(csv_path)

    # 准备配置数据（所有轮次共享）
    config_data = {
        'experiment_id': experiment_id,
        'timestamp': datetime.now().isoformat(),
        'fedavg_rounds': cfg.FEDAVG_ROUNDS,
        'batch_size': cfg.BATCH_SIZE,
        'learning_rate': cfg.LEARNING_RATE,
        'local_epochs': cfg.LOCAL_EPOCHS,
        'gradient_mask_ratio': cfg.GRADIENT_MASK_RATIO,
        'num_clients': len(cfg.CLIENT_TRAIN_CSVS),
        'num_classes': cfg.NUM_CLASSES,
        # 损失权重（精简版）
        'task_weight_public': cfg.TASK_WEIGHT_PUBLIC,
        'logit_distill_weight_public': cfg.LOGIT_DISTILL_WEIGHT_PUBLIC,
        'img_text_align_weight_public': cfg.IMG_TEXT_ALIGN_WEIGHT_PUBLIC,
        'task_weight_private': cfg.TASK_WEIGHT_PRIVATE,
        'logit_distill_weight_private': cfg.LOGIT_DISTILL_WEIGHT_PRIVATE,
        'img_text_align_weight_private': cfg.IMG_TEXT_ALIGN_WEIGHT_PRIVATE,
    }

    # 表头
    fieldnames = list(config_data.keys()) + [
        'round',
        'global_loss',
        'public_macro_auc',
        'public_mAP',
        'val_macro_auc',
        'val_mAP',
        'is_best'
    ]

    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        best_val_auc = max(
            [m.get('val_macro_auc', 0) for m in metrics_history if 'val_macro_auc' in m],
            default=0
        )

        # 每一轮评估写一行
        for metric in metrics_history:
            row_data = {
                **config_data,
                'round': metric.get('round', 0),
                'global_loss': metric.get('global_loss', 0),
                'public_macro_auc': metric.get('public_macro_auc', 0),
                'public_mAP': metric.get('public_mAP', 0),
                'val_macro_auc': metric.get('val_macro_auc', 0),
                'val_mAP': metric.get('val_mAP', 0),
                'is_best': 1 if metric.get('val_macro_auc', 0) == best_val_auc else 0,
            }
            writer.writerow(row_data)

    print(f"\n  训练结果已导出到：{csv_path}")
    print(f"  共记录 {len(metrics_history)} 轮评估数据")


def save_checkpoint(model, round_num, metrics, filepath):
    """保存训练 checkpoint"""
    checkpoint = {
        'round': round_num,
        'model_state_dict': model.state_dict(),
        'metrics': metrics,
        'timestamp': datetime.now().isoformat()
    }
    torch.save(checkpoint, filepath)
    print(f"  Checkpoint saved to {filepath}")


def main():
    print("=" * 60)
    print("联邦多模态双向协同蒸馏训练（+ Image-Text 对齐）")
    print("=" * 60)
    print(cfg.get_config_summary())

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR, exist_ok=True)

    # 初始化 TensorBoard Writer
    writer = SummaryWriter(log_dir=cfg.LOG_DIR)
    print(f"TensorBoard logs will be saved to {cfg.LOG_DIR}")

    # ========== 1. 数据准备 ==========
    print("\n[1/6] 加载数据...")
    tokenizer = get_tokenizer(cfg.TOKENIZER_NAME)

    client_loaders, val_loader, test_loader = prepare_federated_data(
        client_csvs=cfg.CLIENT_TRAIN_CSVS,
        val_csv=cfg.GLOBAL_VAL_CSV,
        test_csv=cfg.GLOBAL_TEST_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        batch_size=cfg.BATCH_SIZE,
        num_workers=cfg.NUM_WORKERS,
        max_length=cfg.TEXT_MAX_LENGTH
    )

    from src.utils.dataset import MultimodalCXRDataset
    public_train_dataset = MultimodalCXRDataset(
        csv_path=cfg.PUBLIC_DATA_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        split='train',
        max_length=cfg.TEXT_MAX_LENGTH
    )
    public_eval_dataset = MultimodalCXRDataset(
        csv_path=cfg.PUBLIC_DATA_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        split='val',
        max_length=cfg.TEXT_MAX_LENGTH
    )
    public_train_loader = torch.utils.data.DataLoader(
        public_train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS
    )
    public_eval_loader = torch.utils.data.DataLoader(
        public_eval_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS
    )

    num_clients = len(cfg.CLIENT_TRAIN_CSVS)
    print(f"  客户端数量：{num_clients}")
    print(f"  公共数据集：{len(public_eval_dataset):,} 样本")

    # ========== 2. 初始化模型 ==========
    print("\n[2/6] 初始化模型...")

    # 全局模型：CLIP + 自注意力融合 + MLP
    global_model = GlobalTeacherModel(
        model_name=cfg.TEACHER_MODEL,
        num_classes=cfg.NUM_CLASSES,
        embed_dim=512,
        num_heads=8,
        dropout=0.1,
        freeze_encoder=True  # 冻结 CLIP 编码器，只训练自注意力和 MLP
    ).to(DEVICE)

    # 客户端模型（ResNet × num_clients）
    client_models = [
        MedicalStudent(feature_dim=cfg.FEATURE_DIM, num_classes=cfg.NUM_CLASSES).to(DEVICE)
        for _ in range(num_clients)
    ]

    print(f"\n  模型配置:")
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │ Global:  CLIP + 自注意力 + MLP (可训练)      │")
    print(f"  │   - CLIP 主体：冻结                           │")
    print(f"  │   - 自注意力模块：可训练                       │")
    print(f"  │   - 融合 MLP: 可训练                          │")
    print(f"  │   输出：logits (吸收客户端集体智慧)            │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │ Client:  ResNet-18 × {num_clients} (可训练)                 │")
    print(f"  │   输出：image_feat, text_feat, logits       │")
    print(f"  └─────────────────────────────────────────────┘")

    # ========== 3. 创建客户端和服务器 ==========
    print("\n[3/6] 创建联邦客户端和服务器聚合器...")
    clients = [
        LocalClient(
            i,
            client_loaders[i],
            public_train_loader,
            DEVICE,
            public_eval_dataloader=public_eval_loader
        )
        for i in range(num_clients)
    ]

    # 服务器聚合器（双向蒸馏）
    server = ServerAggregator(
        server_model=global_model,
        public_dataloader=public_eval_loader,
        device=DEVICE,
        beta=0.4  # 全局模型以真实标签为主 (60%)，吸收客户端知识为辅 (40%)
        # 防止大模型被 Non-IID 数据带偏，降低漂移
    )

    # ========== 4. 训练循环 ==========
    print("\n[4/6] 开始双向协同训练...")
    print("-" * 60)

    metrics_history = []
    best_macro_auc = 0.0

    for r in range(cfg.FEDAVG_ROUNDS):
        print(f"\n>>> Round {r+1}/{cfg.FEDAVG_ROUNDS} <<<")
        current_round = r + 1  # 当前轮次（用于 TensorBoard）

        # ═══════════════════════════════════════════════════
        # 【阶段 1】全局模型作为蒸馏教师
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 1】全局模型就绪（自注意力全局模型）...")
        global_model.train()
        print(f"    全局模型就绪 (CLIP+ 自注意力+MLP)")

        # ═══════════════════════════════════════════════════
        # 【阶段 2】客户端训练（正向蒸馏：全局模型→学生）
        # 包含：Logit 蒸馏 + Image-Text 对齐
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 2】客户端蒸馏训练（公共数据 D₀）...")
        for client in clients:
            _, loss_dict = client.distill_from_teacher(
                client_models[client.client_id],
                global_model,  # 使用全局模型作为教师
                use_combined_loss=True
            )
            print(f"    Client {client.client_id}: Loss={loss_dict['total']:.4f}, "
                  f"Logit={loss_dict['logit']:.4f}, Align={loss_dict['img_text_align']:.4f}")

            # TensorBoard 记录
            writer.add_scalar(f'Client_{client.client_id}/total_loss', loss_dict['total'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/logit_loss', loss_dict['logit'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/align_loss', loss_dict['img_text_align'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/task_loss', loss_dict['task'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/intra_modal', loss_dict['intra_modal'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/cross_modal', loss_dict['cross_modal'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/internal_align', loss_dict['internal_align'], current_round)

        # ═══════════════════════════════════════════════════
        # 【阶段 3】客户端私有数据训练（带蒸馏）
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 3】客户端本地训练（私有数据 Dₖ + 蒸馏）...")
        for client in clients:
            _, loss_dict = client.local_train_on_private(
                client_models[client.client_id],
                teacher_model=global_model  # 使用全局模型作为教师
            )
            print(f"    Client {client.client_id}: Loss={loss_dict['total']:.4f}")

            # TensorBoard 记录
            writer.add_scalar(f'Client_{client.client_id}/private_total', loss_dict['total'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/private_task', loss_dict['task'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/private_logit', loss_dict['logit'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/private_align', loss_dict['img_text_align'], current_round)

        # ═══════════════════════════════════════════════════
        # 【阶段 4】全局模型更新（反向学习：吸收客户端集体智慧）
        # 全局模型拟合客户端聚合 logits + 真实标签
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 4】全局模型反向学习（吸收客户端集体智慧）...")

        # 收集客户端预测
        client_predictions = []
        for client in clients:
            client_logits = client.predict_on_public(client_models[client.client_id])
            client_predictions.append(client_logits.to(DEVICE))

        # 聚合并更新全局模型
        aggregated_logits, drift_info = server.aggregate_predictions(client_predictions)
        print(f"    客户端漂移值：{drift_info['drift_value']:.4f}")

        # 全局模型反向学习
        global_loss, global_loss_dict = server.update_server_model(aggregated_logits)
        print(f"    Global Loss={global_loss:.4f}, "
              f"Absorb={global_loss_dict['absorb']:.4f}, CE={global_loss_dict['ce']:.4f}")

        # TensorBoard 记录
        writer.add_scalar('Global/loss', global_loss, current_round)
        writer.add_scalar('Global/absorb_loss', global_loss_dict['absorb'], current_round)
        writer.add_scalar('Global/ce_loss', global_loss_dict['ce'], current_round)
        writer.add_scalar('Global/client_drift', drift_info['drift_value'], current_round)

        # ═══════════════════════════════════════════════════
        # 评估（每轮同时评估公共数据 + 验证集，监控过拟合）
        # ═══════════════════════════════════════════════════

        # 1. 公共数据 D₀评估（全局模型的"训练集"）
        print(f"\n  【评估】公共数据 D₀性能...")
        public_metrics = evaluate_classification_model(
            global_model, None, public_eval_loader, DEVICE, num_classes=cfg.NUM_CLASSES,
            compute_loss=True  # 计算 D₀ Loss
        )

        # 2. 验证集评估（用于选最佳模型）
        print(f"  【评估】验证集性能...")
        val_metrics = evaluate_classification_model(
            global_model, None, val_loader, DEVICE, num_classes=cfg.NUM_CLASSES,
            compute_loss=True  # 计算 Val Loss
        )

        # 3. 过拟合监控（公共数据 vs 验证集）
        auc_gap = public_metrics['macro_auc'] - val_metrics['macro_auc']
        if auc_gap > 0.1:
            print(f"    ⚠️ 过拟合警告：公共数据 - 验证集 AUC 差距 = {auc_gap:.4f}")

        # Loss 过拟合监控
        if 'loss' in public_metrics and 'loss' in val_metrics:
            loss_gap = val_metrics['loss'] - public_metrics['loss']
            if loss_gap > 0.1:
                print(f"    ⚠️ 过拟合警告：Val Loss - D₀ Loss = {loss_gap:.4f}")

        print(f"    D₀ AUC: {public_metrics['macro_auc']:.4f} | Val AUC: {val_metrics['macro_auc']:.4f}")
        print(f"    D₀ mAP: {public_metrics['mAP']:.4f} | Val mAP: {val_metrics['mAP']:.4f}")
        if 'loss' in public_metrics:
            print(f"    D₀ Loss: {public_metrics['loss']:.4f} | Val Loss: {val_metrics['loss']:.4f}")

        round_metrics = {
            'round': r + 1,
            'global_loss': global_loss,
            'public_macro_auc': public_metrics['macro_auc'],
            'public_mAP': public_metrics['mAP'],
            'public_loss': public_metrics.get('loss', 0),
            'val_macro_auc': val_metrics['macro_auc'],
            'val_mAP': val_metrics['mAP'],
            'val_loss': val_metrics.get('loss', 0),
        }

        # 基于验证集性能选择最佳模型
        if val_metrics['macro_auc'] > best_macro_auc:
            best_macro_auc = val_metrics['macro_auc']
            save_checkpoint(
                global_model, r + 1, round_metrics,
                f"{cfg.CHECKPOINT_DIR}/checkpoint_best.pth"
            )
            print(f"    ★ 新最佳模型！Val Macro AUC={best_macro_auc:.4f}")

        # TensorBoard 记录评估指标
        writer.add_scalar('Eval/public_macro_auc', public_metrics['macro_auc'], current_round)
        writer.add_scalar('Eval/public_mAP', public_metrics['mAP'], current_round)
        writer.add_scalar('Eval/public_loss', public_metrics.get('loss', 0), current_round)
        writer.add_scalar('Eval/val_macro_auc', val_metrics['macro_auc'], current_round)
        writer.add_scalar('Eval/val_mAP', val_metrics['mAP'], current_round)
        writer.add_scalar('Eval/val_loss', val_metrics.get('loss', 0), current_round)
        writer.add_scalar('Eval/auc_gap', auc_gap, current_round)

        metrics_history.append(round_metrics)

        # 只保存 best 和第 20 轮（最后一轮）checkpoint
        if (r + 1) == cfg.FEDAVG_ROUNDS:
            ckpt_path = f"{cfg.CHECKPOINT_DIR}/checkpoint_round_{r+1}.pth"
            save_checkpoint(global_model, r + 1, round_metrics, ckpt_path)

    # ========== 5. 最终评估和保存 ==========
    print("\n[5/6] 最终评估和保存...")
    print("-" * 60)

    torch.save(global_model.state_dict(), "results/global_model_final.pth")

    best_ckpt = None
    if os.path.exists(f"{cfg.CHECKPOINT_DIR}/checkpoint_best.pth"):
        best_ckpt = torch.load(f"{cfg.CHECKPOINT_DIR}/checkpoint_best.pth")
        global_model.load_state_dict(best_ckpt['model_state_dict'])
        print(
            f"\n已加载验证集最佳 checkpoint "
            f"(Round {best_ckpt['round']}, Val AUC={best_ckpt['metrics']['val_macro_auc']:.4f})"
        )

    print("\n最终全局模型评估:")
    final_metrics = evaluate_classification_model(
        global_model, None, test_loader, DEVICE, num_classes=cfg.NUM_CLASSES
    )

    print("\n  模型已保存:")
    print(f"    - results/global_model_final.pth (最后一轮全局模型)")

    if best_ckpt is not None:
        torch.save(best_ckpt['model_state_dict'], "results/global_model_best.pth")
        print(f"    - results/global_model_best.pth (验证集最佳模型)")

    # ========== 完成 ==========
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)

    print("\n最终多标签分类性能指标:")
    print(f"  Macro AUC: {final_metrics['macro_auc']:.4f}")
    print(f"  mAP:       {final_metrics['mAP']:.4f}")

    print("\n双向蒸馏架构总结:")
    print(f"  正向蒸馏：全局模型 (教师) → 客户端学生")
    print(f"  反向学习：客户端 logits → 全局模型 (吸收集体智慧)")
    print(f"  客户端漂移：通过全局模型拟合缓解")
    print(f"  自注意力机制：捕捉多模态交互关系")

    # ========== 绘制公共数据 vs 验证集对比图 ==========
    print("\n[6/6] 绘制公共数据 D₀ vs 验证集对比图...")
    import matplotlib.pyplot as plt

    rounds = [m['round'] for m in metrics_history]
    public_auc = [m['public_macro_auc'] for m in metrics_history]
    val_auc = [m['val_macro_auc'] for m in metrics_history]
    public_map = [m['public_mAP'] for m in metrics_history]
    val_map = [m['val_mAP'] for m in metrics_history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # AUC 对比图
    ax1.plot(rounds, public_auc, 'b-o', label='Public D₀ AUC', linewidth=2, markersize=6)
    ax1.plot(rounds, val_auc, 'r-s', label='Val AUC', linewidth=2, markersize=6)
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Macro AUC', fontsize=12)
    ax1.set_title('Public D₀ vs Val Macro AUC', fontsize=14)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.0])

    # mAP 对比图
    ax2.plot(rounds, public_map, 'b-o', label='Public D₀ mAP', linewidth=2, markersize=6)
    ax2.plot(rounds, val_map, 'r-s', label='Val mAP', linewidth=2, markersize=6)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('mAP', fontsize=12)
    ax2.set_title('Public D₀ vs Val mAP', fontsize=14)
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = f"{cfg.LOG_DIR}/public_vs_val_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  对比图已保存到：{plot_path}")

    # ========== 绘制 Loss 对比图（监控过拟合） ==========
    print("\n[绘图] D₀ Loss vs Val Loss 对比图...")
    public_loss = [m['public_loss'] for m in metrics_history]
    val_loss = [m['val_loss'] for m in metrics_history]
    loss_gap = [v - p for p, v in zip(public_loss, val_loss)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss 对比图
    ax1.plot(rounds, public_loss, 'b-o', label='Public D₀ Loss', linewidth=2, markersize=6)
    ax1.plot(rounds, val_loss, 'r-s', label='Val Loss', linewidth=2, markersize=6)
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('BCE Loss', fontsize=12)
    ax1.set_title('Public D₀ vs Val Loss', fontsize=14)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Loss Gap 图（过拟合指标）
    ax2.plot(rounds, loss_gap, 'g-s', label='Val Loss - D₀ Loss', linewidth=2, markersize=6)
    ax2.axhline(y=0.1, color='r', linestyle='--', label='Overfitting Threshold (0.1)', linewidth=1.5)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Loss Gap', fontsize=12)
    ax2.set_title('Loss Gap (过拟合监控)', fontsize=14)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    loss_plot_path = f"{cfg.LOG_DIR}/loss_comparison.png"
    plt.savefig(loss_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Loss 对比图已保存到：{loss_plot_path}")

    # 关闭 TensorBoard Writer
    writer.close()

    # ========== 导出训练记录到 CSV ==========
    export_training_results(metrics_history, cfg)

    # ========== 保存 metrics_history.json ==========
    import json
    with open(f"{cfg.CHECKPOINT_DIR}/metrics_history.json", 'w', encoding='utf-8') as f:
        json.dump(metrics_history, f, indent=2, ensure_ascii=False)
    print(f"  训练历史已保存到：{cfg.CHECKPOINT_DIR}/metrics_history.json")


if __name__ == "__main__":
    main()
