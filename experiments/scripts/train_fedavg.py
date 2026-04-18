"""
FedAvg 基线训练脚本

FedAvg 流程:
1. 客户端本地训练 (私有数据)
2. 客户端预测公共数据并上传（用于计算漂移）
3. 服务器聚合客户端权重（权重平均）
4. 下发全局模型到客户端

与 Ours 的区别:
- Ours: 双向蒸馏 + 反向学习（全局模型拟合 logits）
- FedAvg: 单向权重平均（无反向学习）
"""
import os
import sys
# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import warnings
import json
from datetime import datetime
warnings.filterwarnings("ignore")

from torch.utils.tensorboard import SummaryWriter

# 导入主模块
from src.utils.preprocess import prepare_federated_data, get_tokenizer
from src.models.student_model import MedicalStudent
from src.federated.client import LocalClient
from src.federated.server import ServerAggregator, federated_average
from src.utils.evaluate import evaluate_classification_model
import config as cfg

torch.set_num_threads(cfg.TORCH_THREADS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")


def save_checkpoint(model, round_num, metrics, filepath):
    """保存训练 checkpoint"""
    try:
        checkpoint = {
            'round': round_num,
            'model_state_dict': model.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }
        torch.save(checkpoint, filepath)
        print(f"  Checkpoint saved to {filepath}")
        return True
    except RuntimeError as e:
        print(f"  ⚠️ 警告：Checkpoint 保存失败（磁盘空间不足？）: {e}")
        return False


def local_train_fedavg(client, model, lr, local_epochs, device):
    """经典 FedAvg 本地训练：仅 BCE 监督，不使用蒸馏或梯度掩码。"""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    total_loss = 0.0
    batch_count = 0

    for _ in range(local_epochs):
        for batch in client.dataloader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            _, _, logits = model(images=images, text_ids=input_ids)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

    avg_loss = total_loss / max(batch_count, 1)
    return avg_loss, {'total': avg_loss, 'task': avg_loss}


def export_training_results(metrics_history, exp_cfg):
    """
    导出训练配置和每轮结果到 CSV 文件（与主实验格式一致）
    """
    import csv
    import os
    from datetime import datetime

    experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"{exp_cfg.LOG_DIR}/training_results.csv"
    file_exists = os.path.exists(csv_path)

    config_data = {
        'experiment_id': experiment_id,
        'timestamp': datetime.now().isoformat(),
        'fedavg_rounds': exp_cfg.FEDAVG_ROUNDS,
        'batch_size': exp_cfg.BATCH_SIZE,
        'learning_rate': exp_cfg.LEARNING_RATE,
        'local_epochs': exp_cfg.LOCAL_EPOCHS,
        'gradient_mask_ratio': getattr(exp_cfg, 'GRADIENT_MASK_RATIO', 0.0),
        'num_clients': len(cfg.CLIENT_TRAIN_CSVS),
        'num_classes': cfg.NUM_CLASSES,
        'task_weight_public': exp_cfg.TASK_WEIGHT_PUBLIC,
        'logit_distill_weight_public': exp_cfg.LOGIT_DISTILL_WEIGHT_PUBLIC,
        'img_text_align_weight_public': exp_cfg.IMG_TEXT_ALIGN_WEIGHT_PUBLIC,
        'task_weight_private': exp_cfg.TASK_WEIGHT_PRIVATE,
        'logit_distill_weight_private': exp_cfg.LOGIT_DISTILL_WEIGHT_PRIVATE,
        'img_text_align_weight_private': exp_cfg.IMG_TEXT_ALIGN_WEIGHT_PRIVATE,
    }

    fieldnames = list(config_data.keys()) + ['round', 'global_loss', 'val_macro_auc', 'val_mAP', 'is_best']

    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        best_val_auc = max([m.get('val_macro_auc', 0) for m in metrics_history if 'val_macro_auc' in m], default=0)

        for metric in metrics_history:
            row_data = {
                **config_data,
                'round': metric.get('round', 0),
                'global_loss': 0.0,  # FedAvg 无全局损失
                'val_macro_auc': metric.get('val_macro_auc', 0),
                'val_mAP': metric.get('val_mAP', 0),
                'is_best': 1 if metric.get('val_macro_auc', 0) == best_val_auc else 0,
            }
            writer.writerow(row_data)

    print(f"\n  训练结果已导出到：{csv_path}")
    print(f"  共记录 {len(metrics_history)} 轮评估数据")


def main():
    # 导入 FedAvg 配置
    from experiments.configs import config_fedavg as exp_cfg

    print("=" * 60)
    print("FedAvg 基线实验")
    print("=" * 60)

    os.makedirs(exp_cfg.CHECKPOINT_DIR, exist_ok=True)
    writer = SummaryWriter(log_dir=exp_cfg.LOG_DIR)
    print(f"TensorBoard logs: {exp_cfg.LOG_DIR}")

    # ========== 1. 数据准备 ==========
    print("\n[1/5] 加载数据...")
    tokenizer = get_tokenizer(cfg.TOKENIZER_NAME)

    client_loaders, val_loader, test_loader = prepare_federated_data(
        client_csvs=cfg.CLIENT_TRAIN_CSVS,
        val_csv=cfg.GLOBAL_VAL_CSV,
        test_csv=cfg.GLOBAL_TEST_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        batch_size=exp_cfg.BATCH_SIZE,
        num_workers=cfg.NUM_WORKERS,
        max_length=cfg.TEXT_MAX_LENGTH
    )

    from src.utils.dataset import MultimodalCXRDataset
    public_dataset = MultimodalCXRDataset(
        csv_path=cfg.PUBLIC_DATA_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        split='val',
        max_length=cfg.TEXT_MAX_LENGTH
    )
    public_loader = torch.utils.data.DataLoader(
        public_dataset, batch_size=exp_cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS
    )

    num_clients = len(cfg.CLIENT_TRAIN_CSVS)
    client_sizes = [len(loader.dataset) for loader in client_loaders]
    print(f"  客户端数量：{num_clients}")

    # ========== 2. 初始化模型 ==========
    print("\n[2/5] 初始化模型...")

    # FedAvg: 全局模型必须与客户端模型结构相同，才能接收聚合权重
    # 使用 MedicalStudent 作为全局模型
    global_model = MedicalStudent(
        feature_dim=cfg.FEATURE_DIM,
        num_classes=cfg.NUM_CLASSES
    ).to(DEVICE)

    client_models = [
        MedicalStudent(feature_dim=cfg.FEATURE_DIM, num_classes=cfg.NUM_CLASSES).to(DEVICE)
        for _ in range(num_clients)
    ]

    # ========== 3. 创建客户端和服务器 ==========
    print("\n[3/5] 创建联邦组件...")
    clients = [
        LocalClient(i, client_loaders[i], public_loader, DEVICE)
        for i in range(num_clients)
    ]

    # FedAvg 服务器：仅聚合权重，不进行反向学习
    # beta 参数不影响 FedAvg（因为不调用 update_server_model）
    server = ServerAggregator(
        server_model=global_model,
        public_dataloader=public_loader,
        device=DEVICE,
        beta=0.0  # FedAvg 无反向学习，beta 设为 0
    )

    # ========== 4. 训练循环 ==========
    print("\n[4/5] 开始 FedAvg 训练...")
    metrics_history = []
    best_macro_auc = 0.0

    for r in range(exp_cfg.FEDAVG_ROUNDS):
        print(f"\n>>> Round {r+1}/{exp_cfg.FEDAVG_ROUNDS} <<<")
        current_round = r + 1

        # 【阶段 1】客户端训练（FedAvg: 纯任务训练，无蒸馏）
        print("\n【阶段 1】客户端本地训练 (无蒸馏)...")
        for client in clients:
            _, loss_dict = local_train_fedavg(
                client,
                client_models[client.client_id],
                lr=exp_cfg.LEARNING_RATE,
                local_epochs=exp_cfg.LOCAL_EPOCHS,
                device=DEVICE
            )
            print(f"  Client {client.client_id}: Loss={loss_dict['total']:.4f}")

        # 【阶段 2】客户端预测并上传（用于计算漂移）
        print("\n【阶段 2】客户端预测公共数据...")
        client_predictions = []
        for client in clients:
            client_logits = client.predict_on_public(client_models[client.client_id])
            client_predictions.append(client_logits.to(DEVICE))

        # 【阶段 3】服务器聚合 (FedAvg: 对客户端权重平均)
        # 标准 FedAvg: 聚合客户端模型权重，不是 logits
        print("\n【阶段 3】服务器聚合客户端权重...")

        # 收集客户端权重
        client_weights = [client.get_weights(client_models[client.client_id])
                         for client in clients]

        # 计算漂移（基于预测差异）
        client_predictions = [p.to(DEVICE) for p in client_predictions]
        _, drift_info = server.aggregate_predictions(client_predictions)
        print(f"  客户端漂移值：{drift_info['drift_value']:.4f}")

        # 标准 FedAvg：按客户端样本数加权聚合
        avg_weights = federated_average(client_weights, client_sizes=client_sizes)

        # 下发全局模型
        for client_model in client_models:
            client_model.load_state_dict(avg_weights)

        # 全局模型也更新为聚合后的权重
        global_model.load_state_dict(avg_weights)

        print(f"  FedAvg 聚合完成（权重平均）")

        # ========== 评估（每轮同时评估公共数据 D₀ + 验证集，监控过拟合） ==========
        # 1. 公共数据 D₀评估（全局模型的"训练集"）
        print("\n【评估】公共数据 D₀性能...")
        public_metrics = evaluate_classification_model(
            global_model, None, public_loader, DEVICE, num_classes=cfg.NUM_CLASSES,
            compute_loss=True  # 计算 D₀ Loss
        )

        # 2. 验证集评估（用于选最佳模型）
        print("【评估】验证集性能...")
        val_cls_metrics = evaluate_classification_model(
            global_model, None, val_loader, DEVICE, num_classes=cfg.NUM_CLASSES,
            compute_loss=True  # 计算 Val Loss
        )

        # 3. 过拟合监控（公共数据 vs 验证集）
        auc_gap = public_metrics['macro_auc'] - val_cls_metrics['macro_auc']
        if auc_gap > 0.1:
            print(f"  ⚠️ 过拟合警告：公共数据 - 验证集 AUC 差距 = {auc_gap:.4f}")

        # Loss 过拟合监控
        if 'loss' in public_metrics and 'loss' in val_cls_metrics:
            loss_gap = val_cls_metrics['loss'] - public_metrics['loss']
            if loss_gap > 0.1:
                print(f"  ⚠️ 过拟合警告：Val Loss - D₀ Loss = {loss_gap:.4f}")

        print(f"  D₀ AUC: {public_metrics['macro_auc']:.4f} | Val AUC: {val_cls_metrics['macro_auc']:.4f}")
        print(f"  D₀ mAP: {public_metrics['mAP']:.4f} | Val mAP: {val_cls_metrics['mAP']:.4f}")
        if 'loss' in public_metrics:
            print(f"  D₀ Loss: {public_metrics['loss']:.4f} | Val Loss: {val_cls_metrics['loss']:.4f}")

        round_metrics = {
            'round': r + 1,
            'public_macro_auc': public_metrics['macro_auc'],
            'public_mAP': public_metrics['mAP'],
            'public_loss': public_metrics.get('loss', 0),
            'val_macro_auc': val_cls_metrics['macro_auc'],
            'val_mAP': val_cls_metrics['mAP'],
            'val_loss': val_cls_metrics.get('loss', 0),
            'client_drift': drift_info['drift_value']
        }

        # 在验证集上选择最佳模型
        if val_cls_metrics['macro_auc'] > best_macro_auc:
            best_macro_auc = val_cls_metrics['macro_auc']
            save_checkpoint(
                global_model, r + 1, round_metrics,
                f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth"
            )
            print(f"  ★ 新最佳模型！Val Macro AUC={best_macro_auc:.4f}")

        print(f"  Val Macro AUC: {val_cls_metrics['macro_auc']:.4f} | Val mAP: {val_cls_metrics['mAP']:.4f} | Drift: {drift_info['drift_value']:.4f}")

        writer.add_scalar('Eval/public_macro_auc', public_metrics['macro_auc'], current_round)
        writer.add_scalar('Eval/public_mAP', public_metrics['mAP'], current_round)
        writer.add_scalar('Eval/public_loss', public_metrics.get('loss', 0), current_round)
        writer.add_scalar('Eval/val_macro_auc', val_cls_metrics['macro_auc'], current_round)
        writer.add_scalar('Eval/val_mAP', val_cls_metrics['mAP'], current_round)
        writer.add_scalar('Eval/val_loss', val_cls_metrics.get('loss', 0), current_round)
        writer.add_scalar('Eval/client_drift', drift_info['drift_value'], current_round)

        # 早停检查
        if drift_info['drift_value'] > 0.25:
            print("  ⚠️ 警告：客户端漂移值 > 0.25")
        if drift_info['drift_value'] > 0.30:
            print("  ⚠️ 警告：漂移值 > 0.30，建议提前停止")

        metrics_history.append(round_metrics)

        # 只保存 best 和第 20 轮（最后一轮）checkpoint
        if (r + 1) == exp_cfg.FEDAVG_ROUNDS:
            ckpt_path = f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_round_{r+1}.pth"
            save_checkpoint(global_model, r + 1, round_metrics, ckpt_path)

    # ========== 5. 保存结果 ==========
    print("\n[5/5] 保存结果...")

    torch.save(global_model.state_dict(), "results_fedavg/global_model_final_fedavg.pth")

    # 加载最佳模型（验证集上选择）
    best_ckpt = None
    if os.path.exists(f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth"):
        best_ckpt = torch.load(f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth")
        global_model.load_state_dict(best_ckpt['model_state_dict'])
        print(f"\n已加载最佳模型 (Round {best_ckpt['round']}, Val AUC={best_ckpt['metrics']['val_macro_auc']:.4f})")

    # 在测试集上最终评估一次（论文报告的数字）
    print("\n【测试集最终评估】（只评估一次）:")
    test_metrics = evaluate_classification_model(
        global_model, None, test_loader, DEVICE, num_classes=cfg.NUM_CLASSES
    )

    if best_ckpt is not None:
        torch.save(best_ckpt['model_state_dict'], "results_fedavg/global_model_best_fedavg.pth")

    print(f"\n  模型已保存:")
    print(f"    - results_fedavg/global_model_final_fedavg.pth (最后一轮模型)")
    if best_ckpt is not None:
        print(f"    - results_fedavg/global_model_best_fedavg.pth (验证集最佳模型)")

    # 导出 metrics（包含验证集和测试集，与主实验格式一致）
    final_results = {
        'experiment': exp_cfg.EXPERIMENT_NAME,
        'best_val_macro_auc': best_macro_auc,
        'best_val_mAP': best_ckpt['metrics']['val_mAP'] if best_ckpt is not None else 0,
        'final_test_macro_auc': test_metrics['macro_auc'],
        'final_test_mAP': test_metrics['mAP'],
        'training_history': metrics_history
    }
    with open(f"{exp_cfg.CHECKPOINT_DIR}/final_results.json", 'w') as f:
        json.dump(final_results, f, indent=2)
    print(f"\n  最终结果已保存到：{exp_cfg.CHECKPOINT_DIR}/final_results.json")

    # 导出训练历史 JSON（与主实验一致）
    with open(f"{exp_cfg.CHECKPOINT_DIR}/metrics_history.json", 'w', encoding='utf-8') as f:
        json.dump(metrics_history, f, indent=2, ensure_ascii=False)
    print(f"  训练历史已保存到：{exp_cfg.CHECKPOINT_DIR}/metrics_history.json")

    # ========== 绘制训练集 vs 验证集对比图 ==========
    print("\n[绘图] 训练集 vs 验证集对比图...")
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
    ax1.set_title('FedAvg: Public D₀ vs Val Macro AUC', fontsize=14)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.0])

    # mAP 对比图
    ax2.plot(rounds, public_map, 'b-o', label='Public D₀ mAP', linewidth=2, markersize=6)
    ax2.plot(rounds, val_map, 'r-s', label='Val mAP', linewidth=2, markersize=6)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('mAP', fontsize=12)
    ax2.set_title('FedAvg: Public D₀ vs Val mAP', fontsize=14)
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = f"{exp_cfg.LOG_DIR}/public_vs_val_comparison.png"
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
    ax1.set_title('FedAvg: Public D₀ vs Val Loss', fontsize=14)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Loss Gap 图（过拟合指标）
    ax2.plot(rounds, loss_gap, 'g-s', label='Val Loss - D₀ Loss', linewidth=2, markersize=6)
    ax2.axhline(y=0.1, color='r', linestyle='--', label='Overfitting Threshold (0.1)', linewidth=1.5)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Loss Gap', fontsize=12)
    ax2.set_title('FedAvg: Loss Gap (过拟合监控)', fontsize=14)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    loss_plot_path = f"{exp_cfg.LOG_DIR}/loss_comparison.png"
    plt.savefig(loss_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Loss 对比图已保存到：{loss_plot_path}")

    # 关闭 TensorBoard Writer
    writer.close()

    # ========== 导出训练记录到 CSV（与主实验一致） ==========
    export_training_results(metrics_history, exp_cfg)

    print("\n" + "=" * 60)
    print("FedAvg 训练完成!")
    print("=" * 60)

    print(f"\n最终多标签分类性能指标:")
    print(f"  验证集最佳 Macro AUC: {best_macro_auc:.4f}")
    if best_ckpt is not None:
        print(f"  验证集最佳 mAP:       {best_ckpt['metrics']['val_mAP']:.4f}")
    print(f"\n  测试集最终 Macro AUC: {test_metrics['macro_auc']:.4f} ← 论文报告")
    print(f"  测试集最终 mAP:       {test_metrics['mAP']:.4f} ← 论文报告")
    print("=" * 60)


if __name__ == "__main__":
    main()
