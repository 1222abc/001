"""
FedProx 基线训练脚本

FedProx 流程:
1. 客户端本地训练（添加近端正则项）
2. 客户端上传权重到服务器
3. 服务器聚合权重（FedAvg）
4. 下发全局模型到客户端

与 FedAvg 的区别:
- FedAvg: 纯本地训练
- FedProx: 本地训练 + 近端正则 ||w - w_global||²

与 Ours 的区别:
- FedProx: 通过正则项限制漂移
- Ours: 通过双向蒸馏锚定客户端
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
from src.utils.dataset import MultimodalCXRDataset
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
        print(f"  ⚠️ 警告：Checkpoint 保存失败：{e}")
        return False


def compute_proximal_loss(model, global_weights, device):
    """
    计算近端正则项：||w - w_global||²

    Args:
        model: 客户端模型
        global_weights: 全局模型权重
        device: 计算设备

    Returns:
        prox_loss: 近端正则损失
    """
    prox_loss = torch.tensor(0.0, device=device)
    for name, param in model.named_parameters():
        if param.requires_grad and name in global_weights:
            diff = param - global_weights[name].to(device)
            prox_loss += torch.sum(diff ** 2)

    return prox_loss


def local_train_with_prox(client, model, global_weights, mu, lr, local_epochs, device):
    """
    经典 FedProx 本地训练：BCE + 0.5 * μ * ||w - w_global||²

    Args:
        client: 客户端对象
        model: 客户端模型
        global_weights: 全局模型权重
        mu: 近端正则强度
        lr: 学习率
        local_epochs: 本地训练轮数
        device: 计算设备

    Returns:
        avg_loss: 平均训练损失
        loss_dict: 损失字典
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    total_loss = 0.0
    task_loss_sum = 0.0
    prox_loss_sum = 0.0
    batch_count = 0

    for _ in range(local_epochs):
        for batch in client.dataloader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()

            # 模型前向
            _, _, logits = model(images=images, text_ids=input_ids)

            # 任务损失
            task_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)

            # 近端正则损失
            prox_loss = compute_proximal_loss(model, global_weights, device)

            # 标准 FedProx 写法：任务损失 + 0.5 * μ * prox_term
            loss = task_loss + 0.5 * mu * prox_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            task_loss_sum += task_loss.item()
            # 记录未加权的 prox_loss 便于监控
            prox_loss_sum += prox_loss.item()
            batch_count += 1

    avg_loss = total_loss / max(batch_count, 1)
    loss_dict = {
        'total': avg_loss,
        'task': task_loss_sum / max(batch_count, 1),
        'prox': prox_loss_sum / max(batch_count, 1),  # 未加权，便于监控
        'prox_weighted': prox_loss_sum / max(batch_count, 1) * 0.5 * mu  # 加权后的实际贡献
    }

    return avg_loss, loss_dict


def export_training_results(metrics_history, exp_cfg):
    """导出训练配置和每轮结果到 CSV 文件"""
    import csv
    import os
    from datetime import datetime

    experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"{exp_cfg.LOG_DIR}/training_results.csv"
    file_exists = os.path.exists(csv_path)

    config_data = {
        'experiment_id': experiment_id,
        'timestamp': datetime.now().isoformat(),
        'fedprox_rounds': exp_cfg.FEDPROX_ROUNDS,
        'batch_size': exp_cfg.BATCH_SIZE,
        'learning_rate': exp_cfg.LEARNING_RATE,
        'local_epochs': exp_cfg.LOCAL_EPOCHS,
        'num_clients': len(cfg.CLIENT_TRAIN_CSVS),
        'num_classes': cfg.NUM_CLASSES,
        'proximal_mu': exp_cfg.PROXIMAL_MU,
    }

    fieldnames = list(config_data.keys()) + ['round', 'val_macro_auc', 'val_mAP', 'is_best']

    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        best_val_auc = max([m.get('val_macro_auc', 0) for m in metrics_history if 'val_macro_auc' in m], default=0)

        for metric in metrics_history:
            row_data = {
                **config_data,
                'round': metric.get('round', 0),
                'val_macro_auc': metric.get('val_macro_auc', 0),
                'val_mAP': metric.get('val_mAP', 0),
                'is_best': 1 if metric.get('val_macro_auc', 0) == best_val_auc else 0,
            }
            writer.writerow(row_data)

    print(f"\n  训练结果已导出到：{csv_path}")


def main():
    # 导入 FedProx 配置
    from experiments.configs import config_fedprox as exp_cfg

    print("=" * 60)
    print("FedProx 基线实验")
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

    num_clients = len(cfg.CLIENT_TRAIN_CSVS)
    client_sizes = [len(loader.dataset) for loader in client_loaders]
    print(f"  客户端数量：{num_clients}")

    # ========== 2. 初始化模型 ==========
    print("\n[2/5] 初始化模型...")

    # FedProx: 全局模型和客户端模型架构相同
    global_model = MedicalStudent(
        feature_dim=cfg.FEATURE_DIM,
        num_classes=cfg.NUM_CLASSES
    ).to(DEVICE)

    client_models = [
        MedicalStudent(feature_dim=cfg.FEATURE_DIM, num_classes=cfg.NUM_CLASSES).to(DEVICE)
        for _ in range(num_clients)
    ]

    print(f"  模型架构：MedicalStudent (ResNet-18)")
    print(f"  近端正则强度 μ = {exp_cfg.PROXIMAL_MU}")

    # ========== 3. 创建客户端和服务器 ==========
    print("\n[3/5] 创建联邦组件...")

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

    clients = [
        LocalClient(i, client_loaders[i], public_loader, DEVICE)
        for i in range(num_clients)
    ]

    # 服务器（用于计算漂移）
    server = ServerAggregator(
        server_model=global_model,
        public_dataloader=public_loader,
        device=DEVICE,
        beta=0.0
    )

    # ========== 4. 训练循环 ==========
    print("\n[4/5] 开始 FedProx 训练...")
    print("-" * 60)

    metrics_history = []
    best_macro_auc = 0.0

    for r in range(exp_cfg.FEDPROX_ROUNDS):
        print(f"\n>>> Round {r+1}/{exp_cfg.FEDPROX_ROUNDS} <<<")
        current_round = r + 1

        # 保存当前全局模型权重（用于近端正则）
        global_weights = {k: v.cpu().clone() for k, v in global_model.state_dict().items()}

        # ═══════════════════════════════════════════════════
        # 【阶段 1】客户端本地训练（带近端正则）
        # ═══════════════════════════════════════════════════
        print("\n【阶段 1】客户端本地训练 (带近端正则)...")
        for client in clients:
            avg_loss, loss_dict = local_train_with_prox(
                client,
                client_models[client.client_id],
                global_weights,
                exp_cfg.PROXIMAL_MU,
                exp_cfg.LEARNING_RATE,
                exp_cfg.LOCAL_EPOCHS,
                DEVICE
            )
            print(f"  Client {client.client_id}: Loss={loss_dict['total']:.4f}, "
                  f"Task={loss_dict['task']:.4f}, Prox={loss_dict['prox']:.4f}")

            # TensorBoard 记录
            writer.add_scalar(f'Client_{client.client_id}/total_loss', loss_dict['total'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/task_loss', loss_dict['task'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/prox_loss', loss_dict['prox'], current_round)

        # ═══════════════════════════════════════════════════
        # 【阶段 2】客户端预测（用于计算漂移）
        # ═══════════════════════════════════════════════════
        print("\n【阶段 2】客户端预测公共数据...")
        client_predictions = []
        for client in clients:
            client_logits = client.predict_on_public(client_models[client.client_id])
            client_predictions.append(client_logits.to(DEVICE))

        # ═══════════════════════════════════════════════════
        # 【阶段 3】服务器聚合权重（FedAvg）
        # ═══════════════════════════════════════════════════
        print("\n【阶段 3】服务器聚合客户端权重...")

        # 收集客户端权重
        client_weights = [client_models[i].state_dict() for i in range(num_clients)]

        # 计算漂移
        client_predictions = [p.to(DEVICE) for p in client_predictions]
        aggregated_logits, drift_info = server.aggregate_predictions(client_predictions)
        print(f"  客户端漂移值：{drift_info['drift_value']:.4f}")

        # 标准 FedProx：仍按客户端样本数加权聚合
        avg_weights = federated_average(client_weights, client_sizes=client_sizes)

        # ═══════════════════════════════════════════════════
        # 【阶段 4】下发全局模型
        # ═══════════════════════════════════════════════════
        print("\n【阶段 4】下发全局模型到客户端...")
        for client_model in client_models:
            client_model.load_state_dict(avg_weights)
        global_model.load_state_dict(avg_weights)
        print(f"  全局模型已下发")

        # ═══════════════════════════════════════════════════
        # 评估（每轮同时评估训练集 + 验证集，监控过拟合）
        # ═══════════════════════════════════════════════════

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

        # 选择最佳模型
        if val_cls_metrics['macro_auc'] > best_macro_auc:
            best_macro_auc = val_cls_metrics['macro_auc']
            save_checkpoint(
                global_model, r + 1, round_metrics,
                f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth"
            )
            print(f"  ★ 新最佳模型！Val Macro AUC={best_macro_auc:.4f}")

        print(f"  Val Macro AUC: {val_cls_metrics['macro_auc']:.4f} | Val mAP: {val_cls_metrics['mAP']:.4f} | Drift: {drift_info['drift_value']:.4f}")

        # TensorBoard 记录
        writer.add_scalar('Eval/public_macro_auc', public_metrics['macro_auc'], current_round)
        writer.add_scalar('Eval/public_mAP', public_metrics['mAP'], current_round)
        writer.add_scalar('Eval/public_loss', public_metrics.get('loss', 0), current_round)
        writer.add_scalar('Eval/val_macro_auc', val_cls_metrics['macro_auc'], current_round)
        writer.add_scalar('Eval/val_mAP', val_cls_metrics['mAP'], current_round)
        writer.add_scalar('Eval/val_loss', val_cls_metrics.get('loss', 0), current_round)

        # 早停检查
        if drift_info['drift_value'] > 0.25:
            print("  ⚠️ 警告：客户端漂移值 > 0.25")
        if drift_info['drift_value'] > 0.30:
            print("  ⚠️ 警告：漂移值 > 0.30，建议提前停止")

        metrics_history.append(round_metrics)

        # 只保存 best 和第 20 轮（最后一轮）checkpoint
        if (r + 1) == exp_cfg.FEDPROX_ROUNDS:
            ckpt_path = f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_round_{r+1}.pth"
            save_checkpoint(global_model, r + 1, round_metrics, ckpt_path)

    # ========== 5. 保存结果 ==========
    print("\n[5/5] 保存结果...")

    torch.save(global_model.state_dict(), "results_fedprox/global_model_final_fedprox.pth")

    # 加载最佳模型
    best_ckpt = None
    if os.path.exists(f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth"):
        best_ckpt = torch.load(f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth")
        global_model.load_state_dict(best_ckpt['model_state_dict'])
        print(f"\n已加载最佳模型 (Round {best_ckpt['round']}, Val AUC={best_ckpt['metrics']['val_macro_auc']:.4f})")

    # 测试集最终评估
    print("\n【测试集最终评估】（只评估一次）:")
    test_metrics = evaluate_classification_model(
        global_model, None, test_loader, DEVICE, num_classes=cfg.NUM_CLASSES
    )

    # 保存模型
    if best_ckpt is not None:
        torch.save(best_ckpt['model_state_dict'], "results_fedprox/global_model_best_fedprox.pth")

    print(f"\n  模型已保存:")
    print(f"    - results_fedprox/global_model_final_fedprox.pth (最后一轮模型)")
    if best_ckpt is not None:
        print(f"    - results_fedprox/global_model_best_fedprox.pth (验证集最佳模型)")

    # 导出 metrics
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

    # 导出训练历史 JSON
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
    ax1.set_title('FedProx: Public D₀ vs Val Macro AUC', fontsize=14)
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.0])

    # mAP 对比图
    ax2.plot(rounds, public_map, 'b-o', label='Public D₀ mAP', linewidth=2, markersize=6)
    ax2.plot(rounds, val_map, 'r-s', label='Val mAP', linewidth=2, markersize=6)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('mAP', fontsize=12)
    ax2.set_title('FedProx: Public D₀ vs Val mAP', fontsize=14)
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
    ax1.set_title('FedProx: Public D₀ vs Val Loss', fontsize=14)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Loss Gap 图（过拟合指标）
    ax2.plot(rounds, loss_gap, 'g-s', label='Val Loss - D₀ Loss', linewidth=2, markersize=6)
    ax2.axhline(y=0.1, color='r', linestyle='--', label='Overfitting Threshold (0.1)', linewidth=1.5)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Loss Gap', fontsize=12)
    ax2.set_title('FedProx: Loss Gap (过拟合监控)', fontsize=14)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    loss_plot_path = f"{exp_cfg.LOG_DIR}/loss_comparison.png"
    plt.savefig(loss_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Loss 对比图已保存到：{loss_plot_path}")

    # 关闭 TensorBoard Writer
    writer.close()

    # 导出训练记录到 CSV
    export_training_results(metrics_history, exp_cfg)

    print("\n" + "=" * 60)
    print("FedProx 训练完成!")
    print("=" * 60)

    print(f"\n最终多标签分类性能指标:")
    print(f"  验证集最佳 Macro AUC: {best_macro_auc:.4f}")
    if 'best_ckpt' in locals():
        print(f"  验证集最佳 mAP:       {best_ckpt['metrics']['val_mAP']:.4f}")
    print(f"\n  测试集最终 Macro AUC: {test_metrics['macro_auc']:.4f} ← 论文报告")
    print(f"  测试集最终 mAP:       {test_metrics['mAP']:.4f} ← 论文报告")
    print("=" * 60)


if __name__ == "__main__":
    main()
