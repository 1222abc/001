"""
基于大小模型协同蒸馏的联邦多模态模型联合建模
双向协同版本：正向蒸馏 (教师→学生) + 反向蒸馏 (学生→教师) + Image-Text 对齐

整体架构:
┌─────────────────────────────────────────────────────────────────────────┐
│                         中央服务器（云端）                               │
│  ┌───────────────────┐                     ┌───────────────────┐       │
│  │   教师模型 f_T     │                     │   全局模型 f₀      │       │
│  │   CLIP + 分类头    │                     │   ResNet-18       │       │
│  │   (~3K 可训练)     │                     │   (~25M 可训练)    │       │
│  └─────────┬─────────┘                     └─────────┬─────────┘       │
│            │ 正向蒸馏 + 反向蒸馏                     │ FedAvg 聚合      │
└────────────┼─────────────────────────────────────────┼─────────────────┘
             │                                         │
┌────────────┼────────────────────┬────────────────────┼────────────────┐
│            │                    │                    │                │
▼            ▼                    ▼                    ▼                ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Client 1      │    │   Client 2      │    │   Client 3      │
│   学生模型 f₁    │    │   学生模型 f₂    │    │   学生模型 f₃    │
│   ResNet-18     │    │   ResNet-18     │    │   ResNet-18     │
│   + 私有数据 D₁ │    │   + 私有数据 D₂ │    │   + 私有数据 D₃ │
└─────────────────┘    └─────────────────┘    └─────────────────┘
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.optim as optim
import torch.nn.functional as F
import warnings
import json
from datetime import datetime
warnings.filterwarnings("ignore")

# TensorBoard 支持
from torch.utils.tensorboard import SummaryWriter

import config as cfg
from src.utils.preprocess import prepare_federated_data, get_tokenizer
from src.models.student_model import MedicalStudent
from src.federated.client import LocalClient
from src.federated.server import federated_average
from src.utils.evaluate import evaluate_classification_model

torch.set_num_threads(cfg.TORCH_THREADS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")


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
        num_workers=0,  # 避免 Windows 多进程问题
        max_length=cfg.TEXT_MAX_LENGTH
    )

    from src.utils.dataset import MultimodalCXRDataset
    public_dataset = MultimodalCXRDataset(
        csv_path=cfg.PUBLIC_DATA_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        split='train',
        max_length=cfg.TEXT_MAX_LENGTH
    )
    public_loader = torch.utils.data.DataLoader(
        public_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0
    )

    num_clients = len(cfg.CLIENT_TRAIN_CSVS)
    print(f"  客户端数量：{num_clients}")
    print(f"  公共数据集：{len(public_dataset):,} 样本")

    # ========== 2. 初始化模型 ==========
    print("\n[2/6] 初始化模型...")

    # 教师模型：CLIP + 可训练分类头
    from src.models.big_model import MedicalTeacher
    teacher = MedicalTeacher(cfg.TEACHER_MODEL).to(DEVICE)
    teacher_optimizer = optim.Adam(teacher.classifier.parameters(), lr=cfg.LEARNING_RATE)

    # 全局模型（ResNet）
    from src.models.server_model import ServerModel
    server_model = ServerModel(feature_dim=cfg.FEATURE_DIM, num_classes=cfg.NUM_CLASSES).to(DEVICE)

    # 客户端模型（ResNet × num_clients）
    client_models = [
        MedicalStudent(feature_dim=cfg.FEATURE_DIM, num_classes=cfg.NUM_CLASSES).to(DEVICE)
        for _ in range(num_clients)
    ]

    print(f"\n  模型配置:")
    print(f"  ┌─────────────────────────────────────────────┐")
    print(f"  │ Teacher: CLIP + 分类头 (可训练 ~3K)          │")
    print(f"  │   输出：image_embed, text_embed, logits     │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │ Global:  ResNet-18 (可训练 ~25M)            │")
    print(f"  │   输出：image_feat, text_feat, logits       │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │ Client:  ResNet-18 × {num_clients} (可训练)                 │")
    print(f"  │   输出：image_feat, text_feat, logits       │")
    print(f"  └─────────────────────────────────────────────┘")

    # ========== 3. 创建客户端和服务器 ==========
    print("\n[3/6] 创建联邦客户端...")
    clients = [
        LocalClient(i, client_loaders[i], public_loader, DEVICE)
        for i in range(num_clients)
    ]

    # ========== 4. 训练循环 ==========
    print("\n[4/6] 开始双向协同训练...")
    print("-" * 60)

    metrics_history = []
    best_macro_auc = 0.0

    for r in range(cfg.FEDAVG_ROUNDS):
        print(f"\n>>> Round {r+1}/{cfg.FEDAVG_ROUNDS} <<<")
        current_round = r + 1  # 当前轮次（用于 TensorBoard）

        # ═══════════════════════════════════════════════════
        # 【阶段 1】分发全局权重到客户端
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 1】分发全局权重...")
        global_weights = server_model.state_dict()
        for client in clients:
            client_models[client.client_id].load_state_dict(global_weights)
        print(f"    已分发到 {len(clients)} 个客户端")

        # ═══════════════════════════════════════════════════
        # 【阶段 2】客户端训练（正向蒸馏：教师→学生）
        # 包含：Logit 蒸馏 + 特征蒸馏 + Image-Text 对齐
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 2】客户端蒸馏训练（公共数据 D₀）...")
        for client in clients:
            _, loss_dict = client.distill_from_teacher(
                client_models[client.client_id],
                teacher,
                use_combined_loss=True
            )
            print(f"    Client {client.client_id}: Loss={loss_dict['total']:.4f}, "
                  f"Logit={loss_dict['logit']:.4f}, Align={loss_dict['img_text_align']:.4f}")

            # TensorBoard 记录
            writer.add_scalar(f'Client_{client.client_id}/total_loss', loss_dict['total'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/logit_loss', loss_dict['logit'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/align_loss', loss_dict['img_text_align'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/feature_loss', loss_dict.get('feature', 0), current_round)
            writer.add_scalar(f'Client_{client.client_id}/task_loss', loss_dict.get('task', 0), current_round)
            writer.add_scalar(f'Client_{client.client_id}/intra_modal', loss_dict.get('intra_modal', 0), current_round)
            writer.add_scalar(f'Client_{client.client_id}/cross_modal', loss_dict.get('cross_modal', 0), current_round)
            writer.add_scalar(f'Client_{client.client_id}/internal_align', loss_dict.get('internal_align', 0), current_round)

        # ═══════════════════════════════════════════════════
        # 【阶段 3】客户端私有数据训练（带蒸馏）
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 3】客户端本地训练（私有数据 Dₖ + 蒸馏）...")
        for client in clients:
            _, loss_dict = client.local_train_on_private(
                client_models[client.client_id],
                teacher_model=teacher
            )
            print(f"    Client {client.client_id}: Loss={loss_dict['total']:.4f}")

            # TensorBoard 记录
            writer.add_scalar(f'Client_{client.client_id}/private_total', loss_dict['total'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/private_task', loss_dict['task'], current_round)
            writer.add_scalar(f'Client_{client.client_id}/private_logit', loss_dict.get('logit', 0), current_round)
            writer.add_scalar(f'Client_{client.client_id}/private_feature', loss_dict.get('feature', 0), current_round)
            writer.add_scalar(f'Client_{client.client_id}/private_align', loss_dict.get('img_text_align', 0), current_round)

        # ═══════════════════════════════════════════════════
        # 【阶段 4】FedAvg 聚合客户端参数
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 4】FedAvg 聚合客户端参数...")
        client_weights = [
            client.get_weights(client_models[c.client_id]) for c in clients
        ]
        aggregated_weights = federated_average(client_weights)
        server_model.load_state_dict(aggregated_weights)
        print(f"    已聚合 {len(client_weights)} 个客户端")

        # ═══════════════════════════════════════════════════
        # 【阶段 5】教师模型更新（反向蒸馏：学生→教师）
        # ═══════════════════════════════════════════════════
        print("\n  【阶段 5】教师模型反向蒸馏（学生集体→教师）...")
        teacher.train()
        teacher_loss_total = 0.0
        batch_count = 0

        for batch in public_loader:
            images = batch['image'].to(DEVICE)
            input_ids = batch['input_ids'].to(DEVICE)

            teacher_optimizer.zero_grad()

            # 获取学生集体的预测（作为伪标签）
            # 重要：使用 torch.no_grad() 确保梯度不会泄漏到学生模型
            with torch.no_grad():
                student_logits_list = []
                for client in clients:
                    _, _, s_log = client_models[client.client_id](
                        images=images, text_ids=input_ids
                    )
                    student_logits_list.append(s_log)
                # 平均聚合
                pseudo_labels = torch.stack(student_logits_list).mean(dim=0)
                pseudo_labels = torch.sigmoid(pseudo_labels).detach()  # 显式 detach，防止梯度泄漏

            # 教师模型前向
            _, _, teacher_logits = teacher(images=images, text_ids=input_ids)

            # 反向蒸馏损失：教师学习学生集体
            teacher_loss = F.binary_cross_entropy_with_logits(teacher_logits, pseudo_labels)
            teacher_loss.backward()
            teacher_optimizer.step()

            teacher_loss_total += teacher_loss.item()
            batch_count += 1

        teacher_loss_avg = teacher_loss_total / max(batch_count, 1)
        print(f"    Teacher Loss={teacher_loss_avg:.4f}")

        # TensorBoard 记录教师损失
        writer.add_scalar('Teacher/loss', teacher_loss_avg, current_round)

        # ═══════════════════════════════════════════════════
        # 评估（每 3 轮或最后一轮）
        # ═══════════════════════════════════════════════════
        if (r + 1) % 3 == 0 or (r + 1) == cfg.FEDAVG_ROUNDS:
            print("\n  【评估】多标签分类性能...")
            cls_metrics = evaluate_classification_model(
                server_model, teacher, test_loader, DEVICE, num_classes=cfg.NUM_CLASSES
            )
            round_metrics = {
                'round': r + 1,
                'teacher_loss': teacher_loss_avg,
                'macro_auc': cls_metrics['macro_auc'],
                'mAP': cls_metrics['mAP'],
            }

            if cls_metrics['macro_auc'] > best_macro_auc:
                best_macro_auc = cls_metrics['macro_auc']
                save_checkpoint(
                    server_model, r + 1, round_metrics,
                    f"{cfg.CHECKPOINT_DIR}/checkpoint_best.pth"
                )
                print(f"    ★ 新最佳模型！Macro AUC={best_macro_auc:.4f}")

            print(f"    Teacher Loss: {teacher_loss_avg:.4f} | "
                  f"Macro AUC: {cls_metrics['macro_auc']:.4f} | "
                  f"mAP: {cls_metrics['mAP']:.4f}")

            # TensorBoard 记录评估指标
            writer.add_scalar('Eval/macro_auc', cls_metrics['macro_auc'], current_round)
            writer.add_scalar('Eval/mAP', cls_metrics['mAP'], current_round)
            writer.add_scalar('Eval/cka', cls_metrics.get('cka_img', 0), current_round)
        else:
            round_metrics = {
                'round': r + 1,
                'teacher_loss': teacher_loss_avg,
            }
            print(f"    Teacher Loss: {teacher_loss_avg:.4f}")

        metrics_history.append(round_metrics)

        if (r + 1) % cfg.SAVE_CHECKPOINT_EVERY == 0:
            ckpt_path = f"{cfg.CHECKPOINT_DIR}/checkpoint_round_{r+1}.pth"
            save_checkpoint(server_model, r + 1, round_metrics, ckpt_path)

        with open(f"{cfg.CHECKPOINT_DIR}/metrics_history.json", 'w') as f:
            json.dump(metrics_history, f, indent=2)

    # ========== 5. 最终评估和保存 ==========
    print("\n[5/6] 最终评估和保存...")
    print("-" * 60)

    print("\n最终全局模型评估:")
    final_metrics = evaluate_classification_model(
        server_model, teacher, test_loader, DEVICE, num_classes=cfg.NUM_CLASSES
    )

    # 保存全局模型（可部署）
    torch.save(server_model.state_dict(), "global_model_final.pth")
    torch.save(teacher.state_dict(), "teacher_model_final.pth")

    print("\n  模型已保存:")
    print(f"    - global_model_final.pth (ResNet-18, 可部署)")
    print(f"    - teacher_model_final.pth (CLIP, 用于后续蒸馏)")

    if os.path.exists(f"{cfg.CHECKPOINT_DIR}/checkpoint_best.pth"):
        best_ckpt = torch.load(f"{cfg.CHECKPOINT_DIR}/checkpoint_best.pth")
        torch.save(best_ckpt['model_state_dict'], "global_model_best.pth")
        print(f"    - global_model_best.pth (最佳 Macro AUC={best_macro_auc:.4f})")

    # ========== 完成 ==========
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)

    print("\n最终多标签分类性能指标:")
    print(f"  Macro AUC: {final_metrics['macro_auc']:.4f}")
    print(f"  mAP:       {final_metrics['mAP']:.4f}")

    print("\n双向协同蒸馏总结:")
    print(f"  正向蒸馏：教师 (CLIP) → 学生 (ResNet)")
    print(f"  反向蒸馏：学生集体 → 教师分类头")
    print(f"  联邦聚合：FedAvg (客户端 → 全局)")
    print(f"  Image-Text 对齐：学生双模态特征 → 教师双模态特征")

    # 关闭 TensorBoard Writer
    writer.close()


if __name__ == "__main__":
    main()
