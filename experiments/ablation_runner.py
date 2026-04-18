"""
Ablation-only training runner.

This module intentionally does not modify or depend on editing the existing
training scripts. It reuses the current project modules, but keeps the
ablation-specific logic in new files only.
"""
import csv
import json
import os
import warnings
from datetime import datetime

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

import config as cfg
from src.core.algo import (
    bce_classification_loss,
    compute_client_drift,
    image_text_alignment_loss,
    logit_distillation_loss,
)
from src.federated.client import LocalClient, apply_gradient_mask
from src.federated.server import ServerAggregator
from src.models.global_model import GlobalTeacherModel
from src.models.global_model_ablation import GlobalTeacherModelNoAttention
from src.models.student_model import MedicalStudent
from src.utils.dataset import MultimodalCXRDataset
from src.utils.evaluate import evaluate_classification_model
from src.utils.preprocess import get_tokenizer, prepare_federated_data

warnings.filterwarnings("ignore")


class MeanLogitServerAggregator(ServerAggregator):
    """Server aggregator that replaces robust aggregation with plain mean."""

    def aggregate_predictions(self, client_predictions_list):
        predictions = [p.to(self.device) for p in client_predictions_list]
        stacked_preds = torch.stack(predictions, dim=0)
        aggregated = stacked_preds.mean(dim=0)

        drift_value, drift_per_class = compute_client_drift(predictions)
        self.drift_history.append(drift_value)

        drift_info = {
            "drift_value": drift_value,
            "drift_per_class": drift_per_class.cpu().numpy() if len(drift_per_class) > 0 else [],
        }

        print(f"    [平均聚合] Mean aggregation (漂移值：{drift_value:.4f})")
        return aggregated, drift_info


def save_checkpoint(model, round_num, metrics, filepath):
    checkpoint = {
        "round": round_num,
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
        "timestamp": datetime.now().isoformat(),
    }
    torch.save(checkpoint, filepath)
    print(f"  Checkpoint saved to {filepath}")


def export_training_results(metrics_history, exp_cfg):
    csv_path = f"{exp_cfg.LOG_DIR}/training_results.csv"
    file_exists = os.path.exists(csv_path)

    config_data = {
        "experiment_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "timestamp": datetime.now().isoformat(),
        "experiment_name": exp_cfg.EXPERIMENT_NAME,
        "ablation_name": exp_cfg.ABLATION_NAME,
        "aggregation_mode": exp_cfg.AGGREGATION_MODE,
        "global_model_variant": exp_cfg.GLOBAL_MODEL_VARIANT,
        "server_beta": exp_cfg.SERVER_BETA,
        "use_private_distillation": int(exp_cfg.USE_PRIVATE_DISTILLATION),
        "public_logit_distill_weight": exp_cfg.PUBLIC_LOGIT_DISTILL_WEIGHT,
        "public_align_weight": exp_cfg.PUBLIC_ALIGN_WEIGHT,
        "private_logit_distill_weight": exp_cfg.PRIVATE_LOGIT_DISTILL_WEIGHT,
        "private_align_weight": exp_cfg.PRIVATE_ALIGN_WEIGHT,
        "rounds": exp_cfg.FEDAVG_ROUNDS,
        "batch_size": exp_cfg.BATCH_SIZE,
        "learning_rate": exp_cfg.LEARNING_RATE,
        "local_epochs": exp_cfg.LOCAL_EPOCHS,
        "gradient_mask_ratio": exp_cfg.GRADIENT_MASK_RATIO,
    }

    fieldnames = list(config_data.keys()) + [
        "round",
        "global_loss",
        "public_macro_auc",
        "public_mAP",
        "val_macro_auc",
        "val_mAP",
        "client_drift",
        "is_best",
    ]

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        best_val_auc = max(
            [m.get("val_macro_auc", 0) for m in metrics_history if "val_macro_auc" in m],
            default=0,
        )

        for metric in metrics_history:
            writer.writerow(
                {
                    **config_data,
                    "round": metric.get("round", 0),
                    "global_loss": metric.get("global_loss", 0),
                    "public_macro_auc": metric.get("public_macro_auc", 0),
                    "public_mAP": metric.get("public_mAP", 0),
                    "val_macro_auc": metric.get("val_macro_auc", 0),
                    "val_mAP": metric.get("val_mAP", 0),
                    "client_drift": metric.get("client_drift", 0),
                    "is_best": 1 if metric.get("val_macro_auc", 0) == best_val_auc else 0,
                }
            )

    print(f"\n  训练结果已导出到：{csv_path}")


def build_global_model(exp_cfg, device):
    if exp_cfg.GLOBAL_MODEL_VARIANT == "attention":
        model = GlobalTeacherModel(
            model_name=cfg.TEACHER_MODEL,
            num_classes=cfg.NUM_CLASSES,
            embed_dim=cfg.FEATURE_DIM,
            num_heads=8,
            dropout=0.1,
            freeze_encoder=True,
        )
    elif exp_cfg.GLOBAL_MODEL_VARIANT == "no_attention":
        model = GlobalTeacherModelNoAttention(
            model_name=cfg.TEACHER_MODEL,
            num_classes=cfg.NUM_CLASSES,
            embed_dim=cfg.FEATURE_DIM,
            dropout=0.1,
            freeze_encoder=True,
        )
    else:
        raise ValueError(f"Unsupported GLOBAL_MODEL_VARIANT: {exp_cfg.GLOBAL_MODEL_VARIANT}")

    return model.to(device)


def build_server(global_model, public_eval_loader, exp_cfg, device):
    aggregator_cls = MeanLogitServerAggregator if exp_cfg.AGGREGATION_MODE == "mean" else ServerAggregator
    return aggregator_cls(
        server_model=global_model,
        public_dataloader=public_eval_loader,
        device=device,
        beta=exp_cfg.SERVER_BETA,
    )


def distill_on_public(client, student_model, teacher_model, exp_cfg, device):
    student_model.train()
    teacher_model.eval()
    optimizer = optim.AdamW(student_model.parameters(), lr=exp_cfg.LEARNING_RATE)

    total_loss = 0.0
    batch_count = 0
    total_loss_dict = {
        "logit": 0.0,
        "img_text_align": 0.0,
        "intra_modal": 0.0,
        "cross_modal": 0.0,
        "internal_align": 0.0,
        "task": 0.0,
        "total": 0.0,
    }

    use_teacher_logits = exp_cfg.PUBLIC_LOGIT_DISTILL_WEIGHT > 0
    use_align = exp_cfg.PUBLIC_ALIGN_WEIGHT > 0
    need_teacher = use_teacher_logits or use_align

    for batch in client.public_dataloader:
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        teacher_img_feat = None
        teacher_txt_feat = None
        teacher_logits = None
        if need_teacher:
            with torch.no_grad():
                teacher_img_feat, teacher_txt_feat, teacher_logits = teacher_model(
                    images=images, text_ids=input_ids
                )

        student_img_feat, student_txt_feat, student_logits = student_model(
            images=images, text_ids=input_ids
        )

        task_loss = bce_classification_loss(student_logits, labels)
        loss = exp_cfg.PUBLIC_TASK_WEIGHT * task_loss
        loss_dict = {
            "task": task_loss.item(),
            "logit": 0.0,
            "img_text_align": 0.0,
            "intra_modal": 0.0,
            "cross_modal": 0.0,
            "internal_align": 0.0,
        }

        if use_teacher_logits:
            logit_loss = logit_distillation_loss(student_logits, teacher_logits, temperature=2.0)
            loss = loss + exp_cfg.PUBLIC_LOGIT_DISTILL_WEIGHT * logit_loss
            loss_dict["logit"] = logit_loss.item()

        if use_align and teacher_img_feat is not None:
            align_loss, align_loss_dict = image_text_alignment_loss(
                student_img_feat,
                student_txt_feat,
                teacher_img_feat,
                teacher_txt_feat,
                temperature=0.07,
            )
            loss = loss + exp_cfg.PUBLIC_ALIGN_WEIGHT * align_loss
            loss_dict["img_text_align"] = align_loss.item()
            loss_dict["intra_modal"] = align_loss_dict["intra_modal"]
            loss_dict["cross_modal"] = align_loss_dict["cross_modal"]
            loss_dict["internal_align"] = align_loss_dict["internal_align"]

        loss.backward()
        apply_gradient_mask(student_model, mask_ratio=exp_cfg.GRADIENT_MASK_RATIO)
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1
        for key in loss_dict:
            total_loss_dict[key] += loss_dict[key]

    total_loss_dict["total"] = total_loss / max(batch_count, 1)
    for key in total_loss_dict:
        if key != "total":
            total_loss_dict[key] /= max(batch_count, 1)

    return total_loss_dict["total"], total_loss_dict


def train_on_private(client, student_model, teacher_model, exp_cfg, device):
    student_model.train()
    if teacher_model is not None:
        teacher_model.eval()

    optimizer = optim.AdamW(student_model.parameters(), lr=exp_cfg.LEARNING_RATE)

    total_loss = 0.0
    batch_count = 0
    loss_dict = {
        "total": 0.0,
        "task": 0.0,
        "logit": 0.0,
        "img_text_align": 0.0,
        "intra_modal": 0.0,
        "cross_modal": 0.0,
        "internal_align": 0.0,
    }

    use_private_teacher = (
        exp_cfg.USE_PRIVATE_DISTILLATION
        and teacher_model is not None
        and (
            exp_cfg.PRIVATE_LOGIT_DISTILL_WEIGHT > 0
            or exp_cfg.PRIVATE_ALIGN_WEIGHT > 0
        )
    )

    for _ in range(exp_cfg.LOCAL_EPOCHS):
        for batch in client.dataloader:
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            student_img_feat, student_txt_feat, student_logits = student_model(
                images=images, text_ids=input_ids
            )
            task_loss = bce_classification_loss(student_logits, labels)
            loss = exp_cfg.PRIVATE_TASK_WEIGHT * task_loss
            loss_dict["task"] += task_loss.item()

            if use_private_teacher:
                with torch.no_grad():
                    teacher_img_feat, teacher_txt_feat, teacher_logits = teacher_model(
                        images=images, text_ids=input_ids
                    )

                if exp_cfg.PRIVATE_LOGIT_DISTILL_WEIGHT > 0:
                    logit_loss = logit_distillation_loss(
                        student_logits, teacher_logits, temperature=2.0
                    )
                    loss = loss + exp_cfg.PRIVATE_LOGIT_DISTILL_WEIGHT * logit_loss
                    loss_dict["logit"] += logit_loss.item()

                if exp_cfg.PRIVATE_ALIGN_WEIGHT > 0:
                    align_loss, align_loss_dict = image_text_alignment_loss(
                        student_img_feat,
                        student_txt_feat,
                        teacher_img_feat,
                        teacher_txt_feat,
                        temperature=0.07,
                    )
                    loss = loss + exp_cfg.PRIVATE_ALIGN_WEIGHT * align_loss
                    loss_dict["img_text_align"] += align_loss.item()
                    loss_dict["intra_modal"] += align_loss_dict["intra_modal"]
                    loss_dict["cross_modal"] += align_loss_dict["cross_modal"]
                    loss_dict["internal_align"] += align_loss_dict["internal_align"]

            loss.backward()
            apply_gradient_mask(student_model, mask_ratio=exp_cfg.GRADIENT_MASK_RATIO)
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

    loss_dict["total"] = total_loss / max(batch_count, 1)
    for key in ["task", "logit", "img_text_align", "intra_modal", "cross_modal", "internal_align"]:
        loss_dict[key] /= max(batch_count, 1)

    return loss_dict["total"], loss_dict


def run_ablation(exp_cfg):
    torch.set_num_threads(cfg.TORCH_THREADS)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print(f"{exp_cfg.EXPERIMENT_NAME}")
    print("=" * 60)
    print(f"Description: {exp_cfg.DESCRIPTION}")
    print(f"Device: {device}")
    print(f"Aggregation: {exp_cfg.AGGREGATION_MODE}")
    print(f"Global model variant: {exp_cfg.GLOBAL_MODEL_VARIANT}")
    print(f"Server beta: {exp_cfg.SERVER_BETA}")
    print(f"Use private distillation: {exp_cfg.USE_PRIVATE_DISTILLATION}")
    print(
        f"Public weights: task={exp_cfg.PUBLIC_TASK_WEIGHT}, "
        f"logit={exp_cfg.PUBLIC_LOGIT_DISTILL_WEIGHT}, "
        f"align={exp_cfg.PUBLIC_ALIGN_WEIGHT}"
    )
    print(
        f"Private weights: task={exp_cfg.PRIVATE_TASK_WEIGHT}, "
        f"logit={exp_cfg.PRIVATE_LOGIT_DISTILL_WEIGHT}, "
        f"align={exp_cfg.PRIVATE_ALIGN_WEIGHT}"
    )

    os.makedirs(exp_cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(exp_cfg.LOG_DIR, exist_ok=True)
    writer = SummaryWriter(log_dir=exp_cfg.LOG_DIR)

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
        max_length=cfg.TEXT_MAX_LENGTH,
    )

    public_train_dataset = MultimodalCXRDataset(
        csv_path=cfg.PUBLIC_DATA_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        split="train",
        max_length=cfg.TEXT_MAX_LENGTH,
    )
    public_eval_dataset = MultimodalCXRDataset(
        csv_path=cfg.PUBLIC_DATA_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        split="val",
        max_length=cfg.TEXT_MAX_LENGTH,
    )
    public_train_loader = torch.utils.data.DataLoader(
        public_train_dataset,
        batch_size=exp_cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
    )
    public_eval_loader = torch.utils.data.DataLoader(
        public_eval_dataset,
        batch_size=exp_cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
    )

    num_clients = len(client_loaders)
    print(f"  客户端数量：{num_clients}")
    print(f"  公共数据集：{len(public_eval_dataset):,} 样本")

    print("\n[2/5] 初始化模型...")
    global_model = build_global_model(exp_cfg, device)
    client_models = [
        MedicalStudent(feature_dim=cfg.FEATURE_DIM, num_classes=cfg.NUM_CLASSES).to(device)
        for _ in range(num_clients)
    ]
    server = build_server(global_model, public_eval_loader, exp_cfg, device)

    print("\n[3/5] 创建联邦客户端...")
    clients = [
        LocalClient(
            i,
            client_loaders[i],
            public_train_loader,
            device,
            public_eval_dataloader=public_eval_loader,
        )
        for i in range(num_clients)
    ]

    print("\n[4/5] 开始训练...")
    print("-" * 60)
    metrics_history = []
    best_macro_auc = 0.0

    for r in range(exp_cfg.FEDAVG_ROUNDS):
        current_round = r + 1
        print(f"\n>>> Round {current_round}/{exp_cfg.FEDAVG_ROUNDS} <<<")

        print("\n  【阶段 1】公共数据蒸馏...")
        for client in clients:
            _, public_loss_dict = distill_on_public(
                client,
                client_models[client.client_id],
                global_model,
                exp_cfg,
                device,
            )
            print(
                f"    Client {client.client_id}: "
                f"Loss={public_loss_dict['total']:.4f}, "
                f"Logit={public_loss_dict['logit']:.4f}, "
                f"Align={public_loss_dict['img_text_align']:.4f}"
            )
            writer.add_scalar(
                f"Client_{client.client_id}/public_total",
                public_loss_dict["total"],
                current_round,
            )

        print("\n  【阶段 2】私有数据本地训练...")
        teacher_for_private = global_model if exp_cfg.USE_PRIVATE_DISTILLATION else None
        for client in clients:
            _, private_loss_dict = train_on_private(
                client,
                client_models[client.client_id],
                teacher_for_private,
                exp_cfg,
                device,
            )
            print(
                f"    Client {client.client_id}: "
                f"Loss={private_loss_dict['total']:.4f}, "
                f"Task={private_loss_dict['task']:.4f}"
            )
            writer.add_scalar(
                f"Client_{client.client_id}/private_total",
                private_loss_dict["total"],
                current_round,
            )

        print("\n  【阶段 3】服务器聚合与反向学习...")
        client_predictions = []
        for client in clients:
            client_logits = client.predict_on_public(client_models[client.client_id])
            client_predictions.append(client_logits.to(device))

        aggregated_logits, drift_info = server.aggregate_predictions(client_predictions)
        print(f"    客户端漂移值：{drift_info['drift_value']:.4f}")

        global_loss, global_loss_dict = server.update_server_model(aggregated_logits)
        print(
            f"    Global Loss={global_loss:.4f}, "
            f"Absorb={global_loss_dict['absorb']:.4f}, "
            f"CE={global_loss_dict['ce']:.4f}"
        )
        writer.add_scalar("Global/loss", global_loss, current_round)
        writer.add_scalar("Global/client_drift", drift_info["drift_value"], current_round)

        print("\n  【评估】公共数据 D₀性能...")
        public_metrics = evaluate_classification_model(
            global_model,
            None,
            public_eval_loader,
            device,
            num_classes=cfg.NUM_CLASSES,
            compute_loss=True,
        )

        print("  【评估】验证集性能...")
        val_metrics = evaluate_classification_model(
            global_model,
            None,
            val_loader,
            device,
            num_classes=cfg.NUM_CLASSES,
            compute_loss=True,
        )

        round_metrics = {
            "round": current_round,
            "global_loss": global_loss,
            "public_macro_auc": public_metrics["macro_auc"],
            "public_mAP": public_metrics["mAP"],
            "public_loss": public_metrics.get("loss", 0),
            "val_macro_auc": val_metrics["macro_auc"],
            "val_mAP": val_metrics["mAP"],
            "val_loss": val_metrics.get("loss", 0),
            "client_drift": drift_info["drift_value"],
        }

        if val_metrics["macro_auc"] > best_macro_auc:
            best_macro_auc = val_metrics["macro_auc"]
            save_checkpoint(
                global_model,
                current_round,
                round_metrics,
                f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth",
            )
            print(f"    ★ 新最佳模型！Val Macro AUC={best_macro_auc:.4f}")

        writer.add_scalar("Eval/public_macro_auc", public_metrics["macro_auc"], current_round)
        writer.add_scalar("Eval/public_mAP", public_metrics["mAP"], current_round)
        writer.add_scalar("Eval/public_loss", public_metrics.get("loss", 0), current_round)
        writer.add_scalar("Eval/val_macro_auc", val_metrics["macro_auc"], current_round)
        writer.add_scalar("Eval/val_mAP", val_metrics["mAP"], current_round)
        writer.add_scalar("Eval/val_loss", val_metrics.get("loss", 0), current_round)

        metrics_history.append(round_metrics)

        if current_round == exp_cfg.FEDAVG_ROUNDS:
            save_checkpoint(
                global_model,
                current_round,
                round_metrics,
                f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_round_{current_round}.pth",
            )

    print("\n[5/5] 保存结果...")
    final_model_path = f"{exp_cfg.CHECKPOINT_DIR}/model_final_last_round.pth"
    torch.save(global_model.state_dict(), final_model_path)

    best_ckpt = None
    best_model_path = None
    if os.path.exists(f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth"):
        best_ckpt = torch.load(f"{exp_cfg.CHECKPOINT_DIR}/checkpoint_best.pth")
        global_model.load_state_dict(best_ckpt["model_state_dict"])
        best_model_path = f"{exp_cfg.CHECKPOINT_DIR}/model_best.pth"
        torch.save(best_ckpt["model_state_dict"], best_model_path)
        print(
            f"  已加载最佳 checkpoint "
            f"(Round {best_ckpt['round']}, Val AUC={best_ckpt['metrics']['val_macro_auc']:.4f})"
        )

    print("\n【测试集最终评估】")
    test_metrics = evaluate_classification_model(
        global_model,
        None,
        test_loader,
        device,
        num_classes=cfg.NUM_CLASSES,
    )

    final_results = {
        "experiment": exp_cfg.EXPERIMENT_NAME,
        "ablation_name": exp_cfg.ABLATION_NAME,
        "description": exp_cfg.DESCRIPTION,
        "best_val_macro_auc": best_macro_auc,
        "best_val_mAP": best_ckpt["metrics"]["val_mAP"] if best_ckpt is not None else 0,
        "final_test_macro_auc": test_metrics["macro_auc"],
        "final_test_mAP": test_metrics["mAP"],
        "final_model_path": final_model_path,
        "best_model_path": best_model_path,
        "training_history": metrics_history,
    }

    with open(f"{exp_cfg.CHECKPOINT_DIR}/final_results.json", "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False)
    with open(f"{exp_cfg.CHECKPOINT_DIR}/metrics_history.json", "w", encoding="utf-8") as f:
        json.dump(metrics_history, f, indent=2, ensure_ascii=False)

    export_training_results(metrics_history, exp_cfg)
    writer.close()

    print("\n" + "=" * 60)
    print(f"{exp_cfg.EXPERIMENT_NAME} 训练完成")
    print("=" * 60)
    print(f"  最佳验证集 Macro AUC: {best_macro_auc:.4f}")
    if best_ckpt is not None:
        print(f"  最佳验证集 mAP:       {best_ckpt['metrics']['val_mAP']:.4f}")
    print(f"  测试集 Macro AUC:     {test_metrics['macro_auc']:.4f}")
    print(f"  测试集 mAP:           {test_metrics['mAP']:.4f}")
