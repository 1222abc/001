"""
联邦客户端模块

实现大小模型协同蒸馏的联邦学习客户端：
1. 从中央服务器教师模型（大模型）蒸馏知识到本地学生模型（小模型）
2. 在公共数据上进行知识蒸馏（Logit + Image-Text 对齐）
3. 在私有数据上进行本地训练（带蒸馏）
4. 梯度掩码隐私保护
5. 输出双模态特征（image + text embedding）

双向蒸馏架构：
- 正向蒸馏：全局模型 (教师) -> 客户端 (学生)
- 反向学习：客户端 logits -> 全局模型（通过服务器聚合）
"""
import torch
import torch.optim as optim
import torch.nn.functional as F
from src.core.algo import (
    bce_classification_loss,
    logit_distillation_loss,
    image_text_alignment_loss
)

# 导入配置
import config as cfg


def apply_gradient_mask(model, mask_ratio=0.3):
    """
    梯度掩码（Gradient Masking）：稀疏化梯度以保护隐私并压缩通信量

    原理：
    - 将绝对值最小的 mask_ratio（如 30%）梯度强制置零
    - 只保留绝对值最大的 (1-mask_ratio) 梯度进行更新

    Args:
        model: 需要应用梯度掩码的模型
        mask_ratio: 要置零的梯度比例（0.3 = 30%）
    """
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is None:
                continue

            grad = param.grad.data
            flat_grad = grad.view(-1)
            k = int(flat_grad.numel() * mask_ratio)

            if k > 0:
                threshold = torch.kthvalue(torch.abs(flat_grad), k).values
                mask = torch.abs(grad) >= threshold
                grad.mul_(mask.float())


class LocalClient:
    """
    联邦客户端（实现大小模型协同蒸馏）

    每轮通信执行：
    1. 从中央服务器教师模型蒸馏知识（Logit + 特征 + Image-Text 对齐）
    2. 预测公共数据并上传预测结果
    3. 在私有数据上本地训练（带蒸馏）
    """
    def __init__(
        self,
        client_id,
        dataloader,
        public_dataloader,
        device="cpu",
        public_eval_dataloader=None
    ):
        """
        Args:
            client_id: 客户端 ID
            dataloader: 私有数据 Dₖ 加载器
            public_dataloader: 公共数据 D₀ 训练/蒸馏加载器
            device: 计算设备
            public_eval_dataloader: 公共数据 D₀ 有序评估加载器
        """
        self.client_id = client_id
        self.dataloader = dataloader  # 私有数据
        self.public_dataloader = public_dataloader  # 公共数据（蒸馏）
        self.public_eval_dataloader = (
            public_eval_dataloader if public_eval_dataloader is not None else public_dataloader
        )
        self.device = device

    def distill_from_teacher(
        self,
        student_model,
        teacher_model,
        use_combined_loss=True
    ):
        """
        从中央服务器教师模型蒸馏知识到学生模型

        支持两种蒸馏模式：
        1. 仅 Logit 蒸馏（轻量级）
        2. 联合蒸馏（Logit + Image-Text 对齐）

        Args:
            student_model: 本地学生模型
            teacher_model: 中央服务器教师模型（冻结）
            use_combined_loss: 是否使用联合蒸馏损失

        Returns:
            total_loss: 总损失值
            loss_dict: 各分项损失字典
        """
        student_model.train()
        teacher_model.eval()

        optimizer = optim.AdamW(student_model.parameters(), lr=cfg.LEARNING_RATE)

        total_loss = 0.0
        batch_count = 0
        total_loss_dict = {
            'logit': 0.0, 'img_text_align': 0.0,
            'intra_modal': 0.0, 'cross_modal': 0.0, 'internal_align': 0.0,
            'task': 0.0, 'total': 0.0
        }

        for batch in self.public_dataloader:
            images = batch['image'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)

            optimizer.zero_grad()

            # 教师模型前向（冻结，不计算梯度）
            with torch.no_grad():
                teacher_img_feat, teacher_txt_feat, teacher_logits = teacher_model(
                    images=images, text_ids=input_ids
                )

            # 学生模型前向 - 输出双模态特征
            student_img_feat, student_txt_feat, student_logits = student_model(
                images=images, text_ids=input_ids
            )

            if use_combined_loss and teacher_img_feat is not None:
                # 联合蒸馏：Logit 蒸馏 + Image-Text 对齐 + 任务损失
                # 公共数据 D₀：蒸馏主导（强知识迁移）

                # 1. Logit 蒸馏
                logit_loss = logit_distillation_loss(
                    student_logits, teacher_logits, temperature=2.0
                )

                # 2. Image-Text 对齐
                align_loss, align_loss_dict = image_text_alignment_loss(
                    student_img_feat, student_txt_feat,
                    teacher_img_feat, teacher_txt_feat,
                    temperature=0.07
                )

                # 3. 任务损失
                task_loss = bce_classification_loss(student_logits, labels)

                # 加权总损失
                total_loss_batch = (
                    cfg.LOGIT_DISTILL_WEIGHT_PUBLIC * logit_loss +
                    cfg.IMG_TEXT_ALIGN_WEIGHT_PUBLIC * align_loss +
                    cfg.TASK_WEIGHT_PUBLIC * task_loss
                )

                loss_dict = {
                    'logit': logit_loss.item(),
                    'img_text_align': align_loss.item(),
                    'intra_modal': align_loss_dict['intra_modal'],
                    'cross_modal': align_loss_dict['cross_modal'],
                    'internal_align': align_loss_dict['internal_align'],
                    'task': task_loss.item()
                }
            else:
                # 仅使用 Logit 蒸馏 + 任务损失
                logit_loss = logit_distillation_loss(
                    student_logits, teacher_logits, temperature=2.0
                )
                task_loss = bce_classification_loss(student_logits, labels)

                total_loss_batch = (
                    cfg.LOGIT_DISTILL_WEIGHT_PUBLIC * logit_loss +
                    cfg.TASK_WEIGHT_PUBLIC * task_loss
                )
                loss_dict = {
                    'logit': logit_loss.item(),
                    'task': task_loss.item()
                }

            total_loss_batch.backward()

            # 梯度掩码（隐私保护）
            apply_gradient_mask(student_model, mask_ratio=cfg.GRADIENT_MASK_RATIO)

            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)

            optimizer.step()

            # 累加损失
            total_loss += total_loss_batch.item()
            batch_count += 1

            # 累加分项损失
            for key, val in loss_dict.items():
                if isinstance(val, torch.Tensor):
                    total_loss_dict[key] += val.item()
                else:
                    total_loss_dict[key] += val

        total_loss_dict['total'] = total_loss / max(batch_count, 1)
        for key in total_loss_dict:
            if key != 'total':
                total_loss_dict[key] /= max(batch_count, 1)

        return total_loss_dict['total'], total_loss_dict

    def local_train_on_private(self, model, teacher_model=None, mask_ratio=0.3):
        """
        客户端在私有数据上更新模型

        支持纯任务训练和带教师指导的蒸馏训练两种模式

        Args:
            model: 客户端模型
            teacher_model: 教师模型（可选，用于私有数据上的蒸馏）
            mask_ratio: 梯度掩码比例

        Returns:
            avg_loss: 平均损失值
            loss_dict: 各分项损失字典
        """
        model.train()
        if teacher_model is not None:
            teacher_model.eval()

        optimizer = optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE)

        total_loss = 0.0
        batch_count = 0
        loss_dict = {'total': 0.0, 'task': 0.0, 'logit': 0.0, 'img_text_align': 0.0, 'intra_modal': 0.0, 'cross_modal': 0.0, 'internal_align': 0.0}

        for epoch in range(cfg.LOCAL_EPOCHS):
            for batch in self.dataloader:
                images = batch['image'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)

                optimizer.zero_grad()

                # 学生模型前向 - 输出双模态特征
                student_img_feat, student_txt_feat, student_logits = model(
                    images=images, text_ids=input_ids
                )

                # 主任务损失：BCE 多标签分类
                loss_task = bce_classification_loss(student_logits, labels)

                # 如果有教师模型，添加蒸馏损失（Logit + Image-Text 对齐）
                if teacher_model is not None:
                    with torch.no_grad():
                        teacher_img_feat, teacher_txt_feat, teacher_logits = teacher_model(
                            images=images, text_ids=input_ids
                        )

                    # Logit 蒸馏
                    logit_loss = logit_distillation_loss(
                        student_logits, teacher_logits, temperature=2.0
                    )

                    # Image-Text 对齐损失
                    align_loss, align_loss_dict = image_text_alignment_loss(
                        student_img_feat, student_txt_feat,
                        teacher_img_feat, teacher_txt_feat,
                        temperature=0.07
                    )

                    # 总损失
                    # 私有数据 Dₖ：任务主导（强监督信号），蒸馏为辅
                    loss = (
                        cfg.TASK_WEIGHT_PRIVATE * loss_task +
                        cfg.LOGIT_DISTILL_WEIGHT_PRIVATE * logit_loss +
                        cfg.IMG_TEXT_ALIGN_WEIGHT_PRIVATE * align_loss
                    )

                    loss_dict['logit'] += logit_loss.item()
                    loss_dict['img_text_align'] += align_loss.item()
                    loss_dict['intra_modal'] += align_loss_dict['intra_modal']
                    loss_dict['cross_modal'] += align_loss_dict['cross_modal']
                    loss_dict['internal_align'] += align_loss_dict['internal_align']
                else:
                    loss = cfg.TASK_WEIGHT_PRIVATE * loss_task

                loss.backward()

                # 梯度掩码（隐私保护）
                apply_gradient_mask(model, mask_ratio=mask_ratio)

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()

                total_loss += loss.item()
                batch_count += 1
                loss_dict['task'] += loss_task.item()

        # 平均损失
        loss_dict['total'] = total_loss / max(batch_count, 1)
        for key in ['task', 'logit', 'img_text_align', 'intra_modal', 'cross_modal', 'internal_align']:
            loss_dict[key] /= max(batch_count, 1)

        return loss_dict['total'], loss_dict

    def predict_on_public(self, model):
        """
        客户端预测公共数据集 D₀

        Args:
            model: 客户端模型

        Returns:
            predictions: 在公共数据上的预测 logits [N, num_classes]
        """
        model.eval()
        predictions = []

        with torch.no_grad():
            for batch in self.public_eval_dataloader:
                images = batch['image'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)

                _, _, logits = model(images=images, text_ids=input_ids)
                predictions.append(logits.cpu())

        return torch.cat(predictions, dim=0)

    def get_weights(self, model):
        """
        获取模型参数（用于上传到服务器进行 FedAvg 聚合）

        Args:
            model: 客户端模型

        Returns:
            state_dict: 模型参数字典
        """
        return model.state_dict().copy()
