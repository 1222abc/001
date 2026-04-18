"""
服务器端聚合与更新（实现图中算法第 8-11 行）

双向蒸馏架构：
1. 正向蒸馏：全局模型 -> 客户端（知识分发）
2. 反向学习：客户端 logits -> 全局模型（知识吸收）
"""
import torch
import torch.optim as optim
import torch.nn.functional as F

# 导入配置
import config as cfg

# 导入全局模型损失函数
from src.core.algo import global_model_learning_loss, compute_client_drift


class ServerAggregator:
    """
    服务器聚合器（实现双向蒸馏架构）

    流程：
    1. 聚合客户端预测结果（第 8-9 行）
    2. 全局模型反向学习：拟合聚合 logits + 真实标签（第 10-11 行）
    3. 更新后的全局模型用于下一轮正向蒸馏

    双向蒸馏：
    - 正向：全局模型 (教师) -> 客户端 (学生) 知识分发
    - 反向：客户端 logits -> 全局模型 知识吸收
    """
    def __init__(self, server_model, public_dataloader, device="cpu", beta=0.5):
        """
        Args:
            server_model: 服务器全局模型 f₀（自注意力全局模型）
            public_dataloader: 公共数据集 D₀ 加载器
            device: 计算设备
            beta: 全局模型损失权重参数
                - beta=0.5: 吸收和 CE 各占 50%
                - beta>0.5: 更强调吸收客户端知识
                - beta<0.5: 更强调拟合真实标签
        """
        self.server_model = server_model
        self.public_dataloader = public_dataloader
        self.device = device
        self.optimizer = optim.AdamW(server_model.parameters(), lr=cfg.LEARNING_RATE)
        self.beta = beta

        # 漂移监控
        self.drift_history = []

    def aggregate_predictions(self, client_predictions_list):
        """
        终极稳健聚合：基于中位数的逆距离软加权 (Robust Median Soft-Weighting)
        结合了中位数的抗噪性与软权重的平滑性

        核心思想：
        1. 用概率空间中的中位数作为鲁棒中心（比平均值更抗离群点）
        2. 计算每个客户端到中位数的距离
        3. 距离越远，权重越小（逆距离加权）
        4. 自动抑制"坏学生"，无需调超参数
        """
        # [K, N, num_classes]
        predictions = [p.to(self.device) for p in client_predictions_list]
        prob_predictions = [torch.sigmoid(p) for p in predictions]
        stacked_probs = torch.stack(prob_predictions, dim=0)

        # 在概率空间中计算距离，避免 logits 数值尺度随置信度增长而夸大分歧。
        median_probs = torch.median(stacked_probs, dim=0).values

        # 2. 计算每个客户端到中位数的 L2 距离
        distances = []
        for probs in prob_predictions:
            dist = torch.norm(probs.flatten() - median_probs.flatten(), p=2)
            distances.append(dist.item())

        distances = torch.tensor(distances, device=self.device)

        # 3. 将距离转化为权重（逆距离加权：距离越大，权重越小）
        # 加上 1e-6 防止除以 0
        inverse_distances = 1.0 / (distances + 1e-6)

        # 归一化，使其和为 1
        weights = inverse_distances / inverse_distances.sum()

        # 4. 加权聚合
        aggregated = torch.zeros_like(predictions[0])
        for i in range(len(predictions)):
            aggregated += weights[i] * predictions[i]

        # 保留原来的漂移计算方法
        drift_value, drift_per_class = compute_client_drift(predictions)
        self.drift_history.append(drift_value)

        drift_info = {
            'drift_value': drift_value,
            'drift_per_class': drift_per_class.cpu().numpy() if len(drift_per_class) > 0 else []
        }

        # 打印本轮权重，方便观察哪个客户端被降权了
        weight_str = ", ".join([f"C{i}:{w:.3f}" for i, w in enumerate(weights)])
        print(f"    [稳健聚合权重] {weight_str} (漂移值：{drift_value:.4f})")

        return aggregated, drift_info

    def update_server_model(self, aggregated_logits, public_labels=None):
        """
        第 10-11 行：服务器全局模型 f₀ 反向学习更新参数

        θ₀^(t+1) ← θ₀^t - α∇L(全局 logits; 聚合 logits; 真实标签; θ₀^t)

        全局模型通过拟合客户端聚合 logits 吸收集体智慧，
        同时通过拟合真实标签保持正确方向。

        Args:
            aggregated_logits: 聚合后的 logits [N, num_classes]
            public_labels: 公共数据集真实标签 [N, num_classes]（可选）

        Returns:
            avg_loss: 平均训练损失
            loss_dict: 分项损失字典 {'absorb': ..., 'ce': ...}
        """
        self.server_model.train()

        total_loss = 0.0
        total_loss_dict = {'absorb': 0.0, 'ce': 0.0}
        batch_idx = 0

        for batch in self.public_dataloader:
            images = batch['image'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            labels = batch.get('labels', None)
            if labels is not None:
                labels = labels.to(self.device)
            elif public_labels is not None:
                labels = public_labels.to(self.device)

            self.optimizer.zero_grad()

            # 全局模型前向（自注意力融合）
            _, _, global_logits = self.server_model(images=images, text_ids=input_ids)

            # 获取对应的聚合预测（软目标）
            batch_size = global_logits.shape[0]
            start_idx = batch_idx * self.public_dataloader.batch_size
            end_idx = start_idx + batch_size
            target_logits = aggregated_logits[start_idx:end_idx].to(self.device)

            # 全局模型损失：吸收客户端知识 + 拟合真实标签
            loss, loss_dict = global_model_learning_loss(
                global_logits=global_logits,
                aggregated_client_logits=target_logits,
                real_labels=labels,
                beta=self.beta
            )

            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.server_model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            for key in loss_dict:
                if isinstance(loss_dict[key], torch.Tensor):
                    total_loss_dict[key] += loss_dict[key].item()
                else:
                    total_loss_dict[key] += loss_dict[key]
            batch_idx += 1

        avg_loss = total_loss / max(batch_idx, 1)
        for key in total_loss_dict:
            total_loss_dict[key] /= max(batch_idx, 1)

        return avg_loss, total_loss_dict


def federated_average(client_weights_list, client_sizes=None):
    """
    传统 FedAvg：对客户端模型参数进行平均/加权平均

    用于初始化或回退方案

    Args:
        client_weights_list: list of state_dict
        client_sizes: list of sample counts，用于按客户端样本数加权

    Returns:
        avg_weights: 平均后的权重
    """
    import copy
    avg_weight = copy.deepcopy(client_weights_list[0])

    if client_sizes is None:
        client_sizes = [1.0] * len(client_weights_list)

    total_size = float(sum(client_sizes))
    normalized_weights = [size / total_size for size in client_sizes]

    for key in avg_weight.keys():
        if not torch.is_floating_point(avg_weight[key]):
            avg_weight[key] = client_weights_list[0][key].clone()
            continue

        avg_weight[key] = avg_weight[key] * normalized_weights[0]
        for i in range(1, len(client_weights_list)):
            avg_weight[key] += client_weights_list[i][key] * normalized_weights[i]

    return avg_weight
