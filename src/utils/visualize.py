import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


def plot_tsne(image_feats, text_feats, labels=None,
              teacher_img_feats=None, teacher_txt_feats=None,
              save_path="tsne_features.png"):
    """
    绘制 t-SNE 特征空间可视化图（增强版）

    输入：
    - image_feats: [N, 512] 学生图像特征
    - text_feats: [N, 512] 学生文本特征
    - labels: [N] 可选标签，用于着色（疾病类别）
    - teacher_img_feats: [N, 512] 教师图像特征（可选，用于对比）
    - teacher_txt_feats: [N, 512] 教师文本特征（可选，用于对比）
    - save_path: 保存路径

    可视化说明：
    - 圆形=图像特征，方形=文本特征
    - 相同颜色=同一样本的配对特征
    - 灰色细线=配对连接（越短表示图文对齐越好）
    - 半透明标记=教师特征（用于对比蒸馏效果）
    """
    n_samples = image_feats.shape[0]

    # 拼接学生特征
    all_feats = torch.cat([image_feats, text_feats], dim=0).cpu().numpy()

    # 如果提供了教师特征，也加入 t-SNE
    has_teacher = teacher_img_feats is not None and teacher_txt_feats is not None
    if has_teacher:
        all_feats = torch.cat([
            image_feats, text_feats,
            teacher_img_feats, teacher_txt_feats
        ], dim=0).cpu().numpy()

    # t-SNE 降维
    print("Running t-SNE...")
    perplexity = min(30, n_samples - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    reduced = tsne.fit_transform(all_feats)

    img_reduced = reduced[:n_samples]
    txt_reduced = reduced[n_samples:n_samples*2]

    if has_teacher:
        t_img_reduced = reduced[n_samples*2:n_samples*3]
        t_txt_reduced = reduced[n_samples*3:]

    # 绘图
    fig, ax = plt.subplots(figsize=(14, 10))

    if labels is not None:
        # 按疾病类别着色
        cmap = plt.get_cmap('tab10')
        colors = [cmap(i % 10) for i in range(n_samples)]

        # 绘制配对连线（学生特征）
        for i in range(n_samples):
            ax.plot([img_reduced[i, 0], txt_reduced[i, 0]],
                    [img_reduced[i, 1], txt_reduced[i, 1]],
                    c=colors[i], alpha=0.3, linewidth=1, linestyle='--')

        # 学生特征
        for i in range(n_samples):
            ax.scatter(img_reduced[i, 0], img_reduced[i, 1],
                      c=[colors[i]], alpha=0.7, s=60, marker='o',
                      edgecolors='white', linewidth=0.5)
            ax.scatter(txt_reduced[i, 0], txt_reduced[i, 1],
                      c=[colors[i]], alpha=0.7, s=60, marker='s',
                      edgecolors='white', linewidth=0.5)

        # 教师特征（半透明，无连线）
        if has_teacher:
            for i in range(n_samples):
                ax.scatter(t_img_reduced[i, 0], t_img_reduced[i, 1],
                          c=[colors[i]], alpha=0.3, s=40, marker='o',
                          edgecolors='gray', linewidth=1)
                ax.scatter(t_txt_reduced[i, 0], t_txt_reduced[i, 1],
                          c=[colors[i]], alpha=0.3, s=40, marker='s',
                          edgecolors='gray', linewidth=1)

        # 创建图例
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Student Image',
                  markerfacecolor='white', markeredgecolor='blue', markersize=8),
            Line2D([0], [0], marker='s', color='w', label='Student Text',
                  markerfacecolor='white', markeredgecolor='red', markersize=8),
        ]
        if has_teacher:
            legend_elements.extend([
                Line2D([0], [0], marker='o', color='w', label='Teacher Image',
                      markerfacecolor='none', markeredgecolor='blue',
                      markeredgewidth=1.5, markersize=6, alpha=0.5),
                Line2D([0], [0], marker='s', color='w', label='Teacher Text',
                      markerfacecolor='none', markeredgecolor='red',
                      markeredgewidth=1.5, markersize=6, alpha=0.5),
            ])
        ax.legend(handles=legend_elements, loc='best')

    else:
        # 无标签：用不同颜色区分模态
        # 绘制配对连线
        for i in range(n_samples):
            ax.plot([img_reduced[i, 0], txt_reduced[i, 0]],
                    [img_reduced[i, 1], txt_reduced[i, 1]],
                    c='gray', alpha=0.2, linewidth=0.8, linestyle='--')

        # 学生特征
        ax.scatter(img_reduced[:, 0], img_reduced[:, 1],
                   c='blue', alpha=0.6, label='Student Image', s=50, marker='o',
                   edgecolors='white', linewidth=0.5)
        ax.scatter(txt_reduced[:, 0], txt_reduced[:, 1],
                   c='red', alpha=0.6, label='Student Text', s=50, marker='s',
                   edgecolors='white', linewidth=0.5)

        # 教师特征
        if has_teacher:
            ax.scatter(t_img_reduced[:, 0], t_img_reduced[:, 1],
                       c='blue', alpha=0.25, label='Teacher Image', s=40, marker='o',
                       edgecolors='gray', linewidth=1)
            ax.scatter(t_txt_reduced[:, 0], t_txt_reduced[:, 1],
                       c='red', alpha=0.25, label='Teacher Text', s=40, marker='s',
                       edgecolors='gray', linewidth=1)

        ax.legend(loc='best')

    ax.set_xlabel('t-SNE Component 1', fontsize=12)
    ax.set_ylabel('t-SNE Component 2', fontsize=12)
    ax.set_title('t-SNE Visualization: Student vs Teacher Features\n' +
                 '(Circle=Image, Square=Text, Dashed Line=Pair, Faint=Teacher)',
                 fontsize=13)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"t-SNE plot saved to {save_path}")
    plt.show()

    return fig


def plot_training_progress(metrics_history, save_path="training_progress.png"):
    """
    绘制训练进度图（Loss 和 mAP 曲线）

    输入：
    - metrics_history: list of dict, 每轮的指标记录
    - save_path: 保存路径
    """
    rounds = list(range(1, len(metrics_history) + 1))

    train_losses = [m.get('train_loss', 0) for m in metrics_history]
    test_losses = [m.get('test_loss', 0) for m in metrics_history]
    mAP = [m.get('mAP', 0) for m in metrics_history]
    auc = [m.get('macro_auc', 0) for m in metrics_history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss 曲线
    ax1.plot(rounds, train_losses, 'b-o', label='Train Loss', marker='o')
    ax1.plot(rounds, test_losses, 'r-s', label='Test Loss', marker='s')
    ax1.set_xlabel('Federated Round')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # mAP 和 AUC 曲线
    ax2.plot(rounds, mAP, 'g-o', label='mAP', marker='o')
    ax2.plot(rounds, auc, 'm-s', label='Macro AUC', marker='s')
    ax2.set_xlabel('Federated Round')
    ax2.set_ylabel('Classification Metric')
    ax2.set_title('Multi-label Classification Performance')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Federated Medical Multi-label Classification Training Progress')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Training progress plot saved to {save_path}")
    plt.show()

    return fig


def plot_similarity_heatmap(image_feats, text_feats, save_path="similarity_heatmap.png"):
    """
    绘制图文相似度热力图

    输入：
    - image_feats: [N, 512] 图像特征
    - text_feats: [N, 512] 文本特征
    - save_path: 保存路径
    """
    n = min(20, image_feats.shape[0])  # 最多显示 20x20

    similarity = image_feats[:n] @ text_feats[:n].T
    similarity_np = similarity.cpu().numpy()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(similarity_np, cmap='coolwarm', vmin=-1, vmax=1)

    # 对角线应该是最高相似度
    for i in range(n):
        for j in range(n):
            color = 'white' if abs(similarity_np[i, j]) > 0.5 else 'black'
            ax.text(j, i, f'{similarity_np[i, j]:.2f}', ha='center', va='center',
                    color=color, fontsize=8)

    ax.set_xlabel('Text Index')
    ax.set_ylabel('Image Index')
    ax.set_title('Image-Text Similarity Heatmap')

    plt.colorbar(im, ax=ax, label='Cosine Similarity')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Heatmap saved to {save_path}")
    plt.show()

    return fig
