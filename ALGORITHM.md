# 联邦多模态知识蒸馏算法实现 (CLIP LoRA 微调版)

## 算法概述

本实现基于**CLIP LoRA 参数高效微调**的联邦多模态知识蒸馏算法。

云端教师模型使用 CLIP ViT-B/32，通过 LoRA 适配器实现参数高效微调 (~1-2M 可训练参数)，客户端使用 ResNet-18 学生模型接收知识蒸馏。

## 核心组件

### 1. 模型架构

| 模型 | 角色 | 架构 | 更新方式 |
|------|------|------|----------|
| **教师模型 f_teacher** | 云端大模型 + 知识提供者 | CLIP ViT-B/32 + LoRA + 分类头 | **LoRA 微调** (~1-2M 参数) |
| **客户端模型 fₖ** | 本地模型 | ResNet-18 + Transformer | 在私有数据 Dₖ 上更新 |

**LoRA 配置:**
- 目标模块：CLIP Vision Encoder 的 `q_proj` 和 `v_proj`
- Rank: 8 (默认)
- Alpha: 16 (缩放比例 = 2)
- Dropout: 0.1

### 2. 数据集

| 数据集 | 符号 | 用途 | 位置 |
|--------|------|------|------|
| **公共数据集** | D₀ | 客户端蒸馏 + 教师微调 | 服务器 |
| **私有数据集** | Dₖ | 客户端本地训练 | 客户端 k |
| **测试集** | D_test | 最终评估 | 服务器 |

## 算法流程

```
初始化：教师模型 f_teacher (CLIP+LoRA+ 分类头), 客户端模型 fₖ

for r = 0, 1, ..., R-1 do:

    # 阶段 1: 客户端在公共数据上向教师蒸馏（正向蒸馏）
    for k = 0, 1, ..., K in parallel do:
        # 公共数据 D₀: Logit 蒸馏 + 特征蒸馏 + Image-Text 对齐
        L_k = w_task * L_task + w_logit * L_logit + w_feat * L_feat + w_align * L_align
        θₖ ← θₖ - α∇L_k(D₀; θₖ, f_teacher)

    # 阶段 2: 客户端在私有数据上训练（带蒸馏正则化）
    for k = 0, 1, ..., K in parallel do:
        # 私有数据 Dₖ: 任务主导 + 蒸馏作为正则化
        L_k = w_task * L_task + w_logit * L_logit + w_feat * L_feat + w_align * L_align
        θₖ ← θₖ - α∇L_k(Dₖ; θₖ, f_teacher)

    # 阶段 3: 教师模型微调（反向蒸馏：学生集体→教师）
    # 使用学生集体预测作为伪标签
    for batch in D₀:
        with torch.no_grad():
            # 学生集体预测平均
            pseudo_labels = sigmoid(mean(fₖ(images) for k in clients))
        
        # 教师模型前向 (LoRA 激活)
        teacher_logits = f_teacher(images)
        
        # 反向蒸馏损失
        L_teacher = BCE_with_logits(teacher_logits, pseudo_labels.detach())
        θ_teacher ← θ_teacher - α∇L_teacher

返回最终教师模型 θ_teacher (CLIP + LoRA + 分类头，可部署)
```

## 损失函数

### 1. 正向蒸馏损失 (公共数据 D₀)

```python
L_public = w_task * L_task           # BCE 多标签分类
           + w_logit * L_logit       # Logit 蒸馏 (KL 散度，T=2.0)
           + w_feat * L_feat         # 特征蒸馏 (MSE)
           + w_align * L_align       # Image-Text 对齐 (InfoNCE)
```

**默认权重 (D₀ 蒸馏主导):**
- `w_task = 0.6`
- `w_logit = 1.0` (核心)
- `w_feat = 0.3`
- `w_align = 0.3`

### 2. 私有数据训练损失 (私有数据 Dₖ)

```python
L_private = w_task * L_task          # BCE 多标签分类
            + w_logit * L_logit      # Logit 蒸馏作为正则化
            + w_feat * L_feat        # 特征蒸馏作为正则化
            + w_align * L_align      # Image-Text 对齐作为正则化
```

**默认权重 (Dₖ 任务 + 正则化):**
- `w_task = 0.8`
- `w_logit = 0.5`
- `w_feat = 0.2`
- `w_align = 0.2`

### 3. Image-Text 对齐损失 (InfoNCE)

```python
L_align = 0.4 * L_intra_modal    # 学生→教师同模态对齐 (img-img, txt-txt)
          + 0.4 * L_cross_modal  # 学生→教师跨模态对齐 (img-txt, txt-img)
          + 0.2 * L_internal     # 学生内部自对齐 (img-txt)
```

### 4. 反向蒸馏损失 (教师微调)

```python
L_teacher = BCE_with_logits(teacher_logits, pseudo_labels)
```

其中 `pseudo_labels = sigmoid(mean(student_logits))` 是学生集体的平均预测。

## 参数效率

| 组件 | 参数量 | 可训练 |
|------|--------|--------|
| CLIP Vision Encoder | ~86M | ❌ (冻结) |
| CLIP Text Encoder | ~63M | ❌ (冻结) |
| LoRA 适配器 (q_proj, v_proj) | ~1-2M | ✅ |
| 分类头 | ~3K | ✅ |
| **总计** | **~150M** | **~1-2M (0.7%)** |

## 隐私保护

- **梯度掩码**: 30% 梯度置零，减少隐私泄漏
- **梯度裁剪**: max_norm=1.0，防止梯度爆炸
- **伪标签 detach**: 确保反向蒸馏时梯度不泄漏到学生模型

## 文件结构

```
e:\project1/
├── config.py                 # 统一配置 (超参数、LoRA 配置、损失权重)
├── train_fed_server.py       # 主训练脚本
├── src/
│   ├── models/
│   │   ├── big_model.py      # 教师模型 (CLIP + LoRA + 分类头)
│   │   └── student_model.py  # 学生模型 (ResNet-18)
│   ├── federated/
│   │   └── client.py         # 客户端 (蒸馏 + 本地训练)
│   ├── core/
│   │   └── algo.py           # 损失函数实现
│   └── utils/
│       ├── preprocess.py     # 数据预处理
│       ├── dataset.py        # 数据集定义
│       └── evaluate.py       # 评估指标
```

## 关键设计决策

1. **为什么用 LoRA 而不是全量微调？**
   - 联邦场景数据少，全量微调容易过拟合
   - LoRA 参数量仅 1-2M，是参高效微调 (PEFT) 的黄金标准
   - 实验表明 LoRA 性能接近全量微调，但训练稳定性更好

2. **为什么只用反向蒸馏更新教师？**
   - 正向蒸馏已经让学生模型学到了教师知识
   - 反向蒸馏让教师从学生集体中学习，形成知识闭环
   - 学生集体预测作为伪标签，提供软监督信号

3. **为什么保留 ResNet 学生模型？**
   - 客户端计算资源有限，ResNet-18 轻量高效
   - 学生模型可作为独立模型部署到边缘设备
   - 蒸馏过程学生学到的表示比直接训练更鲁棒
