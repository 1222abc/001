"""
MIMIC-CXR 联邦多模态数据集
自定义 PyTorch Dataset 用于加载医学图像和文本报告

对齐 CLIP 教师模型的预处理要求：
- 图像：使用 CLIP 专用均值/方差和 BICUBIC 插值
- 文本：使用 CLIP tokenizer 编码，max_length=77
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from transformers import PreTrainedTokenizer
from typing import Optional, Dict, Any


# ============ CLIP 模型专用图像预处理参数 ============
# CLIP ViT-B/32 的 ImageNet 统计参数（必须严格对齐教师模型）
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

# 疾病标签列名（按此顺序提取，用于多标签分类）
# 共 6 种常见胸部疾病（根据实际数据 CSV 文件）
DISEASE_COLUMNS = [
    "Pneumonia",         # 肺炎
    "Edema",             # 水肿
    "Atelectasis",       # 肺不张
    "Cardiomegaly",      # 心脏肥大
    "Pleural Effusion",  # 胸腔积液
    "No Finding"         # 无异常
]


def get_train_transform(image_size: int = 224):
    """
    训练集图像增强（医学影像专用，禁用水平翻转）

    🚨 禁止使用 RandomHorizontalFlip：
        胸片中器官位置具有固定解剖学意义（心脏偏左），
        水平翻转会破坏这一医学常识，导致模型学习错误的空间关系。

    Args:
        image_size: 输出图像尺寸，默认 224

    Returns:
        transforms.Compose
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        # 随机裁剪：增加平移不变性，模拟不同拍摄角度
        transforms.RandomCrop(image_size, padding=16, fill=0, padding_mode='edge'),
        # 小角度旋转：模拟患者体位轻微变化
        transforms.RandomRotation(degrees=10, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
    ])


def get_val_transform(image_size: int = 224):
    """
    验证集/测试集图像预处理（确定性变换）

    Args:
        image_size: 输出图像尺寸，默认 224

    Returns:
        transforms.Compose
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        # 中心裁剪：保持图像中心区域（医学上最重要的区域）
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
    ])


class MultimodalCXRDataset(Dataset):
    """
    多模态胸部 X 光数据集

    支持同时加载 X 光图像和放射学文本报告，用于联邦多模态知识蒸馏训练。

    数据格式说明：
    - CSV 必须包含列：image_path, clean_report, 以及 6 个疾病标签列
    - image_path 是相对于 data_root 的物理路径
    - clean_report 是清洗后的英文放射学报告
    - 疾病标签列值为 0 或 1（多标签分类）

    Args:
        csv_path: CSV 文件路径
        data_root: 图像数据根目录（image_path 将拼接到此目录后）
        tokenizer: HuggingFace 分词器（推荐使用 CLIP tokenizer）
        split: 数据集划分，'train' 使用增强，'val'/'test' 使用确定性变换
        max_length: 文本序列最大长度，默认 77（CLIP 文本编码器限制）

    Returns:
        __getitem__ 返回字典格式：
        {
            'image': [3, 224, 224] 图像张量,
            'input_ids': [max_length] token IDs,
            'attention_mask': [max_length] 注意力掩码,
            'labels': [6] 6 个疾病的 FloatTensor 标签
        }

    Example:
        >>> from transformers import CLIPProcessor
        >>> tokenizer = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32").tokenizer
        >>> dataset = MultimodalCXRDataset(
        ...     csv_path="./data/client_1_train.csv",
        ...     data_root="./data",
        ...     tokenizer=tokenizer,
        ...     split="train"
        ... )
        >>> sample = dataset[0]
        >>> print(sample['image'].shape)  # torch.Size([3, 224, 224])
        >>> print(sample['labels'].shape)  # torch.Size([6])
    """

    def __init__(
        self,
        csv_path: str,
        data_root: str,
        tokenizer: PreTrainedTokenizer,
        split: str = 'train',
        max_length: int = 77
    ):
        # 参数验证
        if split not in ['train', 'val', 'test']:
            raise ValueError(f"split 必须是 'train', 'val' 或 'test'，收到：{split}")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV 文件不存在：{csv_path}")
        if not os.path.exists(data_root):
            raise FileNotFoundError(f"数据根目录不存在：{data_root}")

        # 导入 pandas（延迟导入，避免不必要依赖）
        import pandas as pd

        self.csv_path = csv_path
        self.data_root = data_root
        self.tokenizer = tokenizer
        self.split = split
        self.max_length = max_length

        # 读取 CSV 数据
        self.df = pd.read_csv(csv_path)

        # 验证必需列是否存在
        required_cols = ['image_path', 'clean_report'] + DISEASE_COLUMNS
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"CSV 缺少必需列：{missing_cols}")

        # 根据 split 选择 transform
        if split == 'train':
            self.transform = get_train_transform(image_size=224)
        else:
            self.transform = get_val_transform(image_size=224)

        # 预提取标签为 numpy 数组（加速 __getitem__）
        self.labels_array = self.df[DISEASE_COLUMNS].values.astype('float32')

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取单个样本（多模态多标签分类）

        Args:
            idx: 样本索引

        Returns:
            字典：
            {
                'image': 图像张量 [3, 224, 224],
                'input_ids': 文本 token IDs [max_length],
                'attention_mask': 注意力掩码 [max_length],
                'labels': 14 种疾病的多标签 Ground Truth [14], dtype=float32
            }
        """
        # ========== 图像处理 ==========
        image_path_rel = self.df.iloc[idx]['image_path']
        image_path_full = os.path.join(self.data_root, image_path_rel)

        try:
            # 读取图像并转换为 RGB
            image = Image.open(image_path_full).convert('RGB')
        except (FileNotFoundError, IOError) as e:
            # 图片不存在时返回黑色占位图并打印警告
            print(f"⚠️  警告：图片不存在 {image_path_full}，使用黑色占位图")
            image = Image.new('RGB', (224, 224), color='black')

        # 应用图像增强/预处理
        image = self.transform(image)

        # ========== 文本处理 ==========
        clean_report = self.df.iloc[idx]['clean_report']

        # 处理空报告
        if not isinstance(clean_report, str) or not clean_report.strip():
            clean_report = "No findings reported."

        # 使用 tokenizer 编码
        # padding='max_length': 固定长度，适合批量训练
        # truncation=True: 超过 max_length 时截断
        tokenized = self.tokenizer(
            clean_report,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        # 去除 batch 维度 [1, seq_len] -> [seq_len]
        input_ids = tokenized['input_ids'].squeeze(0)
        attention_mask = tokenized['attention_mask'].squeeze(0)

        # ========== 标签处理 ==========
        # 从预加载的 numpy 数组中提取当前样本的标签
        # self.labels_array 形状：[N, 14]，dtype=float32
        # 对应 14 种胸部疾病的 Ground Truth（0 或 1）
        # 注意：必须使用 float32 类型，因为后续使用 BCEWithLogitsLoss 需要 float 格式的 target
        labels = torch.from_numpy(self.labels_array[idx])  # [14], dtype=torch.float32

        return {
            'image': image,                    # [3, 224, 224]
            'input_ids': input_ids,            # [max_length]
            'attention_mask': attention_mask,  # [max_length]
            'labels': labels                   # [14] 多标签分类 Ground Truth
        }

    def get_class_distribution(self) -> Dict[str, Any]:
        """
        统计数据集中各类别的分布情况

        Returns:
            包含统计信息的字典
        """
        import pandas as pd

        total = len(self.df)
        label_sums = self.df[DISEASE_COLUMNS].sum()
        label_means = self.df[DISEASE_COLUMNS].mean()

        return {
            'total_samples': total,
            'split': self.split,
            'positive_counts': label_sums.to_dict(),
            'positive_rates': label_means.to_dict(),
            'positive_rates_percent': {k: f"{v*100:.2f}%" for k, v in label_means.items()}
        }


def get_dataloader(
    csv_path: str,
    data_root: str,
    tokenizer: PreTrainedTokenizer,
    split: str = 'train',
    batch_size: int = 8,
    num_workers: int = 0,
    max_length: int = 77,
    shuffle: Optional[bool] = None,
    pin_memory: bool = True
) -> DataLoader:
    """
    便捷函数：创建 DataLoader

    Args:
        csv_path: CSV 文件路径
        data_root: 图像数据根目录
        tokenizer: HuggingFace 分词器
        split: 数据集划分 ('train', 'val', 'test')
        batch_size: 批次大小
        num_workers: 数据加载进程数
        max_length: 文本最大长度
        shuffle: 是否打乱数据（默认 train=True，其他=False）
        pin_memory: 是否使用锁页内存（GPU 训练建议 True）

    Returns:
        DataLoader
    """
    if shuffle is None:
        shuffle = (split == 'train')

    dataset = MultimodalCXRDataset(
        csv_path=csv_path,
        data_root=data_root,
        tokenizer=tokenizer,
        split=split,
        max_length=max_length
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(split == 'train')
    )


def get_federated_dataloaders(
    client_csvs: list,
    val_csv: str,
    test_csv: str,
    data_root: str,
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 8,
    num_workers: int = 0,
    max_length: int = 77
) -> tuple:
    """
    为联邦学习创建所有客户端和数据加载器

    Args:
        client_csvs: 客户端训练 CSV 列表
        val_csv: 全局验证集 CSV
        test_csv: 全局测试集 CSV
        data_root: 图像数据根目录
        tokenizer: HuggingFace 分词器
        batch_size: 批次大小
        num_workers: 数据加载进程数
        max_length: 文本最大长度

    Returns:
        (client_loaders, val_loader, test_loader)
    """
    print("=" * 60)
    print("加载联邦数据集...")
    print("=" * 60)

    # 客户端训练集
    client_loaders = []
    for i, csv_path in enumerate(client_csvs):
        loader = get_dataloader(
            csv_path=csv_path,
            data_root=data_root,
            tokenizer=tokenizer,
            split='train',
            batch_size=batch_size,
            num_workers=num_workers,
            max_length=max_length
        )
        client_loaders.append(loader)

        # 统计信息
        dataset = MultimodalCXRDataset(csv_path, data_root, tokenizer, 'train', max_length)
        dist = dataset.get_class_distribution()
        print(f"\nClient {i+1}: {dist['total_samples']} 样本")
        print(f"  疾病阳性率：{dist['positive_rates_percent']}")

    # 验证集
    val_loader = get_dataloader(
        csv_path=val_csv,
        data_root=data_root,
        tokenizer=tokenizer,
        split='val',
        batch_size=batch_size,
        num_workers=num_workers,
        max_length=max_length,
        shuffle=False
    )
    val_dataset = MultimodalCXRDataset(val_csv, data_root, tokenizer, 'val', max_length)
    print(f"\n验证集：{len(val_dataset)} 样本")

    # 测试集
    test_loader = get_dataloader(
        csv_path=test_csv,
        data_root=data_root,
        tokenizer=tokenizer,
        split='test',
        batch_size=batch_size,
        num_workers=num_workers,
        max_length=max_length,
        shuffle=False
    )
    test_dataset = MultimodalCXRDataset(test_csv, data_root, tokenizer, 'test', max_length)
    print(f"测试集：{len(test_dataset)} 样本")

    print("\n" + "=" * 60)
    print(f"疾病标签列：{DISEASE_COLUMNS}")
    print("=" * 60)

    return client_loaders, val_loader, test_loader


# ============ 测试脚本 ============
if __name__ == "__main__":
    """
    测试数据加载器是否正常工作

    在服务器上运行：
    python src/utils/dataset.py
    """
    from transformers import AutoTokenizer

    # 配置
    CSV_PATH = r"./data/federated_data_splits/client_1_train.csv"
    DATA_ROOT = r"./"
    # 使用 CLIP tokenizer（与教师模型对齐）
    TOKENIZER_NAME = "openai/clip-vit-base-patch32"
    BATCH_SIZE = 4
    MAX_LENGTH = 77  # CLIP 文本编码器默认最大长度

    print("=" * 60)
    print("MultimodalCXRDataset 测试")
    print("=" * 60)

    # 加载 tokenizer
    print(f"\n[1/4] 加载 Tokenizer: {TOKENIZER_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    # 创建数据集
    print(f"\n[2/4] 创建数据集")
    print(f"  CSV: {CSV_PATH}")
    print(f"  数据根目录：{DATA_ROOT}")
    dataset = MultimodalCXRDataset(
        csv_path=CSV_PATH,
        data_root=DATA_ROOT,
        tokenizer=tokenizer,
        split='train',
        max_length=MAX_LENGTH
    )
    print(f"  数据集大小：{len(dataset)} 样本")

    # 打印统计信息
    print("\n[3/4] 类别分布统计")
    dist = dataset.get_class_distribution()
    print(f"  总样本数：{dist['total_samples']}")
    print(f"  疾病阳性率:")
    for disease, rate in dist['positive_rates_percent'].items():
        print(f"    {disease}: {rate}")

    # 创建 DataLoader 并测试
    print(f"\n[4/4] 测试 DataLoader (batch_size={BATCH_SIZE})")
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    # 获取第一个 batch
    batch = next(iter(dataloader))

    print("\n" + "=" * 60)
    print("输出张量形状")
    print("=" * 60)
    print(f"  image:          {batch['image'].shape}")
    print(f"  input_ids:      {batch['input_ids'].shape}")
    print(f"  attention_mask: {batch['attention_mask'].shape}")
    print(f"  labels:         {batch['labels'].shape}")

    print("\n" + "=" * 60)
    print("数据验证")
    print("=" * 60)
    print(f"  image dtype:      {batch['image'].dtype}")
    print(f"  image range:      [{batch['image'].min():.3f}, {batch['image'].max():.3f}]")
    print(f"  input_ids dtype:  {batch['input_ids'].dtype}")
    print(f"  labels dtype:     {batch['labels'].dtype}")
    print(f"  labels 阳性统计：{batch['labels'].sum(dim=0).tolist()}")

    # 验证 CLIP 预处理是否正确
    print("\n" + "=" * 60)
    print("CLIP 预处理验证")
    print("=" * 60)
    # CLIP 归一化后图像均值应接近 0，标准差应接近 1
    img_mean = batch['image'].mean().item()
    img_std = batch['image'].std().item()
    print(f"  图像整体均值：{img_mean:.4f} (应接近 0)")
    print(f"  图像整体标准差：{img_std:.4f} (应接近 1)")

    if abs(img_mean) < 0.5 and 0.5 < img_std < 2.0:
        print("  ✅ CLIP 归一化正确")
    else:
        print("  ⚠️  CLIP 归一化可能有问题，请检查均值/方差参数")

    print("\n" + "=" * 60)
    print("✅ 测试通过！数据加载器工作正常。")
    print("=" * 60)