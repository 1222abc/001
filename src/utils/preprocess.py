"""
MIMIC-CXR 联邦数据数据加载模块
使用新的 MultimodalCXRDataset 类（CLIP 对齐版本）
"""
import os
# 必须在导入 transformers 之前设置环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoTokenizer
from src.utils.dataset import get_federated_dataloaders


def get_tokenizer(model_name: str = "openai/clip-vit-base-patch32"):
    """
    获取 Tokenizer

    Args:
        model_name: HuggingFace 模型名称

    Returns:
        tokenizer
    """
    print(f"加载 Tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer


def prepare_federated_data(
    client_csvs: list,
    val_csv: str,
    test_csv: str,
    data_root: str,
    tokenizer,
    batch_size: int = 8,
    num_workers: int = 0,
    max_length: int = 77
):
    """
    准备联邦学习数据加载器

    Args:
        client_csvs: 客户端训练 CSV 文件列表
        val_csv: 全局验证集 CSV
        test_csv: 全局测试集 CSV
        data_root: 图像数据根目录
        tokenizer: HuggingFace tokenizer
        batch_size: 批次大小
        num_workers: 数据加载进程数
        max_length: 文本最大长度

    Returns:
        client_loaders: 客户端训练 DataLoader 列表
        val_loader: 全局验证 DataLoader
        test_loader: 全局测试 DataLoader
    """
    return get_federated_dataloaders(
        client_csvs=client_csvs,
        val_csv=val_csv,
        test_csv=test_csv,
        data_root=data_root,
        tokenizer=tokenizer,
        batch_size=batch_size,
        num_workers=num_workers,
        max_length=max_length
    )


if __name__ == "__main__":
    """
    测试数据加载
    """
    import config as cfg

    print("=" * 60)
    print("MIMIC-CXR 联邦数据加载测试")
    print("=" * 60)

    # 加载 tokenizer
    tokenizer = get_tokenizer(cfg.TOKENIZER_NAME)

    # 准备数据
    client_loaders, val_loader, test_loader = prepare_federated_data(
        client_csvs=cfg.CLIENT_TRAIN_CSVS[:3],  # 只用前 3 个客户端测试
        val_csv=cfg.GLOBAL_VAL_CSV,
        test_csv=cfg.GLOBAL_TEST_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        batch_size=cfg.BATCH_SIZE,
        num_workers=cfg.NUM_WORKERS,
        max_length=cfg.TEXT_MAX_LENGTH
    )

    # 测试获取一个 batch
    print("\n" + "=" * 60)
    print("测试数据批次...")
    print("=" * 60)

    loader = client_loaders[0]
    batch = next(iter(loader))

    print("\n[Batch 形状]")
    print(f"  image:          {batch['image'].shape}")
    print(f"  input_ids:      {batch['input_ids'].shape}")
    print(f"  attention_mask: {batch['attention_mask'].shape}")
    print(f"  labels:         {batch['labels'].shape}")

    print("\n[数据验证]")
    print(f"  image dtype:       {batch['image'].dtype}")
    print(f"  input_ids dtype:   {batch['input_ids'].dtype}")
    print(f"  labels dtype:      {batch['labels'].dtype}")
    print(f"  labels 阳性统计：{batch['labels'].sum(dim=0)}")

    print("\n" + "=" * 60)
    print("测试通过!")
    print("=" * 60)
