from pathlib import Path
import numpy as np
import torch
def load_and_split(csv_path, train_rows=1000, test_rows=432):
    """读取无表头、无索引列的原始 CSV，并按顺序划分。默认：前 1000 行作为训练集；后 432 行作为测试集。返回：train_raw [train_rows, D]；test_raw [test_rows, D]。"""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"找不到数据文件：{csv_path.resolve()}")
    if train_rows <= 0 or test_rows <= 0:
        raise ValueError("训练行数和测试行数必须大于 0")
    data = np.loadtxt(csv_path, delimiter=",", encoding="utf-8-sig", dtype=np.float64, ndmin=2)
    if data.size == 0:
        raise ValueError("数据文件为空")
    expected_rows = train_rows + test_rows
    if data.shape[0] != expected_rows:
        raise ValueError(f"数据共有 {data.shape[0]} 行，但划分要求 {train_rows} + {test_rows} = {expected_rows} 行。请检查文件是否包含表头或修改划分参数。")
    if not np.isfinite(data).all():
        raise ValueError("数据包含 NaN 或 Inf，请先处理缺失值或异常值")
    # 划分前不打乱数据
    train_raw = data[:train_rows].copy()
    test_raw = data[train_rows:].copy()
    return train_raw, test_raw


def normalize_data(train_raw, test_raw):
    """Min-Max 归一化，仅在训练集上拟合参数。公式：normalized = (raw - minimum) / scale。常量列：scale 设为 1，训练集该列归一化后为 0。测试集：复用训练集参数，不裁剪超出 [0,1] 的数值。返回：train_normalized float32 数组；test_normalized float32 数组；scaler 可保存为 JSON 的参数字典。"""
    train_raw = np.asarray(train_raw, dtype=np.float64)
    test_raw = np.asarray(test_raw, dtype=np.float64)
    if train_raw.ndim != 2 or test_raw.ndim != 2:
        raise ValueError("训练集和测试集必须为二维 [N,D] 数组")
    if train_raw.size == 0 or test_raw.size == 0:
        raise ValueError("训练集和测试集不能为空")
    if train_raw.shape[1] != test_raw.shape[1]:
        raise ValueError("训练集和测试集的特征数必须相同")
    if (not np.isfinite(train_raw).all() or not np.isfinite(test_raw).all()):
        raise ValueError("训练集或测试集包含 NaN 或 Inf")
    # 只使用训练集计算参数
    minimum = train_raw.min(axis=0)
    maximum = train_raw.max(axis=0)
    span = maximum - minimum
    constant_columns = span == 0
    scale = np.where(constant_columns, 1.0, span)
    train_normalized = ((train_raw - minimum) / scale).astype(np.float32)
    test_normalized = ((test_raw - minimum) / scale).astype(np.float32)
    scaler = {"minimum": minimum.tolist(), "maximum": maximum.tolist(), "scale": scale.tolist(), "constant_columns_1_based": (np.flatnonzero(constant_columns) + 1).tolist()}
    return train_normalized, test_normalized, scaler


def load_image_datasets(name, root, train_limit=0, test_limit=0):
    """读取 Fashion-MNIST / CIFAR-10，ToTensor 归一化到 [0,1] 后展平为 [N,D] 数组。name：'fashion-mnist' 或 'cifar10'；train_limit/test_limit：样本上限（<=0 表示全量）。返回：train [N,D]；test [N,D]。"""
    from torch.utils.data import Subset
    from torchvision import datasets, transforms

    dataset_class = datasets.FashionMNIST if name == "fashion_mnist" else datasets.CIFAR10
    train = dataset_class(root=root, train=True, download=False, transform=transforms.ToTensor())
    test = dataset_class(root=root, train=False, download=False, transform=transforms.ToTensor())

    def limit(dataset, count, seed):
        if count <= 0:
            return dataset
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(dataset), generator=generator)
        return Subset(dataset, indices[:min(count, len(dataset))].tolist())

    train = limit(train, train_limit, 42)
    test = limit(test, test_limit, 43)

    def flatten(dataset):
        return np.asarray([img.numpy().reshape(-1) for img, _ in dataset], dtype=np.float32)

    return flatten(train), flatten(test)
