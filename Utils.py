import json
import random
from pathlib import Path
import numpy as np
import torch


def set_seed(seed):
    """设置 Python、NumPy 和 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_array(output_dir, name, array):
    """同时保存为 NPY 和无表头 CSV。参数：output_dir 输出目录；name 文件名（不含扩展名）；array NumPy 数组或 PyTorch 张量。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(array, torch.Tensor):
        array = array.detach().cpu().numpy()
    else:
        array = np.asarray(array)
    np.save(output_dir / f"{name}.npy", array)
    np.savetxt(output_dir / f"{name}.csv", array, delimiter=",", fmt="%.10g")


def _json_default(value):
    """支持 JSON 保存 NumPy 数值、数组和 Path。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"无法将 {type(value).__name__} 序列化为 JSON")


def save_json(path, content):
    """以 UTF-8 编码保存 JSON，自动创建父目录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
