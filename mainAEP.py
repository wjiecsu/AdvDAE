import argparse
from pathlib import Path
import numpy as np
import torch
from AdvDAE import AdvDAE
from data import load_and_split, normalize_data
from evaluation import reconstruct, calculate_rmse
from Utils import set_seed, save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Adv-DAE 训练与测试，评价指标为 RMSE")
    parser.add_argument("--dataroot", default="TrainingData.csv", help="原始无表头 CSV 文件路径")
    parser.add_argument("--dataset", default="alu", choices=["tep", "alu", "mnist", "fashion_mnist", "cifar10", "custom"])
    # 数据划分
    parser.add_argument("--train-rows", type=int, default=1000)
    parser.add_argument("--test-rows", type=int, default=432)
    # 模型训练
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    # L2-PGD
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--pgd-steps", type=int, default=20)
    # 运行设置
    parser.add_argument("--device", default=None, help="运行设备：cuda / cpu，默认自动选择（优先 GPU）")
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--out",    default="results/alu")
    args = parser.parse_args()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if min(args.train_rows, args.test_rows, args.epochs, args.batch_size) <= 0:
        parser.error("训练行数、测试行数、epochs 和 batch-size 必须大于 0")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr 必须为有限正数")
    if (not np.isfinite(args.epsilon) or not np.isfinite(args.step_size) or args.epsilon < 0 or args.step_size < 0 or args.pgd_steps < 0):
        parser.error("PGD 参数必须为有限非负数")
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(f"设备参数无效：{exc}")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 环境无法使用 CUDA")
    return args, device


def main():
    args, device = parse_args()
    set_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(1)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    # ========================================================
    # 1. 读取原始 CSV，按顺序划分训练集与测试集
    # ========================================================
    train_raw, test_raw = load_and_split(args.dataroot, train_rows=args.train_rows, test_rows=args.test_rows)
    # ========================================================
    # 2. 仅使用训练集拟合归一化参数
    # ========================================================
    train, test, scaler = normalize_data(train_raw, test_raw)
    print("运行设备:", device)
    print("训练集形状:", train.shape)
    print("测试集形状:", test.shape)
    # ========================================================
    # 3. 创建模型
    # ========================================================
    model = AdvDAE(input_dim=train.shape[1], dataset=args.dataset).to(device)
    # ========================================================
    # 4. 通过模型实例调用训练方法
    # ========================================================
    optimizer, history = model.train_model(train, args)
    save_json(output_dir / "history.json", history)
    # ========================================================
    # 5. 保存 checkpoint
    # ========================================================
    checkpoint_path = output_dir / "model.pt"
    torch.save({"model_config": model.config, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "scaler": scaler, "args": vars(args), "epoch": args.epochs}, checkpoint_path)
    print("\n模型已保存:", checkpoint_path.resolve())

    # ========================================================
    # 6. 重新加载模型，执行测试
    # ========================================================
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    test_model = AdvDAE(**checkpoint["model_config"]).to(device)
    test_model.load_state_dict(checkpoint["model_state"])

    # reconstruct 内部设置 eval()，不执行 PGD
    reconstruction, latent = reconstruct(test_model, test, batch_size=args.batch_size, device=device)
    # ========================================================
    # 7. 计算测试集 RMSE
    # ========================================================
    reconstruction_raw, metrics = calculate_rmse(reconstruction_normalized=reconstruction, test_normalized=test, test_raw=test_raw, scaler=checkpoint["scaler"])
    metrics.update({"train_shape": list(train.shape), "test_shape": list(test.shape), "latent_shape": list(latent.shape)})
    # ========================================================
    # 8. 保存测试结果
    # ========================================================
    save_json(output_dir / "metrics.json", metrics)
    print("\n测试结果:")
    print("整体归一化 RMSE:", f"{metrics['test_rmse_normalized']:.6f}")

if __name__ == "__main__":
    main()
