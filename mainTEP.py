import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
from data import load_and_split, normalize_data
import matplotlib.pyplot as plt
from AdvDAE import AdvDAE
from evaluation import reconstruct, calculate_rmse
from Utils import set_seed, save_json

KINDS = ["bias", "drift", "spike", "stuck", "erratic"]


def parse_args():
    parser = argparse.ArgumentParser(description="TEP Adv-DAE 对抗训练与两种噪声鲁棒性实验")
    parser.add_argument("--data", default="./TEP.csv", help="无表头 CSV 文件路径（d00_te 与 d00 已合并）")
    parser.add_argument("--dataset", default="tep", choices=["tep", "alu", "mnist", "fashion_mnist", "cifar10", "custom"])
    # 数据划分
    parser.add_argument("--train-rows", type=int, default=960)
    parser.add_argument("--test-rows", type=int, default=500)
    # 模型训练
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    # L2-PGD
    parser.add_argument("--epsilon",   type=float, default=0.2)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--pgd-steps", type=int, default=20)
    # 运行设置
    parser.add_argument("--device", default=None, help="运行设备：cuda / cpu，默认自动选择（优先 GPU）")
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--out", default="results/tep")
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


# ============================================================
# 五种噪声
# 每次调用都重新复制干净数据，取消跨等级累积
# 噪声覆盖完整测试序列
# ============================================================
def corrupt(clean, columns, amplitude, rng):
    noisy = {kind: clean.copy() for kind in KINDS}
    length = len(clean)
    interval = max(1, int(length / (amplitude * 50)))

    for column in columns:
        original = clean[:, column]

        # 与原 notebook 一致：Bias 仅限制上界
        noisy["bias"][:, column] = np.minimum(original + amplitude, 1)

        # 与原 notebook 一致：Drift 是固定负偏移，仅限制下界
        noisy["drift"][:, column] = np.maximum(original - amplitude, 0)

        # Spike：尖峰值为 1，强度控制间隔
        noisy["spike"][::interval, column] = 1

        # 完整时间段下，Stuck 使用首尾值的平均值
        noisy["stuck"][:, column] = (clean[0, column] + clean[-1, column]) / 2

        # 使用 Python random，保留本次运行的随机数生成方式
        noise = np.array([rng.uniform(-amplitude, amplitude) for _ in range(length)])
        noisy["erratic"][:, column] = np.clip(original + noise, 0, 1)

    # 检查未选中的变量没有变化
    remaining = [j for j in range(clean.shape[1]) if j not in columns]
    for array in noisy.values():
        assert np.array_equal(array[:, remaining], clean[:, remaining])

    return noisy


# ============================================================
# 两组实验
# 强度：固定同一组 20 个变量，a=0.02~0.20
# 数量：固定 a=0.20，每级重新选择 2、4、…、20 个变量
# ============================================================
def evaluate(model, clean, test_raw, scaler, experiment, args, device):
    rng = random.Random(10)

    fixed_columns = (rng.sample(range(52), 26) if experiment == "intensity" else None)

    rows = []
    selections = []

    for level in range(1, 11):
        if experiment == "intensity":
            amplitude = 0.02 * level
            count = 26
            columns = fixed_columns
        else:
            amplitude = 0.2
            count = int(level * 0.04 * 52)
            columns = rng.sample(range(52), count)

        selections.append(list(columns))

        row = {"level": level, "amplitude": amplitude, "selected_count": count}

        # 每一级从 clean 重新生成五份加噪数据
        noise_data = corrupt(clean, columns, amplitude, rng)

        for kind, data in noise_data.items():
            prediction, _ = reconstruct(model, data, args.batch_size, device)
            _, metrics = calculate_rmse(prediction, clean, test_raw, scaler)
            row[kind] = metrics["test_mse_normalized"]

        # 图中每个点：五种噪声的 MSE 算术平均
        row["mean_mse"] = float(np.mean([row[kind] for kind in KINDS]))

        rows.append(row)
        print(experiment, json.dumps(row), flush=True)

    return rows, selections


# ============================================================
# 绘图
# ============================================================
def draw_curve(ax, rows, experiment):
    xlabel = ("Noise intensity level" if experiment == "intensity" else "Noise number level")
    ax.plot(range(1, 11), [row["mean_mse"] for row in rows], color="#bc3f15", marker=">", label="Adv-DAE")
    ax.set(xlabel=xlabel, ylabel="MSE", xticks=range(1, 11))
    ax.grid(True, alpha=0.4)
    ax.legend()
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)


def main():
    args, device = parse_args()
    set_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(1)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # 1. 读取原始 CSV，按顺序划分训练集与测试集
    # ========================================================
    train_raw, test_raw = load_and_split(args.data, train_rows=args.train_rows, test_rows=args.test_rows)

    # ========================================================
    # 2. 仅使用训练集拟合归一化参数
    # ========================================================
    train, test, scaler = normalize_data(train_raw, test_raw)
    print("运行设备:", device)
    print("训练集形状:", train.shape)
    print("测试集形状:", test.shape)

    # ========================================================
    # 3. 创建模型并训练
    # ========================================================
    model = AdvDAE(input_dim=train.shape[1], dataset=args.dataset).to(device)
    optimizer, history = model.train_model(train, args)

    # ========================================================
    # 4. 保存 checkpoint
    # ========================================================
    torch.save({"model_config": model.config, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "scaler": scaler, "args": vars(args), "epoch": args.epochs}, output / "model.pt")
    np.save(output / "train_normalized.npy", train)
    np.save(output / "test_normalized.npy", test)

    # ========================================================
    # 5. 干净测试集指标
    # ========================================================
    clean_prediction, _ = reconstruct(model, test, args.batch_size, device)
    _, clean_metrics = calculate_rmse(clean_prediction, test, test_raw, scaler)
    clean_mse = clean_metrics["test_mse_normalized"]

    report = {"train_shape": list(train.shape), "test_shape": list(test.shape), "clean_mse": clean_mse, "cross_level_accumulation": False, "training_seed": args.seed, "noise_seed": 10, "torch_version": str(torch.__version__), "training_config": {"epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr, "epsilon": args.epsilon, "step_size": args.step_size, "pgd_steps": args.pgd_steps, "device": args.device}, "scaler": scaler}

    # ========================================================
    # 6. 两种噪声鲁棒性实验并绘图
    # ========================================================
    combined, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, experiment in zip(axes, ["intensity", "quantity"]):
        rows, selections = evaluate(model, test, test_raw, scaler, experiment, args, device)

        report[experiment] = {"rows": rows, "selected_columns_0_based": selections}

        with (output / f"{experiment}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        draw_curve(ax, rows, experiment)

        figure, axis = plt.subplots(figsize=(6.4, 4.8))
        draw_curve(axis, rows, experiment)
        figure.tight_layout()
        figure.savefig(output / f"{experiment}.png", dpi=220)
        figure.savefig(output / f"{experiment}.pdf")
        plt.close(figure)

    combined.tight_layout()
    combined.savefig(output / "advdae_two_experiments.png", dpi=200)
    plt.close(combined)

    # ========================================================
    # 7. 保存结果
    # ========================================================
    save_json(output / "report.json", report)
    save_json(output / "history.json", history)

    print(f"干净测试集 MSE：{clean_mse:.8f}")
    print("结果目录：", output.resolve())


if __name__ == "__main__":
    main()
