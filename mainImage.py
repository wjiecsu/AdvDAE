import argparse
import csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from AdvDAE import AdvDAE
from data import load_image_datasets
from evaluation import reconstruct, calculate_mse
from Utils import set_seed, save_json


KINDS = ["bias", "drift", "spike", "stuck", "erratic"]

def parse_args():
    parser = argparse.ArgumentParser(description="图像 Adv-DAE 对抗训练与两种噪声鲁棒性实验")
    parser.add_argument("--data", default="./imagedata")
    parser.add_argument("--dataset", choices=["fashion_mnist", "cifar10"], default="fashion-mnist")
    # 运行设置
    parser.add_argument("--out", type=str)
    parser.add_argument("--device", default=None, help="运行设备：cuda / cpu，默认自动选择（优先 GPU）")
    parser.add_argument("--seed", type=int, default=42)
    # 模型训练
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    # L2-PGD
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--pgd-steps", type=int, default=20)
    # 0 表示使用完整官方数据集, 数据集划分
    parser.add_argument("--train-limit", type=int, default=1000)
    parser.add_argument("--test-limit", type=int, default=500)
    args = parser.parse_args()
    args.out = './results/imagedata/' + args.dataset + '/'
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if min(args.epochs, args.batch_size) <= 0 or args.epsilon < 0 or args.step_size < 0 or args.pgd_steps < 0 or args.lr <= 0:
        parser.error("请检查训练参数范围")
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(f"设备参数无效：{exc}")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 环境无法使用 CUDA")
    return args, device


# ============================================================
# 图像噪声
# columns 表示展平后的像素通道位置
# 每次调用均从干净输入复制，不累积
# ============================================================
def corrupt(clean, columns, amplitude, kind, rng):
    noisy = clean.copy()
    block = clean[:, columns]

    if kind == "bias":
        block = np.clip(block + amplitude, 0, 1)

    elif kind == "drift":
        # 延续原代码的固定负偏移定义
        block = np.clip(block - amplitude, 0, 1)

    elif kind == "spike":
        # 图像版：选中位置以 amplitude 的概率变为 1
        mask = rng.random(block.shape) < amplitude
        block = np.where(mask, 1, block)

    elif kind == "stuck":
        # 图像版：固定到中灰值
        block = np.full_like(block, 0.5)

    elif kind == "erratic":
        noise = rng.uniform(-amplitude, amplitude, block.shape)
        block = np.clip(block + noise, 0, 1)

    else:
        raise ValueError(kind)

    noisy[:, columns] = block
    return noisy


# ============================================================
# 两组实验
# 强度：固定一半像素，a = 0.02 × level
# 数量：固定 a = 0.2，每级重新选择 int(0.04 × level × dim) 个像素
# ============================================================
def evaluate(model, test, experiment, args, device):
    dim = test.shape[1]
    selection_rng = np.random.default_rng(10)
    fixed_columns = selection_rng.choice(dim, dim // 2, replace=False)

    rows = []
    selections = []

    for level in range(1, 11):
        if experiment == "intensity":
            amplitude = 0.02 * level
            columns = fixed_columns
        else:
            amplitude = 0.2
            columns = selection_rng.choice(dim, int(0.04 * level * dim), replace=False)

        selections.append(columns.tolist())

        row = {"level": level, "amplitude": amplitude, "selected_count": len(columns)}

        # 每种噪声单独加噪并计算 MSE（rng 固定 seed=10，保证可复现）
        for kind in KINDS:
            rng = np.random.default_rng(10)
            noisy = corrupt(test, columns, amplitude, kind, rng)
            pred, _ = reconstruct(model, noisy, args.batch_size, device)
            row[kind] = calculate_mse(pred, test)

        # 图中每个点：五种噪声的 MSE 算术平均
        row["mean_mse"] = float(np.mean([row[kind] for kind in KINDS]))

        rows.append(row)
        print(experiment, row, flush=True)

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

    # ========================================================
    # 1. 读取图像数据集，ToTensor 归一化到 [0,1] 后展平为 [N,D]
    # ========================================================
    train, test = load_image_datasets(args.dataset, args.data, args.train_limit, args.test_limit)
    dim = train.shape[1]

    print("运行设备:", device)
    print("训练集形状:", train.shape)
    print("测试集形状:", test.shape)

    output = Path(args.out) / args.dataset
    output.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # 2. 创建模型并训练（图像版：dim -> 512 -> 256 -> 128）
    # ========================================================
    model = AdvDAE(input_dim=dim, dataset=args.dataset).to(device)
    optimizer, history = model.train_model(train, args)

    # ========================================================
    # 3. 保存 checkpoint
    # ========================================================
    torch.save({"model_config": model.config, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "args": vars(args), "epoch": args.epochs}, output / "model.pt")

    # ========================================================
    # 4. 干净测试集指标（测试阶段不执行 PGD）
    # ========================================================
    clean_pred, _ = reconstruct(model, test, args.batch_size, device)
    clean_mse = calculate_mse(clean_pred, test)

    report = {"train_shape": list(train.shape), "test_shape": list(test.shape), "clean_mse": clean_mse, "cross_level_accumulation": False, "training_seed": args.seed, "noise_seed": 10, "torch_version": str(torch.__version__), "training_config": {"epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr, "epsilon": args.epsilon, "step_size": args.step_size, "pgd_steps": args.pgd_steps, "device": args.device}}

    # ========================================================
    # 5. 两种噪声鲁棒性实验并绘图
    # 强度：固定一半像素，a = 0.02 × level
    # 数量：固定 a = 0.2，每级重新选择 int(0.04 × level × dim) 个像素
    # ========================================================
    combined, axes = plt.subplots(1, 2, figsize=(11, 4))

    for axis, experiment in zip(axes, ["intensity", "quantity"]):
        rows, selections = evaluate(model, test, experiment, args, device)

        report[experiment] = {"rows": rows, "selected_columns_0_based": selections}

        with (output / f"{experiment}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        draw_curve(axis, rows, experiment)

        figure, ax = plt.subplots(figsize=(6.4, 4.8))
        draw_curve(ax, rows, experiment)
        figure.tight_layout()
        figure.savefig(output / f"{experiment}.png", dpi=220)
        figure.savefig(output / f"{experiment}.pdf")
        plt.close(figure)

    combined.tight_layout()
    combined.savefig(output / "advdae_two_experiments.png", dpi=200)
    plt.close(combined)

    # ========================================================
    # 6. 保存结果
    # ========================================================
    save_json(output / "report.json", report)
    save_json(output / "history.json", history)

    print(f"干净测试集 MSE：{clean_mse:.8f}")
    print("结果目录：", output.resolve())


if __name__ == "__main__":
    main()
