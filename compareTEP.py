import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_and_split, normalize_data
from AdvDAE import AdvDAE
from DAE import DAE
from AdvDAE_inf import AdvDAE_inf
from ARAE import ARAE
from AAE import AAE
from AE import AE
from SAE import SAE
from VAE import VAE
from CAE import CAE
from SDAE import SDAE
from MaskAE import MaskAE
from DiffusionAE import DiffusionAE
from evaluation import reconstruct, calculate_rmse
from Utils import set_seed, save_json


KINDS = ["bias", "drift", "spike", "stuck", "erratic"]


def parse_args():
    parser = argparse.ArgumentParser(description="TEP 数据集上多自编码器对比实验（含五种噪声鲁棒性）")
    parser.add_argument("--dataroot", default="TEP.csv", help="无表头 CSV 文件路径（d00_te 与 d00 已合并）")
    parser.add_argument("--dataset", default="tep", choices=["tep", "alu", "mnist", "fashion_mnist", "cifar10", "custom"])
    # 数据划分
    parser.add_argument("--train-rows", type=int, default=960)
    parser.add_argument("--test-rows", type=int, default=500)
    # 模型训练
    parser.add_argument("--epochs", type=int, default=3500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    # Adv-DAE 的 L2-PGD
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--pgd-steps", type=int, default=20)
    # DAE 的高斯噪声
    parser.add_argument("--noise-std", type=float, default=None, help="DAE 噪声标准差，默认等于 epsilon")
    # ARAE 的潜变量正则权重
    parser.add_argument("--gamma", type=float, default=1.0, help="ARAE 潜变量损失权重")
    # SAE 稀疏约束
    parser.add_argument("--sae-beta", type=float, default=1e-2, help="SAE 稀疏损失权重")
    parser.add_argument("--sae-rho",  type=float, default=0.2, help="SAE 目标平均激活")
    # CAE 收缩约束
    parser.add_argument("--cae-lambda", type=float, default=1e-2, help="CAE 收缩正则权重")
    # SDAE 逐层预训练
    parser.add_argument("--sdae-pretrain-epochs", type=int, default=50, help="SDAE 逐层预训练轮数")
    # MaskAE 特征掩码
    parser.add_argument("--mask-ratio", type=float, default=0.3, help="MaskAE 特征掩码比例")
    # DiffusionAE 扩散噪声调度
    parser.add_argument("--diffusion-timesteps", type=int, default=100, help="DiffusionAE 扩散时间步数")
    # 运行设置
    parser.add_argument("--device", default=None, help="运行设备：cuda / cpu，默认自动选择（优先 GPU）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str)
    # 指定条件汇总（amplitude 与 selected_count）
    parser.add_argument("--condition-amplitude", type=float, default=0.1, help="指定条件汇总的噪声幅度 amplitude")
    parser.add_argument("--condition-count", type=int, default=10, help="指定条件汇总的选中变量数 selected_count")
    args = parser.parse_args()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out = './results/' + args.dataset + '/compare/'
    if args.noise_std is None:
        args.noise_std = args.epsilon
    if min(args.train_rows, args.test_rows, args.epochs, args.batch_size) <= 0:
        parser.error("训练行数、测试行数、epochs 和 batch-size 必须大于 0")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr 必须为有限正数")
    if (not np.isfinite(args.epsilon) or not np.isfinite(args.step_size) or args.epsilon < 0 or args.step_size < 0 or args.pgd_steps < 0):
        parser.error("PGD 参数必须为有限非负数")
    if not np.isfinite(args.noise_std) or args.noise_std < 0:
        parser.error("noise-std 必须为有限非负数")
    if not np.isfinite(args.gamma) or args.gamma < 0:
        parser.error("gamma 必须为有限非负数")
    if not np.isfinite(args.sae_beta) or args.sae_beta < 0:
        parser.error("sae-beta 必须为有限非负数")
    if not np.isfinite(args.sae_rho) or not (0 < args.sae_rho < 1):
        parser.error("sae-rho 必须在 (0,1) 之间")
    if not np.isfinite(args.cae_lambda) or args.cae_lambda < 0:
        parser.error("cae-lambda 必须为有限非负数")
    if args.sdae_pretrain_epochs < 0:
        parser.error("sdae-pretrain-epochs 必须为非负数")
    if not np.isfinite(args.mask_ratio) or not (0 < args.mask_ratio < 1):
        parser.error("mask-ratio 必须在 (0,1) 之间")
    if args.diffusion_timesteps < 1:
        parser.error("diffusion-timesteps 必须为正整数")
    if not np.isfinite(args.condition_amplitude) or args.condition_amplitude < 0:
        parser.error("condition-amplitude 必须为有限非负数")
    if args.condition_count <= 0:
        parser.error("condition-count 必须大于 0")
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
def evaluate(model, name, clean, test_raw, scaler, experiment, args, device):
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
        print(name, experiment, json.dumps(row), flush=True)

    return rows, selections


# ============================================================
# 绘图
# ============================================================
def draw_curve(ax, rows, experiment, label):
    xlabel = ("Noise intensity level" if experiment == "intensity" else "Noise number level")
    ax.plot(range(1, 11), [row["mean_mse"] for row in rows], marker=">", label=label)
    ax.set(xlabel=xlabel, ylabel="MSE", xticks=range(1, 11))


def compute_condition_row(model, clean, test_raw, scaler, columns, amplitude, args, device):
    """在单个指定条件 (columns, amplitude) 下计算五种噪声的重建 MSE 行。

    用于「指定条件汇总」：当 amplitude 与 selected_count 的组合不在
    intensity/quantity 两级实验网格中时，用本函数按该条件现算一行。
    corrupt 一次生成五种噪声，分别重建并求 MSE，再取算术平均为 mean_mse。

    参数：
        model     已训练的模型
        clean     干净归一化测试集 [N,D]
        test_raw  原始测试集（供 calculate_rmse 反归一化）
        scaler    归一化参数
        columns   被加噪的变量下标（其长度即 selected_count）
        amplitude 噪声幅度
        args      通用运行参数（用其 batch_size）
        device    运行设备
    返回：
        row  dict，含 amplitude、selected_count、五种噪声 MSE、mean_mse
    """
    rng = random.Random(10)
    row = {"amplitude": amplitude, "selected_count": len(columns)}
    noise_data = corrupt(clean, columns, amplitude, rng)
    for kind, data in noise_data.items():
        prediction, _ = reconstruct(model, data, args.batch_size, device)
        _, metrics = calculate_rmse(prediction, clean, test_raw, scaler)
        row[kind] = metrics["test_mse_normalized"]
    row["mean_mse"] = float(np.mean([row[kind] for kind in KINDS]))
    return row


def run_model(name, model_class, args, device, train, test, test_raw, scaler):
    set_seed(args.seed)
    model = model_class(input_dim=train.shape[1], dataset=args.dataset).to(device)
    # 训练计时（不含模型构建）
    t0 = time.perf_counter()
    optimizer, history = model.train_model(train, args)
    train_time = time.perf_counter() - t0
    # 测试计时（仅模型推理，不含指标计算）
    t0 = time.perf_counter()
    reconstruction, latent = reconstruct(model, test, batch_size=args.batch_size, device=device)
    test_time = time.perf_counter() - t0
    _, metrics = calculate_rmse(reconstruction, test, test_raw, scaler)
    metrics.update({
        "latent_shape": list(latent.shape),
        "train_time_seconds": train_time,
        "test_time_seconds": test_time,
    })
    # 两种噪声鲁棒性实验
    experiments = {}
    for experiment in ["intensity", "quantity"]:
        rows, selections = evaluate(model, name, test, test_raw, scaler, experiment, args, device)
        experiments[experiment] = {"rows": rows, "selected_columns_0_based": selections}
    return history, metrics, experiments, model


def main():
    args, device = parse_args()
    if device.type == "cpu":
        torch.set_num_threads(1)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = load_and_split(args.dataroot, train_rows=args.train_rows, test_rows=args.test_rows)
    train, test, scaler = normalize_data(train_raw, test_raw)
    print("运行设备:", device)
    print("训练集形状:", train.shape, "测试集形状:", test.shape)
    print("DAE 噪声标准差:", args.noise_std)

    models = {"advdae": AdvDAE, "dae": DAE, "advdae_inf": AdvDAE_inf, "arae": ARAE, "aae": AAE, "ae": AE, "sae": SAE, "vae": VAE, "cae": CAE, "sdae": SDAE, "maskae": MaskAE, "diffusionae": DiffusionAE}
    results = {}
    for name, model_class in models.items():
        print(f"\n{'=' * 60}\n训练 {name.upper()}\n{'=' * 60}")
        history, metrics, experiments, model = run_model(name, model_class, args, device, train, test, test_raw, scaler)
        results[name] = {"metrics": metrics, "experiments": experiments, "model": model}
        save_json(output_dir / f"{name}_history.json", history)
        save_json(output_dir / f"{name}_metrics.json", metrics)
        save_json(output_dir / f"{name}_experiments.json", experiments)

    # 干净测试集指标对比
    print(f"\n{'=' * 60}\n对比结果（测试集归一化，越低越好）\n{'=' * 60}")
    print(f"{'model':<12} {'RMSE':>10} {'MSE':>12} {'train(s)':>10} {'test(s)':>10}")
    for name in models:
        m = results[name]["metrics"]
        print(f"{name.upper():<12} {m['test_rmse_normalized']:>10.6f} {m['test_mse_normalized']:>12.6e} {m['train_time_seconds']:>10.2f} {m['test_time_seconds']:>10.4f}")

    # 噪声鲁棒性对比图与 CSV
    model_names = list(models)
    first_name = model_names[0]
    for experiment in ["intensity", "quantity"]:
        fig, ax = plt.subplots(figsize=(8, 6))
        for name in model_names:
            rows = results[name]["experiments"][experiment]["rows"]
            draw_curve(ax, rows, experiment, label=name.upper())
        ax.legend()
        ax.grid(True, alpha=0.4)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        fig.tight_layout()
        fig.savefig(output_dir / f"{experiment}.png", dpi=220)
        fig.savefig(output_dir / f"{experiment}.pdf")
        plt.close(fig)

        levels = [row["level"] for row in results[first_name]["experiments"][experiment]["rows"]]
        with (output_dir / f"{experiment}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["level"] + model_names)
            for i, level in enumerate(levels):
                mean_mses = [results[name]["experiments"][experiment]["rows"][i]["mean_mse"] for name in model_names]
                writer.writerow([level] + mean_mses)

    # ========================================================
    # 指定条件汇总：在 (amplitude, selected_count) 指定的单一工作点下，
    # 汇总各模型五种噪声的 MSE 和 mean_mse，输出一张 CSV。
    #
    # 为什么需要「找不到就现算」：intensity 实验固定 selected_count，
    # quantity 实验固定 amplitude（0.2），因此「amplitude 与 selected_count
    # 都固定」的组合通常不在两者网格里，需要单独计算。
    # ========================================================
    target_amplitude = args.condition_amplitude
    target_count = args.condition_count
    # 确定性选择 target_count 个变量（与实验同 seed=10）
    target_columns = random.Random(10).sample(range(52), target_count)
    target_rows = {}
    for name in model_names:
        found = None
        # 先在两组实验（intensity / quantity）结果里查找匹配的行
        for experiment in ["intensity", "quantity"]:
            for row in results[name]["experiments"][experiment]["rows"]:
                if row["selected_count"] == target_count and abs(row["amplitude"] - target_amplitude) < 1e-9:
                    found = row
                    break
            if found is not None:
                break
        if found is None:
            # 找不到就在该条件下重新计算
            found = compute_condition_row(results[name]["model"], test, test_raw, scaler, target_columns, target_amplitude, args, device)
        target_rows[name] = found

    with (output_dir / f"noise_mse_amplitude{target_amplitude}_count{target_count}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model"] + KINDS + ["mean_mse"])
        for name in model_names:
            row = target_rows[name]
            writer.writerow([name.upper()] + [row[kind] for kind in KINDS] + [row["mean_mse"]])

    # 汇总对比 JSON
    comparison = {
        name: {
            "test_rmse_normalized": results[name]["metrics"]["test_rmse_normalized"],
            "test_mse_normalized": results[name]["metrics"]["test_mse_normalized"],
            "train_time_seconds": results[name]["metrics"]["train_time_seconds"],
            "test_time_seconds": results[name]["metrics"]["test_time_seconds"],
            "intensity_mean_mse": [row["mean_mse"] for row in results[name]["experiments"]["intensity"]["rows"]],
            "quantity_mean_mse": [row["mean_mse"] for row in results[name]["experiments"]["quantity"]["rows"]],
        } for name in models
    }
    save_json(output_dir / "comparison.json", comparison)
    print("\n结果保存到:", output_dir.resolve())


if __name__ == "__main__":
    main()
