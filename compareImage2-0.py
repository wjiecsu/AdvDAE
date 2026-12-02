import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_image_datasets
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
from evaluation import reconstruct, calculate_mse
from Utils import set_seed, save_json


KINDS = ["Gaussian", "Speckle", "Rayleigh", "Gamma", "Poisson"]

# 5 个自定义评估 seeds（list 容器，按需修改）
SEEDS = [40, 42, 43, 44, 46]

def parse_args():
    parser = argparse.ArgumentParser(description="图像数据集上多自编码器对比实验（含五种噪声鲁棒性）")
    parser.add_argument("--dataroot", default="./imagedata")
    parser.add_argument("--dataset", default="fashion_mnist", choices=["fashion_mnist", "cifar10"])
    # 数据集划分
    parser.add_argument("--train-limit", type=int, default=5000)
    parser.add_argument("--test-limit", type=int, default=500)

    # 模型训练
    parser.add_argument("--epochs", type=int, default=3500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.001)
    # Adv-DAE 的 L2-PGD
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--pgd-steps", type=int, default=20)
    # DAE 的高斯噪声
    parser.add_argument("--noise-std", type=float, default=None, help="DAE 噪声标准差，默认等于 epsilon")
    # ARAE 的潜变量正则权重
    parser.add_argument("--gamma", type=float, default=1.0, help="ARAE 潜变量损失权重")
    # SAE 稀疏约束
    parser.add_argument("--sae-beta", type=float, default=1e-2, help="SAE 稀疏损失权重")
    parser.add_argument("--sae-rho", type=float, default=0.2, help="SAE 目标平均激活")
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
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="评估所用自定义随机种子列表（如 --seeds 1 2 3 4 5）；不指定时用 SEEDS 列表")
    parser.add_argument("--out", type=str)
    # 指定条件汇总（amplitude 与 selected_count）
    parser.add_argument("--condition-amplitude", type=float, default=0.1, help="指定条件汇总的噪声幅度 amplitude")
    parser.add_argument("--condition-count", type=int, default=int(784*0.04*5), help="指定条件汇总的选中像素数 selected_count")
    # 每种噪声的自定义参数（用于自定义噪声参数汇总对比）
    parser.add_argument("--gaussian-param", type=float, default=0.15, help="Gaussian 噪声参数")
    parser.add_argument("--speckle-param", type=float, default=0.25, help="Speckle 噪声参数")
    parser.add_argument("--rayleigh-param", type=float, default=0.1, help="Rayleigh 噪声参数")
    parser.add_argument("--gamma-shape", type=float, default=0.1, help="Gamma 噪声形状参数 a")
    parser.add_argument("--gamma-scale", type=float, default=0.15, help="Gamma 噪声尺度参数 b")
    parser.add_argument("--poisson-param", type=float, default=0.15, help="Poisson 噪声参数")
    args = parser.parse_args()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out = './results/imagedata/' + args.dataset + '/compare2/'
    if args.noise_std is None:
        args.noise_std = args.epsilon
    if min(args.train_limit, args.test_limit, args.epochs, args.batch_size) < 0:
        parser.error("样本数、epochs 和 batch-size 必须大于 0")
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
    for key in ("gaussian_param", "speckle_param", "rayleigh_param", "poisson_param", "gamma_shape", "gamma_scale"):
        p = getattr(args, key)
        if not np.isfinite(p) or p < 0:
            parser.error(f"{key.replace('_', '-')} 必须为有限非负数")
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

    if kind == "Gaussian":
        # 加性零均值高斯噪声
        block = np.clip(block + rng.normal(0, amplitude, block.shape), 0, 1)

    elif kind == "Speckle":
        # 乘性高斯噪声
        block = np.clip(block * (1 + rng.normal(0, amplitude, block.shape)), 0, 1)

    elif kind == "Rayleigh":
        # 加性 Rayleigh 噪声（正值，会使图像变亮）
        block = np.clip(block + rng.rayleigh(amplitude, block.shape), 0, 1)

    elif kind == "Gamma":
        # 加性 Gamma 噪声（正值），支持 (shape, scale) 两个参数
        if isinstance(amplitude, (tuple, list)):
            shape, scale = amplitude
        else:
            shape, scale = 1.0, amplitude
        block = np.clip(block + rng.gamma(shape, scale, block.shape), 0, 1)

    elif kind == "Poisson":
        # 泊松（散粒）噪声：幅度越大光子数越少、噪声越强
        lam = np.clip(block, 0, None) / amplitude
        block = np.clip(rng.poisson(lam) * amplitude, 0, 1)

    else:
        raise ValueError(kind)

    noisy[:, columns] = block
    return noisy


# ============================================================
# 两组实验
# 强度：固定一半像素，a = 0.02 × level
# 数量：固定 a = 0.2，每级重新选择 int(0.04 × level × dim) 个像素
# ============================================================
def evaluate(model, name, test, experiment, args, device):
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
        print(name, experiment, row, flush=True)

    return rows, selections


# ============================================================
# 绘图
# ============================================================
def draw_curve(ax, rows, experiment, label):
    xlabel = ("Noise intensity level" if experiment == "intensity" else "Noise number level")
    ax.plot(range(1, 11), [row["mean_mse"] for row in rows], marker=">", label=label)
    ax.set(xlabel=xlabel, ylabel="MSE", xticks=range(1, 11))


def compute_condition_row(model, test, columns, amplitude, args, device):
    """在单个指定条件 (columns, amplitude) 下计算五种噪声的重建 MSE 行。

    用于「指定条件汇总」：当 amplitude 与 selected_count 的组合不在
    intensity/quantity 两级实验网格中时，用本函数按该条件现算一行。
    五种噪声各自独立加噪（rng 固定 seed=10，保证可复现），分别重建并求
    MSE，再取五种 MSE 的算术平均作为 mean_mse。

    参数：
        model     已训练的模型
        test      干净测试集 [N,D]
        columns   被加噪的像素下标（其长度即 selected_count）
        amplitude 噪声幅度
        args      通用运行参数（用其 batch_size）
        device    运行设备
    返回：
        row  dict，含 amplitude、selected_count、五种噪声 MSE、mean_mse
    """
    row = {"amplitude": amplitude, "selected_count": len(columns)}
    for kind in KINDS:
        rng = np.random.default_rng(10)
        noisy = corrupt(test, columns, amplitude, kind, rng)
        pred, _ = reconstruct(model, noisy, args.batch_size, device)
        row[kind] = calculate_mse(pred, test)
    row["mean_mse"] = float(np.mean([row[kind] for kind in KINDS]))
    return row


def compute_custom_noise_row(model, test, columns, noise_params, args, device):
    """在指定像素集合与每种噪声各自参数下，计算五种噪声的重建 MSE 行。"""
    row = {"selected_count": len(columns)}
    for kind in KINDS:
        rng = np.random.default_rng(10)
        noisy = corrupt(test, columns, noise_params[kind], kind, rng)
        pred, _ = reconstruct(model, noisy, args.batch_size, device)
        row[kind] = calculate_mse(pred, test)
    row["mean_mse"] = float(np.mean([row[kind] for kind in KINDS]))
    return row


def _mean_std(values):
    """返回一组数值的 (mean, std)。"""
    values = np.asarray(values, dtype=float)
    return float(np.mean(values)), float(np.std(values))


def _level_mean_std(results_per_model, experiment):
    """跨 seed 聚合某实验逐 level 的 mean_mse。"""
    levels = [row["level"] for row in results_per_model[0]["experiments"][experiment]["rows"]]
    mean_list, std_list = [], []
    for i in range(len(levels)):
        m, s = _mean_std([res["experiments"][experiment]["rows"][i]["mean_mse"] for res in results_per_model])
        mean_list.append(m)
        std_list.append(s)
    return levels, mean_list, std_list


def run_model(name, model_class, args, device, train, test, seed):
    set_seed(seed)
    model = model_class(input_dim=train.shape[1], dataset=args.dataset).to(device)
    # 训练计时（不含模型构建）
    t0 = time.perf_counter()
    optimizer, history = model.train_model(train, args)
    train_time = time.perf_counter() - t0
    # 测试计时（仅模型推理，不含指标计算）
    t0 = time.perf_counter()
    reconstruction, latent = reconstruct(model, test, batch_size=args.batch_size, device=device)
    test_time = time.perf_counter() - t0
    clean_mse = calculate_mse(reconstruction, test)
    metrics = {"test_mse_normalized": clean_mse, "test_rmse_normalized": float(np.sqrt(clean_mse)), "latent_shape": list(latent.shape), "train_time_seconds": train_time, "test_time_seconds": test_time}
    # 两种噪声鲁棒性实验
    experiments = {}
    for experiment in ["intensity", "quantity"]:
        rows, selections = evaluate(model, name, test, experiment, args, device)
        experiments[experiment] = {"rows": rows, "selected_columns_0_based": selections}
    return history, metrics, experiments, model


def main():
    args, device = parse_args()
    if device.type == "cpu":
        torch.set_num_threads(1)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    train, test = load_image_datasets(args.dataset, args.dataroot, args.train_limit, args.test_limit)
    print("运行设备:", device)
    print("训练集形状:", train.shape, "测试集形状:", test.shape)

    models = {"advdae": AdvDAE, "dae": DAE, "advdae_inf": AdvDAE_inf, "arae": ARAE, "aae": AAE, "ae": AE, "sae": SAE, "vae": VAE, "cae": CAE, "sdae": SDAE, "maskae": MaskAE, "diffusionae": DiffusionAE}
    seeds = args.seeds if args.seeds is not None else SEEDS
    print("评估种子:", seeds)

    # results[name] -> 每个 seed 一个 dict: {"metrics", "experiments", "model", "seed"}
    results = {}
    for name, model_class in models.items():
        results[name] = []
        for seed in seeds:
            print(f"\n{'=' * 60}\n训练 {name.upper()}  seed={seed}\n{'=' * 60}")
            history, metrics, experiments, model = run_model(name, model_class, args, device, train, test, seed)
            results[name].append({"metrics": metrics, "experiments": experiments, "model": model, "seed": seed})
            suffix = f"_seed{seed}" if len(seeds) > 1 else ""
            save_json(output_dir / f"{name}{suffix}_history.json", history)
            save_json(output_dir / f"{name}{suffix}_metrics.json", metrics)
            save_json(output_dir / f"{name}{suffix}_experiments.json", experiments)

    model_names = list(models)

    # 干净测试集指标对比：跨 seed 均值 ± 标准差
    metric_keys = [
        ("test_rmse_normalized", "RMSE", 6),
        ("test_mse_normalized", "MSE", 4),
        ("train_time_seconds", "train(s)", 2),
        ("test_time_seconds", "test(s)", 4),
    ]
    print(f"\n{'=' * 80}")
    print(f"干净测试集指标（无噪声干扰）｜ {len(seeds)} 个 seeds 的均值 ± 标准差，越低越好")
    print(f"{'=' * 80}")
    print(f"{'model':<12}" + "".join(f"{label:>24}" for _, label, _ in metric_keys))
    print(f"{'':<12}" + "".join(f"{'mean±std':>24}" for _ in metric_keys))
    for name in model_names:
        line = f"{name.upper():<12}"
        for key, _, nd in metric_keys:
            m, s = _mean_std([res["metrics"][key] for res in results[name]])
            line += f"{m:.{nd}f}±{s:.{nd}f}".rjust(24)
        print(line)

    # 各指标均值 / 标准差写入 CSV
    with (output_dir / "seed_metrics_mean_std.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model"] + [c for key, _, _ in metric_keys for c in (f"{key}_mean", f"{key}_std")])
        for name in model_names:
            row = [name.upper()]
            for key, _, _ in metric_keys:
                m, s = _mean_std([res["metrics"][key] for res in results[name]])
                row += [m, s]
            writer.writerow(row)

    # 噪声鲁棒性对比图与 CSV（跨 seed 取均值，不画标准差误差棒）
    for experiment in ["intensity", "quantity"]:
        fig, ax = plt.subplots(figsize=(8, 6))
        xlabel = "Noise intensity level" if experiment == "intensity" else "Noise number level"
        for name in model_names:
            levels, mean_mse, _ = _level_mean_std(results[name], experiment)
            ax.plot(levels, mean_mse, marker=">", label=name.upper())
        ax.legend()
        ax.grid(True, alpha=0.4)
        ax.set(xlabel=xlabel, ylabel="MSE", xticks=levels)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        fig.tight_layout()
        fig.savefig(output_dir / f"{experiment}.png", dpi=220)
        fig.savefig(output_dir / f"{experiment}.pdf")
        plt.close(fig)

        levels, _, _ = _level_mean_std(results[model_names[0]], experiment)
        # 均值 CSV（保持原格式，向后兼容）
        with (output_dir / f"{experiment}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["level"] + model_names)
            for i, level in enumerate(levels):
                writer.writerow([level] + [np.mean([res["experiments"][experiment]["rows"][i]["mean_mse"] for res in results[name]]) for name in model_names])
        # 标准差 CSV
        with (output_dir / f"{experiment}_std.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["level"] + model_names)
            for i, level in enumerate(levels):
                writer.writerow([level] + [np.std([res["experiments"][experiment]["rows"][i]["mean_mse"] for res in results[name]]) for name in model_names])

    # ========================================================
    # 指定条件汇总：在 (amplitude, selected_count) 指定的单一工作点下，
    # 汇总各模型五种噪声的 MSE 和 mean_mse，跨 seed 输出均值与标准差。
    # ========================================================
    target_amplitude = args.condition_amplitude
    target_count = args.condition_count
    # 确定性选择 target_count 个像素（与实验同 seed=10）
    target_columns = np.random.default_rng(10).choice(test.shape[1], target_count, replace=False)
    target_mean, target_std = {}, {}
    for name in model_names:
        per_seed_rows = []
        for res in results[name]:
            found = None
            # 先在两组实验（intensity / quantity）结果里查找匹配的行
            for experiment in ["intensity", "quantity"]:
                for row in res["experiments"][experiment]["rows"]:
                    if row["selected_count"] == target_count and abs(row["amplitude"] - target_amplitude) < 1e-9:
                        found = row
                        break
                if found is not None:
                    break
            if found is None:
                # 找不到就在该条件下重新计算
                found = compute_condition_row(res["model"], test, target_columns, target_amplitude, args, device)
            per_seed_rows.append(found)
        target_mean[name] = {kind: float(np.mean([row[kind] for row in per_seed_rows])) for kind in KINDS + ["mean_mse"]}
        target_std[name] = {kind: float(np.std([row[kind] for row in per_seed_rows])) for kind in KINDS + ["mean_mse"]}

    # 均值 CSV（保持原格式，向后兼容）
    with (output_dir / f"noise_mse_amplitude{target_amplitude}_count{target_count}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model"] + KINDS + ["mean_mse"])
        for name in model_names:
            row = target_mean[name]
            writer.writerow([name.upper()] + [row[kind] for kind in KINDS] + [row["mean_mse"]])
    # 标准差 CSV
    with (output_dir / f"noise_mse_amplitude{target_amplitude}_count{target_count}_std.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model"] + KINDS + ["mean_mse"])
        for name in model_names:
            row = target_std[name]
            writer.writerow([name.upper()] + [row[kind] for kind in KINDS] + [row["mean_mse"]])

    # ========================================================
    # 自定义噪声参数汇总：每种噪声使用各自参数，跨 seed 输出均值与标准差。
    # ========================================================
    noise_params = {
        "Gaussian": args.gaussian_param,
        "Speckle": args.speckle_param,
        "Rayleigh": args.rayleigh_param,
        "Gamma": (args.gamma_shape, args.gamma_scale),
        "Poisson": args.poisson_param,
    }
    custom_mean, custom_std = {}, {}
    for name in model_names:
        per_seed_rows = [compute_custom_noise_row(res["model"], test, target_columns, noise_params, args, device) for res in results[name]]
        custom_mean[name] = {kind: float(np.mean([row[kind] for row in per_seed_rows])) for kind in KINDS + ["mean_mse"]}
        custom_std[name] = {kind: float(np.std([row[kind] for row in per_seed_rows])) for kind in KINDS + ["mean_mse"]}

    with (output_dir / "noise_mse_custom.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model"] + KINDS + ["mean_mse"])
        for name in model_names:
            row = custom_mean[name]
            writer.writerow([name.upper()] + [row[kind] for kind in KINDS] + [row["mean_mse"]])
    with (output_dir / "noise_mse_custom_std.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model"] + KINDS + ["mean_mse"])
        for name in model_names:
            row = custom_std[name]
            writer.writerow([name.upper()] + [row[kind] for kind in KINDS] + [row["mean_mse"]])

    # 汇总对比 JSON：原有字段存跨 seed 均值，另加 _std 字段存标准差
    comparison = {}
    for name in model_names:
        rmse_mean, rmse_std = _mean_std([res["metrics"]["test_rmse_normalized"] for res in results[name]])
        mse_mean, mse_std = _mean_std([res["metrics"]["test_mse_normalized"] for res in results[name]])
        train_mean, train_std = _mean_std([res["metrics"]["train_time_seconds"] for res in results[name]])
        test_mean, test_std = _mean_std([res["metrics"]["test_time_seconds"] for res in results[name]])
        _, intensity_mean, intensity_std = _level_mean_std(results[name], "intensity")
        _, quantity_mean, quantity_std = _level_mean_std(results[name], "quantity")
        comparison[name] = {
            "test_rmse_normalized": rmse_mean,
            "test_rmse_normalized_std": rmse_std,
            "test_mse_normalized": mse_mean,
            "test_mse_normalized_std": mse_std,
            "train_time_seconds": train_mean,
            "train_time_seconds_std": train_std,
            "test_time_seconds": test_mean,
            "test_time_seconds_std": test_std,
            "intensity_mean_mse": intensity_mean,
            "intensity_mean_mse_std": intensity_std,
            "quantity_mean_mse": quantity_mean,
            "quantity_mean_mse_std": quantity_std,
        }
    save_json(output_dir / "comparison.json", comparison)
    print("\n结果保存到:", output_dir.resolve())


if __name__ == "__main__":
    main()
