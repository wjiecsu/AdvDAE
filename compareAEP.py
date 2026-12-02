import argparse
import csv
import json
import random
from pathlib import Path
import time

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
from data import load_and_split, normalize_data
from evaluation import reconstruct, calculate_rmse
from Utils import set_seed, save_json


# 5 个自定义评估 seeds（list 容器，按需修改）
SEEDS = [40, 42, 43, 44, 46]

# 五种噪声类型
KINDS = ["bias", "drift", "spike", "stuck", "erratic"]


def parse_args():
    parser = argparse.ArgumentParser(description="Adv-DAE、DAE、AE、SAE、VAE、CAE、SDAE、MaskAE、DiffusionAE、ARAE、AAE 等自编码器对比实验，评价指标为 RMSE")
    parser.add_argument("--dataroot", default="TrainingData.csv", help="原始无表头 CSV 文件路径")
    parser.add_argument("--dataset", default="alu", choices=["tep", "alu", "mnist", "fashion_mnist", "cifar10", "custom"])
    # 数据划分
    parser.add_argument("--train-rows", type=int, default=1000)
    parser.add_argument("--test-rows", type=int, default=432)
    # 模型训练
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    # Adv-DAE 的 L2-PGD
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--pgd-steps", type=int, default=20)
    # DAE 的高斯噪声
    parser.add_argument("--noise-std", type=float, default=None, help="DAE 噪声标准差，默认等于 epsilon")
    # ARAE 的潜变量正则权重
    parser.add_argument("--gamma", type=float, default=1.0, help="ARAE 潜变量损失权重")
    # SAE 稀疏约束
    parser.add_argument("--sae-beta", type=float, default=1e-3, help="SAE 稀疏损失权重")
    parser.add_argument("--sae-rho", type=float, default=0.1, help="SAE 目标平均激活")
    # CAE 收缩约束
    parser.add_argument("--cae-lambda", type=float, default=1e-3, help="CAE 收缩正则权重")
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
    parser.add_argument("--condition-count", type=int, default=3, help="指定条件汇总的选中变量数 selected_count")
    args = parser.parse_args()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out='./results/'+args.dataset+'/compare/'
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


def run_model(name, model_class, args, device, train, test, test_raw, scaler, seed):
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
    reconstruction_raw, metrics = calculate_rmse(reconstruction_normalized=reconstruction, test_normalized=test, test_raw=test_raw, scaler=scaler)
    metrics.update({
        "latent_shape": list(latent.shape),
        "train_time_seconds": train_time,
        "test_time_seconds": test_time,
    })
    # 两种噪声鲁棒性实验（强度 1~10 级、数量 1~10 级）
    experiments = {}
    for experiment in ["intensity", "quantity"]:
        rows, selections = evaluate(model, name, test, test_raw, scaler, experiment, args, device)
        experiments[experiment] = {"rows": rows, "selected_columns_0_based": selections}
    return history, metrics, experiments, model


def _mean_std(values):
    """返回一组数值的 (mean, std)。"""
    values = np.asarray(values, dtype=float)
    return float(np.mean(values)), float(np.std(values))


def _level_mean_std(results_per_model, experiment):
    """跨 seed 聚合某实验逐 level 的 mean_mse。

    results_per_model: 单个模型多个 seed 的结果列表，元素含 "experiments"。
    返回 (levels, mean_list, std_list)。
    """
    levels = [row["level"] for row in results_per_model[0]["experiments"][experiment]["rows"]]
    mean_list, std_list = [], []
    for i in range(len(levels)):
        m, s = _mean_std([res["experiments"][experiment]["rows"][i]["mean_mse"] for res in results_per_model])
        mean_list.append(m)
        std_list.append(s)
    return levels, mean_list, std_list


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

        # Bias 仅限制上界
        noisy["bias"][:, column] = np.minimum(original + amplitude, 1)
        # Drift 是固定负偏移，仅限制下界
        noisy["drift"][:, column] = np.maximum(original - amplitude, 0)
        # Spike：尖峰值为 1，强度控制间隔
        noisy["spike"][::interval, column] = 1
        # Stuck 使用首尾值的平均值
        noisy["stuck"][:, column] = (clean[0, column] + clean[-1, column]) / 2
        # Erratic 均匀噪声
        noise = np.array([rng.uniform(-amplitude, amplitude) for _ in range(length)])
        noisy["erratic"][:, column] = np.clip(original + noise, 0, 1)

    # 检查未选中的变量没有变化
    remaining = [j for j in range(clean.shape[1]) if j not in columns]
    for array in noisy.values():
        assert np.array_equal(array[:, remaining], clean[:, remaining])

    return noisy


# ============================================================
# 两组实验
# 强度：固定同一组变量，a=0.02~0.20（1~10 级）
# 数量：固定 a=0.20，每级重新选择 2、4、… 个变量（1~10 级）
# ============================================================
def evaluate(model, name, clean, test_raw, scaler, experiment, args, device):
    rng = random.Random(10)
    n_features = clean.shape[1]

    fixed_columns = (rng.sample(range(n_features), n_features // 2) if experiment == "intensity" else None)

    rows = []
    selections = []

    for level in range(1, 11):
        if experiment == "intensity":
            amplitude = 0.02 * level
            columns = fixed_columns
            count = len(columns)
        else:
            amplitude = 0.2
            count = int(0.04 * level * n_features)
            columns = rng.sample(range(n_features), count)

        selections.append(list(columns))

        row = {"level": level, "amplitude": amplitude, "selected_count": count}

        # 每一级从 clean 重新生成五份加噪数据
        noise_data = corrupt(clean, columns, amplitude, rng)

        for kind, data in noise_data.items():
            prediction, _ = reconstruct(model, data, args.batch_size, device)
            _, metrics = calculate_rmse(reconstruction_normalized=prediction, test_normalized=clean, test_raw=test_raw, scaler=scaler)
            row[kind] = metrics["test_mse_normalized"]

        # 图中每个点：五种噪声的 MSE 算术平均
        row["mean_mse"] = float(np.mean([row[kind] for kind in KINDS]))

        rows.append(row)
        print(name, experiment, json.dumps(row), flush=True)

    return rows, selections


def compute_condition_row(model, clean, test_raw, scaler, columns, amplitude, args, device):
    """在单个指定条件 (columns, amplitude) 下计算五种噪声的重建 MSE 行。"""
    rng = random.Random(10)
    row = {"amplitude": amplitude, "selected_count": len(columns)}
    noise_data = corrupt(clean, columns, amplitude, rng)
    for kind, data in noise_data.items():
        prediction, _ = reconstruct(model, data, args.batch_size, device)
        _, metrics = calculate_rmse(reconstruction_normalized=prediction, test_normalized=clean, test_raw=test_raw, scaler=scaler)
        row[kind] = metrics["test_mse_normalized"]
    row["mean_mse"] = float(np.mean([row[kind] for kind in KINDS]))
    return row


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
    seeds = args.seeds if args.seeds is not None else SEEDS
    print("评估种子:", seeds)

    # results[name] -> 每个 seed 一个 dict: {"metrics", "experiments", "model", "seed"}
    results = {}
    for name, model_class in models.items():
        results[name] = []
        for seed in seeds:
            print(f"\n{'=' * 60}\n训练 {name.upper()}  seed={seed}\n{'=' * 60}")
            history, metrics, experiments, model = run_model(name, model_class, args, device, train, test, test_raw, scaler, seed)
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
    target_columns = random.Random(10).sample(range(test.shape[1]), target_count)
    target_mean, target_std = {}, {}
    for name in model_names:
        per_seed_rows = []
        for res in results[name]:
            found = None
            for experiment in ["intensity", "quantity"]:
                for row in res["experiments"][experiment]["rows"]:
                    if row["selected_count"] == target_count and abs(row["amplitude"] - target_amplitude) < 1e-9:
                        found = row
                        break
                if found is not None:
                    break
            if found is None:
                found = compute_condition_row(res["model"], test, test_raw, scaler, target_columns, target_amplitude, args, device)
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
