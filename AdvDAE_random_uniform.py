import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import math


# ============================================================
# 1. 重建损失
# 特征维度求和，样本维度取平均
# ============================================================
def reconstruction_loss(prediction, target):
    return ((prediction - target).square().sum(dim=1).mean())


# ============================================================
# 2. 随机均匀噪声（非对抗基线，无 L∞ 居中约束）
#
# u = x + delta，delta ~ U[0, epsilon]
# 与 random_uniform_linf（U[-epsilon, epsilon]）的区别：
#   这里不加 *2-1 居中，直接取原始均匀乘 epsilon，扰动非对称
# 不依赖梯度、不依赖模型，仅用于对照"扰动分布"是否关键
# ============================================================
def generate_random_uniform_adversarial(model, x, epsilon=0.2, step_size=0.05, steps=20):
    clean = x.detach()
    if epsilon == 0:
        return clean.clone()
    # 原始均匀 × epsilon：delta ~ U[0, epsilon]
    delta = epsilon * torch.rand_like(clean)
    return (clean + delta).detach()


# ============================================================
# 3. Adv-DAE-random-Uniform 模型（非对抗消融基线）
# 与 Adv-DAE 同架构，内层由 PGD 换成同 epsilon 的非对称均匀噪声
# ============================================================
class AdvDAE_random_uniform(nn.Module):
    def __init__(self, input_dim, dataset="alu"):
        super().__init__()
        supported = {"tep", "alu", "mnist", "fashion_mnist", "cifar10", "custom"}
        if dataset not in supported:
            raise ValueError(f"不支持的数据集名称：{dataset}")
        if input_dim <= 0:
            raise ValueError("input_dim 必须大于 0")
        hidden_dims = {"tep": [32, 16], "alu": [5, 3],"fashion_mnist":[512, 256, 128],"cifar10":[1024,512,128]}.get(dataset, [math.ceil(input_dim/2), math.ceil(input_dim/4)])
        self.config = {"input_dim": input_dim, "dataset": dataset}
        self.latent_dim = hidden_dims[-1]
        encoder_dims = [input_dim] + hidden_dims
        decoder_dims = [hidden_dims[-1]] + hidden_dims[-2::-1] + [input_dim]
        self.encoder = self.build_mlp(encoder_dims)
        self.decoder = self.build_mlp(decoder_dims)

    @staticmethod
    def build_mlp(dims):
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.extend([nn.Linear(in_dim, out_dim), nn.Sigmoid()])
        return nn.Sequential(*layers)

    def encode(self, x):
        """提取瓶颈层潜变量。"""
        return self.encoder(x)

    def forward(self, x):
        latent = self.encode(x)
        return self.decoder(latent)

    # ========================================================
    # 4. 模型训练（内层：非对称均匀噪声，非对抗消融）
    #
    # 外层目标：min ||x - f(x_adv)||²
    # ========================================================
    def train_model(self, train_data, args):
        train_data = np.asarray(train_data, dtype=np.float32)
        if (train_data.ndim != 2 or min(train_data.shape) == 0 or not np.isfinite(train_data).all()):
            raise ValueError("训练数据必须为非空、有限数值的 [N,D] 数组")
        if train_data.shape[1] != self.config["input_dim"]:
            raise ValueError("训练数据的特征数与模型 input_dim 不一致")
        if args.epochs <= 0 or args.batch_size <= 0:
            raise ValueError("epochs 和 batch_size 必须大于 0")
        if not np.isfinite(args.lr) or args.lr <= 0:
            raise ValueError("lr 必须为有限正数")
        if (not np.isfinite(args.epsilon) or not np.isfinite(args.step_size) or args.epsilon < 0 or args.step_size < 0 or not isinstance(args.pgd_steps, int) or args.pgd_steps < 0):
            raise ValueError("PGD 参数不合法")
        loader = DataLoader(TensorDataset(torch.from_numpy(train_data)), batch_size=args.batch_size, shuffle=True)
        device = next(self.parameters()).device
        optimizer = torch.optim.Adam(self.parameters(), lr=args.lr)
        history = []
        for epoch in range(1, args.epochs + 1):
            self.train()
            total_squared_error = 0.0
            for (clean,) in loader:
                clean = clean.to(device)
                optimizer.zero_grad(set_to_none=True)
                attacked = generate_random_uniform_adversarial(self, clean, epsilon=args.epsilon, step_size=args.step_size, steps=args.pgd_steps)
                reconstruction = self(attacked)
                loss = reconstruction_loss(reconstruction, clean)
                loss.backward()
                optimizer.step()
                total_squared_error += loss.item() * clean.shape[0]
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_random_uniform_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train random-Uniform RMSE: {rmse:.6f}", flush=True)
        return optimizer, history
