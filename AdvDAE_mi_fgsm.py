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
# 2. MI-FGSM 对抗样本生成（多步、L∞、动量累积）
#
# 内层目标：
# max ||u - f(u)||²
# g_{t+1} = g_t + ∇loss / ||∇loss||₁   （动量累积，衰减系数 1.0）
# u_{t+1} = clip(u_t + step_size * sign(g_{t+1}), x±epsilon)
# ============================================================
def generate_mi_fgsm_adversarial(model, x, epsilon=0.2, step_size=0.05, steps=20):
    clean = x.detach()
    if epsilon == 0:
        return clean.clone()
    u = clean.clone()
    momentum = torch.zeros_like(clean)
    for _ in range(steps):
        u = u.detach().requires_grad_(True)
        with torch.enable_grad():
            loss = reconstruction_loss(model(u), u)
            gradient, = torch.autograd.grad(loss, u)
        # L1 归一化 + 动量累积（MI-FGSM 标准做法）
        momentum = momentum + gradient / gradient.abs().sum(dim=1, keepdim=True).clamp_min(1e-12)
        u = (u + step_size * momentum.sign()).clamp(clean - epsilon, clean + epsilon).detach()
    return u


# ============================================================
# 3. Adv-DAE-MI-FGSM 模型
# 与 Adv-DAE 同架构，内层攻击由 L2-PGD 换成 MI-FGSM
# ============================================================
class AdvDAE_mi_fgsm(nn.Module):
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
    # 4. 模型训练（内层攻击：MI-FGSM）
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
                attacked = generate_mi_fgsm_adversarial(self, clean, epsilon=args.epsilon, step_size=args.step_size, steps=args.pgd_steps)
                reconstruction = self(attacked)
                loss = reconstruction_loss(reconstruction, clean)
                loss.backward()
                optimizer.step()
                total_squared_error += loss.item() * clean.shape[0]
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_mi_fgsm_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train MI-FGSM RMSE: {rmse:.6f}", flush=True)
        return optimizer, history
