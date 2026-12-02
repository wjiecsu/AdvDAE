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
# 2. L2-PGD 对抗样本生成
#
# 内层目标：
# max ||u - f(u)||²
# u = x + delta，||delta||₂ <= epsilon
# ============================================================
def generate_adversarial(model, x, epsilon=0.2, step_size=0.05, steps=20):
    clean = x.detach()
    if epsilon == 0:
        return clean.clone()
    tau = 1e-12
    # 每个样本独立在 L2 球内随机初始化
    delta = torch.randn_like(clean)
    delta = delta / delta.norm(p=2, dim=1, keepdim=True).clamp_min(tau)
    radius = torch.rand((clean.shape[0], 1), device=clean.device, dtype=clean.dtype)
    delta = delta * epsilon * radius.pow(1.0 / clean.shape[1])
    with torch.enable_grad():
        for _ in range(steps):
            u = (clean + delta).detach().requires_grad_(True)
            # 两处 u 均参与输入梯度计算
            reconstruction = model(u)
            loss = reconstruction_loss(reconstruction, u)
            # 仅计算输入梯度，不累积模型参数梯度
            gradient, = torch.autograd.grad(loss, u)
            gradient_norm = gradient.norm(p=2, dim=1, keepdim=True).clamp_min(tau)
            # L2 归一化梯度上升
            delta = delta + step_size * gradient / gradient_norm
            # 逐样本投影回半径 epsilon 的 L2 球
            delta_norm = delta.norm(p=2, dim=1, keepdim=True)
            delta = delta / (delta_norm / epsilon).clamp_min(1.0)
            delta = delta.detach()
    # 外层训练不对 PGD 迭代过程反向传播
    return (clean + delta).detach()


# ============================================================
# 3. Adv-DAE 模型
# 每个 Linear 后均使用 Sigmoid，包括输出层
# ============================================================
class AdvDAE(nn.Module):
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
    # 4. 模型训练
    #
    # 外层目标：
    # min ||x - f(x_adv)||²
    #
    # 调用：
    # optimizer, history = model.train_model(train_data, args)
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
                # 内层：生成对抗输入
                attacked = generate_adversarial(self, clean, epsilon=args.epsilon, step_size=args.step_size, steps=args.pgd_steps)
                # 外层：重建原始样本
                reconstruction = self(attacked)
                loss = reconstruction_loss(reconstruction, clean)
                loss.backward()
                optimizer.step()
                total_squared_error += loss.item() * clean.shape[0]
            # 汇总各 batch 的逐元素训练 RMSE
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_adversarial_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train adversarial RMSE: {rmse:.6f}", flush=True)
        return optimizer, history
