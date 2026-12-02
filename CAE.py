import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. 重建损失
# 特征维度求和，样本维度取平均
# ============================================================
def reconstruction_loss(prediction, target):
    return ((prediction - target).square().sum(dim=1).mean())


# ============================================================
# 2. CAE 模型（收缩自编码器，Rifai et al. 2011）
# 损失 = 重建误差 + lam * ||∂Enc(x)/∂x||²_F
# 通过逐潜变量单元的二阶 autograd 计算雅可比 Frobenius 范数。
# ============================================================
class CAE(nn.Module):
    def __init__(self, input_dim, dataset="alu"):
        super().__init__()
        supported = {"tep", "alu", "mnist", "fashion_mnist", "cifar10", "custom"}
        if dataset not in supported:
            raise ValueError(f"不支持的数据集名称：{dataset}")
        if input_dim <= 0:
            raise ValueError("input_dim 必须大于 0")
        hidden_dims = {"tep": [32, 16], "alu": [5, 3]}.get(dataset, [512, 256, 128])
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
    # 3. 收缩正则：逐单元计算 ∂h_j/∂x 并求平方和
    # ========================================================
    def contractive_penalty(self, x):
        latent = self.encode(x)
        penalty = torch.zeros((), device=latent.device, dtype=latent.dtype)
        for j in range(latent.shape[1]):
            grad, = torch.autograd.grad(latent[:, j].sum(), x, create_graph=True, retain_graph=True)
            penalty = penalty + (grad ** 2).sum()
        return penalty / x.shape[0]

    # ========================================================
    # 4. 训练：min ||x - f(x)||² + lam * ||∂Enc(x)/∂x||²_F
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
        lam = getattr(args, "cae_lambda", 1e-3)
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("cae_lambda 必须为有限非负数")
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
                x = clean.clone().requires_grad_(True)
                latent = self.encode(x)
                reconstruction = self.decoder(latent)
                rec_loss = reconstruction_loss(reconstruction, clean)
                loss = rec_loss + lam * self.contractive_penalty(x)
                loss.backward()
                optimizer.step()
                total_squared_error += rec_loss.item() * clean.shape[0]
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_cae_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train CAE RMSE: {rmse:.6f}", flush=True)
        return optimizer, history
