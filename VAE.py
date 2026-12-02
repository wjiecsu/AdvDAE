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
# 2. VAE 模型（变分自编码器，Kingma & Welling 2014）
# 编码器输出 mu 与 logvar，重参数化采样后解码；
# 损失 = 重建误差 + KL(q(z|x) || N(0, I))。
# 测试阶段用 mu 作为潜变量做确定性重建。
# ============================================================
class VAE(nn.Module):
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
        # 特征提取到瓶颈（Sigmoid 输出），再线性映射出 mu / logvar
        self.encoder = self.build_mlp([input_dim] + hidden_dims)
        self.fc_mu = nn.Linear(self.latent_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(self.latent_dim, self.latent_dim)
        decoder_dims = [self.latent_dim] + hidden_dims[-2::-1] + [input_dim]
        self.decoder = self.build_mlp(decoder_dims)

    @staticmethod
    def build_mlp(dims):
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.extend([nn.Linear(in_dim, out_dim), nn.Sigmoid()])
        return nn.Sequential(*layers)

    def encode(self, x):
        """返回近似后验的均值 mu（测试阶段确定性潜变量）。"""
        return self.fc_mu(self.encoder(x))

    def _encode_params(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x):
        mu, logvar = self._encode_params(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z)

    # ========================================================
    # 3. 训练：min ||x - f(z)||² + KL(q(z|x) || N(0,I))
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
                mu, logvar = self._encode_params(clean)
                z = self.reparameterize(mu, logvar)
                reconstruction = self.decoder(z)
                rec_loss = reconstruction_loss(reconstruction, clean)
                kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
                loss = rec_loss + kl
                loss.backward()
                optimizer.step()
                total_squared_error += rec_loss.item() * clean.shape[0]
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_vae_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train VAE RMSE: {rmse:.6f}", flush=True)
        return optimizer, history
