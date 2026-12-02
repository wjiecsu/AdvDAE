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
# 2. 判别器二元交叉熵
# pred 已经过 Sigmoid，为 (0,1) 概率
# ============================================================
def _bce(real_pred, fake_pred=None, eps=1e-8):
    if fake_pred is None:
        # 生成器损失：让判别器相信编码器输出来自先验
        return -(torch.log(real_pred + eps).mean())
    # 判别器损失：区分真实先验与编码器输出
    return -(torch.log(real_pred + eps).mean() + torch.log(1 - fake_pred + eps).mean())


# ============================================================
# 3. AAE 模型（对抗自编码器，Makhzani et al. 2015）
# 编码器输出潜变量，判别器将潜变量分布拉向标准正态先验；
# 测试阶段仅用编码器+解码器重建，评价指标为 RMSE。
# ============================================================
class AAE(nn.Module):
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
        # 判别器：区分先验样本与编码器输出
        self.discriminator = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim * 2), nn.Sigmoid(),
            nn.Linear(self.latent_dim * 2, 1), nn.Sigmoid(),
        )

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
    # 4. AAE 训练（每 batch 分两阶段）
    #
    # 重建阶段：min ||x - Dec(Enc(x))||²
    # 正则阶段：先训练判别器区分先验/编码器输出，
    #           再训练编码器欺骗判别器，使潜变量逼近 N(0, I)。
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
        optimizer_ae = torch.optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=args.lr)
        optimizer_disc = torch.optim.Adam(self.discriminator.parameters(), lr=args.lr)
        optimizer_gen = torch.optim.Adam(self.encoder.parameters(), lr=args.lr)
        history = []
        for epoch in range(1, args.epochs + 1):
            self.train()
            total_squared_error = 0.0
            for (clean,) in loader:
                clean = clean.to(device)
                batch_size = clean.shape[0]

                # ---- 重建阶段：更新 encoder + decoder ----
                optimizer_ae.zero_grad(set_to_none=True)
                z = self.encode(clean)
                rec = self.decoder(z)
                rec_loss = reconstruction_loss(rec, clean)
                rec_loss.backward()
                optimizer_ae.step()

                # ---- 正则阶段 ----
                # 2a. 训练判别器：先验样本为真，编码器输出为假
                z_real = torch.randn(batch_size, self.latent_dim, device=device)
                z_fake = self.encode(clean).detach()
                optimizer_disc.zero_grad(set_to_none=True)
                real_pred = self.discriminator(z_real)
                fake_pred = self.discriminator(z_fake)
                disc_loss = _bce(real_pred, fake_pred)
                disc_loss.backward()
                optimizer_disc.step()

                # 2b. 训练生成器（编码器）：欺骗判别器
                optimizer_gen.zero_grad(set_to_none=True)
                z_gen = self.encode(clean)
                gen_pred = self.discriminator(z_gen)
                gen_loss = _bce(gen_pred)
                gen_loss.backward()
                optimizer_gen.step()

                total_squared_error += rec_loss.item() * batch_size
            # 汇总各 batch 的重建 RMSE（与其他模型口径一致）
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_aae_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train AAE RMSE: {rmse:.6f}", flush=True)
        return optimizer_ae, history
