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
# 2. DiffusionAE 模型（轻量扩散去噪自编码器）
# 训练：按 DDPM 噪声调度随机采样噪声级别 t，对输入加噪
#       x_t = sqrt(alpha_bar_t) x + sqrt(1 - alpha_bar_t) eps，
#       时间条件解码器从潜变量重建干净输入 x。
# 测试：t=0（干净路径）重建，评价指标为 RMSE。
# ============================================================
class DiffusionAE(nn.Module):
    def __init__(self, input_dim, dataset="alu", time_emb_dim=8):
        super().__init__()
        supported = {"tep", "alu", "mnist", "fashion_mnist", "cifar10", "custom"}
        if dataset not in supported:
            raise ValueError(f"不支持的数据集名称：{dataset}")
        if input_dim <= 0:
            raise ValueError("input_dim 必须大于 0")
        hidden_dims = {"tep": [32, 16], "alu": [5, 3]}.get(dataset, [512, 256, 128])
        self.config = {"input_dim": input_dim, "dataset": dataset}
        self.latent_dim = hidden_dims[-1]
        self.time_emb_dim = time_emb_dim
        encoder_dims = [input_dim] + hidden_dims
        self.encoder = self.build_mlp(encoder_dims)
        # 时间条件解码器：输入为 [latent + 时间嵌入]
        decoder_dims = [self.latent_dim + self.time_emb_dim] + hidden_dims[-2::-1] + [input_dim]
        self.decode_net = self.build_mlp(decoder_dims)

    @staticmethod
    def build_mlp(dims):
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.extend([nn.Linear(in_dim, out_dim), nn.Sigmoid()])
        return nn.Sequential(*layers)

    # --------------------------------------------------------
    # 正弦时间嵌入
    # --------------------------------------------------------
    @staticmethod
    def _timestep_embedding(t, dim):
        half = dim // 2
        freqs = torch.exp(-np.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / max(half, 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(t.shape[0], 1, device=t.device)], dim=1)
        return emb

    def encode(self, x):
        """提取瓶颈层潜变量。"""
        return self.encoder(x)

    def decode(self, z, t):
        """时间条件解码：t 为 [B] 整型时间步。"""
        emb = self._timestep_embedding(t, self.time_emb_dim)
        return self.decode_net(torch.cat([z, emb], dim=1))

    def decoder(self, z):
        """测试接口：t=0 干净路径重建。"""
        t = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
        return self.decode(z, t)

    def forward(self, x):
        return self.decoder(self.encode(x))

    # ========================================================
    # 3. 训练：扩散噪声调度下的去噪重建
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
        timesteps = getattr(args, "diffusion_timesteps", 100)
        if not isinstance(timesteps, int) or timesteps < 1:
            raise ValueError("diffusion_timesteps 必须为正整数")
        loader = DataLoader(TensorDataset(torch.from_numpy(train_data)), batch_size=args.batch_size, shuffle=True)
        device = next(self.parameters()).device
        # 线性 beta 调度，alpha_bar[0]=1 对应 t=0（干净路径）
        betas = np.linspace(1e-4, 0.02, timesteps)
        alpha_bar = np.concatenate([[1.0], np.cumprod(1.0 - betas)])
        alpha_bar = torch.tensor(alpha_bar, dtype=torch.float32, device=device)
        optimizer = torch.optim.Adam(self.parameters(), lr=args.lr)
        history = []
        for epoch in range(1, args.epochs + 1):
            self.train()
            total_squared_error = 0.0
            for (clean,) in loader:
                clean = clean.to(device)
                optimizer.zero_grad(set_to_none=True)
                # 每个样本独立采样时间步 t ∈ [0, T]
                t = torch.randint(0, timesteps + 1, (clean.shape[0],), device=device)
                a_bar = alpha_bar[t].unsqueeze(1)
                noise = torch.randn_like(clean)
                x_t = torch.sqrt(a_bar) * clean + torch.sqrt(1.0 - a_bar) * noise
                z = self.encode(x_t)
                reconstruction = self.decode(z, t)
                loss = reconstruction_loss(reconstruction, clean)
                loss.backward()
                optimizer.step()
                total_squared_error += loss.item() * clean.shape[0]
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_diffusionae_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train DiffusionAE RMSE: {rmse:.6f}", flush=True)
        return optimizer, history
