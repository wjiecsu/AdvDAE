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
# 2. 潜变量损失（ARAE 的对抗目标）
# L_latent = ||Enc(x + delta) - Enc(x)||²
# ============================================================
def latent_loss(latent_adv, latent_clean):
    return ((latent_adv - latent_clean).square().sum(dim=1).mean())


# ============================================================
# 3. ARAE 对抗样本生成（L∞-PGD，最大化潜变量损失）
#
# 内层目标：
# max ||Enc(x + delta) - Enc(x)||²
# ||delta||∞ <= epsilon
#
# 与 AdvDAE_inf 的区别：对抗目标为潜变量之差，而非重建误差。
# ============================================================
def generate_arae_adversarial(model, x, epsilon=0.2, step_size=0.05, steps=20):
    clean = x.detach()
    if epsilon == 0:
        return clean.clone()
    # 干净样本的潜变量作为固定的对抗目标
    latent_clean = model.encode(clean).detach()
    # 每个样本独立在 L∞ 球内随机初始化
    delta = (torch.rand_like(clean) * 2 - 1) * epsilon
    with torch.enable_grad():
        for _ in range(steps):
            u = (clean + delta).detach().requires_grad_(True)
            loss = latent_loss(model.encode(u), latent_clean)
            gradient, = torch.autograd.grad(loss, u)
            # 符号梯度上升，逐维 clamp 到 [-epsilon, epsilon]
            delta = (delta + step_size * gradient.sign()).clamp(-epsilon, epsilon)
            delta = delta.detach()
    return (clean + delta).detach()


# ============================================================
# 4. ARAE 模型
# 与 Adv-DAE 同架构，但对抗目标为潜变量损失，
# 外层损失为 L_rec + gamma * L_latent
# ============================================================
class ARAE(nn.Module):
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
    # 5. ARAE 训练
    #
    # 外层目标：
    # min ||x - f(x_adv)||² + gamma * ||Enc(x_adv) - Enc(x)||²
    #
    # 内层目标（L∞-PGD）：
    # max ||Enc(x_adv) - Enc(x)||²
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
        gamma = getattr(args, "gamma", 1.0)
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma 必须为有限非负数")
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
                # 内层：生成最大化潜变量损失的对抗输入
                attacked = generate_arae_adversarial(self, clean, epsilon=args.epsilon, step_size=args.step_size, steps=args.pgd_steps)
                # 外层：重建原始样本 + 潜变量正则
                latent_clean = self.encode(clean)
                latent_adv = self.encode(attacked)
                reconstruction = self.decoder(latent_adv)
                rec_loss = reconstruction_loss(reconstruction, clean)
                loss = rec_loss + gamma * latent_loss(latent_adv, latent_clean)
                loss.backward()
                optimizer.step()
                total_squared_error += rec_loss.item() * clean.shape[0]
            # 汇总各 batch 的重建 RMSE（与其他模型口径一致）
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_arae_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train ARAE RMSE: {rmse:.6f}", flush=True)
        return optimizer, history
