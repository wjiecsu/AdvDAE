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
# 2. SDAE 模型（堆叠去噪自编码器）
# 先逐层贪心预训练（每层作为单层去噪自编码器），再整体微调。
# 与 DAE 同架构，区别在于加入逐层预训练初始化。
# ============================================================
class SDAE(nn.Module):
    def __init__(self, input_dim, dataset="alu"):
        super().__init__()
        supported = {"tep", "alu", "mnist", "fashion_mnist", "cifar10", "custom"}
        if dataset not in supported:
            raise ValueError(f"不支持的数据集名称：{dataset}")
        if input_dim <= 0:
            raise ValueError("input_dim 必须大于 0")
        hidden_dims = {"tep": [32, 16], "alu": [5, 3]}.get(dataset, [512, 256, 128])
        self.config = {"input_dim": input_dim, "dataset": dataset}
        self.hidden_dims = hidden_dims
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
    # 3. 逐层贪心预训练：每层训练一个单层去噪自编码器，
    #    并把编码权重复制到主编码器对应 Linear 层。
    # ========================================================
    def _greedy_pretrain(self, data, args, noise_std, pretrain_epochs, device):
        current = data
        linear_indices = list(range(0, len(self.encoder), 2))
        for layer_idx, target_dim in enumerate(self.hidden_dims):
            in_dim = current.shape[1]
            layer_encoder = nn.Linear(in_dim, target_dim).to(device)
            layer_decoder = nn.Linear(target_dim, in_dim).to(device)
            optimizer = torch.optim.Adam(list(layer_encoder.parameters()) + list(layer_decoder.parameters()), lr=args.lr)
            loader = DataLoader(TensorDataset(current.detach()), batch_size=args.batch_size, shuffle=True)
            for _ in range(pretrain_epochs):
                for (batch,) in loader:
                    batch = batch.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    noisy = batch + noise_std * torch.randn_like(batch)
                    h = torch.sigmoid(layer_encoder(noisy))
                    reconstruction = layer_decoder(h)
                    loss = reconstruction_loss(reconstruction, batch)
                    loss.backward()
                    optimizer.step()
            # 复制编码权重到主编码器
            self.encoder[linear_indices[layer_idx]].weight.data.copy_(layer_encoder.weight.data)
            self.encoder[linear_indices[layer_idx]].bias.data.copy_(layer_encoder.bias.data)
            # 用干净特征计算下一层的输入表示
            with torch.no_grad():
                current = torch.sigmoid(layer_encoder(current))

    # ========================================================
    # 4. 微调：整体作为去噪自编码器训练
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
        noise_std = getattr(args, "noise_std", args.epsilon)
        pretrain_epochs = getattr(args, "sdae_pretrain_epochs", 50)
        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError("noise_std 必须为有限非负数")
        if not isinstance(pretrain_epochs, int) or pretrain_epochs < 0:
            raise ValueError("sdae_pretrain_epochs 必须为非负整数")
        device = next(self.parameters()).device
        train_tensor = torch.from_numpy(train_data).to(device)
        if pretrain_epochs > 0:
            self._greedy_pretrain(train_tensor, args, noise_std, pretrain_epochs, device)
        loader = DataLoader(TensorDataset(train_tensor), batch_size=args.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.parameters(), lr=args.lr)
        history = []
        for epoch in range(1, args.epochs + 1):
            self.train()
            total_squared_error = 0.0
            for (clean,) in loader:
                clean = clean.to(device)
                optimizer.zero_grad(set_to_none=True)
                noisy = clean + noise_std * torch.randn_like(clean)
                reconstruction = self(noisy)
                loss = reconstruction_loss(reconstruction, clean)
                loss.backward()
                optimizer.step()
                total_squared_error += loss.item() * clean.shape[0]
            rmse = float(np.sqrt(total_squared_error / (train_data.shape[0] * train_data.shape[1])))
            history.append({"epoch": epoch, "train_sdae_rmse": rmse})
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] Train SDAE RMSE: {rmse:.6f}", flush=True)
        return optimizer, history
