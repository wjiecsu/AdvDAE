import numpy as np
import torch


def reconstruct(model, data, batch_size, device):
    """对归一化数据执行重建和潜变量提取。测试阶段不执行 PGD。参数：model 已加载权重的 AdvDAE 模型；imagedata [N,D] 归一化数据；batch_size 测试批量大小；device 运行设备，与模型所在设备一致。返回：reconstruction [N,D] 归一化重建结果；latent [N,latent_dim] 潜变量。"""
    data = np.asarray(data, dtype=np.float32)
    if (data.ndim != 2 or data.size == 0 or not np.isfinite(data).all()):
        raise ValueError("测试数据必须为非空、有限数值的二维 [N,D] 数组")
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")
    model.eval()
    reconstructions = []
    latent_features = []
    with torch.inference_mode():
        for start in range(0, len(data), batch_size):
            batch = torch.from_numpy(data[start:start + batch_size]).to(device)
            latent = model.encode(batch)
            reconstruction = model.decoder(latent)
            reconstructions.append(reconstruction.cpu().numpy())
            latent_features.append(latent.cpu().numpy())
    return (np.concatenate(reconstructions, axis=0), np.concatenate(latent_features, axis=0))


def calculate_rmse(reconstruction_normalized, test_normalized, test_raw, scaler):
    """计算测试集 RMSE，并将重建结果恢复到原始量纲。整体 RMSE：在归一化空间，对所有样本和特征计算。逐变量 RMSE：分别在归一化空间和原始量纲下计算。返回：reconstruction_raw [N,D] 原始量纲重建结果；metrics 测试指标字典。"""
    prediction = np.asarray(reconstruction_normalized, dtype=np.float64)
    target = np.asarray(test_normalized, dtype=np.float64)
    raw_target = np.asarray(test_raw, dtype=np.float64)
    if prediction.ndim != 2 or prediction.size == 0:
        raise ValueError("重建结果必须为非空二维 [N,D] 数组")
    if (prediction.shape != target.shape or prediction.shape != raw_target.shape):
        raise ValueError("重建结果、归一化测试集和原始测试集的形状必须一致")
    if not all(np.isfinite(array).all() for array in (prediction, target, raw_target)):
        raise ValueError("重建结果或测试数据包含 NaN/Inf")
    minimum = np.asarray(scaler["minimum"], dtype=np.float64)
    scale = np.asarray(scaler["scale"], dtype=np.float64)
    feature_dim = prediction.shape[1]
    if (minimum.shape != (feature_dim,) or scale.shape != (feature_dim,)):
        raise ValueError("归一化参数的维度与特征数不一致")
    if (not np.isfinite(minimum).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("归一化参数无效，scale 必须为有限正数")
    # 恢复原始量纲
    reconstruction_raw = prediction * scale + minimum
    error_normalized = prediction - target
    error_raw = reconstruction_raw - raw_target
    # 所有样本、所有变量的整体归一化 RMSE / MSE
    squared_error_normalized = error_normalized ** 2
    squared_error_raw = error_raw ** 2
    overall_mse = float(np.mean(squared_error_normalized))
    overall_rmse = float(np.sqrt(overall_mse))
    # 每列分别计算 RMSE / MSE
    per_feature_mse_normalized = np.mean(squared_error_normalized, axis=0)
    per_feature_mse_raw = np.mean(squared_error_raw, axis=0)
    per_feature_normalized = np.sqrt(per_feature_mse_normalized)
    per_feature_raw = np.sqrt(per_feature_mse_raw)
    metrics = {
        "test_rmse_normalized": overall_rmse,
        "test_mse_normalized": overall_mse,
        "test_rmse_per_feature_normalized": per_feature_normalized.tolist(),
        "test_rmse_per_feature_raw": per_feature_raw.tolist(),
        "test_mse_per_feature_normalized": per_feature_mse_normalized.tolist(),
        "test_mse_per_feature_raw": per_feature_mse_raw.tolist(),
    }
    return reconstruction_raw, metrics


def calculate_mse(prediction, target):
    """计算逐元素均方误差（MSE），对所有样本和特征取平均。返回标量 float。"""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return float(np.mean((prediction - target) ** 2))
