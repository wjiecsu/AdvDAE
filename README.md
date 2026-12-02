# Adv-DAE 实验代码

本项目用于评估 Adv-DAE 及多种自编码器在工业过程数据和图像数据上的重构性能与抗噪能力。

## 1. 实验内容

- **工业数据对比实验**：比较 Adv-DAE、DAE、AE、VAE、ARAE、AAE、SAE、CAE、SDAE、MaskAE 和 DiffusionAE 等模型。
- **消融实验**：比较不同对抗扰动生成方式对模型性能的影响。
- **图像数据实验**：在 Fashion-MNIST 和 CIFAR-10 上进行重构及噪声鲁棒性测试。

## 2. 数据集

| 数据集 | 用途 | 数据格式及默认设置 |
|---|---|---|
| TEP（Tennessee Eastman Process） | 工业过程传感器数据去噪 | 使用合并后的 `d00_te` 与 `d00` 数据，CSV 无表头；默认训练 960 条、测试 500 条 |
| AEP（铝电解过程数据） | 铝电解过程传感器数据去噪 | CSV 无表头；默认训练 1000 条、测试 432 条 |
| Fashion-MNIST | 灰度图像重构与去噪 | 由数据加载程序读取；默认使用 5000 张训练图像、500 张测试图像 |
| CIFAR-10 | 彩色图像重构与去噪 | 由数据加载程序读取；默认使用 5000 张训练图像、500 张测试图像 |

工业数据通过 `--dataroot` 指定。图像数据通过 `--dataroot` 指定数据目录，默认目录为 `./imagedata`。请根据项目中的 `data.py` 数据加载实现准备数据。

## 3. 运行环境

建议使用 Python 3.9 或更高版本，并安装项目所需依赖：

```bash
pip install numpy matplotlib torch torchvision
```

请确保项目中的模型文件（如 `AdvDAE.py`、`DAE.py`、`evaluation.py`、`data.py` 等）与运行脚本位于正确的导入路径下。

## 4. 运行示例

在项目根目录打开终端，按需运行以下命令。

### 4.1 TEP 数据集：模型对比实验

```bash
python compareTEP.py --dataroot TEP.csv --device cuda
```

### 4.2 TEP 数据集：消融实验

```bash
python compareAblation.py --dataroot TEP.csv --device cuda
```

### 4.3 AEP 数据集：模型对比实验

```bash
python "compareAEP(2).py" --dataroot TrainingData.csv --device cuda
```

### 4.4 Fashion-MNIST：五种传感器式噪声实验

```bash
python compareImage1-0.py --dataset fashion_mnist --dataroot ./imagedata --device cuda
```

### 4.5 CIFAR-10：五种传感器式噪声实验

```bash
python compareImage1.py --dataset cifar10 --dataroot ./imagedata --device cuda
```

### 4.6 Fashion-MNIST：常见图像噪声实验

```bash
python compareImage2-0.py --dataset fashion_mnist --dataroot ./imagedata --device cuda
```

### 4.7 CIFAR-10：常见图像噪声实验

```bash
python compareImage2.py --dataset cifar10 --dataroot ./imagedata --device cuda
```

如果没有可用 GPU，将命令中的 `--device cuda` 改为 `--device cpu`，或省略该参数以自动选择设备。

## 5. 噪声实验

工业数据和图像实验中的第一组噪声测试包括：

- **Bias**：固定正向偏移；
- **Drift**：固定负向偏移；
- **Spike**：尖峰干扰；
- **Stuck**：变量值固定；
- **Erratic**：随机扰动。

第二组图像实验使用 Gaussian、Speckle、Rayleigh、Gamma 和 Poisson 五种常见图像噪声。

程序分别开展噪声强度实验和噪声数量实验，并在指定噪声条件下汇总各模型的结果。具体噪声生成方式以对应脚本实现为准。

## 6. 结果保存

实验结果默认保存在 `results/` 目录下，按数据集和实验类型分类。主要结果包括：

- `*.png`、`*.pdf`：噪声鲁棒性对比曲线；
- `*.csv`：模型指标、噪声实验结果及统计数据；
- `*.json`：训练记录、评价指标和实验汇总结果。

多数对比脚本默认使用 5 个随机种子（40、42、43、44、46），并统计均值和标准差。可通过 `--seeds` 指定其他随机种子，例如：

```bash
python compareTEP.py --dataroot TEP.csv --seeds 1 2 3 4 5 --device cuda
```

## 7. 注意事项

1. 运行前请确认数据文件路径正确，且 CSV 格式符合对应数据加载程序的要求。
2. 工业数据 CSV 文件应为无表头格式。
3. 图像数据请放在 `--dataroot` 指定的目录中，并确保 `data.py` 能够正确读取。
4. 各脚本的默认训练轮数、学习率和数据划分可能不同；如需调整，请以对应脚本的命令行参数为准。
