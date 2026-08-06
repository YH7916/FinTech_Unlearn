# 实验运行说明

本仓库的正式实验入口是 `run_experiment.py`。它基于现有 `dataset.py`、`model.py`、`unlearn.py`、`metrics.py` 和 `utils.py`，完成以下流程：

1. 训练或加载原始分类模型；
2. 构造 forget / retain 数据划分；
3. 运行 Amnesiac Unlearning；
4. 运行 Bad Teacher / Blindspot Unlearning；
5. 运行 Retain-Aware Bad Teacher；
6. 输出 Forget Acc、Retain Acc、MIA、ZRF；
7. 保存 `unlearning_results.csv`、`fig_accuracy_comparison.png`、`fig_privacy_metrics.png`。

## 环境

当前本机已验证：

- Python: `E:\Program Files\python\python.exe`
- GPU: `NVIDIA GeForce RTX 4060 Laptop GPU`
- torch: `2.8.0+cu126`
- torchvision: `0.23.0+cu126`
- CUDA available: `True`

如果换环境，先安装：

```powershell
python -m pip install -r requirements.txt
```

有 NVIDIA GPU 时，建议安装 CUDA 版 torch/torchvision。当前本机使用过的安装方式是：

```powershell
python -m pip install --force-reinstall torch==2.8.0+cu126 torchvision==0.23.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```

如果官方 PyTorch 源下载过慢，可以先下载 wheel 到本地，再用：

```powershell
python -m pip install --force-reinstall --no-deps .\wheels\torch-2.8.0+cu126-cp313-cp313-win_amd64.whl .\wheels\torchvision-0.23.0+cu126-cp313-cp313-win_amd64.whl
```

## 本地流程验证

下面命令使用随机小数据和 TinyCNN，只验证代码链路，不作为报告正式结果：

```powershell
python run_experiment.py --synthetic --quick --skip-gold --out-dir outputs\smoke --force-retrain
```

我已在本机验证该命令可以跑通，并能生成结果 CSV 和两张图。

GPU 链路验证命令：

```powershell
python run_experiment.py --synthetic --quick --skip-gold --out-dir outputs\gpu_smoke --force-retrain
```

本机验证输出包含 `device=cuda`。

## 正式实验

有 GPU 时推荐运行：

```powershell
python run_experiment.py --pretrained --out-dir outputs\full --batch-size 256 --base-epochs 5 --gold-epochs 5 --amnesiac-epochs 3 --badteacher-epochs 1 --force-retrain
```

如果只想先跳过 Gold Model 节省时间：

```powershell
python run_experiment.py --pretrained --skip-gold --out-dir outputs\full_no_gold --batch-size 256 --base-epochs 5 --amnesiac-epochs 3 --badteacher-epochs 1 --force-retrain
```

当前机器已能识别 RTX 4060 并使用 CUDA。完整实验的主要外部依赖是 CIFAR-100 数据集下载；如果官方源下载不稳定，可以先手动准备 `data\cifar-100-python.tar.gz`，再运行上面的正式实验命令。

## 当前可用于汇报的中等规模结果

已保存到 `results/medium_no_gold/`。

运行命令：

```powershell
python run_experiment.py --skip-gold --out-dir outputs\medium_no_gold --batch-size 128 --base-epochs 3 --amnesiac-epochs 2 --badteacher-epochs 1 --max-forget-train 500 --max-retain-train 5000 --max-forget-valid 100 --max-retain-valid 2000 --force-retrain
```

核心结果：

| Method | Forget Acc ↓ | Retain Acc ↑ | MIA ↓ | ZRF ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original | 78.00 | 15.07 | 0.000 | 0.494 |
| Amnesiac | 3.00 | 24.04 | 0.012 | 0.700 |
| Bad Teacher | 68.00 | 15.92 | 0.000 | 0.762 |
| Bad Teacher + Retain (Ours) | 56.00 | 20.31 | 0.000 | 0.734 |

当前汇报重点建议放在 `Bad Teacher` 与 `Bad Teacher + Retain (Ours)` 的对比：加入 retain-set 约束后，Forget Acc 从 `68.00%` 降到 `56.00%`，Retain Acc 从 `15.92%` 提升到 `20.31%`，说明改进方法在增强目标类遗忘的同时，也更好地保留了非遗忘知识。

## 当前主结果：完整 no-gold 实验

已保存到 `results/full_no_gold/`。

运行命令：

```powershell
python run_experiment.py --skip-gold --out-dir outputs\full_no_gold --batch-size 256 --base-epochs 5 --amnesiac-epochs 3 --badteacher-epochs 1 --force-retrain
```

核心结果：

| Method | Forget Acc ↓ | Retain Acc ↑ | MIA ↓ | ZRF ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original | 55.00 | 47.14 | 1.000 | 0.492 |
| Amnesiac | 7.00 | 60.02 | 1.000 | 0.628 |
| Bad Teacher | 22.00 | 47.67 | 1.000 | 0.745 |
| Bad Teacher + Retain (Ours) | 23.00 | 54.25 | 1.000 | 0.702 |

该结果更适合作为汇报主结果：`Bad Teacher + Retain (Ours)` 与 `Bad Teacher` 保持接近的遗忘效果，Forget Acc 分别为 `23.00%` 和 `22.00%`；同时 Retain Acc 从 `47.67%` 提升到 `54.25%`。因此这版结果应表述为“在基本维持遗忘效果的同时提升非遗忘知识保留能力”，不要表述为“遗忘更强”。

## 补全实验：Gold-1 与 lambda 消融

已保存到 `results/full_complete_gold1/`。这版补齐了 Gold Model 对照、`lambda = 0.5 / 1 / 2` 消融，并将 MIA 从单一熵特征升级为多特征攻击器。为控制运行时间，本次 Gold Model 训练 `1` 个 epoch，因此它是可运行参照点，不是充分训练后的最终上界。

运行命令：

```powershell
python run_experiment.py --out-dir outputs\full_complete_gold1 --batch-size 256 --base-epochs 5 --gold-epochs 1 --amnesiac-epochs 1 --badteacher-epochs 1 --retain-ce-weights 0.5 1 2 --mia-max-samples 1000
```

核心结果：

| Method | Forget Acc ↓ | Retain Acc ↑ | MIA ↓ | ZRF ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original | 55.00 | 47.14 | 0.716 | 0.549 |
| Gold | 0.00 | 22.51 | 0.442 | 0.733 |
| Amnesiac | 15.00 | 56.94 | 0.156 | 0.679 |
| Bad Teacher | 27.00 | 47.51 | 0.616 | 0.769 |
| Bad Teacher + Retain lambda=0.5 | 31.00 | 51.93 | 0.396 | 0.745 |
| Bad Teacher + Retain lambda=1 | 28.00 | 54.54 | 0.400 | 0.720 |
| Bad Teacher + Retain lambda=2 | 35.00 | 55.76 | 0.388 | 0.680 |

当前推荐把 `lambda=1` 作为 retain-aware 主设置：相比 Bad Teacher，Forget Acc 基本接近（`28.00%` vs `27.00%`），Retain Acc 从 `47.51%` 提升到 `54.54%`，MIA 从 `0.616` 降到 `0.400`。`lambda=2` 的 Retain Acc 更高，但 Forget Acc 升到 `35.00%`，遗忘更保守。

## Entanglement-Aware Gradient-Projected Bad Teacher

新增 `--run-ea-gpbt` 后，实验会在现有 baseline 后追加 EA-GPBT：

1. 使用原模型倒数第二层特征，计算 retain 样本与 forget 集的最大余弦相似度；
2. 选择最相似的 retain 子集作为重点保护集；
3. 分别计算 forget 和 related-retain 梯度；
4. 当两者冲突时，将 forget 梯度投影到 retain 梯度的正交方向；
5. 对两个梯度分别归一化后更新，减少对固定全局 lambda 的依赖。

推荐先运行 synthetic smoke test：

```powershell
python run_experiment.py --synthetic --quick --skip-gold --run-ea-gpbt --out-dir outputs\ea_smoke
```

正式运行示例：

```powershell
python run_experiment.py --out-dir outputs\ea_gpbt_seed42 --batch-size 256 --base-epochs 5 --gold-epochs 5 --amnesiac-epochs 3 --badteacher-epochs 1 --run-ea-gpbt --related-retain-ratio 0.3 --seed 42
```

EA-GPBT 会额外保存 `ea_gpbt.pt`，并在 `unlearning_results.csv` 中写入 `EA-GPBT (ours)`；特征筛选统计会写入 `experiment_meta.json`。当前实现默认以 retain 训练集的 30% 作为候选重点保护集，建议后续用 `0.1/0.3/0.5` 做比例消融。

## 最终完整实验：Gold-5、full MIA 与 EA-GPBT

已保存到 `results/full_complete_gold5_fullmia/`。这版作为当前最终主结果：Gold Model 训练 `5` 个 epoch，Amnesiac 训练 `3` 个 epoch，MIA 使用完整样本评估（`--mia-max-samples 0`），包含 `lambda = 0.5 / 1 / 2` 消融，并补充最新 EA-GPBT 改进方案。

运行命令：

```powershell
python run_experiment.py --out-dir outputs\full_complete_gold5_fullmia --batch-size 256 --base-epochs 5 --gold-epochs 5 --amnesiac-epochs 3 --badteacher-epochs 1 --retain-ce-weights 0.5 1 2 --mia-max-samples 0
```

EA-GPBT 补跑命令（复用已有 baseline CSV 和 base checkpoint，不重复训练已完成方法）：

```powershell
python run_experiment.py --out-dir outputs\full_complete_gold5_fullmia --batch-size 256 --base-epochs 5 --gold-epochs 5 --amnesiac-epochs 3 --badteacher-epochs 1 --retain-ce-weights 0.5 1 2 --mia-max-samples 0 --only-ea-gpbt --baseline-results results\full_complete_gold5_fullmia\unlearning_results.csv --related-retain-ratio 0.3 --force-ea-gpbt
```

核心结果：

| Method | Forget Acc ↓ | Retain Acc ↑ | MIA ↓ | ZRF ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original | 55.00 | 47.14 | 0.622 | 0.549 |
| Gold | 0.00 | 55.59 | 0.002 | 0.586 |
| Amnesiac | 7.00 | 60.03 | 0.098 | 0.682 |
| Bad Teacher | 25.00 | 47.69 | 0.328 | 0.774 |
| Bad Teacher + Retain lambda=0.5 | 25.00 | 52.69 | 0.390 | 0.760 |
| Bad Teacher + Retain lambda=1 | 23.00 | 53.83 | 0.316 | 0.722 |
| Bad Teacher + Retain lambda=2 | 36.00 | 54.64 | 0.392 | 0.682 |
| EA-GPBT (ours) | 6.00 | 47.75 | 0.042 | 0.864 |

当前最终结论分两层：

1. `Bad Teacher + Retain lambda=1` 是 retain-aware 方法中最平衡的一版。相比标准 Bad Teacher，Forget Acc 从 `25.00%` 降到 `23.00%`，Retain Acc 从 `47.69%` 提升到 `53.83%`，MIA 从 `0.328` 降到 `0.316`。说明 retain 真实标签约束可以在增强目标类遗忘的同时，提高非遗忘知识保留能力，并略微降低成员信息残留。
2. EA-GPBT 是更激进的隐私/遗忘方案。它取得 Forget Acc `6.00%`、MIA `0.042`、ZRF `0.864`，在近似逆学习方法中遗忘和隐私指标最好；但 Retain Acc 为 `47.75%`，低于 `lambda=1` 的 `53.83%`。因此报告中应把它定位为“更强遗忘、更强隐私，但保留性能收益有限”的新改进方案，而不是单纯替代 `lambda=1`。

