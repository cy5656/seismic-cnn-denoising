# 轻量级一维残差CNN地震随机噪声压制实验

本项目是《轻量级一维残差CNN地震随机噪声压制实验评价》的配套数值复现材料，包含模型、训练与评价代码、原始实验记录和绘图参考源码。

**核对报告结果**：依次完成环境安装和数据放置，使用随附模型运行第4节的两条评价命令。

**重新训练模型**：完成环境和数据准备后，运行第5节命令。原始训练记录和绘图参考源码的用途见第6节。

## 1. 下载材料与文件结构

本项目的代码、报告对应模型、训练日志和说明文件放在GitHub仓库中；较大的原始数据包放在同一仓库的Releases下载区。课程平台提交Word报告，复现者通过报告附录中的仓库链接获取配套材料。

### 1.1 获取报告对应版本

本报告配套版本为 `v1.0`。请在仓库主页右侧打开 **Releases**，进入 `v1.0`，按以下步骤下载：

1. 下载该版本的 **Source code (zip)** 并解压，进入包含 `README.md` 和 `run_coursework.py` 的文件夹。
2. 在同一版本的 **Assets** 下载 `seismic_data_D17.zip`、`seismic_data_D17r.zip` 和 `SHA256SUMS.txt`。
3. 将两个数据ZIP分别解压到上述项目根目录。压缩包已包含 `data/Forward_RTM/` 层级，合并同名文件夹即可；不要再套一层 `data` 或压缩包名称文件夹。
4. 按第2节安装环境，按第4节运行评价。仅需查阅代码时，无需下载数据包。

`Source code (zip)` 只包含仓库文件，不包含另外上传的两个数据ZIP；复现计算时需要一并下载数据。

可选下载校验：在PowerShell运行 `Get-FileHash .\seismic_data_D17.zip -Algorithm SHA256`，将结果与 `SHA256SUMS.txt` 中相应文件的值比较；另一个ZIP采用相同方法。

### 1.2 解压后的目录


```text
seismic-cnn-denoising/
├── README.md                         本复现说明
├── environment.yml                   数值复现的CPU环境配置
├── run_coursework.py                  统一运行入口
├── data/Forward_RTM/                  从Release解压的数据（不存入代码仓库）
├── src/                              数值复现所用模型、训练和评价代码
├── checkpoints/day12_formal_best.pt   报告对应模型
├── results/
│   ├── logs/                         报告对应的三组原始训练日志
│   └── tables/                       原始学习率比较表及运行后生成的指标表
├── supplementary/
│   ├── original_data_inventory.csv   原实验数据清单
│   └── original_project/
│       ├── src/                      原项目源码参考副本，含绘图代码
│       └── environment.yml           原始Linux环境记录

```

## 2. 安装环境

请先安装 Conda（Miniconda 或 Anaconda 均可），在终端中进入包含 `run_coursework.py` 的项目根目录。以下命令均在该目录执行：

```bash
conda env create -f environment.yml
conda activate deeplearning-final-homework
```

配置版本为Python 3.10.21、PyTorch 2.14.0+cpu、NumPy 2.2.5、SciPy 1.15.3，使用CPU。

## 3. 数据与实验设置

- 数据：D17、D17r各34炮；每炮501道×20000点，小端float32，按道×时间排列，采样间隔0.1 ms，每文件40,080,000字节。
- 划分：编号1—24训练、25—29验证、30—34测试；同编号D17与D17r归入同一集合。
- 固定时窗：1024点；训练、验证、测试分别6000、1000、1000个；样本随机种子依次为20260920、20260921、20260922；目标输入SNR为20 dB。
- 训练：Adam，批量32，学习率0.001、0.01、0.0001，每组15轮；依据验证集MSE选择模型。
- 完整炮集：逐道添加20 dB噪声，D17种子为20260920+20000+编号，D17r为20260920+30000+编号；各处理方法使用相同含噪输入。
- CNN整炮推理：1024点窗、512点步长，Hann权重下限1e-3，加权重叠重建。
- 带通：Butterworth设计阶数4（带通实现阶数8），沿完整20000点地震道执行`sosfiltfilt`；频带为5–60、5–100、2–100 Hz。

将原始数据放到 `data/Forward_RTM/`，保持以下目录层级；D17、D17r的编号均为1—34：

```text
data/Forward_RTM/
├── forward_output_D17_1_model/1source_seismogram.bin
├── ...
├── forward_output_D17_34_model/1source_seismogram.bin
├── forward_output_D17r_1_model/1source_seismogram.bin
├── ...
└── forward_output_D17r_34_model/1source_seismogram.bin
```

程序默认只读使用该目录。若数据存放在其他位置，可在运行命令的同一终端中设置 `SEISMIC_DATA_ROOT`，指向直接包含 `forward_output_*_model` 子目录的位置。

Windows PowerShell示例（将路径替换为实际数据目录）：

```powershell
$env:SEISMIC_DATA_ROOT = "D:\seismic_data\Forward_RTM"
```

Linux或macOS终端示例：

```bash
export SEISMIC_DATA_ROOT="/path/to/Forward_RTM"
```

随附模型位于`checkpoints/day12_formal_best.pt`，为报告采用的学习率0.001、第15轮CNN模型，用于复算报告中的评价结果。

## 4. 使用随附模型复算报告结果

以下流程直接加载随附模型，无需先训练。数值入口生成指标表和计算数组，不自动重绘报告图片。

### 固定时窗

```bash
python run_coursework.py windows
```

计算1000个验证时窗的CNN指标，以及1000个测试时窗的CNN与5–60 Hz带通对照。测试带通沿整道上下文处理，仅在与CNN相同的1024点窗口内评分；窗口外噪声用于构造滤波上下文。

输出位于`results/tables/`：

- `day14_validation_metrics.csv`：验证时窗CNN指标。
- `day19_test_metrics.csv`：测试时窗CNN指标。
- `test_method_comparison_fulltrace.csv`：测试时窗CNN与整道上下文带通对照。

将 `test_method_comparison_fulltrace.csv` 的 `snr_db` 列与下表核对：

| 测试时窗处理方法 | 报告参考SNR（dB） |
|---|---:|
| 含噪输入 | 20.000000 |
| CNN | 19.998248 |
| 5–60 Hz带通（整道上下文） | 9.399700 |

### 完整炮集

```bash
python run_coursework.py full
```

先计算测试10炮的CNN与5–60 Hz结果，再计算验证和测试各10炮的三频带对照，最后生成测试10炮×4种方法的去除成分诊断表。

主要输出：

- `results/full_gather_comparison/test/metrics_by_gather.csv`与`metrics_summary.csv`。
- `results/bandpass_sensitivity/metrics_summary.csv`。
- `results/bandpass_sensitivity/validation/metrics_by_gather.csv`与`test/metrics_by_gather.csv`。
- `results/tables/test_removed_noise_diagnostics.csv`（40行）。

同时保存NPY计算数组及JSON数据来源记录。首次运行请预留至少10 GiB可用磁盘空间。已有完整频带结果仅在数据、模型和数组指纹一致时复用；更换数据或修改计算设置后，应先移走旧结果目录，再重新运行。

将 `results/bandpass_sensitivity/metrics_summary.csv` 中 `split` 为 `test` 的各方法 `snr_db` 与下表核对：

| 完整测试炮集处理方法 | 报告参考SNR（dB） |
|---|---:|
| CNN | 20.123515 |
| 5–60 Hz带通 | 9.059257 |
| 5–100 Hz带通 | 28.675251 |
| 2–100 Hz带通 | 27.623016 |

以上数值用于对照报告第3、4章；不同运行环境可能带来末位浮点差异。

总体指标由全部评分样本的信号能量与误差平方和计算。固定时窗与完整炮集采用不同的加噪、评分范围和拼接方式。

诊断表中，Q为去除成分与已知加入噪声的能量比，C为两者的余弦相似度，R为两者差异相对于已知噪声的RMSE。去除成分为`noisy − output`，可能包含有效信号；Q不代表噪声去除率。

## 5. 从头训练

```bash
python run_coursework.py retrain
```

程序新建`retraining/`工作目录，依次训练三组学习率并生成比较表，不覆盖随附模型。目录已存在时，需使用新的目录名：

```bash
python run_coursework.py retrain --work-dir retraining_run2
```

工作目录内的输出：

- `checkpoints/`：三组学习率的最佳与最新检查点。
- `results/logs/`：三份逐轮训练/验证损失CSV。
- `results/tables/learning_rate_comparison.csv`：按最佳验证MSE排序的学习率比较表。

从头训练存在与原报告不同的学习率排序，不能保证得到相同权重。复算报告评价数值应使用随附模型；新训练模型按本次验证集结果比较。


## 6. 原始实验记录与绘图参考源码

### 报告对应的训练记录

| 文件 | 内容 |
|---|---|
| `results/logs/day12_formal_training.csv` | 学习率0.001的训练与验证损失 |
| `results/logs/lr_0p01_training.csv` | 学习率0.01的训练与验证损失 |
| `results/logs/lr_0p0001_training.csv` | 学习率0.0001的训练与验证损失 |
| `results/tables/learning_rate_comparison.csv` | 三组学习率的最佳验证结果比较 |

原始记录与对应模型随 `v1.0` 固定发布。每份日志包含15轮记录。使用 `epoch`、`train_mse` 和 `val_mse` 列可核对或绘制报告对应的训练曲线；比较表记录模型选择结果。这些文件是原始实验记录，第5节重新训练生成的记录位于独立工作目录中。

### 原始源码和环境记录

`supplementary/original_project/src/` 保存原项目源码参考副本，包括绘图、模型、训练与评价模块。其中 `plot_*.py`、`export_experiment_figures_hd.py` 提供绘图代码，`shot_display.py` 定义统一炮集显示参数。

数值复现请使用项目根目录的 `environment.yml`、`src/` 和 `run_coursework.py`。参考副本保留原实验路径和历史结果依赖；若使用其中的绘图程序，需要调整输入路径、准备相应计算结果，并安装脚本所需的 Matplotlib、Pillow 等绘图依赖。请勿用参考副本覆盖当前数值复现代码。

`supplementary/original_project/environment.yml` 是原始Linux环境记录，仅供查询实验环境；安装数值复现环境时使用项目根目录的配置文件。

`supplementary/original_data_inventory.csv` 为原实验数据清单，记录炮集编号、原始位置、文件大小和数据形状。
