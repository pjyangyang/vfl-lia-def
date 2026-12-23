# VFL 标签推断攻击与防御研究

本仓库用于研究纵向联邦学习（Vertical Federated Learning, VFL）中的标签推断风险与防御方法。项目以 FuChong-cyber 的 [Label Inference Attacks](https://github.com/FuChong-cyber/label-inference-attacks) 为基础，保留其攻击实验框架，并逐步加入防御复现、对比实验和自研防御方法。

> 当前处于实验阶段。已有数值来自单次运行（seed=42），部分实验尚未完成；不同模型结构或 Teacher 配置的结果不能直接用于严格比较。Teacher 协议刚统一为 ResNet-50 随机初始化训练 100 epoch，旧 L-v2 结果来自另一套 Teacher 配置，必须重跑后才能与 L-v1 对比。

## 研究目标

- 在 VFL 场景下复现并评估标签推断攻击。
- 复现已有防御方法，当前接入的基线方法为 KDk（Knowledge Distillation with k-anonymity）。
- 在统一的数据划分、模型结构和评价方式下比较防御效果与主任务效用。
- 在已有方法分析的基础上设计并评估新的标签保护方法。

## 攻击与防御

基础代码包含以下标签推断攻击实验：

- **PMC**：被动模型补全攻击（Passive Model Completion）。
- **AMC**：主动模型补全攻击（Active Model Completion）。
- **DLI**：直接标签推断攻击（Direct Label Inference）。

当前防御实现：

- **KDk**：使用 teacher 生成软标签，并对高置信度候选标签进行 k 匿名处理。图像数据配置采用 ResNet-50 teacher；VFL 主模型使用 ResNet-18 底模。运行参数和命令见 [`mycmd.txt`](mycmd.txt)。
- **L-v1（RA-KAD 风格）**：按 Teacher margin 自适应确定候选数和 ε；候选集合取 Teacher Top-k，不保证包含真实类别，候选内先归一化 Teacher 概率，再与均匀分布混合。代码、命令和软标签缓存均使用 L-v1 独立命名。
- **L-v2（原 L 模块）**：由 Teacher 输出的 Top-1 与 Top-2 概率差定义 margin，并按 margin 自适应选择候选类别数和软化强度。当前配置为 `k_min=2`、`k_max=6`、`epsilon_min=0.1`、`epsilon_max=0.45`；真值类别包含在候选集合中，剩余概率按 Teacher 在其他候选类别上的归一化概率分配。代码、命令和软标签缓存均使用 L-v2 独立命名。
- **统一 Teacher 协议**：KDk、L-v1 和 L-v2 共用同一份按数据集、视图和 seed 缓存的独立 B-only ResNet-50 Teacher。Teacher 从随机初始化训练 100 epoch，batch size 32，SGD（lr=0.1、momentum=0.9、weight decay=5e-4）、MultiStepLR milestones `[50, 85]`；固定 seed=42，从训练集划出 2,000 个样本用于选最佳 epoch。模型输入为 B 方右半幅 `image[:, :, :, half:32]`，Teacher 不与 VFL 底模共享权重。首次运行某种防御时自动训练并保存 Teacher，后续方法复用该 checkpoint。详细命令见 [`mycmd.txt`](mycmd.txt)。

## 当前阶段实验结果

以下数值是旧实验日志（seed=42），Teacher 尚未使用上方统一协议；表格仅作历史记录，不能作为新版 L-v1/L-v2 的公平对照。ACC 为 VFL 主任务测试集准确率；PMC/AMC 的 ASR 列记录模型补全攻击在测试集上的 Top-k 标签推断准确率；DLI 按 NoTopModel 日志记录。

| 数据集 | 攻击 | 指标 | 无防御 | KDk | L-v2(k=2–6, ε=0.1–0.45) |
|---|---|---:|---:|---:|---:|
| CIFAR-10 | PMC | Top-1 ACC | 81.49% | 69.36% | 70.11% |
| CIFAR-10 | PMC | Top-4 ACC | 97.00% | 94.80% | 95.35% |
| CIFAR-10 | PMC | Top-1 ASR | 63.06% | 37.08% | 35.12% |
| CIFAR-10 | PMC | Top-4 ASR | 90.37% | 76.92% | 75.02% |
| CIFAR-10 | AMC | Top-1 ACC | 75.03% | 63.34% | 67.23% |
| CIFAR-10 | AMC | Top-4 ACC | 95.11% | 93.14% | 94.56% |
| CIFAR-10 | AMC | Top-1 ASR | 10.00%* | 10.00%* | 10.00%* |
| CIFAR-10 | AMC | Top-4 ASR | 40.00%* | 40.00%* | 40.00%* |
| CIFAR-10 | DLI | ASR | 100.00% | 36.26% | 40.43% |
| CINIC-10L | PMC | Top-1 ACC | 64.31% | 60.35% | 待补 |
| CINIC-10L | PMC | Top-4 ACC | 92.57% | 92.52% | 待补 |
| CINIC-10L | PMC | Top-1 ASR | 48.07% | 37.15% | 待补 |
| CINIC-10L | PMC | Top-4 ASR | 84.53% | 77.37% | 待补 |
| CINIC-10L | AMC | Top-1 ACC | 58.74% | 待补 | 54.10% |
| CINIC-10L | AMC | Top-4 ACC | 90.10% | 待补 | 91.04% |
| CINIC-10L | AMC | Top-1 ASR | 10.00%* | 待补 | 10.00%* |
| CINIC-10L | AMC | Top-4 ASR | 40.00%* | 待补 | 40.00%* |
| CINIC-10L | DLI | ASR | 100.00% | 38.63% | 44.83% |

### 结果说明

- PMC 的 ACC 使用正常优化器底模，AMC 的 ACC 使用恶意优化器底模。表中 L-v2 数值来自旧的预训练 Teacher 配置，需要按新版统一协议重跑；CINIC-10L L-v2 PMC 日志尚未找到。
- `*` 表示攻击模型补全结果恰好为 10 类任务随机猜测水平（Top-1 10%、Top-4 40%），对应日志中的训练损失也基本停留在随机水平，暂不应据此声称防御效果。
- 表中 KDk 的 CINIC-10L AMC ResNet-20 结果缺失；仓库里有 ResNet-18 KDk AMC 结果，但未混入此表。KDk PMC 使用 ε=0.45、k=3；KDk AMC 的既有配置使用 ε=0.50、k=3。L 模块按 margin 自适应，ε 范围为 0.1–0.45。
- 当前是单次运行（seed=42），尚未做多 seed 重复或显著性分析。模型补全脚本没有单独定义第二套 ASR，表里的 ASR 是其测试集 Top-k 推断准确率。

## 运行与数据

- CIFAR-10：通过项目数据集代码下载或读取本地数据。
- CINIC-10：数据集名称在代码参数中为 `CINIC10L`，示例路径为 `.\data\CINIC10`。
- Windows PowerShell 下的训练及攻击命令见 [`mycmd.txt`](mycmd.txt)。命令包含 seed=42、PMC/AMC/DLI、KDk 和 L 模块运行示例。
- 数据集、模型权重、软标签缓存和实验输出不应提交到 GitHub；仓库 `.gitignore` 已忽略本地 `data/` 和 `results/`。

## 环境与复现说明

项目基于 PyTorch 实现。原始仓库面向较早版本的 Python/PyTorch；本分支对部分接口做了兼容性修改。建议使用独立环境，并根据显卡和已安装的 PyTorch/CUDA 版本配置依赖。训练命令中的模型结构、学习率、batch size 等参数应与要复现的论文设置保持一致；如因显存不足调整 batch size，请在实验记录中注明。

## 项目来源与引用

本项目扩展自以下工作，使用或修改其代码时请遵循原项目许可并引用相关论文：

1. Chong Fu et al., [Label Inference Attacks Against Vertical Federated Learning](https://www.usenix.org/conference/usenixsecurity22/presentation/fu-chong), USENIX Security 2022.
2. Marco Arazzi et al., [A Defense Mechanism Against Label Inference Attacks in Vertical Federated Learning](https://doi.org/10.1016/j.neucom.2025.129476), Neurocomputing, 2025.
3. L. N. Darlow et al., [CINIC-10 Is Not ImageNet or CIFAR-10](https://arxiv.org/abs/1810.03505), 2018.

原项目关于 `keep_predict_loss` 的梯度传递说明见下图：

![keep_predict_loss gradient derivation](illustration_keep_predict_loss.png)
