# VFL 标签推断攻击与防御研究

本仓库用于研究纵向联邦学习（Vertical Federated Learning, VFL）中的标签推断风险与防御方法。项目以 FuChong-cyber 的 [Label Inference Attacks](https://github.com/FuChong-cyber/label-inference-attacks) 为基础，保留其攻击实验框架，并逐步加入防御复现、对比实验和自研防御方法。

> 当前处于实验阶段。已有数值来自单次运行（seed=42），部分实验尚未完成；不同模型结构的结果不能直接用于严格比较。自研防御方法仍在设计阶段，暂未纳入结果表。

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
- **自研方法**：研究与实现中，尚无可报告的实验结果。

## 当前阶段实验结果

数据集为 CIFAR-10 和 CINIC-10，随机种子为 42。主任务准确率取自测试集日志；攻击准确率按各攻击脚本实际统计的数据集记录。

### VFL 主任务测试准确率

| 数据集 | 设置 | 底模 | Top-1 ACC | Top-4 ACC |
|---|---|---|---:|---:|
| CIFAR-10 | 无防御 | ResNet-20 | 81.49% | 97.00% |
| CIFAR-10 | KDk（ε=0.45, k=3） | 预训练 ResNet-18 | 68.51% | 93.86% |
| CINIC-10 | 无防御 | ResNet-20 | 64.31% | 92.57% |
| CINIC-10 | KDk（ε=0.45, k=3） | 预训练 ResNet-18 | 53.30% | 90.17% |

### DLI 直接攻击准确率

| 数据集 | 设置 | 底模 | 训练集上的 DLI 攻击准确率 |
|---|---|---|---:|
| CIFAR-10 | 无防御 | ResNet-20 | 100.00% |
| CIFAR-10 | KDk（ε=0.45, k=3） | 预训练 ResNet-18 | 34.59% |
| CINIC-10 | 无防御 | ResNet-20 | 待补 |
| CINIC-10 | KDk（ε=0.45, k=3） | 预训练 ResNet-18 | 37.09% |

### PMC / AMC 模型补全攻击

| 数据集 | 攻击 | 无防御 Top-1 / Top-4 | KDk Top-1 / Top-4 | 状态 |
|---|---|---:|---:|---|
| CIFAR-10 | PMC | 63.06% / 90.37% | 待补 | 无防御初步结果已记录；KDk 攻击评估待运行 |
| CIFAR-10 | AMC | 待补 | 待补 | AMC 对照和 KDk 攻击评估待完成/核验 |
| CINIC-10 | PMC | 待补 | 待补 | 攻击评估待运行 |
| CINIC-10 | AMC | 待补 | 待补 | 攻击评估待运行 |

**比较限制：**原始 LIA 论文的图像底模为 ResNet-18，但该仓库默认实现使用 ResNet-20。当前无防御记录主要来自默认 ResNet-20，KDk 记录来自预训练 ResNet-18，因此上表数值仅作阶段性记录，不能把差值直接归因于 KDk。严格对比需要用相同底模结构、数据划分、训练参数和随机种子重新运行对照组。DLI 攻击准确率由代码按训练样本计数。PMC/AMC 的表格数值是模型补全脚本在测试集输出的 Top-1/Top-4 攻击准确率；本代码没有独立生成另一组 PMC/AMC ASR 指标。

上述结果为单 seed 的初步结果，尚未进行多 seed 重复实验或统计显著性分析。后续补齐实验后会更新表格。

## 运行与数据

- CIFAR-10：通过项目数据集代码下载或读取本地数据。
- CINIC-10：数据集名称在代码参数中为 `CINIC10L`，示例路径为 `.\data\CINIC10`。
- Windows PowerShell 下的训练及攻击命令见 [`mycmd.txt`](mycmd.txt)。命令包含 seed=42、PMC/AMC/DLI 与 KDk 运行示例。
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
