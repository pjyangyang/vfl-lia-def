# VFL 标签推断攻防实验结果汇总表

> **统一实验设置**：Bottom Model = `ResNet-20`，`batch_size=32`，`lr=0.1`，`epochs=100`（`stone1=50, stone2=85`），`half=16`，`seed=42`；Model Completion：`n_labeled=40`，`epochs=25`，`batch_size=16`，`lr=2e-3`，`val_iteration=1024`，`manualSeed=42`。
>
> **指标说明**：
> * `Top-1 / Top-4 ACC`：VFL 主任务在**测试集**上的分类准确率；
> * `Top-1 / Top-4 ASR`：Model Completion 标签推断攻击成功率，格式记为 **`训练集 ASR / 测试集 ASR`**（原论文 USENIX Security '22 以训练集 ASR 为主、同时报告测试集泛化 ASR）；
> * `DLI ASR`：无 Top Model 场景下的直接标签推断准确率。

| 数据集 | 攻击 | 指标 | 无防御（实测 `seed=42`） | 论文参考值（Fu et al., USENIX '22） | KDk | L-v1 | L-v2 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **CIFAR10** | **PMC** | Top-1 ACC | **81.41%** | 82.80% | 待运行 | 待运行 | 待运行 |
| | | Top-4 ACC | **96.52%** | — | 待运行 | 待运行 | 待运行 |
| | | Top-1 ASR | **83.71% / 64.30%** | 80.24% / 62.99% | 待运行 | 待运行 | 待运行 |
| | | Top-4 ASR | **98.64% / 92.18%** | — | 待运行 | 待运行 | 待运行 |
| | **AMC** | Top-1 ACC | *运行中 (Epoch 3/100)* | 81.39% | 待运行 | 待运行 | 待运行 |
| | | Top-4 ACC | *运行中* | — | 待运行 | 待运行 | 待运行 |
| | | Top-1 ASR | *运行中* | 84.84% / 63.42% | 待运行 | 待运行 | 待运行 |
| | | Top-4 ASR | *运行中* | — | 待运行 | 待运行 | 待运行 |
| | **DLI** | ASR | **100.00%** (50000/50000) | 100.00% | 待运行 | 待运行 | 待运行 |
| **CINIC10L** | **PMC** | Top-1 ACC | 待运行 | 73.69% | 待运行 | 待运行 | 待运行 |
| | | Top-4 ACC | 待运行 | — | 待运行 | 待运行 | 待运行 |
| | | Top-1 ASR | 待运行 | ~75% | 待运行 | 待运行 | 待运行 |
| | | Top-4 ASR | 待运行 | — | 待运行 | 待运行 | 待运行 |
| | **AMC** | Top-1 ACC | 待运行 | 74.00% | 待运行 | 待运行 | 待运行 |
| | | Top-4 ACC | 待运行 | — | 待运行 | 待运行 | 待运行 |
| | | Top-1 ASR | 待运行 | 78.18% / 59.95% | 待运行 | 待运行 | 待运行 |
| | | Top-4 ASR | 待运行 | — | 待运行 | 待运行 | 待运行 |
| | **DLI** | ASR | 待运行 | 100.00% | 待运行 | 待运行 | 待运行 |

---

## 原始日志归档
* `result/raw_logs/cifar10_no_defense/cifar10_dli.log` & `CIFAR10_saved_framework_lr=0.1_normal_half=16_NoTopModel.txt`
* `result/raw_logs/cifar10_no_defense/cifar10_vfl_normal.log` & `CIFAR10_saved_framework_lr=0.1_normal_half=16.txt`
* `result/raw_logs/cifar10_no_defense/cifar10_pmc.log`
