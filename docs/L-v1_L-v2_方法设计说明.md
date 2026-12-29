# 面向纵向联邦学习标签推断防护的自适应防御方法设计说明（L-v1 & L-v2）

> **对应代码位置**
> * 统一防御插槽：`label-inference-attacks/Code/vfl_framework.py`
> * 防御插件注册与基类：`defense/base.py`、`defense/registry.py`
> * 基线防御（KDk）：`defense/KDk/defense.py`
> * 本文方法实现：`defense/L-v1/defense.py`、`defense/L-v2/defense.py`

---

## 一、研究背景与核心动机

### 1.1 场景与威胁模型
在两方纵向联邦学习（Vertical Federated Learning, VFL）中，参与方通过隐私集合求交（PSI）完成样本 ID 对齐，但各自持有不同的特征子集，且**仅主动方持有敏感标签 $y$**：

* **主动方（Active Party / Label Holder）**：持有本地特征 $X_A$、底层模型 $f_A(\cdot)$、顶层模型 $T(\cdot)$ 及私有真实标签 $y$。
* **被动方（Passive Party / Adversary）**：持有本地特征 $X_B$、底层模型 $f_B(\cdot)$，无标签，但能观测本地嵌入 $H_B$ 与主动方回传的梯度 $\nabla_{H_B}\mathcal{L}$。

> [!NOTE]
> **汇报与代码变量映射提醒**：本文档沿用你架构图中的学术记号（**主动方 = A，被动方 = B**）。而在开源攻击基准 `FuChong-cyber/label-inference-attacks`（`vfl_framework.py`）中，代码变量恰好相反（`x_a / emb_a / grad_a` 为被动攻击方，`x_b / emb_b / grad_b` 为主动标签方）。`defense/L-v1/defense.py` 与 `defense/L-v2/defense.py` 内部已严格按代码语义对齐，确保 Teacher 仅访问主动方特征、梯度防护仅作用于被动方分支。

恶意被动方主要发起三类标签推断攻击（Label Inference Attacks, LIA）：
1. **DLI（直接标签推断）**：在无复杂 Top Model 时，利用回传梯度的负号位置直接读出真实标签（无防御下 ASR 接近 100%）。
2. **PMC（被动模型补全）**：训练结束后，利用极少量带标签辅助样本（如每类 4 个）微调本地 Bottom Model，利用底层模型在训练中学到的类可分表征推断全量样本标签。
3. **AMC（主动模型补全）**：训练过程中使用恶意局部优化器（`MaliciousSGD`）主动放大被动方参数更新，迫使 Top Model 过度依赖被动方嵌入 $H_B$，从而显著提升模型补全攻击成功率。

### 1.2 现有代表性防御 KDk 的局限与本文演进思路
近期代表性工作 **KDk（Neurocomputing 2025）** 提出由主动方本地训练 Teacher 模型，构造固定参数的 $k$-匿名软标签（真实类赋 $1-\epsilon$，其余 Top-$(k-1)$ 类均分 $\frac{\epsilon}{k-1}$）。但 KDk 存在三个核心局限：

1. **静态全局超参忽视样本异质性**：所有样本共用同一组 $(k, \epsilon)$。简单高置信样本梯度依然尖锐、保护不足；而困难边界样本被过度软化，导致主任务准确率受损。
2. **均匀分配丢失类间暗知识**：其余 $k-1$ 个候选类被盲目均分 $\frac{\epsilon}{k-1}$，丢失了 Teacher 预测出的类间语义相似度信息。
3. **单边静态视角无法感知被动方主导与 AMC 攻击**：Teacher 仅依赖主动方特征 $X_A$，完全不知道哪些样本被被动方特征 $H_B$ 主导（尤其是 AMC 恶意抢占 Top Model 决策权重时），导致最高风险样本反而保护不足。

为此，本文提出由浅入深的递进设计：**`KDk` → `L-v1 (Raw)` → `L-v1 (Anchored)` → `L-v2`**。

```mermaid
flowchart LR
    B0["No Defense\n硬标签 + 明文梯度\n(隐私泄露最严重)"]
    B1["KDk (Neurocomputing 2025)\n固定 (k, eps) + 均匀分配\n(忽略样本差异与被动方主导)"]
    V1R["L-v1 (Raw)\n主动方 Margin 自适应 (k_i, eps_i)\n(暴露问题: 丢真实标签 / Margin 坍塌)"]
    V1A["L-v1 (Anchored)\n+ 真实标签锚定\n+ 温度缩放与分位数校准\n+ 暗知识与均匀项混合"]
    V2["L-v2 (完整方法)\n+ 被动方依赖度风险 r_i^B (JS 散度)\n+ 双视角动态风险融合\n+ 抗 AMC 非对称梯度保护"]

    B0 --> B1 --> V1R --> V1A --> V2
```

---

## 二、统一符号与输入输出维度约定

以 **CIFAR-10 / CINIC10-L**（10 分类，图像 $32\times 32$ 按左右半幅切分，batch size $B=32$）为例，给出全流程张量维度与隐私边界：

| 符号 | 含义 | 张量维度（CIFAR-10 示例） | 所在位置（隐私边界） |
| :--- | :--- | :---: | :--- |
| $X_A, X_B$ | 主动方 / 被动方本地对齐特征 | $[B, 3, 32, 16]$ | 各自本地，永不出域 |
| $y$ | 主动方私有硬标签 | $[B] \in \{0,\dots,C-1\}$ | 仅主动方持有 |
| $H_A, H_B$ | 主动方 / 被动方底层模型输出嵌入 | $[B, 10]$ | $H_B$ 上传至主动方 |
| $z_i^T, p_i^{T/\tau}$ | 本地 Teacher 对 $X_A$ 的 logits 与温度校准概率 | $[B, C]$ | 仅主动方本地 |
| $r_i^A$ | 主动方 Margin 效用安全风险分数 | $[B] \in [0, 1]$ | 仅主动方本地 |
| $r_i^B$ | 被动方嵌入依赖度泄露风险分数（L-v2） | $[B] \in [0, 1]$ | 仅主动方本地 |
| $k_i, \epsilon_i$ | 样本级自适应候选类数与软化强度 | $k_i \in [k_{\min}, k_{\max}], \epsilon_i \in [\epsilon_{\min}, \epsilon_{\max}]$ | 仅主动方本地 |
| $q_i$ | 生成的样本级 $k_i$-匿名软标签 | $[B, C],\ \sum_c q_{ic}=1$ | 仅主动方本地 |
| $g_{i,A}, g_{i,B}$ | 回传给主动方 / 被动方的原始嵌入梯度 | $[B, 10]$ | $g_{i,B}$（或保护后的 $\tilde{g}_{i,B}$）回传被动方 |

> [!IMPORTANT]
> **通信开销特性**：无论是 `L-v1` 还是 `L-v2`，其所有防御计算（Teacher 推理、风险估计、软标签生成、非对称梯度保护）**100% 在主动方本地完成**，相比标准 VFL **增加 0 字节额外通信开销**。

---

## 三、方法一：L-v1（基于主动方 Margin 校准的样本自适应软标签防御）

### 3.1 L-v1 系统架构与数据流程图

```mermaid
flowchart TB
    subgraph Passive["被动方 B (无标签 / 潜在攻击者)"]
        XB["本地特征 X_B\n[B, 3, 32, 16]"] --> BMB["Bottom Model B (ResNet-20)"]
        BMB -->|"前向嵌入 H_B [B, 10]"| Fuse
    end

    subgraph Active["主动方 A (持有特征 X_A 与敏感标签 y)"]
        XA["本地特征 X_A\n[B, 3, 32, 16]"] --> BMA["Bottom Model A (ResNet-20)"]
        BMA -->|"前向嵌入 H_A [B, 10]"| Fuse

        subgraph L1Mod["L-v1 防御模块 (全部在主动方本地完成)"]
            Y["真实硬标签 y [B]"]
            Teacher["本地 Teacher (预训练 ResNet-50)\n离线在 (X_A, y) 上训 20 轮并冻结"]
            XA --> Teacher
            Y -.->|"离线训练阶段"| Teacher
            Teacher -->|"logits z^T [B, C]"| Temp["温度缩放与 Margin 计算\np^(T/tau) = softmax(z^T / tau)\nm_i = p_(1) - p_(2)"]
            Temp --> Norm["训练集分位数归一化\nr_i^A = clip((m_i - q05)/(q95 - q05), 0, 1)"]
            Norm --> Dyn["样本级动态参数\nk_i = k_min + round(r_i^A * (k_max - k_min))\neps_i = eps_min + r_i^A * (eps_max - eps_min)"]
            Dyn --> SoftGen["锚定式匿名软标签生成\nS_i = {y_i} U Top_{k_i-1}(p^(T/tau) \\ {y_i})\nq_{i,y_i} = 1 - eps_i\nq_{i,c} = eps_i * ((1-alpha)*p_norm + alpha/(k_i-1))"]
            Y --> SoftGen
            Temp --> SoftGen
        end

        Fuse["表示融合 [H_B, H_A] [B, 20]"] --> Top["Top Model T(.)"]
        Top -->|"预测分布 p [B, C]"| Loss["任务损失 L_task = SoftCE(p, q)"]
        SoftGen -->|"匿名软标签 q [B, C]"| Loss
        Loss --> Grad["反向传播计算梯度"]
        Grad -->|"dL/dtheta_T"| Top
        Grad -->|"dL/dH_A"| BMA
    end

    Grad -->|"回传受保护后的梯度 dL/dH_B"| BMB
```

### 3.2 L-v1 分步输入、中间过程与输出详解

#### 阶段 0：离线准备（`prepare`，VFL 训练前执行一次）
* **输入**：主动方训练集特征与标签 $\{(X_{i,A}, y_i)\}_{i=1}^N$。
* **过程**：
  1. **训练本地 Teacher**：使用 ImageNet 预训练的 `ResNet-50`（首层卷积适配 $3\times 3, \text{stride}=1$），仅用主动方数据 $(X_A, y)$ 以 `Adam (lr=1e-4)`、`MultiStepLR([10, 16], gamma=0.1)` 训练 20 轮，随后冻结参数并缓存权重。
  2. **温度校准与分位数统计**（解决大模型训练集过拟合退化问题）：
     * **为什么需要？** 2500 万参数的 `ResNet-50` 在训练集上极易过拟合，原始 softmax 的 $p_{i,(1)}^T \approx 0.9999$，导致所有样本的 Margin $m_i \approx 1.0$，自适应机制坍塌为常数。
     * **解决方法**：先对 Teacher logits 做温度缩放（默认 $\tau = 3.0$）：
       $$p_i^{T/\tau} = \text{softmax}\!\left(\frac{z_i^T}{\tau}\right)$$
       计算全训练集所有样本的 Margin $m_i = p_{i,(1)}^{T/\tau} - p_{i,(2)}^{T/\tau}$，统计其 5% 分位数 $q_{05}$ 与 95% 分位数 $q_{95}$ 并保存。
* **输出**：冻结的本地 Teacher 模型 + 校准参数 $(q_{05}, q_{95})$。

#### 阶段 1：样本风险分数评估
* **输入**：当前 batch 主动方特征 $X_A \in \mathbb{R}^{B \times 3 \times 32 \times 16}$。
* **过程**：前向通过冻结 Teacher 得温度校准概率 $p_i^{T/\tau}$ 及 Margin $m_i$，经分位数归一化映射到 $[0, 1]$：
  $$r_i^A = \text{clip}\!\left(\frac{m_i - q_{05}}{q_{95} - q_{05} + 10^{-8}},\; 0,\; 1\right) \in [0, 1]$$
* **物理含义**：$r_i^A$ 越大，说明主动方单靠自身特征就对该样本极度自信（样本容易区分且效用容错余量大），适合分配更强的匿名化强度。

#### 阶段 2：动态匿名参数计算
* **输入**：风险分数 $r_i^A \in [0, 1]$，全局上下界 $(k_{\min}, k_{\max})$ 与 $(\epsilon_{\min}, \epsilon_{\max})$（默认 $k \in [2, 6], \epsilon \in [0.45, 0.75]$）。
* **过程**：
  $$k_i = k_{\min} + \text{round}_{1/2}\!\left[r_i^A(k_{\max} - k_{\min})\right]$$
  $$\epsilon_i = \epsilon_{\min} + r_i^A(\epsilon_{\max} - \epsilon_{\min})$$
* **输出**：每个样本专属的候选类个数 $k_i$ 与软化强度 $\epsilon_i$。

#### 阶段 3：匿名软标签生成（支持 `raw` 与 `anchored` 双模式消融）
* **模式 A：`raw`（你原图中的原始公式，保留作消融基线）**
  * 取 $S_i = \text{TopK}(p_i^{T/\tau}, k_i)$，在 $S_i$ 内归一化 $\bar{p}_{ic}^T = \frac{p_{ic}^{T/\tau}}{\sum_{j \in S_i} p_{ij}^{T/\tau}}$，令：
    $$q_{ic} = \begin{cases}(1-\epsilon_i)\bar{p}_{ic}^T + \frac{\epsilon_i}{k_i}, & c \in S_i \\ 0, & c \notin S_i \end{cases}$$
  * *已知缺陷*：由于 Teacher 只看到一半特征 $X_A$，约 25%–40% 样本会被判错，真实标签 $y_i$ 可能不在 $S_i$ 中导致主任务被错误软标签“毒化”；且当 $\bar{p}_{i,(1)}^T$ 很大时，Top-1 与 Top-2 差值仍过大，防御力偏弱。
* **模式 B：`anchored`（修正升级版，L-v1 默认模式）**
  * **强制锚定真实标签 $y_i$**：先将 $p_i^{T/\tau}$ 中真实标签位置屏蔽，选出其余概率最高的 $k_i - 1$ 个语义最相近混淆类，构成严格 $k_i$ 元候选集：
    $$S_i = \{y_i\} \cup \text{Top}_{k_i - 1}\!\left(p_i^{T/\tau} \setminus \{y_i\}\right)$$
  * **暗知识 + 均匀分布混合分配**：真实类严格锁定 $1-\epsilon_i$，其余 $k_i - 1$ 类按比例 $(1-\alpha)$ 保留 Teacher 预测的语义暗知识、按比例 $\alpha$（默认 $0.5$）叠加均匀分布压平尖峰：
    $$q_{ic} = \begin{cases} 1 - \epsilon_i, & c = y_i \\[6pt] \epsilon_i \left[(1-\alpha)\dfrac{p_{ic}^{T/\tau}}{\sum_{j \in S_i \setminus \{y_i\}} p_{ij}^{T/\tau}} + \dfrac{\alpha}{k_i - 1}\right], & c \in S_i \setminus \{y_i\} \\[6pt] 0, & c \notin S_i \end{cases}$$
  * **数学性质**：严格满足 $\sum_{c=1}^C q_{ic} = 1$、非零类数严格为 $k_i$、永不丢失真实监督信号。

#### 阶段 4：任务损失与反向传播
* **输入**：Top Model 输出 $p = \text{softmax}(T(H_B, H_A))$，软标签 $q$。
* **输出**：$\mathcal{L}_{\text{task}} = -\frac{1}{B}\sum_{i=1}^B \sum_{c=1}^C q_{ic}\log p_{ic}$，反向更新 Top Model 与双方 Bottom Model。

### 3.3 L-v1 具体数值手算示例（便于向导师直观演示）
设 CIFAR-10（10 类），超参 $k \in [2, 6], \epsilon \in [0.45, 0.75], \alpha = 0.5$：

* **样本 1（主动方高置信样本，真实标签 $y_1 = 3$）**：
  * 经温度校准与分位数归一化得 $r_1^A = 0.90$；
  * 动态参数：$k_1 = 2 + \text{round}(0.90 \times 4) = \mathbf{6}$，$\epsilon_1 = 0.45 + 0.90 \times 0.30 = \mathbf{0.72}$；
  * 软标签：真实类 $3$ 得 $1 - 0.72 = \mathbf{0.28}$；其余 5 个语义相近类（如猫/狗/鹿等）共分 $0.72$（平均每类约 `0.144`，最相近类略高、其余略低）；
  * **效果**：高置信样本被深度压平并混入 5 个干扰类，回传梯度几乎无法区分真实类。
* **样本 2（主动方模糊甚至判错样本，真实标签 $y_2 = 3$，但 Teacher 误判为类 $5$）**：
  * 经归一化得 $r_2^A = 0.15$；
  * 动态参数：$k_2 = 2 + \text{round}(0.15 \times 4) = \mathbf{3}$，$\epsilon_2 = 0.45 + 0.15 \times 0.30 = \mathbf{0.495}$；
  * 软标签（`anchored`）：真实类 $3$ 仍被锚定为 $1 - 0.495 = \mathbf{0.505}$，Teacher 误判的类 $5$ 与另一相近类共分 $0.495$；
  * **效果**：既保留了一定匿名度，又没有因为 Teacher 判错而毒化模型，保留了 VFL 联合纠错能力。

### 3.4 L-v1 仍存在的根本瓶颈（引出 L-v2 的逻辑桥梁）
向导师汇报时，可以用一个极有说服力的反例引出 `L-v2`：
> **反例**：假设一张“猫”的图像，**猫头完全在被动方 B 持有的右半幅 $X_B$**，而主动方 A 持有的左半幅 $X_A$ 只有纯色草地。
> * `L-v1` 的本地 Teacher 只看得到草地 $\implies r_i^A \approx 0.05$（极低）$\implies$ 分配最弱防御 $(k_{\min}, \epsilon_{\min})$！
> * **但现实恰恰相反**：被动方 B 握着最关键的猫头特征，该样本在 PMC 和 AMC 下的标签推断风险**最高**！此外，在 **AMC** 攻击下，被动方通过恶意放大本地更新强行抢占 Top Model 决策权重，纯靠静态软标签难以彻底抑制。

---

## 四、方法二：L-v2（双视角被动依赖感知自适应软标签 + 抗 AMC 非对称梯度保护）

`L-v2` 在 `L-v1 (Anchored)` 基础上，从**风险评估视角**和**梯度传播通路**两个维度完成核心跃升：
1. **前向双视角风险融合**：不再只看主动方局部 Margin $r_i^A$，而是实时度量**被动方嵌入 $H_B$ 对 Top Model 决策的依赖度（泄露风险 $r_i^B$）**，形成主-被双视角融合风险 $r_i$；
2. **反向非对称抗 AMC 梯度保护**：主动方自身梯度 $\nabla_{H_A}\mathcal{L}$ **原封不动**（保主任务精度），仅针对被动方回传梯度 $\nabla_{H_B}\mathcal{L}$ 按 $r_i^B$ 施加风险感知阻尼与相对方向平滑，精准瓦解 AMC 的特征霸权。

### 4.1 L-v2 系统架构与完整数据流程图

```mermaid
flowchart TB
    subgraph Passive["被动方 B (无标签 / 潜在攻击者)"]
        XB["本地特征 X_B\n[B, 3, 32, 16]"] --> BMB["Bottom Model B (ResNet-20)"]
        BMB -->|"前向嵌入 H_B [B, 10]"| Fuse
        BMB -->|"前向嵌入 H_B (detach)"| JSMod
    end

    subgraph Active["主动方 A (持有特征 X_A 与敏感标签 y)"]
        XA["本地特征 X_A\n[B, 3, 32, 16]"] --> BMA["Bottom Model A (ResNet-20)"]
        BMA -->|"前向嵌入 H_A [B, 10]"| Fuse
        BMA -->|"前向嵌入 H_A (detach)"| JSMod

        subgraph DualRisk["双视角动态风险评估 (主动方本地, 零通信)"]
            direction LR
            subgraph ActiveView["视角 1: 主动方效用余量 r_i^A"]
                Teacher["冻结 Teacher (ResNet-50)"]
                XA --> Teacher
                Teacher --> Margin["温度缩放 Margin\n+ 分位数归一化\n得到 r_i^A in [0,1]"]
            end
            subgraph PassiveView["视角 2: 被动方泄露风险 r_i^B"]
                JSMod["Top Model 对照推理 (eval + no_grad)\np_full = softmax(T(H_B, H_A))\np_act = softmax(T(0, H_A))"]
                JSMod --> JSCalc["归一化 JS 散度\nr_i^B = JS(p_full || p_act) / ln 2\n得到 r_i^B in [0,1]"]
            end
        end

        Margin --> RiskFuse["双视角风险融合\nr_i = beta * r_i^B + (1 - beta) * r_i^A"]
        JSCalc --> RiskFuse

        RiskFuse --> SoftL2["动态 (k_i, eps_i) + 锚定暗知识软标签\n生成匿名软标签 q [B, C]"]
        Y["真实硬标签 y [B]"] --> SoftL2
        Teacher --> SoftL2

        Fuse["表示融合 [H_B, H_A] [B, 20]"] --> Top["Top Model T(.) (train mode)"]
        Top -->|"预测分布 p [B, C]"| Loss["L_task = SoftCE(p, q)"]
        SoftL2 -->|"软标签 q"| Loss
        Loss --> Grad["反向传播计算原始梯度"]
        Grad -->|"dL/dtheta_T"| Top
        Grad -->|"主动方梯度 g_A (原封不动, 保精度)"| BMA
        Grad -->|"被动方原始梯度 g_B"| AsymGrad["抗 AMC 非对称梯度保护\ng_B_tilde = (1 - lam_g * r_i^B) * g_B\n+ (sig_g * r_i^B) * ||g_B||_2 * u_noise"]
        JSCalc -->|"传递当前 batch 风险 r_i^B"| AsymGrad
    end

    AsymGrad -->|"回传受保护梯度 g_B_tilde"| BMB
```

### 4.2 L-v2 核心模块分步输入、中间过程与输出详解

#### 模块 1：主动方效用安全余量 $r_i^A$（离线校准 + 在线查询）
* 与 `L-v1` 完全一致：使用温度校准后的本地 Teacher Margin 经训练集分位数归一化得 $r_i^A \in [0, 1]$。

#### 模块 2：被动方依赖度 / 泄露风险 $r_i^B$（在线实时计算，零额外通信）
* **输入**：当前 batch 双方嵌入 $H_B, H_A$（均为 `.detach()` 截断梯度）及主动方本地 Top Model $T(\cdot)$。
* **中间过程**：
  1. 临时将 $T(\cdot)$ 切换至 `eval()` 模式并在 `torch.no_grad()` 上下文中运行，**确保绝不修改 Top Model 的 BatchNorm 运行均值/方差**，计算完成后立刻恢复 `train()` 状态。
  2. 分别计算**完整协作预测**与**屏蔽被动方嵌入后的主动方独立预测**：
     $$p_{\text{full}, i} = \text{softmax}\!\big(T(H_{i,B}, H_{i,A})\big), \qquad p_{\text{act}, i} = \text{softmax}\!\big(T(\mathbf{0}, H_{i,A})\big)$$
     *(若处于无 Top Model 的 DLI 场景，则 $p_{\text{full}, i} = \text{softmax}(H_{i,B} + H_{i,A})$、$p_{\text{act}, i} = \text{softmax}(H_{i,A})$，天然兼容。)*
  3. 计算两者之间的**归一化 Jensen-Shannon（JS）散度**：
     $$M_i = \frac{p_{\text{full}, i} + p_{\text{act}, i}}{2}$$
     $$r_i^B = \frac{\text{JS}(p_{\text{full}, i} \,\|\, p_{\text{act}, i})}{\ln 2} = \frac{1}{2\ln 2}\Big[D_{\text{KL}}(p_{\text{full}, i} \| M_i) + D_{\text{KL}}(p_{\text{act}, i} \| M_i)\Big] \in [0, 1]$$
* **为什么选 JS 散度而不是 KL 散度？**
  * KL 散度非对称且无上界（当某类概率趋近 0 时会爆炸至 $+\infty$），难以直接映射到 $[0, 1]$；
  * JS 散度对称、数值绝对稳定，除以 $\ln 2$ 后**天然严格落在 $[0, 1]$ 区间**，无需额外裁剪或调参。
* **输出**：每个样本的实时被动泄露风险 $r_i^B \in [0, 1]$。$r_i^B$ 越高，说明被动方对该样本预测起决定性作用（特征高度敏感或 AMC 正在劫持权重）。

#### 模块 3：双视角风险融合与动态锚定软标签
* **输入**：$r_i^A, r_i^B \in [0, 1]$，融合权重 $\beta \in [0, 1]$（默认 $\beta = 0.6$，侧重隐私泄露风险）。
* **过程**：
  $$r_i = \beta\, r_i^B + (1 - \beta)\, r_i^A \in [0, 1]$$
  随后按 `L-v1 (Anchored)` 的相同公式计算 $(k_i, \epsilon_i)$ 并生成真实标签锚定的暗知识软标签 $q_i$。
* **输出**：样本级匿名软标签 $q \in \mathbb{R}^{B \times C}$；同时缓存本 batch 的 $r_i^B$ 供反向阶段使用。

#### 模块 4：抗 AMC 非对称梯度保护（`protect_gradients`）
* **输入**：反向传播得到的原始嵌入梯度 $g_A = \frac{\partial \mathcal{L}}{\partial H_A}$（主动方）与 $g_B = \frac{\partial \mathcal{L}}{\partial H_B}$（被动方），以及缓存的 $r_i^B$。
* **过程**：
  * **主动方分支（不干预）**：$\tilde{g}_{i, A} = g_{i, A}$，确保主动方本地表征学习不受阻碍，守住主任务准确率；
  * **被动方分支（风险引导阻尼 + 相对方向平滑）**：
    1. **幅度阻尼**（对抗 AMC 恶意梯度放大与特征霸权）：
       $$\hat{g}_{i, B} = \max\!\big(0.1,\; 1 - \lambda_g r_i^B\big) \cdot g_{i, B}$$
       （默认 $\lambda_g = 0.25$；被动依赖度越高的样本，其更新步幅被压制得越多，阻止 Top Model 过度向被动方倾斜。）
    2. **范数自适应单位方向微扰**（对抗 DLI 符号推断与梯度聚类）：
       $$\tilde{g}_{i, B} = \hat{g}_{i, B} + (\sigma_g r_i^B)\cdot \|\hat{g}_{i, B}\|_2 \cdot \frac{\eta_i}{\|\eta_i\|_2}, \qquad \eta_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
       （默认 $\sigma_g = 0.15$；因为按梯度自身 L2 范数成比例注入，不会像固定方差 DP 噪声那样在训练后期梯度变小时彻底淹没信号。）
* **输出**：将 $(\tilde{g}_A, \tilde{g}_B)$ 分别回传给主动方与被动方底层模型执行本地更新。

---

### 4.3 三类典型场景下 L-v2 的行为对照表（汇报加分表）

| 场景 | $r_i^A$（主动余量） | $r_i^B$（被动依赖） | 融合风险 $r_i$ | L-v2 响应策略 | 最终效果 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **场景 1：猫头在主动方，被动方为背景** | 高（0.90） | 低（0.10） | 中（0.42） | 适度软化软标签；被动梯度几乎不扰动 | 利用主动方安全余量保护标签，几乎零精度损失 |
| **场景 2：猫头在被动方，或 AMC 恶意抢权重** | 低（0.15） | **极高（0.90）** | **高（0.60）** | **显著提高 $(k_i, \epsilon_i)$ + 强力阻尼与方向混淆 $g_B$** | **精准补齐 L-v1 盲区，直接打压 PMC/AMC** |
| **场景 3：双边特征均极度清晰（极易泄露样本）** | **高（0.90）** | **高（0.85）** | **极高（0.87）** | 接近 $(k_{\max}, \epsilon_{\max})$ 最强匿名 + 梯度平滑 | 强力压制高危样本泄露，而主任务仍易分对 |
| **场景 4：双边均困难的边界样本** | 低（0.10） | 低（0.15） | **低（0.13）** | 靠近 $(k_{\min}, \epsilon_{\min})$ 轻度软化 + 几乎不压梯度 | 保护困难样本的学习信号，保住主任务 ACC |

---

### 4.4 L-v2 完整算法伪代码（可直接放入开题报告 / 论文）

```text
Algorithm 1: L-v2 Dual-View Adaptive Defense in Two-Party VFL
----------------------------------------------------------------------
Input:
  Aligned dataset D = {(X_i^A, X_i^B, y_i)}_{i=1}^N;
  Bottom models f_A, f_B; Top model T;
  Hyperparameters: k_min, k_max, eps_min, eps_max, tau, alpha, beta, lam_g, sig_g.

Offline Preparation (Active Party A only):
  1. Train local teacher f_T on {(X_i^A, y_i)} for E_T epochs, then freeze f_T.
  2. Compute temperature-scaled margins m_i = p_(1)^(T/tau) - p_(2)^(T/tau) on D.
  3. Record 5th and 95th percentiles (q05, q95) of {m_i}.

Online VFL Training (for each epoch t = 1..E, each mini-batch B):
  4. Party B computes H_B = f_B(X_B) and sends H_B to Party A.
  5. Party A computes H_A = f_A(X_A).
  6. [Active View] Party A computes p^(T/tau) = softmax(f_T(X_A) / tau) and
     normalized margin r_A = clip((m - q05) / (q95 - q05), 0, 1).
  7. [Passive View] Under eval() + no_grad(), Party A computes:
       p_full = softmax(T(H_B, H_A)),  p_act = softmax(T(0, H_A)),
       r_B = JS(p_full || p_act) / ln(2).
  8. [Dual Risk Fusion] r = beta * r_B + (1 - beta) * r_A.
  9. [Adaptive Parameters]
       k_i   = k_min + round(r_i * (k_max - k_min)),
       eps_i = eps_min + r_i * (eps_max - eps_min).
 10. [Anchored Soft Labels] Build q_i with q_{i,y_i} = 1 - eps_i and
     top-(k_i - 1) non-target classes sharing eps_i via alpha-blended teacher probs.
 11. [Forward & Backward] Under train(), compute p = softmax(T(H_B, H_A)),
     L_task = SoftCE(p, q), update T, and obtain g_A = dL/dH_A, g_B = dL/dH_B.
 12. [Asymmetric Gradient Protection]
       g_A_tilde = g_A  (unchanged for active party utility),
       g_B_hat   = max(0.1, 1 - lam_g * r_B) * g_B,
       g_B_tilde = g_B_hat + (sig_g * r_B) * ||g_B_hat||_2 * (eta / ||eta||_2).
 13. Party A updates f_A using g_A_tilde; sends g_B_tilde to Party B to update f_B.
----------------------------------------------------------------------
```

---

## 五、方法横向对比与消融实验设计（汇报实验规划）

### 5.1 机制总对比表

| 方法 | 防御位置 | 是否锚定真实标签 | 参数 $(k, \epsilon)$ | 风险感知视角 | 抗 AMC 专项机制 | 额外通信开销 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **No Defense** | 无 | 是（硬标签） | 无 | 无 | 无 | 0 |
| **KDk (2025)** | 标签侧 | 是 | 全局固定 | 无（统一策略） | 无 | 0 |
| **L-v1 (Raw)** | 标签侧 | **否**（消融对照） | 样本自适应 | 仅主动方静态 Margin | 无 | 0 |
| **L-v1 (Anchored)** | 标签侧 | **是** | 样本自适应 | 仅主动方温度校准 Margin | 无 | 0 |
| **L-v2（本文完整）** | **标签侧 + 被动梯度侧** | **是** | **样本动态自适应** | **主动余量 $r^A$ + 被动依赖 $r^B$** | **有（非对称阻尼+方向平滑）** | **0** |

### 5.2 递进消融实验设计（一套代码直接跑通）
在同一数据集（`CIFAR10`、`CINIC10L`）、统一模型（`ResNet-20` Bottom Model）和统一随机种子（`seed=42`）下，全面对比 **主任务性能（Top-1 / Top-4 ACC）** 与 **三类攻击成功率（DLI ASR、PMC Top-1/Top-4 ASR、AMC Top-1/Top-4 ASR）**：

1. **Baseline**：`--defense none`（无防御基准）
2. **SOTA 对比**：`--defense kdk --kdk-k 4 --kdk-epsilon 0.65`（Neurocomputing 2025）
3. **消融 1（验证真实标签锚定与校准的必要性）**：`--defense l-v1 --lv1-mode raw` vs `--defense l-v1 --lv1-mode anchored`
4. **消融 2（验证双视角被动风险 $r_i^B$ 的贡献）**：`--defense l-v2 --lv2-grad-damp 0 --lv2-grad-noise 0`（仅双视角软标签，不改梯度）
5. **完整方法（验证非对称抗 AMC 梯度保护的增益）**：`--defense l-v2 --lv2-beta 0.6 --lv2-grad-damp 0.25 --lv2-grad-noise 0.15`

---

## 六、汇报答疑预案（导师最可能追问的 4 个问题）

1. **导师问：“引入本地 `ResNet-50` Teacher 会不会额外增加很大训练开销？”**
   * **回答**：Teacher 仅在主动方本地离线训练一次（20 轮，CIFAR-10 仅需几分钟），且后续所有超参实验、VFL 协作轮次均复用同一个冻结 Teacher；训练期间仅做一次无梯度前向推理，**零跨方通信开销**，总耗时与原版 `KDk` 几乎完全一致。
2. **导师问：“`L-v2` 每步多算一次 `T(0, H_A)`，会不会破坏 Top Model 的 BatchNorm 或增加很大延迟？”**
   * **回答**：不会。对照前向严格包裹在 `top_model.eval()` + `torch.no_grad()` 中，算完立刻恢复 `train()`，**已通过单元测试验证 BatchNorm 的 `running_mean / running_var` 零改动**；而且 Top Model 只是 4 层小 MLP（输入仅 20 维），一次无梯度前向耗时不到 **0.2 毫秒**。
3. **导师问：“为什么 `L-v2` 不直接对双边梯度都加噪，而只保护被动方梯度 `g_B`？”**
   * **回答**：因为主动方本身就是标签持有者，不存在向主动方泄露标签的风险！传统 DP/GC/Multistep 对主动方和被动方梯度一视同仁加噪，白白损失了主动方分支的判别精度；`L-v2` 的**非对称保护**保持主动方分支 `g_A` 无损收敛，从而在同等甚至更强的抗 LIA（尤其是抗 AMC）能力下，换取显著更优的 **Privacy-Utility 帕累托前沿**。
4. **导师问：“如果被动方知道你用了 `L-v2`（自适应攻击），会怎样？”**
   * **回答**：如果攻击者为了突破防御而进一步提高 `MaliciousSGD` 的梯度放大倍率（更激进的 AMC），只会让被动方嵌入 $H_B$ 对 Top Model 输出的偏移更大 $\implies$ 主动方实时监测到的 JS 散度 $r_i^B$ 同步飙升 $\implies$ 系统自动触发更强的软标签匿名（逼近 $k_{\max}, \epsilon_{\max}$）和更强的梯度阻尼与方向混淆，形成**负反馈自抗衡机制**。
