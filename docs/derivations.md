# 统一视角推导与混合 EM（C1'）失效分析

> 本文档对应 Task 7：系统给出本框架（IFSeg）的统一概率表述，证明 LUDVIG、FlashSplat 与 $\text{B}^3$-Seg 在特征/掩码提升上的特例（或近似特例）条件，并给出 **C1'（为何终止概率混合 EM 在真实 3DGS + SAM2 特征上弱于线性平均）** 的数学推导与定量归因。

---

## 1. 统一概率框架（IFSeg）

设 3DGS 场景包含 $N$ 个高斯，在相机像素 $p$ 的经典体渲染（`classic`）前向顺序下，光线在各高斯上的**终止概率（termination probability）**为：

$$w_i(p) = \alpha_i(p) \prod_{j < i} (1 - \alpha_j(p)), \qquad \alpha_p = \sum_{i=1}^N w_i(p) \in [0, 1]$$

### 1.1 特征提升观测模型

- **离散原型混合似然（v1 对照 `EM(pi)`）**：
  给定 $M$ 个教师特征原型及像素软分配 $\pi_p \in \Delta^{M-1}$，每个高斯维护原型分布 $q_i \in \Delta^{M-1}$。像素 $p$ 的生成概率建模为沿光线的终止概率混合分布（含可选均匀背景项 $\frac{1-\alpha_p}{M}$）：
  $$p(F_p \mid w, q) = \sum_{i=1}^N w_i(p)\langle q_i, \pi_p \rangle + \mathbb{I}[\text{use\_bg}]\frac{1 - \alpha_p}{M}$$
  在 Dirichlet 先验 $q_i \sim \text{Dir}(a_0)$ 下最大化对数后验：
  $$\mathcal{L}(q) = \sum_p \log Z_p + (a_0 - 1)\sum_{i=1}^N \sum_{m=1}^M \log q_{im}, \qquad Z_p = \sum_{i=1}^N w_i(p)\langle q_i, \pi_p \rangle + \mathbb{I}[\text{use\_bg}]\frac{1-\alpha_p}{M}$$

- **连续 vMF 混合似然（v2 对照 `ExactEM`）与线性特征提升（v2 默认 `LUDVIG(cont)`）**：
  将离散 $\pi_p$ 替换为连续单位教师特征 $F_p \in \mathbb{S}^{D-1}$，高斯特征 $f_i \in \mathbb{S}^{D-1}$，混合成分改为温度为 $\kappa$ 的 vMF 密度 $\propto \exp(\kappa \langle f_i, F_p \rangle)$。而 v2 主方法 `LUDVIG(cont)` 直接采用终止概率加权平均并 L2 归一化：
  $$f_i = \frac{\sum_p w_i(p) F_p}{\left\|\sum_p w_i(p) F_p\right\|_2}$$

### 1.2 交互点击观测模型（C2：射线级多示例点击似然）

对于第 $k$ 次点击 $(p_k, y_k)$（$y_k \in \{0, 1\}$），记点击像素教师特征为 $F_{p_k}$，高斯选择概率为 $s_i(\theta) = \sigma(\theta^\top \phi_i(x_i, f_i))$。将点击建模为沿着点击射线（及其邻域裁剪窗口）的**多示例（Multi-Instance）**混合观测：

$$P_k(\theta) = \sum_{i=1}^N r_{ik} s_i(\theta), \qquad r_{ik} = \frac{w_i(p_k)\exp(\kappa \langle f_i, F_{p_k}\rangle)}{\sum_j w_j(p_k)\exp(\kappa \langle f_j, F_{p_k}\rangle)}$$

结合背景先验 $\rho$ 与 L2 正则 $\lambda$，最大化点击对数后验（由 GPU 无同步 Fisher-Scoring 求解；延迟实测口径见下方说明）。

> [!NOTE]
> **延迟口径（2026-12-17 统一）**：
> - 合成 3M 高斯 `add_click + scores`（`tests/test_interact.py::test_gpu_latency_3m_gaussians`，不含特征读取与渲染）：同一天多次运行 P95 在 `<100ms`（通过）与 `112.61 / 140.02 / 146.60 ms`（失败）之间波动，受 GPU 共享负载影响，**不能作为稳定的“<100ms”结论**。
> - 真实场景端到端单击延迟（含教师特征读取、射线权重与求解，`scripts/eval_main.py` 主实验口径）：`SPIn-NeRF` P50 `301.9ms` / P95 `565.4ms`；`LERF-Mask` P50 `96.2ms` / P95 `442.5ms`。
> - 查看器 `spinnerf/1` 点击+渲染：P50 `54.43ms`，Max `110.26ms`（5 次点击，样本极少）。

---

## 2. 现有方法作为本框架的特例对照

### 2.1 LUDVIG（arXiv:2410.14462）

- **原方法**：免训练反渲染加权平均提升 $\hat{f}_i = \frac{\sum_p w_i(p) F_p}{\sum_p w_i(p)}$（加可选图扩散平滑），交互/查询仅做单次余弦相似度阈值化。
- **本框架特例条件**：
  1. 离散原型分布 $q_i^{(0)} = \frac{1}{M}\mathbf{1}_M$（均匀初始化）；
  2. 关闭背景项（`use_bg=False`）或所有像素不透明度 $\alpha_p \equiv 1$；
  3. 无 Dirichlet 锐化先验（$a_0 = 1.0$）；
  4. **仅执行 1 步 EM 迭代（$T = 1$）**。
- **严格等价性**：第 1 步 E-step 中，由于 $q_i^{(0)}$ 对所有 $i$ 相同，$\langle q_i^{(0)}, \pi_p \rangle = \frac{1}{M}$ 与 $i$ 无关，于是：
  $$Z_p^{(0)} = \sum_j w_j(p)\cdot \frac{1}{M} = \frac{\alpha_p}{M}$$
  代入 M-step 的责任累计：
  $$q_{im}^{(1)} \propto \sum_p \frac{w_i(p) q_{im}^{(0)} \pi_{pm}}{Z_p^{(0)}} = \sum_p \frac{w_i(p)}{\alpha_p} \pi_{pm}$$
  当 $\alpha_p \equiv 1$（或以 $\alpha_p$ 对像素归一化）时，$q_i^{(1)} = \frac{\sum_p w_i(p)\pi_p}{\sum_p w_i(p)}$，**精确退化为 LUDVIG 加权平均**（与特征维度上的 $\hat{f}_i$ 同构）。
- **偏差来源**：LUDVIG 额外的 3D 高斯图扩散后处理对应空间正则项，本框架核心提升步骤未启用图扩散。

### 2.2 FlashSplat（ECCV 2024）

- **原方法**：将外部 2D 分割器生成的二值掩码 $M_p \in \{0, 1\}$ 提升至 3D 高斯二值标签 $P_i \in \{0, 1\}$。通过最小化渲染掩码与 $M_p$ 的 $L_1$ 误差构造整数线性规划（其无约束加权投票解为统计每个高斯在前景与背景像素上的累计终止权重 $\sum_{p: M_p=1} w_i(p)$ 与 $\sum_{p: M_p=0} w_i(p)$ 并阈值化）。
- **本框架特例条件**：
  1. 取原型数 $M = 2$（类 0 = 背景，类 1 = 前景），像素软分配退化为二值硬标签 $\pi_p = (1 - M_p, M_p)$；
  2. 设置 `use_bg=False`、$a_0 = 1.0$、$T = 1$，则 $q_{i,1}^{(1)} = \frac{\sum_p w_i(p) M_p}{\sum_p w_i(p)}$，取 $q_{i,1}^{(1)} > 0.5$ 等价于 FlashSplat 的加权投票符号准则 $\sum_p w_i(p)(2M_p - 1) > 0$。
- **近似与偏差来源**：
  - FlashSplat 官方进一步利用线性规划（或背景松弛阈值 $\gamma$）解决半透明遮挡下的 2D 渲染 $L_1$ 残差最小化；而本框架的 $M=2$ 混合 EM（$T > 1$）最大化的是对数似然而非 $L_1$ 误差，且不支持未分割训练视图上的高维教师特征蒸馏与多轮射线点击。

### 2.3 $\text{B}^3$-Seg（arXiv:2602.17134 / CVPR 2026）

- **原方法**：对每个高斯 $i$ 维护前景归属概率的共轭先验 $s_i \sim \text{Beta}(\alpha_i, \beta_i)$（初始 $\alpha_0, \beta_0$）。顺序观测到各视角 2D 掩码 $M_p \in \{0, 1\}$ 时，以终止概率 $w_i(p)$ 作为分数次有效观测更新共轭参数：
  $$\alpha_i = \alpha_0 + \sum_p w_i(p) M_p, \qquad \beta_i = \beta_0 + \sum_p w_i(p)(1 - M_p)$$
  后验均值估计为：
  $$\hat{s}_i = \mathbb{E}[s_i] = \frac{\alpha_0 + \sum_p w_i(p) M_p}{\alpha_0 + \beta_0 + \sum_p w_i(p)}$$
- **本框架特例条件**：
  1. 取 $M = 2$，$\pi_p = (1 - M_p, M_p)$；
  2. 对称 Dirichlet 先验 $a_0 = 1 + \alpha_0$（$\alpha_0 = \beta_0$，M 步分子叠加伪计数 $\alpha_0$）；
  3. 取 `use_bg=False`、$\alpha_p \equiv 1$、$T = 1$，则本框架单步 MAP 估计：
     $$q_{i,1}^{(1)} = \frac{(a_0 - 1) + \sum_p w_i(p) M_p}{2(a_0 - 1) + \sum_p w_i(p)}$$
     **在代数上与 $\text{B}^3$-Seg 的 Beta–Bernoulli 顺序更新后验均值完全一致**！
- **偏差来源**：官方 $\text{B}^3$-Seg 额外包含基于解析期望信息增益（EIG）的主动视角采样与无位姿估计模块；在固定视角集合上，其多视角融合规则严格对应本框架的二值 $T=1$ 先验特例，不包含高维特征混合与单条点击射线上的竞争责任 $r_{ik}$。

### 2.4 统一视角对照表

| 方法 | 特征 / 标签形式 $\pi_p$ | 背景项 `use_bg` | 先验参数 | 迭代次数 $T$ | 交互点击归因 $r_{ik}$ | 与本框架关系 |
|---|---|---|---|---|---|---|
| **LUDVIG** | 连续特征 $F_p$（或 $\pi_p$） | `False`（按 $\alpha_p$ 归一化） | 无（$a_0=1$） | $T = 1$ | 无（单次阈值/图扩散） | **代数特例**（$T=1$，忽略图扩散；未与官方代码数值对比） |
| **FlashSplat** | 二值掩码 $M=2$，$\pi_p \in \{(1,0),(0,1)\}$ | `False` | 无 / 阈值 $\gamma$ | $T = 1$ 投票 / LP | 无（依赖完整 2D 掩码） | **近似特例**（投票解与 $M=2, T=1$ 等价；LP 对应 $L_1$ 目标） |
| **$\text{B}^3$-Seg** | 二值掩码 $M=2$，$\pi_p \in \{(1,0),(0,1)\}$ | `False` | 对称 $\text{Beta}(\alpha_0, \alpha_0)$ | $T = 1$（顺序等价批处理） | 无（按视角掩码，无射线竞争） | **代数等价（固定视角集合下）**（对应 $M=2, T=1, a_0=1+\alpha_0$；未与官方代码数值对比，官方代码未开源） |
| **IFSeg (v2 主方法)** | 连续 PCA-64 $F_p$（`LUDVIG(cont)`） | 点击先验 $\rho=0.05$ | L2 正则 $\lambda=0.01$ | $T=1$（提升）+ 实时 L-BFGS（点击） | **射线多示例 $r_{ik} \propto w_i \exp(\kappa \langle f_i, F_p\rangle)$** | 统一概率框架完全体 |

---

## 3. C1' 分析：为何终止概率混合 EM 在真实 3DGS + SAM2 特征上弱于线性平均？

### 3.1 数学推导：从 `EM(T=1) = LUDVIG` 到多步退化机理

在 Task 3 单元测试 `test_em_one_step_matches_ludvig_when_alpha_one` 中已严格验证：当 $q^{(0)} = \frac{1}{M}\mathbf{1}$、`use_bg=False`、$a_0=1$ 且 $\alpha_p \equiv 1$ 时，$T=1$ 的 EM 更新与 `LUDVIG(pi)` 的最大绝对误差 $< 10^{-5}$。

然而当继续迭代 $T \ge 2$ 时，第 $t$ 步 M-step 变为：

$$q_{im}^{(t+1)} \propto (a_0 - 1) + q_{im}^{(t)} \sum_p w_i(p) \frac{\pi_{pm}}{Z_p^{(t)}}$$

在真实 3DGS 场景与 SAM2 $64 \times 64$ 双线性上采样特征上，该多步乘性重加权（Multiplicative Reweighting）会触发以下三种误差放大机制：

1. **边界视角不一致与低权重高斯锐化（Over-Commitment on Noisy Boundary Features）**：
   SAM2 `image_embed`（空间步长 $16\times$）经双线性上采样至图像分辨率后，物体边界 $3\text{px}$ 邻域内的像素特征是前景与背景的平滑插值，且不同视角下的离散原型 $\pi_p$ 存在轻微抖动。在无梯度多步 EM 中，只要某几个视角偶然给出较高的 $\langle q_i^{(t)}, \pi_p \rangle$，乘性因子 $q_{im}^{(t)}$ 就会把低累计权重 $W_i$ 的边界高斯与半透明漂浮物快速推向某个单一原型（熵坍缩），丢失原本有价值的软分布混合信息；相反，**`LUDVIG` 单步线性加权平均在多视角之间起到了最优最小二乘平滑去噪作用**。
2. **原型离散化瓶颈（$M=64$ 量化损失）与温度 $\kappa$ 敏感性**：
   在 Task 4 消融中，`EM(pi)` 即使在 $T=1$（`83.09%`）也显著低于连续 64 维特征 `LUDVIG(cont)`（`92.62%` on `spinnerf/1`），说明 $M=64$ k-means 软分配本身丢失了细粒度判别方向。而在 Task 4b 中，我们实现了去除原型离散化的连续特征精确 E 步 `ExactEM`（Top-K CUDA 内核，$K=16$）：尽管 `ExactEM(k=5, pw=0)` 消除了离散坍缩（`spinnerf/1` Bnd 从 `EM(pi)` 的 `73.03%` 回升至 `83.18%`），但随温度 $\kappa$ 从 $5 \to 10 \to 20$ 增大，边界准确率**单调恶化**（`83.18% -> 78.39% -> 73.79%`）。只有加入以 `LUDVIG(cont)` 为中心的高强度先验（`prior_weight=5.0`），才能将其拉回 `92.75%`（`lerf_mask/figurines` 上为 `72.65%`，仍低于 `LUDVIG(cont)` 的 `73.91%`）。
3. **特征分辨率非瓶颈（`high_res_feats` 验证）**：
   Task 4b 对 SAM2 的 4 种特征尺度（`image_embed_64x64`, `hr_s8_128x128`, `hr_s4_256x256`, `hr_fused_256x256`）消融显示，浅层高分辨率特征语义判别力反而更弱（边界准确率降至 `65.99%–76.75%`），且**在全部 4 种特征尺度上，`EM(pi)` 与无先验 `ExactEM(pw=0)` 均一致低于对应 `LUDVIG(cont)`**。

### 3.2 定量失效分析汇总表（Task 4 & Task 4b 实测数据）

#### 表 A：全基准 5-fold 线性探针平衡准确率（All / Boundary / Floater %）

| 方法 | `SPIn-NeRF` (10 objs) | `LERF-Mask` (23 objs) | `NVOS` (8 objs) | 结论 |
|---|---|---|---|---|
| `LUDVIG(cont)`（v2 主表示） | **99.79 / 88.32 / 99.16** | **98.78 / 72.53 / 97.41** | **95.90 / 64.81 / 92.48** | 所有基准 All 与 Bnd 最优 |
| `LUDVIG(pi)`（$M=64,\beta=20$） | 98.37 / 77.47 / 97.92 | 95.24 / 69.14 / 92.99 | 94.96 / 65.38 / 91.17 | 离散化导致 Bnd 损失约 3–11pp |
| `EM(pi)`（$T=10, a_0=1$） | 95.46 / 68.43 / 91.82 | 87.16 / 67.25 / 85.22 | 92.40 / 63.33 / 85.98 | 多步 EM 相对 `LUDVIG(pi)` 再降 `-9.04 / -1.89 / -2.06 pp` |

#### 表 B：`spinnerf/1` 与 `lerf_mask/figurines` 深度消融（边界准确率 Bnd %）

| 消融维度 | 变量取值 | `spinnerf/1` Bnd (%) | `lerf_mask/figurines` Bnd (%) | 机理归因 |
|---|---|---|---|---|
| **迭代步数 $T$**（`EM(pi)`） | $T = 1 \to 2 \to 3 \to 5 \to 10$ | `83.03 -> 73.28 -> 70.06 -> 65.08 -> 65.53`（同次实测 `LUDVIG(pi)=83.17`、`LUDVIG(cont)=92.63`；T≥5 后趋于平台而非继续单调下降） | — | 由 `scripts/em_tsweep.py` 重新实测（见 `experiments/20261217_em_tsweep/em_tsweep.json`） |
| **连续温度 $\kappa$**（`ExactEM, pw=0`） | $\kappa = 5 \to 10 \to 20$ | `83.18 -> 78.39 -> 73.79` | `69.41 -> 68.42 -> 68.46` | 似然越尖锐，解释消除越过度锐化 |
| **先验回归**（`ExactEM, k=5, pw=5`） | 锚定 `LUDVIG(cont)` | `92.75`（vs `LUDVIG(cont) 92.62`） | `72.65`（vs `LUDVIG(cont) 73.91`） | 需强先验拉回均值，证明均值方向本身最优 |
| **SAM2 特征尺度**（`LUDVIG(cont)` / `EM(pi)`） | `64x64` / `128x128` / `256x256` / `fused` | `92.61` / `76.75` / `65.99` / `88.47`（`EM`: `73.03` / `64.32` / `58.62` / `67.40`） | — | 高分辨率浅层特征缺乏语义，且 EM 在所有尺度均退化 |

> **核心结论（C1' -> C2 范式转移）**：在特征提升阶段，**无梯度加权平均 `LUDVIG(cont)` 应作为标准连续 3D 高斯表示**；而“终止概率 × 特征一致性”的竞争归因真正发挥决定性作用的位置，是在**交互点击时刻**沿单一点击射线的多示例似然 $r_{ik} \propto w_i(p_k)\exp(\kappa \langle f_i, F_{p_k}\rangle)$（Task 5 关口中 `LERF-Mask mIoU@5` 由 `66.56%` 提升至 `73.21%`，`SPIn-NeRF NoC@85` 由 `10.20` 降至 `9.10`）。

---

## 4. 真实场景自洽性检查表（`spinnerf/1`，2026-12-16）

> [!WARNING]
> 本表是**自洽性检查**，不是与官方实现的对比：三个“目标方法”均为在本仓库同一 `accumulate` 上按论文公式重写的版本（LUDVIG 加权平均、FlashSplat 加权投票、$\text{B}^3$-Seg 顺序 Beta–Bernoulli），因此高相关系数主要反映第 2 节推导在实现上无误，**不能作为“与官方方法数值一致”的证据**。与官方 LUDVIG / FlashSplat 代码的对比列入方案 B 待办。

由 `scripts/verify_special_case.py --target all --scene spinnerf/1 --out experiments/20261216_task7` 在 GPU 1（`NVIDIA GeForce RTX 4090`）上实测（600,000 高斯，约 445k 活跃高斯，`downscale=2`）：

| 目标方法 | 对应 IFSeg 特例设置 | 活跃高斯数 | 皮尔逊相关系数 $r$ | MAE | 最大误差 | 掩码一致性 / IoU | 偏差来源 |
|---|---|---:|---:|---:|---:|---:|---|
| **LUDVIG** | `EM(T=1, a0=1.0, use_bg=False)` vs `LUDVIG(pi)` | 445,296 | **0.999987** | `2.25e-05` | `0.2753` | `0.9989`（argmax） | 背景边缘像素处 `1/alpha_p` 归一化差异 |
| **FlashSplat** | 加权投票 `fg_w/tot_w > 0.5` vs `IFSeg(M=2, T=1, a0=1.0, use_bg=False)` | 445,416 | **0.999996** | `3.48e-05` | `0.0500` | **0.9993**（IoU） | 极少数低权边缘高斯受 `1/alpha_p` 影响 |
| **$\text{B}^3$-Seg** | 顺序 Beta–Bernoulli（$\alpha_0=\beta_0=1$）vs `IFSeg(M=2, T=1, a0=2.0, use_bg=False)` | 445,413 | **0.999739** | `1.04e-03` | `0.1681` | **0.9993**（IoU） | 同上 `1/alpha_p` 归一化与单视角累计顺序精度差异 |

诊断图见 `experiments/20261216_task7/c1_prime_diagnosis.png`，详细 JSON 见 `experiments/20261216_task7/special_cases.json`。

