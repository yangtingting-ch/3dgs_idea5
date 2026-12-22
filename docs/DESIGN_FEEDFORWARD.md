# 前馈式 2D-3D 协同交互 3DGS 分割方案设计（Feed-Forward Interactive 3DGS Segmentation）

> 起草日期：2026-12-22（待导师审阅确认后再开始编码）

---

## 1. 研究动机与核心定位

- **现有范式的两难**：
  1. **2D 免训练提升（FlashSplat / LUDVIG / SAM2Prop / 我们此前的 B3）**：强依赖点击视图的 2D 掩码或耗时的视频传播（4–5 秒/击），无法利用大规模 3D 场景几何先验；手写后验规则在漂浮物、多轮纠错与跨视角补全上缺乏端到端学习能力。
  2. **纯 3D 前馈点云交互分割（AGILE3D / Point-SAM / PartSAM）**：面向干净表面点云，未针对 3DGS 的各向异性协方差、半透明漂浮物与非均匀密度设计；且完全丢弃 2D 掩码条件在跨域零样本场景（如 LERF-Mask 桌面小物体、SPIn-NeRF 室外物体）上泛化困难。
- **我们的核心主张（Feed-Forward Dual-Modal 3DGS Interactive Segmenter）**：
  提出首个面向 3DGS 的**端到端前馈交互分割框架**：以预训练原生 3DGS 主干（`SceneSplat` PTv3）一次性编码全场景 3D 高斯几何-语义表征；每次点击时将 **3D 点击提示** 与可选的 **点击视图 2D 软掩码反投影提示** 注入轻量的 **Gaussian-Aware Cross-Attention 交互解码器**，单次前向（`< 30ms` 解码）直接输出 3D 高斯掩码。

---

## 2. 现有服务器数据与预训练资产（已核实）

| 资产 | 路径 | 规模与内容 | 用途 |
|---|---|---|---|
| **ScanNet 3DGS 训练集** | `/data/datasets/3dgs_dataset/base_3dgs/scannet_mcmc_3dgs_lang_base/train` | **50 场景**（含 `coord/color/opacity/quat/scale/normal/instance/segment200.npy` 与 `cameras.json`） | 端到端交互解码器主训练集（每场景约 20–50 个实例，共 ~1500+ 3D 实例） |
| **ScanNet 3DGS 验证集** | `.../scannet_mcmc_3dgs_lang_base/val` | **5 场景**（含 `instance.npy` 与 `pc_instance.npy`） | 同域交互验证集（调参与早停） |
| **3RScan 3DGS** | `/data/datasets/3dgs_dataset/3rscan_mcmc_3dgs` | **26 场景**（`point_cloud_30000.ply` + `sceneverse_3rscan` 标注） | 可选训练扩充或室内跨域评测 |
| **SPIn-NeRF / LERF-Mask / NVOS** | 本仓库已建好的 20 场景 + B4 冻结基线 | **26 个封闭测试对象** + 完整 `FlashSplat`/`LUDVIG`/`SAM2Prop`/`DenseRay` 基线 | **零样本跨域评测（Zero-Shot Cross-Dataset Benchmark）** |
| **SceneSplat 预训练权重** | `/data/ytt/Interactive3DGS/SceneSplat/checkpoint/` | `lang-pretrain-concat-scan-ppv2-matt-mcmc-wo-normal-contrastive.pth`、`dinov2-pretrain-...pth` 等 4 个权重 | 原生 3DGS 场景编码器（冻结或 LoRA/轻微调） |
| **运行环境** | conda `scenesplat` | `torch 2.5.0`、`spconv 2.3.8`、`flash_attn 2.8.4`、`torch_scatter`、`pointops` 均已就绪 | 直接运行 PTv3 主干与前馈交互解码器 |

---

## 3. 网络架构与张量流

### 3.1 阶段一：每场景一次的前馈 3DGS 场景编码（Scene Encoder，加载时运行 1 次）
- **输入**：高斯原语集合 $\mathcal{G} = \{(\mu_i, q_i, s_i, o_i, c_i)\}_{i=1}^N$（坐标、四元数、各向异性尺度、不透明度、DC 颜色；体素下采样网格 `grid_size=0.02`）。
- **主干**：复用 `SceneSplat` 预训练 **PTv3（Point Transformer v3）** 编码器（支持先冻结主干仅训解码器快速验证，再解冻末层微调）。
- **输出**：
  - 逐高斯 3D 语义-几何特征 $H_{\text{3D}} \in \mathbb{R}^{N \times C}$（$C = 128$，经线性投影对齐）；
  - 逐高斯质量门控特征 $g_i = \text{MLP}(o_i, \log s_i, \|s_i\|_{\max}/\|s_i\|_{\min})$（显式刻画半透明漂浮物与极细长各向异性高斯）。

### 3.2 阶段二：每次点击的 2D-3D 协同提示编码（Prompt Encoder）
在第 $t$ 次交互点击时，给定历史点击集合 $\{(p_k, y_k)\}_{k=1}^t$（$y_k \in \{0, 1\}$）：
1. **3D 点击提示流（始终可用）**：
   - 将点击像素通过 Top-K 射线最大贡献高斯（或 3D 点选）映射为 3D 锚点 $x_k \in \mathbb{R}^3$，构造点击 Query Token：
     $$Q_k = \text{PE}_{\text{3D}}(x_k) + E_{\text{type}}(y_k) + E_{\text{step}}(k) \in \mathbb{R}^{C}$$
   - 同时保留上一轮预测的 3D 掩码概率 $m^{(t-1)} \in [0, 1]^N$ 作为稠密状态输入（第 1 击时全 0）。
2. **点击视图 2D 掩码条件流（可选，训练时做 Modality Dropout）**：
   - 在当前点击视图上运行 SAM2 得到 2D 软掩码 $p_v(u) \in [0, 1]$，经 Top-K CUDA 投影得到逐高斯 2D 证据向量 $e_i^{\text{2D}} = [E_i^+, E_i^-, E_i^+ + E_i^-] \in \mathbb{R}^3$（无 2D 提示时置 0 并置 `has_2d=0` 标志位）。
   - 将 $[m^{(t-1)}_i, e_i^{\text{2D}}, \text{has\_2d}]$ 经轻量 MLP 融合进当前轮的高斯特征：
     $$\tilde{H}_i^{(t)} = H_{\text{3D}, i} + \text{Gate}(g_i) \odot \text{MLP}_{\text{prompt}}(m^{(t-1)}_i, e_i^{\text{2D}}, \text{has\_2d})$$
   - **关键创新点（Opacity-Covariance Gated Fusion）**：用高斯自身的不透明度与各向异性门控 $\text{Gate}(g_i)$ 调制 2D 投影提示的注入强度——半透明漂浮物即使在 2D 投影中沾到前景概率，门控也能自动抑制其错误激活！

### 3.3 阶段三：前馈式 Gaussian Cross-Attention 交互解码器（Interactive Decoder）
- 参照 AGILE3D / SAM Decoder，堆叠 $L = 3$ 层 **双向交叉注意力（Click Queries $\leftrightarrow$ Superpoint / Voxel-Pooled Gaussian Tokens）**：
  1. 先按 PTv3 最深层/次深层体素（约 2,000–4,000 个 Gaussian super-tokens，按不透明度加权池化）做全场景全局交互，确保复杂度 $O(T \cdot M_{\text{tok}})$，单次解码 `< 15ms`；
  2. 每层包含：`Query-to-Scene Cross-Attention` → `Query Self-Attention` → `Scene-to-Query Cross-Attention`（让全局场景 token 感知所有正/负点击与 2D 提示）；
  3. 输出头：将更新后的场景 token 上采样回逐高斯，与目标 Mask Token 点积生成逐高斯 logits $\hat{z}^{(t)} \in \mathbb{R}^N$，即 $\hat{m}^{(t)} = \sigma(\hat{z}^{(t)})$。

---

## 4. 训练策略与损失函数

- **交互模拟训练（Iterative Click Simulation，类似 RITM / AGILE3D）**：
  - 每个训练样本从 ScanNet 3DGS 场景中随机采样 1 个目标实例（`instance.npy`）；
  - 前向模拟 $K \in [1, 5]$ 轮点击：前 $K-1$ 轮不回传梯度，根据当前预测的 FN/FP 最大连通区域采样下一击（带随机扰动）；最后 1 轮回传梯度；
  - **2D 掩码条件模拟（训练期免重跑 SAM2，极速训练）**：在训练场景上用 `cameras.json` 将当前目标的 3D GT 实例（或加边界膨胀/腐蚀噪声的伪 2D 掩码）投影/反投影模拟点击视图的 2D 软掩码提示，以概率 $p_{\text{drop}} = 0.4$ 做 **Modality Dropout**（40% 概率只给纯 3D 点击、60% 概率给 2D 掩码提示 + 3D 点击）。
- **损失函数**：
  $$\mathcal{L} = \lambda_{\text{bce}}\,\mathcal{L}_{\text{Focal}}(\hat{z}, y) + \lambda_{\text{dice}}\,\mathcal{L}_{\text{Dice}}(\hat{m}, y) + \lambda_{\text{flt}}\,\mathcal{L}_{\text{Opacity-Weighted-BCE}}(\hat{z}, y)$$
  其中后两项对前景小物体与边界/低不透明度漂浮物提供精细监督。

---

## 5. 评测协议与对比基线

1. **同域评测（ScanNet 3DGS `val`，5 场景全部实例）**：
   - 对比：纯 3D 模式（无 2D 掩码）vs 2D-3D 协同模式 vs AGILE3D / 点云基线，报告 NoC@85、NoC@90、mIoU@1/3/5。
2. **零样本跨域评测（SPIn-NeRF `test` 7 对象、LERF-Mask `test` 13 对象、NVOS `test` 6 对象）**：
   - **完全不微调**，直接将 ScanNet 上训练好的前馈模型零样本迁移到这 3 个基准，直接对比我们已冻结的 B4 强基线：
     - `FlashSplat`、`LUDVIG (GraphDiff)`、`SAM2Prop`、`DenseRay-MAP (B3)`；
   - 同时对比 **纯 3D 极速模式（`< 20ms`，无需 2D 视图）** 与 **2D-3D 协同高精度模式**，用实测数据回答“2D 掩码条件给前馈 3DGS 模型带来多少跨域增益”。

---

## 6. 最小可行性验证路线（Phase 1 关口）

在投入大规模训练前，建议分三步快速验证（每步设关口）：
1. **F1 数据与主干打通（1–2 天）**：打通 `scenesplat` 环境下加载 `lang-pretrain` 预训练权重对 ScanNet 3DGS 提取特征，以及 `instance.npy` 交互点击采样 DataLoader。
2. **F2 前馈解码器原型与同域验证（2–3 天）**：在 50 个 ScanNet 3DGS 训练场景上训练 `GaussianInteractiveDecoder`（含 Modality Dropout），在 `val` 上验证纯 3D 与 2D-3D 协同两种模式的 NoC@85 与 mIoU@1/5。
3. **F3 零样本跨域关口（1–2 天）**：将 F2 模型直接零样本跑在我们冻结的 `SPIn-NeRF / LERF-Mask / NVOS` 测试集上，与 B4 冻结基线正面对比，决定是否扩充 `3RScan` / 解冻主干微调。
