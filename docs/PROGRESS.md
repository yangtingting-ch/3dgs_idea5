# 进度

| Task | 状态 | 完成日期 | 关键结果 / 产物 |
|---|---|---|---|
| 1 环境、数据和文献核对 | 已完成 | 2026-12-15 | 环境 `ifseg`、20 场景 3DGS 重建、3 个数据适配器、`related_work.md`、`tests/test_data.py` 与 `tests/test_render.py` 全部通过（4 passed） |
| 2 教师特征、原型和 LUDVIG 基线 | 已完成 | 2026-12-15 | `accumulate`/`ray_weights`、SAM2 PCA 缓存、GPU k-means 原型与 LUDVIG 提升完成；`spinnerf/1` LUDVIG 耗时 `6.71s`（RTX 4090）；全部 8 项测试通过 |
| 3 EM 混合蒸馏（对照） | 已完成 | 2026-12-15 | `lift_em` 实现完成；`spinnerf/1` (`T=10, downscale=2`) 耗时 `30.92s`（RTX 4090）；全部 12 项测试通过 |
| 4 评测框架和前提验证关口 | 已完成（关口 FAIL） | 2026-12-15 | 关口 **FAIL**（`98805ea`）：3 个数据集全部未达标，用户选择提前验证精确 E 步与高分辨率特征 |
| 4b 精确 E 步与特征层补充验证 | 已完成 | 2026-12-15 | Top-K CUDA + `ExactEM`（20 passed）与 SAM2 4 种特征尺度消融完成；排除离散化与分辨率瓶颈，确认转入 v2 主线 |
| 5 连续特征上的射线级点击似然（关口） | 未开始 | | 待用户确认按 v2 执行指导开始 |
| 6 交互查看器 | 未开始 | | |
| 7 统一视角与混合 EM 分析 | 未开始 | | |
| 8 基线、基准和消融 | 未开始 | | |
| 9 写作缓冲 | 未开始 | | |

## 关口记录

- **日期与产物**：2026-12-15，报告见 `experiments/20261215_gate/report.md`（图表：`gate_probe_bars.png`、`gate_sweep_heatmap.png`），GPU：`NVIDIA GeForce RTX 4090`。
- **关口结果**：**FAIL**（`passed_datasets = []`；通过条件要求至少 2 个数据集上 `EM(pi)` 边界平衡准确率 $\ge \text{LUDVIG}(\pi) + 5\text{pp}$ 且 floater 子集无退化）。
- **核心汇总数据（5-fold 线性探针平衡准确率 % / 1-click BIoU %）**：
  - `spinnerf`（10 对象）：LUDVIG(pi) All/Bnd/Flt = `98.37 / 77.47 / 97.92`，LUDVIG(cont) = `99.79 / 88.32 / 99.16`，EM(pi) = `95.46 / 68.43 / 91.82`（$\Delta\text{Bnd} = -9.04\text{pp}$，$\Delta\text{Flt} = -6.10\text{pp}$；1c-BIoU `1.08 / 0.83`）。
  - `lerf_mask`（23 对象）：LUDVIG(pi) = `95.24 / 69.14 / 92.99`，LUDVIG(cont) = `98.78 / 72.53 / 97.41`，EM(pi) = `87.16 / 67.25 / 85.22`（$\Delta\text{Bnd} = -1.89\text{pp}$，$\Delta\text{Flt} = -7.77\text{pp}$；1c-BIoU `11.75 / 8.67`）。
  - `nvos`（8 对象）：LUDVIG(pi) = `94.96 / 65.38 / 91.17`，LUDVIG(cont) = `95.90 / 64.81 / 92.48`，EM(pi) = `92.40 / 63.33 / 85.98`（$\Delta\text{Bnd} = -2.06\text{pp}$，$\Delta\text{Flt} = -5.19\text{pp}$）。
  - `(M, beta)` 网格扫描（`M in {32,64,128}`, `beta in {10,20,40}`）：9 组配置在代表场景上的 $\Delta\text{Bnd}$ 全部为负（`-4.94pp` 到 `-0.46pp`）。
- **定位根因（基于 `spinnerf/1` 消融）**：
  - `EM(T=1)` 与 `LUDVIG(pi)` 完全一致（`83.09%` bnd），但随 `T=2,3,5,10` 逐步跌至 `65.54%`；
  - 修改 `a0 in {1.01,1.05,1.2,2.0}`、改小 `beta in {5,10}`、以及切换 `KL-EM` 目标（`83.11% -> 64.58%`）均出现同样退化，而连续 64 维特征 `LUDVIG(cont)` 达 `88.32%`（`spinnerf`）/ `72.53%`（`lerf_mask`）；
  - 根因在于：多步逆渲染更新会在 SAM2 64×64 双线性上采样特征的视角不一致边界与低权重 floater 上放大噪声并锐化丢失子簇软分布结构，而加权平均 (`LUDVIG`) 反而在多视角间起到了平滑去噪作用。
- **用户决定（2026-12-15）**：用户选择先提前验证 Task 9 连续特征精确 E 步（方案 2）。
  - **Task 9 验证结果（GPU 1 `NVIDIA GeForce RTX 4090`）**：实现 Top-K CUDA 内核（`ifseg/cuda/topk_kernel.cu`，`K=16`）与连续 vMF 混合 EM（`ifseg/lift/exact_em.py`），`pytest -v tests` **20 passed**。
  - `spinnerf/1`：`ExactEM(k=5, pw=0)` All/Bnd/Flt = `99.66 / 83.18 / 99.31`（29.2s），`ExactEM(k=5, pw=5)` = `99.84 / 92.75 / 99.74`；对比 `LUDVIG(pi)` = `99.35 / 83.11 / 98.99`、`LUDVIG(cont)` = `99.86 / 92.62 / 99.79`。
  - `lerf_mask/figurines`：`ExactEM(k=5, pw=0)` = `97.99 / 69.41 / 96.75`（152.7s），`ExactEM(k=5, pw=5)` = `99.36 / 72.65 / 99.03`；对比 `LUDVIG(pi)` = `92.98 / 68.48 / 90.13`、`LUDVIG(cont)` = `99.67 / 73.91 / 98.36`。
  - **关键洞察**：去除原型离散化并改用精确 Top-K E 步后，确实逆转了 `EM(pi)` 的大幅退化并超越 `LUDVIG(pi)`，但与 `LUDVIG(cont)` 相比，随着 `kappa` 增大（`5 -> 10 -> 20`），无先验 `ExactEM(pw=0)` 在边界上单调下降（`83.18% -> 78.39% -> 73.79%`）；加入 `pw=5` 才将其拉回 `LUDVIG(cont)` 附近。
  - **多尺度特征补充验证（2026-12-15，`spinnerf/1`）**：按用户要求对比 `image_embed_64x64`、`hr_s8_128x128`、`hr_s4_256x256`、`hr_fused_256x256` 四种特征源，发现 `high_res_feats` 语义弱于 `image_embed`（`LUDVIG(cont)` Bnd 从 `92.61%` 降至 `76.75% / 65.99% / 88.47%`），且在全部 4 种分辨率下 `EM(pi)` 与无先验 `ExactEM` 均未能超过 `LUDVIG(cont)`。待用户确认最终主线（建议转 **方向 B：`LUDVIG(cont)` + 射线级点击后验 C2**，进入 Task 5）。

## 问题与决定
- 2026-12-14：远程缺少 Replica 与 ScanNet++ 数据集，用户决定暂不使用，先使用现有数据集（SPIn-NeRF、NVOS、LERF-Mask）。
- 2026-12-14：远程访问 GitHub 采用 Deploy Key 方案。
- 2026-12-16：根据 Task 4（关口 FAIL）与 Task 4b（Top-K `ExactEM` 与 SAM2 多尺度特征层消融）结果，将 `docs/EXECUTION_GUIDE.md` 修订为 **v2**：默认高斯表示改为 `LUDVIG(cont)`，核心贡献聚焦 **C2（连续特征上的射线级点击似然）** 与 **C1'（混合 EM 失效的系统分析）**，并在 Task 5 设置新关口检验 `credit=ray` vs `credit=seed`。
