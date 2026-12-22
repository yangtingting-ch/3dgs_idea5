# 进度

| Task | 状态 | 完成日期 | 关键结果 / 产物 |
|---|---|---|---|
| 1 环境、数据和文献核对 | 已完成 | 2026-12-15 | 环境 `ifseg`、20 场景 3DGS 重建、3 个数据适配器、`related_work.md`、`tests/test_data.py` 与 `tests/test_render.py` 全部通过（4 passed） |
| 2 教师特征、原型和 LUDVIG 基线 | 已完成 | 2026-12-15 | `accumulate`/`ray_weights`、SAM2 PCA 缓存、GPU k-means 原型与 LUDVIG 提升完成；`spinnerf/1` LUDVIG 耗时 `6.71s`（RTX 4090）；全部 8 项测试通过 |
| 3 EM 混合蒸馏（对照） | 已完成 | 2026-12-15 | `lift_em` 实现完成；`spinnerf/1` (`T=10, downscale=2`) 耗时 `30.92s`（RTX 4090）；全部 12 项测试通过 |
| 4 评测框架和前提验证关口 | 已完成（关口 FAIL） | 2026-12-15 | 关口 **FAIL**（`98805ea`）：3 个数据集全部未达标，用户选择提前验证精确 E 步与高分辨率特征 |
| 4b 精确 E 步与特征层补充验证 | 已完成 | 2026-12-15 | Top-K CUDA + `ExactEM`（20 passed）与 SAM2 4 种特征尺度消融完成；排除离散化与分辨率瓶颈，确认转入 v2 主线 |
| 5 连续特征上的射线级点击似然（关口） | 已完成（关口 PASS） | 2026-12-16 | 26 tests passed（3M 高斯 `P50=37.20ms / P95=61.98ms`）；混合核模型在 `LERF-Mask` 达 `NoC85=10.78 / mIoU@5=73.21% / BIoU=46.71%`（`ray` 显著优于 `seed` 66.56% 与 `EM(pi)` 23.54%），`SPIn-NeRF` `NoC85=9.10`（vs `seed` 10.20），停在关口待确认进 Task 6 |
| 6 交互查看器 | 已完成 | 2026-12-16 | `ifseg/viewer/app.py`（`ViewerController` + `viser 1.1.1` 服务）、`tests/test_viewer_e2e.py` 通过；`spinnerf/1`（600k 高斯）点击+渲染总延迟 `P50=54.43ms / Max=110.26ms`（`<0.2s`）；远程 `tmux` 会话 `ifseg_viewer` 端口 `8080` 已启动（HTTP 200） |
| 7 统一视角与混合 EM 分析 | 已完成 | 2026-12-16 | 完成 `docs/derivations.md`（统一框架、特例推导与 C1' 分析）、`ifseg/lift/special_cases.py`、`scripts/verify_special_case.py` 及 `tests/test_special_cases.py`（PASSED）；`spinnerf/1` 自洽性检查（非官方代码对比）：LUDVIG `r=0.999987`、FlashSplat `r=0.999996 (IoU=0.9993)`、$\text{B}^3$-Seg `r=0.999739 (IoU=0.9993)`；生成 `c1_prime_diagnosis.png` |
| 8 基线、基准和消融 | 已完成 | 2026-12-16 | 实现 LUDVIG/FlashSplat/SAGA 适配器（`tests/test_baselines.py` 1 passed）；全量主实验与 15 组消融实验完成（`experiments/20261216_main/`）：`SPIn-NeRF` `ours` NoC85=`9.10` / BIoU=`17.43%`（vs LUDVIG `14.50`/FlashSplat `10.90`/SAGA `10.50`），`LERF-Mask` `ours` NoC85=`10.78` / BIoU=`46.71%`（vs LUDVIG `17.28`/FlashSplat `10.94`/SAGA `16.83`）；同卵物体失败率未统计（原“0%”无依据已撤回）；基线为本仓库简化复现，非官方实现 |
| 9 写作缓冲 | 已完成 | 2026-12-17 | 跨数据集论文汇总表（`experiments/20261216_paper/paper_summary.{md,tex}`）、失败案例可视化（`figs/failure_cases.png`），全量 `pytest -v tests` **29 passed in 13.49s**（GPU 1 RTX 4090） |

## 方案 B（v3 顶会冲刺路线，2026-12-17 确认）

| 阶段 | 状态 | 完成日期 | 关键结果 / 产物 |
|---|---|---|---|
| B0 诚信修正 | 已完成 | 2026-12-17 | 实测 `EM(pi)` T-sweep（`83.03→73.28→70.06→65.08→65.53`），撤回无依据数字，统一延迟口径，明确 Task 7 为自洽性检查（`312b271`） |
| B1 协议与数据 | 已完成（关口 B1） | 2026-12-17 | 锁定 `configs/splits.yaml`（严格 dev/test 划分），实现 `ifseg/eval/{nvos_eval,stats}.py` 与多 seed 点击扰动；`tests/test_b1_protocol.py` + `test_eval.py`（9 passed）；`dev` 集 3-seed 关口评测完成（`experiments/20261217_b1_dev/report.md`），NVOS dev `mIoU=87.37% / Acc=96.33%` |
| B2 官方基线 | 已完成（关口 B2） | 2026-12-17 | 接入官方 `LUDVIG` 图扩散（`ludvig_official.py`）、`FlashSplat`（`multi_instance_opt`）及强基线 `SAM2` 视频传播（`sam2_prop_adapter.py`）；`dev` 集关口评测完成（`experiments/20261217_b2_dev/report.md`）：`sam2_prop` 达 `SPIn-NeRF NoC85=7.33/mIoU@1=83.59%`、`LERF NoC85=5.20/mIoU@1=82.34%`、`NVOS=88.87%`（P50 ~4.3s），确立 B3 追赶目标 |
| B3 方法补强（硬关口） | 已完成（通过关口 B3） | 2026-12-18 | 实现 `DenseRaySession`（`ifseg/interact/dense_ray.py`：全像素 Top-K 射线特征归因 + 3D 引导 SAM2 精修 + 平方根先验径向 MAP，`tests/test_dense_ray.py` 1 passed）；锁定 `k=10, p=2.0`，用户确认通过关口 B3 进入 B4 |
| B4 完整基准与严格延迟测量 | 已完成（关口 B4 冻结） | 2026-12-20 | 封闭 `test` 集 26 对象一次性评测完成并冻结（`experiments/20261220_b4_test/table_test.{md,csv}`）：`ours_b3` 在 `LERF-Mask` 达 `NoC85=5.18 / mIoU@1=75.50% / mIoU@5=82.21%`（vs `FlashSplat` `p=0.0061`）、`NVOS` 达 `89.11% / Acc=98.50%`（vs `FlashSplat` `p=0.0312`，超 `SAM2Prop` `+7.49pp`）、`SPIn-NeRF` 达 `NoC85=8.67 / BIoU=12.87%`（vs `FlashSplat`/`SAM2Prop` `p=0.0156`），速度比 `SAM2Prop` 快 ~27–52×；同卵物体失败率 `0/4 (0.0%)` |
| B5 写作与演示 | 已完成 | 2026-12-20 | 由冻结 JSON 自动生成最终论文汇总（`experiments/20261220_b5_paper/paper_final.{md,tex}`）、3 张终稿图表（`figs/{noc_curves_test,ablation_bars_test,latency_breakdown}.png`）与交互演示视频 `viewer_demo.mp4`（58 帧，504×283@10fps） |

## 前馈式 2D-3D 交互 3DGS 分割路线（`docs/DESIGN_FEEDFORWARD.md`，2026-12-22 确认）

| 阶段 | 状态 | 完成日期 | 关键结果 / 产物 |
|---|---|---|---|
| F1 数据与主干打通 | 已完成（关口 F1） | 2026-12-22 | 实现 `ifseg/feedforward/{dataset,backbone}.py`；`SceneSplat` 预训练 PTv3（11 通道 → 768 维）`strict=True` 加载并前向通过；预缓存 50 `train` + 5 `val`（169 验证实例）ScanNet 3DGS 场景特征（~5s/场景） |
| F2 前馈解码器与同域验证 | 已完成（关口 F2） | 2026-12-22 | 实现 `GaussianInteractiveDecoder`（1.19M 参数，Opacity-Covariance 质量门控 + Super-Token 双向交叉注意力 + Modality Dropout `p=0.4`）；ScanNet `val`（5 场景 168 实例，20 epoch）单模型双模式达 **Pure-3D**: `NoC85=8.18 / mIoU@1=52.57% / mIoU@5=69.94%`（`14.05ms`），**2D-3D Guided**: `NoC85=5.73 / mIoU@1=74.19% / mIoU@5=81.63%`（`13.87ms`，较 Pure-3D `mIoU@1 +21.62pp / NoC85 -2.45`） |
| F3 零样本跨域关口 | 已完成（关口 F3） | 2026-12-22 | 预缓存 14 个冻结 `test` 场景 `SceneSplat` 特征（`116.0s`），实现 `FeedForward3DGSSession`（`test_f3_session.py` 1 passed）；26 对象 3-seed 零样本评测完成（`experiments/20261222_f3_zeroshot/table_f3.md`）：`ff_pure3d`（无 2D 掩码，27–36ms）在 `SPIn-NeRF` 达 `mIoU@5=75.91% / BIoU=11.98%`（超 `FlashSplat`/`LUDVIG`/`SAM2Prop`），在 `NVOS` 达 `75.12% / BIoU=21.94%`（超 `FlashSplat` `+5.60pp`）；`ff_guided2d` 首击大涨（`LERF-Mask mIoU@1 10.34%→53.02%`，`+42.68pp`），但多击后因 `evidence_2d` 负背景射线过饱和与多轮点击分布偏移出现退化（`NVOS 41.97%`），已定位根因待下一轮修复 |
| F4 2D-3D 多击融合修复与 40-epoch 训练 | 已完成（关口 F4） | 2026-12-22 | 修复 3 个核心瓶颈（体素最大透明度聚合、锐利 SAM2 掩码 `[0.05,0.95]` + 前表面 `wc>=0.05`、分视角有界概率平均 + 纠错视角防抹除），先在 6 个 `dev` 场景验证通过；ScanNet 40-epoch 训练（`f4_decoder`）在 `val` 168 实例上达 **2D-3D Guided `NoC85=4.18 / mIoU@1=79.37% / mIoU@5=86.33%`（`17.8ms`）**、**Pure-3D `NoC85=7.87 / mIoU@5=71.00%`**，并完成 `--no-quality-gate` 消融对照；冻结 26 对象 `test` 零样本复测（`experiments/20261222_f4_test/table_f4.md`）：`ff_guided2d` 在 `NVOS` 暴涨 `+29.98pp` 至 **`71.95%`**（超 `FlashSplat`），在 `SPIn-NeRF` `NoC85` 从 `18.67→12.00`、`mIoU@3` 达 **`75.98%`**（`59.6ms`），`ff_pure3d` 在 `SPIn-NeRF` 达 **`mIoU@5=78.58% / BIoU=14.11% / NoC90=17.19`**（全面超越含 `ours_b3` 在内的所有免训练方法，`33.2ms`） |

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
- **Task 5 关口结果（v2 混合核查询头 + `topk_crop` 重测，2026-12-16，`experiments/20261216_task5_v2/report.md`，GPU 4 `NVIDIA GeForce RTX 4090 D`）**：
  - **关口判定**：**PASS**。
  - **测试与延迟**：`pytest -v -s tests` **26 passed**（`f3a7c70`）；300 万高斯单次点击+打分延迟：`P50=37.20ms, P95=61.98ms`（`RTX 4090 D`）；`LERF-Mask` 端到端中位点击延迟 `27.9ms`（`topk_crop` 单像素 `0.72ms` vs `ray_weights` `1.30ms`）。
  - **SPIn-NeRF（10 对象）**：`LUDVIG(cont)+ray` NoC@85/90 = `9.10 / 14.00`，mIoU@1/3/5 = `14.27 / 66.90 / 77.35%`，BIoU = `18.22%`；对比 `LUDVIG(cont)+seed` `10.20 / 14.30`（`13.36 / 60.85 / 77.54%`，BIoU `17.09%`），`EM(pi)+ray` `13.30 / 18.80`（BIoU `9.50%`），`ExactEM+ray` `8.70 / 13.60`（BIoU `19.42%`）。
  - **LERF-Mask（18 多视图对象，5 单视图跳过）**：`LUDVIG(cont)+ray` NoC@85/90 = `10.78 / 14.61`，mIoU@1/3/5 = `36.67 / 58.76 / 73.21%`，BIoU = `46.71%`（较纯线性版 `NoC85` 降 7.22 次、`mIoU@5` 涨 +28.75pp、`BIoU` 涨 +13.96pp）；对比 `seed` `10.33 / 14.61`（`34.85 / 55.55 / 66.56%`），`EM(pi)+ray` `19.06 / 19.06`（`23.54%`），`ExactEM+ray` `11.78 / 14.72`（`59.69%`）。
  - **用户决定**：待用户确认进入 Task 6。

## 问题与决定
- 2026-12-14：远程缺少 Replica 与 ScanNet++ 数据集，用户决定暂不使用，先使用现有数据集（SPIn-NeRF、NVOS、LERF-Mask）。
- 2026-12-14：远程访问 GitHub 采用 Deploy Key 方案。
- 2026-12-16：根据 Task 4（关口 FAIL）与 Task 4b（Top-K `ExactEM` 与 SAM2 多尺度特征层消融）结果，将 `docs/EXECUTION_GUIDE.md` 修订为 **v2**：默认高斯表示改为 `LUDVIG(cont)`，核心贡献聚焦 **C2（连续特征上的射线级点击似然）** 与 **C1'（混合 EM 失效的系统分析）**，并在 Task 5 设置新关口检验 `credit=ray` vs `credit=seed`。
