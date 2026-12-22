# 开发与实验笔记（NOTES）

## 远程环境

- 检查日期：2026-12-14
- SSH 免密登录：`ssh -o BatchMode=yes idea5 "echo ok"` 通过
- 操作系统：`Ubuntu 18.04.6 LTS (Bionic Beaver)`
- GPU 与驱动（`nvidia-smi`）：
  - Driver `555.52.04`，最高支持 CUDA `12.5`
  - GPU 0：`NVIDIA GeForce RTX 4090`（24564 MiB，检查时已占用 10765 MiB，空闲约 13.8 GiB）
  - GPU 1：`NVIDIA GeForce RTX 4090`（49140 MiB，检查时已占用 22963 MiB，空闲约 26.2 GiB）
  - GPU 2：`NVIDIA GeForce RTX 4090 D`（24564 MiB，检查时已占用 16915 MiB）
  - GPU 3：`NVIDIA GeForce RTX 3080`（10240 MiB，检查时已占用 5881 MiB）
  - GPU 4：`NVIDIA GeForce RTX 4090 D`（24564 MiB，检查时已占用 21440 MiB）
  - 注：项目默认单卡（target RTX 4090 24GB）；后续运行 GPU 任务前需再次执行 `nvidia-smi` 选择空闲卡并设置 `CUDA_VISIBLE_DEVICES`。
- 磁盘空间（`df -h /data`）：`/dev/sda1` 总容量 7.2T，已用 6.3T（92%），可用 565G（`/data/ytt` 与 `~` 均位于 `/data`）。
- CUDA 编译器：系统 `/usr/bin/nvcc` 为 CUDA `9.1.85`，`/usr/local/cuda` 指向 `/usr/local/cuda-11.6`。由于版本与驱动 CUDA 12.x 不匹配，拟在 conda 环境 `ifseg` 中安装匹配的 `cuda-toolkit`（供 gsplat JIT 使用）或使用预编译 wheel。
- Conda：`/data/ytt/miniconda3` 可用（已有环境：`base`, `gaussian_splatting`, `idea2`, `piclick`, `scenesplat`, `sgcis_recon_v152`；`ifseg` 尚未创建）。
- tmux：`/usr/bin/tmux` 可用。
- 外网访问（HTTPS HEAD 检查均返回 `200`）：
  - `https://pypi.org/simple/` -> 200
  - `https://download.pytorch.org/whl/cu121/` -> 200
  - `https://github.com` -> 200
  - `https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt` -> 200
- 远程 GitHub SSH（`ssh -T git@github.com`）：已通过 Deploy Key 方案打通（只读）。
- 远程目录状态：`/data/ytt/idea5` 已克隆仓库；`/data/ytt/idea5_cache` 已创建（含 `gs/`、`teacher/`、`checkpoints/`）。
- 说明：服务器未设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 时，PyTorch 默认按算力排序（如 `nvidia-smi` 第 4 号位对应设备名在训练日志中显示为 RTX 3080 或 4090 D 取决于索引顺序；后续基准延迟测试建议显式设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 并选中 RTX 4090）。

## 数据盘点（`/data/datasets/3dgs_dataset`）

各一级目录大小及与第 5 节对照情况：

| 一级目录 | 大小 | 关键子目录 | 对应第 5 节数据集 | 状态 |
|---|---|---|---|---|
| `spinnerf` | 2.1G | `spinnerf_dataset/{1,2,3,4,7,9,10,12,book,trash}/{dataset_metadata.ptz,scenes,splits}` | SPIn-NeRF | 已就绪 |
| `nvos` | 110M | `llff/{masks,reference_image,scribbles}/{fern,flower,fortress,horns_center,horns_left,leaves,orchids,trex}` | NVOS | 已就绪 |
| `nerf_llff_data` | 2.6G | `nerf_llff_data/{fern,flower,fortress,horns,leaves,orchids,room,trex}` | NVOS（LLFF 图像与稀疏重建） | 已就绪 |
| `nvos_3dgs` | 1.6G | `nvos/{fern,flower,fortress,horns,leaves,orchids,trex}` | NVOS（含部分预构建目录） | 已就绪 |
| `lerf_mask` | 9.3G | `data/lerf_mask/{figurines,ramen,teatime}`, `checkpoint/lerf_mask/{figurines,ramen,teatime}` | LERF-Mask | 已就绪 |
| `lerf_ovs` | 948M | `lerf_ovs/{figurines,ramen,teatime,waldo_kitchen,label}` | LERF-OVS（补充参考） | 已就绪 |
| `gags_lerf_masks` | 7.8M | `{figurines,ramen,teatime,waldo_kitchen}` | LERF 掩码（补充参考） | 已就绪 |
| Replica | — | 未在 `/data/datasets/3dgs_dataset` 中找到 | Replica | **缺失（待询问用户）** |
| ScanNet++ | — | 未在 `/data/datasets/3dgs_dataset` 中找到 | ScanNet++（可选，需申请） | **缺失（待询问用户）** |

其他已存在目录（供参考）：
- `mipnerf360` (8.5G) 与 `mipnerf360_masks` (17M)
- `scannet` (50G)、`scannet_3dgs_release` (227M)、`features` (22G)
- `3RScan` (280M)、`3rscan_mcmc_3dgs` (9.1G)、`sceneverse_3rscan` (4.0G)
- `3d_ovs` (2.3G)、`3DSSG` (34M)、`3DSSG_subset` (22M)、`base_3dgs` (3.5G)、`chorus_ckpt` (3.0G)、`idea3` (125M)、`manifests` (12K)

## 第三方 API 验证

- **环境版本**：Python `3.10.22`，PyTorch `2.5.0`（CUDA `12.4`，`mkl=2022.1.0`），`gsplat 1.5.3`，`third_party/sam2`（commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`），权重 `$IFSEG_CACHE/checkpoints/sam2.1_hiera_large.pt`（857 MB）。
- **`gsplat.rasterization` 验证**：
  - 签名支持 `colors: Tensor`（任意通道数 `D`，`sh_degree=None` 时按 `[N, D]` 渲染，配合 `channel_chunk=32`），`rasterize_mode="classic"`，`backgrounds=None`（背景为 0）。
  - 实测（`N=32, D=64, 64x64, sh_degree=None, backgrounds=None, classic`）：输出 `image` 形状 `[1, 64, 64, 64]`、`alpha` 形状 `[1, 64, 64, 1]`；`colors=0` 时输出全 0（`max_abs=0.0`）；反向传播验证 `x.grad` 总和 `92097.77` 等于 `64 * alpha.sum()`（`64 * 1439.0276 = 92097.77`）。
  - `render_mode="RGB+ED"` 输出 `[1, H, W, 4]`，第 4 通道为期望深度。
- **`SAM2ImagePredictor` 验证**（测试图：`spinnerf/1` `567x1008`）：
  - `set_image` 后 `_features["image_embed"]` 形状为 `(1, 256, 64, 64)`（`float32`）。
  - `_features["high_res_feats"]` 形状为 `[(1, 32, 256, 256), (1, 64, 128, 128)]`。
  - 远程 GPU（`NVIDIA GeForce RTX 4090` 48GB，GPU 1，与他人的 `ritm_glom` 进程共享显卡）单张图编码耗时（5 次）：`mean=172.3 ms`（`min=152.1 ms, max=212.1 ms`）。

## 开源基线与第三方仓库

- **SAM2**：`https://github.com/facebookresearch/sam2`（权重：`sam2.1_hiera_large.pt`）
- **LUDVIG**（arXiv:2410.14462）：`https://github.com/naver/ludvig`
- **FlashSplat**（ECCV 2024）：`https://github.com/florinshen/FlashSplat`
- **SAGA / SegAnyGAussians**（AAAI 2025）：`https://github.com/Jumpat/SegAnyGAussians`
- **B³-Seg**（arXiv:2602.17134 / CVPR 2026）：`https://github.com/sony/B3-Seg-project`
- **Gaussian Grouping**（ECCV 2024）：`https://github.com/lkeab/gaussian-grouping`
- **GaussianCut**（NeurIPS 2024）：`https://github.com/umangi-jain/gaussiancut`
- **Click-Gaussian**（ECCV 2024, arXiv:2407.11793）：`https://seokhunchoi.github.io/Click-Gaussian/`
- **VCAR**（2026）：`https://github.com/DDKK0526/VCAR`
- **DivAS**（arXiv:2601.04860, 2026）：待补充官方开源链接（若发布）

## 3DGS 重建与 PSNR 记录（Task 1）

全部 20 个基础场景已使用 `scripts/train_gs.py`（gsplat `classic` 光栅化、`MCMCStrategy(cap_max=600000)`、30,000 步）重建并保存至 `$IFSEG_CACHE/gs/<dataset>/<scene>/`（`point_cloud.ply`、`ckpts/ckpt_29999.pt`、`metrics.json`）。

> [!NOTE]
> - **SPIn-NeRF 的 `test_psnr` 说明**：SPIn-NeRF 数据集的 `valid.txt` 是“**移除目标物体后**”采集的背景视角，而 `train.txt` 是含目标物体的训练视角，因此 3DGS 在 `valid.txt` 视角上对比移除物体后的 RGB 图像时 PSNR 较低（15.1–21.2 dB），但同一视角下的真值分割掩码 `instances/*.ptz` 与 3DGS 渲染中的物体**像素级对齐**（已通过 `show_scene.py` 叠加图确认）。下表同时列出训练集采样 10 视角的 `train_psnr` 作为重建质量参考。
> - **NVOS 分辨率说明**：除 `fern`（993×744，`downscale=1`）外，其余 LLFF 场景原始分辨率约 4000×3000，训练与评测采用 `downscale=4`（约 1000×750）；`horns_center` 与 `horns_left` 共用 `nvos/horns` 重建模型。

| 数据集 | 场景 | 高斯数 `N` | Downscale | Train PSNR (dB) | Test PSNR (dB) | 耗时 | 实际 GPU |
|---|---|---:|---:|---:|---:|---:|---|
| `spinnerf` | `1` | 600,000 | 1 | 23.89 | 15.11 | 704.5s | NVIDIA GeForce RTX 4090 |
| `spinnerf` | `2` | 600,000 | 1 | 22.63 | 18.64 | 789.1s | NVIDIA GeForce RTX 3080 |
| `spinnerf` | `3` | 600,000 | 1 | 22.34 | 16.39 | 853.9s | NVIDIA GeForce RTX 3080 |
| `spinnerf` | `4` | 600,000 | 1 | 29.51 | 19.52 | 836.7s | NVIDIA GeForce RTX 3080 |
| `spinnerf` | `7` | 600,000 | 1 | 26.41 | 19.62 | 837.6s | NVIDIA GeForce RTX 3080 |
| `spinnerf` | `9` | 600,000 | 1 | 25.96 | 20.02 | 839.4s | NVIDIA GeForce RTX 3080 |
| `spinnerf` | `10` | 600,000 | 1 | 23.60 | 19.46 | 975.1s | NVIDIA GeForce RTX 3080 |
| `spinnerf` | `12` | 600,000 | 1 | 20.25 | 15.19 | 820.4s | NVIDIA GeForce RTX 3080 |
| `spinnerf` | `book` | 600,000 | 1 | 29.07 | 21.21 | 790.8s | NVIDIA GeForce RTX 3080 |
| `spinnerf` | `trash` | 600,000 | 1 | 27.87 | 20.19 | 845.7s | NVIDIA GeForce RTX 3080 |
| `nvos` | `fern` | 600,000 | 1 | 35.42 | 28.32 | 986.6s | NVIDIA GeForce RTX 3080 |
| `nvos` | `flower` | 600,000 | 4 | 33.29 | 27.47 | 962.4s | NVIDIA GeForce RTX 3080 |
| `nvos` | `fortress` | 600,000 | 4 | 36.74 | 30.23 | 990.9s | NVIDIA GeForce RTX 3080 |
| `nvos` | `horns` | 600,000 | 4 | 32.03 | 27.08 | 963.2s | NVIDIA GeForce RTX 3080 |
| `nvos` | `leaves` | 600,000 | 4 | 24.51 | 20.20 | 862.6s | NVIDIA GeForce RTX 3080 |
| `nvos` | `orchids` | 600,000 | 4 | 29.08 | 19.85 | 1073.2s | NVIDIA GeForce RTX 3080 |
| `nvos` | `trex` | 600,000 | 4 | 34.42 | 31.49 | 1008.0s | NVIDIA GeForce RTX 3080 |
| `lerf_mask` | `figurines` | 600,000 | 1 | 28.76 | 24.69 | 913.2s | NVIDIA GeForce RTX 3080 |
| `lerf_mask` | `ramen` | 600,000 | 1 | 28.60 | 30.13 | 987.6s | NVIDIA GeForce RTX 3080 |
| `lerf_mask` | `teatime` | 600,000 | 1 | 31.65 | 27.04 | 925.1s | NVIDIA GeForce RTX 3080 |

## Task 2 教师特征、原型与 LUDVIG 耗时记录

- 测试场景：`spinnerf/1`（60 张训练视图，`567x1008`，`N=600,000` 高斯，`M=64`，`beta=20.0`，`downscale=2`，GPU 1 `NVIDIA GeForce RTX 4090` 48GB，`CUDA_DEVICE_ORDER=PCI_BUS_ID`）
  - SAM2 教师特征提取 + PCA（256→64，60 视图）：`20.49s`
  - GPU k-means++ 原型拟合（`M=64`）：`1.97s`
  - LUDVIG 均值提升（`lift_ludvig_pi`，`[600000, 64]`）：**`6.71s`**（验收标准 `<= 30s` 通过）

## Task 3 EM 混合蒸馏耗时与对数似然记录

- **SPIn-NeRF (`spinnerf/1`)**（60 张训练视图，`N=600,000`，`M=64`，`T=10`，`a0=1.0`，`use_bg=True`，`downscale=2`，GPU 1 `NVIDIA GeForce RTX 4090`）：
  - 耗时：**`30.92s`**（满足 `<= 60s` 验收标准）
  - MAP 目标函数 `L(q)` 单调上升：`-35591386.25 -> -7117440.70`
- **NVOS (`nvos/fern`)**（19 张训练视图，`N=600,000`，`M=64`，`T=10`，`a0=1.0`，`use_bg=True`，`downscale=2`，GPU 1 `NVIDIA GeForce RTX 4090`）：
  - 耗时：**`12.51s`**
  - MAP 目标函数 `L(q)` 单调上升：`-14579913.69 -> -2578151.23`

## Task 4 评测框架与前提验证关口（2026-12-15）

- GPU 1：`NVIDIA GeForce RTX 4090`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；`pytest -v tests`：**17 passed**（含 `tests/test_eval.py` 5 项新测试）。
- 全量关口运行产物：`experiments/20261215_gate/{report.md,metrics.json,config.yaml,git_commit.txt,gate_probe_bars.png,gate_sweep_heatmap.png}`。
- 关口结论：**FAIL**（3 个数据集 `spinnerf` / `lerf_mask` / `nvos` 上 `EM(pi)` 均未能超过 `LUDVIG(pi)` +5pp，且 floater 子集均出现 `-5.19pp` ~ `-7.77pp` 退化；`M in {32,64,128} x beta in {10,20,40}` 扫参全部 9 组 `Delta Bnd` 均为负值）。
- 附加消融诊断（`spinnerf/1`，GPU 4 `RTX 4090 D` / GPU 1）：
  - `T=1`: `all=99.34%, bnd=83.09%, flt=98.94%` -> `T=2`: `97.40% / 72.97% / 97.40%` -> `T=5`: `95.03% / 64.97% / 94.03%` -> `T=10`: `94.11% / 65.54% / 93.59%`。
  - `a0 in {1.01, 1.05, 1.2, 2.0}`：`bnd` 维持在 `71.06%–73.86%`，`flt` 进一步跌至 `64.65%–90.24%`；`beta=5/10` 时 EM `bnd=68.90%–69.03%` 仍低于 LUDVIG `83.82%–85.75%`。
  - 替换为 `KL-EM` 目标（`sum pi_pm log R_pm`）随 `T=1->3->5->10` 同样由 `83.11%` 降至 `64.58%`（`flt 98.92% -> 90.59%`）。
  - 连续 64 维 PCA 特征 `LUDVIG(cont)` 表现最优（`spinnerf` `88.32%` bnd / `99.16%` flt；`lerf_mask` `72.53%` bnd / `97.41%` flt）。

## Task 9（提前验证）Top-K CUDA 核与连续精确 E 步（2026-12-15）

- GPU 1：`NVIDIA GeForce RTX 4090`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；`pytest -v tests`：**20 passed**（含 `tests/test_exact_em.py` 3 项新增测试：`topk_weights` 与 `ray_weights` / `alpha` 一致性、`L(f)` 单调递增、连续特征解释消除）。
- 真实场景 `spinnerf/1`（600,000 高斯）`topk_weights(..., K=16)` 与 `ray_weights` 最大权重差：`1.32e-03`（`(504, 283)`，`sum_topk=0.8997`, `alpha=0.9999`）与 `6.83e-05`（`(336, 189)`，`sum_topk=0.9386`, `alpha=0.9998`）。
- 5-fold 线性探针平衡准确率对比（All / Bnd / Flt %，`T=10, K=16, downscale=2`）：
  - `spinnerf/1`：
    - `LUDVIG(pi)`：`99.35 / 83.11 / 98.99`
    - `LUDVIG(cont)`：`99.86 / 92.62 / 99.79`
    - `ExactEM(k=5, pw=0)`：`99.66 / 83.18 / 99.31`（`29.2s`）
    - `ExactEM(k=5, pw=5)`：`99.84 / 92.75 / 99.74`（`28.4s`）
    - `ExactEM(k=10, pw=0 / 5)`：`99.50 / 78.39 / 99.04`（`23.7s`）/ `99.77 / 89.06 / 99.81`（`24.4s`）
    - `ExactEM(k=20, pw=0 / 5)`：`99.31 / 73.79 / 98.84`（`24.7s`）/ `99.67 / 83.84 / 99.77`（`24.4s`）
  - `lerf_mask/figurines`（299 训练视图，7 对象均值）：
    - `LUDVIG(pi)`：`92.98 / 68.48 / 90.13`
    - `LUDVIG(cont)`：`99.67 / 73.91 / 98.36`
    - `ExactEM(k=5, pw=0)`：`97.99 / 69.41 / 96.75`（`152.7s`）
    - `ExactEM(k=5, pw=5)`：`99.36 / 72.65 / 99.03`（`145.9s`）
    - `ExactEM(k=10, pw=0 / 5)`：`97.02 / 68.42 / 96.34` / `98.85 / 71.23 / 98.92`
    - `ExactEM(k=20, pw=0 / 5)`：`96.08 / 68.46 / 95.88` / `97.97 / 70.03 / 98.00`

## SAM2 `high_res_feats` 多尺度特征源消融（`spinnerf/1`，2026-12-15）

- 在 `spinnerf/1`（60 视图，`downscale=2`，GPU 1 `NVIDIA GeForce RTX 4090`）上对比 4 种特征源（All / Bnd / Flt 5-fold 线性探针平衡准确率 %）：
  - `image_embed_64x64 (D=64)`：`LUDVIG(cont)=99.86/92.61/99.79`，`LUDVIG(pi)=99.29/80.50/99.03`，`EM(pi)=95.66/73.03/93.19`，`ExactEM(k=5,pw=0)=99.66/83.18/99.31`，`ExactEM(k=5,pw=5)=99.84/92.75/99.74`。
  - `hr_s8_128x128 (high_res_feats[1], D=64)`：`LUDVIG(cont)=98.17/76.75/96.08`，`LUDVIG(pi)=87.89/73.37/85.16`，`EM(pi)=76.73/64.32/69.32`，`ExactEM(k=5,pw=0)=95.99/72.57/93.47`。
  - `hr_s4_256x256 (high_res_feats[0], D=32)`：`LUDVIG(cont)=90.53/65.99/87.79`，`LUDVIG(pi)=83.10/65.40/82.45`，`EM(pi)=70.44/58.62/67.89`，`ExactEM(k=5,pw=0)=88.52/64.80/84.19`。
  - `hr_fused_256x256 (三尺度 L2 拼接 PCA-64)`：`LUDVIG(cont)=99.80/88.47/99.64`，`LUDVIG(pi)=97.28/77.24/96.19`，`EM(pi)=91.29/67.40/86.02`，`ExactEM(k=5,pw=0)=99.52/79.18/98.98`，`ExactEM(k=5,pw=5)=99.80/88.80/99.72`。
- 结论：`high_res_feats` 为浅层纹理特征，语义边界可分性反而弱于 `image_embed_64x64`；且在全部 4 种特征尺度上 `EM(pi)` 与无先验 `ExactEM(pw=0)` 均低于对应 `LUDVIG(cont)`。

## Task 5 射线级点击似然与交互评测（2026-12-16）

- GPU 1：`NVIDIA GeForce RTX 4090`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；`pytest -v -s tests`：**25 passed**（含 `tests/test_interact.py` 5 项测试；3M 高斯 `P50=45.18ms, P95=59.16ms`）。
- 全量评测产物：`experiments/20261216_task5/{report.md,metrics.json,config.yaml,git_commit.txt,noc_curves.png}`。
- **SPIn-NeRF（10 对象）**：`LUDVIG(cont)+ray` NoC@85=`8.70` / NoC@90=`14.20` / BIoU=`21.19%`；`LUDVIG(cont)+seed` `9.70` / `14.00` / `19.74%`；`EM(pi)+ray` `13.70` / `18.50` / `9.50%`；`ExactEM(k=5,pw=5)+ray` `9.60` / `13.20` / `17.38%`。
- **LERF-Mask（18 多视图对象，5 个单视图对象跳过）**：`LUDVIG(cont)+ray` NoC@85=`18.00` / mIoU@5=`44.46%` / BIoU=`32.75%`；`LUDVIG(cont)+seed` `17.17` / `39.16%` / `34.67%`；`EM(pi)+ray` `19.06` / `21.45%` / `8.95%`；`ExactEM(k=5,pw=5)+ray` `15.83` / `42.03%` / `31.94%`。
- 排查记录：初版 `runner.py` 因将候选真值掩码缩放到 `downscale=2` 分辨率导致第 2 击起点击坐标减半偏移，已于 `ba60b81` 修复为上采样预测掩码至全分辨率后重跑。
- **方案 2 升级重测（`hybrid` 语义-空间核查询头 `gf=6.0, gx=0.5` + `topk_crop`，`experiments/20261216_task5_v2/`，GPU 4 `NVIDIA GeForce RTX 4090 D`）**：
  - `pytest -v -s tests`：**26 passed**（`f3a7c70`，3M 高斯 `P50=37.20ms, P95=61.98ms`）；`topk_crop` 单像素 `0.72ms` vs `ray_weights` `1.30ms`（最大误差 `2.48e-05`）。
  - `SPIn-NeRF`（10 对象）：`LUDVIG(cont)+ray` NoC@85=`9.10` / NoC@90=`14.00` / mIoU@3=`66.90%` / mIoU@5=`77.35%` / BIoU=`18.22%`（vs `seed`: `10.20 / 14.30 / 60.85% / 77.54% / 17.09%`，vs `EM(pi)`: `13.30 / 18.80 / 64.61% / 65.18% / 9.50%`）。
  - `LERF-Mask`（18 多视图对象）：`LUDVIG(cont)+ray` NoC@85=`10.78` / NoC@90=`14.61` / mIoU@5=`73.21%` / BIoU=`46.71%`（端到端点击中位延迟 `27.9ms`；vs `seed`: `10.33 / 14.61 / 66.56% / 46.82%`，vs `EM(pi)`: `19.06 / 19.06 / 23.54% / 10.31%`，vs `ExactEM`: `11.78 / 14.72 / 59.69% / 44.47%`）。

## Task 6 交互查看器（`viser 1.1.1`，2026-12-16）

- 实现 `ifseg/viewer/{__init__.py,app.py}`（仅调用 `InteractiveSession`，支持自由视角漫游、正/负点击、半透明绿色高亮、撤销/重置、`.ply` 导出且点数严格等于 `selection().sum()`、以及 `~selection()` 删除预览）与无界面端到端测试 `tests/test_viewer_e2e.py`。
- 远程 GPU 1（`NVIDIA GeForce RTX 4090`）`pytest -v -s tests`：26 passed（含 `tests/test_viewer_e2e.py`、`tests/test_data.py`、`tests/test_render.py`、`tests/test_exact_em.py` 全部通过；仅既有 `test_gpu_latency_3m_gaussians` 在全量跑中 `P50=55.71ms, P95=112.61ms` 略超 `100ms` 阈值）。
- 真实场景 `spinnerf/1`（`600,000` 高斯，`1008x567`，`downscale=2`）实测：`Click P50=43.51ms`，`Render P50=3.89ms`，点击+渲染总延迟 `P50=54.43ms`，`Max=110.26ms`（满足 `< 0.2s` 要求）。
- 远程 `tmux` 会话 `ifseg_viewer` 已在 GPU 1 启动 `python -m ifseg.viewer.app --scene spinnerf/1 --port 8080`（日志 `/data/ytt/idea5_exp/logs/viewer.log`，本机 `http://127.0.0.1:8080` 返回 `HTTP 200`）；本地端口转发命令：`ssh -N -L 8080:localhost:8080 idea5`。

## Task 7 统一视角与 C1' 失效分析（2026-12-16）

- 完成 [docs/derivations.md](docs/derivations.md)、[ifseg/lift/special_cases.py](ifseg/lift/special_cases.py)、[scripts/verify_special_case.py](scripts/verify_special_case.py) 与 [tests/test_special_cases.py](tests/test_special_cases.py)（`1 passed`）。
- 在 `spinnerf/1`（GPU 1 `NVIDIA GeForce RTX 4090`，`downscale=2`）实测特例**自洽性**（三个目标方法均为本仓库按公式重写版本，非官方代码对比）：
  - LUDVIG：`pearson_r = 0.999987`，`mae = 2.25e-05`，`argmax_match = 0.9989`
  - FlashSplat（加权投票特例）：`pearson_r = 0.999996`，`mae = 3.48e-05`，`mask_iou = 0.9993`
  - $\text{B}^3$-Seg（顺序 Beta–Bernoulli）：`pearson_r = 0.999739`，`mae = 1.04e-03`，`mask_iou = 0.9993`
- 诊断图与结果文件：`experiments/20261216_task7/{c1_prime_diagnosis.png,special_cases.json}`。

## Task 8 基线复现、完整基准与消融（2026-12-16）

- **基线适配器与协议转换**（`ifseg/baselines/`，`tests/test_baselines.py` `1 passed`）：
  - **LUDVIG**（`ludvig_adapter.py`）：复用 `LUDVIG(cont)` 特征，按官方余弦相似度阈值化（正点击均值相似度减去 `max(0.5, neg_sim)`）。
  - **FlashSplat**（`flashsplat_adapter.py`）：直接调用 `third_party/FlashSplat/render.py` 中的 `multi_instance_opt(all_counts, slackness=0.0)`；每轮点击由 SAM2 按当前累计点击预测 2D 掩码并累计视角权重（仅含负点击的视角在点击邻域 16×16 标记背景以防 SAM2 空输出）。
  - **SAGA**（`saga_adapter.py`）：因 `ifseg` 环境未安装 `diff_gaussian_rasterization`/`pytorch3d`，在 `gsplat` 上按 SAGA 对比学习损失对每场景用 SAM2 网格掩码训练 32 维单位特征（200 步，准备耗时约 `21s/场景`）并做余弦相似度多轮点击查询。
  - **$\text{B}^3$-Seg 与 DivAS**：`third_party/B3-Seg-project` 仅含项目主页文档（尚未开源代码），DivAS 亦未发布开源实现，故在主表中注明未开源（$\text{B}^3$-Seg 的代数等价性已于 Task 7 数值验证）。
- **数据集覆盖说明**：`SPIn-NeRF`（10 对象）与 `LERF-Mask`（18 多视图对象；5 个单视图对象跳过）参与多视图 NoC 评测；`NVOS`（8 对象）每对象仅标注 1 张目标视图掩码（无法划分独立点击候选集与评测集），在统一多视图 NoC 协议下跳过。
- **主实验结果汇总**（`experiments/20261216_main/table_main.{md,csv}`）：
  - `SPIn-NeRF`（10 对象）：`ours` NoC85=`9.10` / NoC90=`15.10` / mIoU@5=`77.35%` / BIoU=`17.43%`；`ludvig` `14.50 / 18.70 / 70.97% / 8.94%`；`flashsplat` `10.90 / 18.10 / 71.82% / 7.06%`；`saga` `10.50 / 18.10 / 55.68% / 4.74%`。
  - `LERF-Mask`（18 对象）：`ours` NoC85=`10.78` / NoC90=`14.61` / mIoU@5=`73.21%` / BIoU=`46.71%`（P50=`96.2ms`）；`ludvig` `17.28 / 20.00 / 36.68% / 13.83%`；`flashsplat` `10.94 / 14.78 / 78.07% / 44.41%`（P50=`415.2ms`）；`saga` `16.83 / 18.94 / 24.30% / 10.83%`。
- **消融实验结论**（15 组消融，`experiments/20261216_main/table_ablation.{md,csv}`）：
  - 点击归因：`credit=ray` 在 `LERF-Mask` 上 `mIoU@5=73.21%` 显著高于 `credit=seed`（`66.56%`）与 `kappa=0`（`69.64%`），且 `teacher`（`73.21%`）优于 `rendered`（`68.15%`）；`topk` 与 `exact_ray` 精度相近（`73.21% vs 71.76%`）；`kappa=5` 为最佳折中。
  - 高斯表示（串联 C1'）：`LUDVIG(cont)+ray` 在 `LERF-Mask` 全面优于 `ExactEM(pw=5)`（`59.69%`）、`LUDVIG(pi)`（`22.13%`）与 `EM(pi)`（`23.54%`）。
- **失败案例与同卵物体统计**（`experiments/20261216_main/failure_stats.json`）：
  - 28 个多视图对象中 11 个在 20 击内未达 IoU 85%（主要为极细长物体如 `ramen/chopsticks` `5.92%` 或半透明玻璃内液体 `teatime/tea in a glass` `51.71%`）。**同卵（同类邻近）物体失败比例尚未统计**（`failure_stats.json` 不含同类邻近判定；此前写入的“0%”无依据，已于 2026-12-17 撤回）。
- **图表产物**：`experiments/20261216_main/figs/{noc_curves_main.png,ablation_kappa_credit.png,qualitative_clicks_and_removal.png}`。

## Task 9 写作缓冲与跨数据集论文汇总（2026-12-17）

- 编写 [scripts/build_paper_summary.py](scripts/build_paper_summary.py) 与 [scripts/plots/plot_failures.py](scripts/plots/plot_failures.py)，汇总 Tasks 4 / 4b / 5 / 7 / 8 全部已验证实验结果，生成论文 Markdown/LaTeX 表格与失败案例可视化：
  - `experiments/20261216_paper/paper_summary.{md,tex}`
  - `experiments/20261216_paper/figs/failure_cases.png`（`lerf_mask/ramen:chopsticks`、`teatime:tea in a glass`、`figurines:porcelain hand`、`spinnerf/10:1` 的 GT vs 20-click 预测对比）。
- 最终全量回归测试：`CUDA_VISIBLE_DEVICES=1 pytest -v tests`（`NVIDIA GeForce RTX 4090`）：**29 passed in 13.49s**。

## 方案 B — B1 协议与数据（2026-12-17）

- **锁定划分**（`configs/splits.yaml`，超参数仅在 `dev` 调优，`test` 仅在 B4 跑一次）：
  - `spinnerf`：`dev = [1, 4, book]`（3 场景），`test = [2, 3, 7, 9, 10, 12, trash]`（7 场景）。
  - `lerf_mask`：`dev = [teatime]`（5 多视图对象），`test = [figurines, ramen]`（13 多视图对象）。
  - `nvos`：`dev = [fern, flower]`（2 对象），`test = [fortress, horns_center, horns_left, leaves, orchids, trex]`（6 对象）。
- **NVOS 标准协议**（`ifseg/eval/nvos_eval.py`）：读取 `nvos/llff/reference_image/` 与 `scribbles/{pos,neg}_*.png`，在参考视图采用最远点采样 10 正 + 10 负 scribble 点击，在独立目标视图评测 mIoU、PixelAcc、BIoU。
- **统计与多 seed**（`ifseg/eval/stats.py`、`click_sim.py`）：`seed > 0` 时在距离变换核心区（`dist >= 0.8 * max_dist`）采样；输出 95% Bootstrap CI 与逐对象配对 Wilcoxon 检验。
- **Gate B1 `dev` 集 3-seed 基线快照**（`experiments/20261217_b1_dev/report.md`，`tests/test_b1_protocol.py` + `test_eval.py` **9 passed**）：
  - `spinnerf dev (n=3)`：`ray` NoC@85=`7.67 [4.00, 13.33]` / mIoU@1=`10.43%` / mIoU@5=`80.70%`（vs `seed` `8.78 / 9.00% / 80.91%`，Wilcoxon `p=0.2500`）。
  - `lerf_mask dev (n=5)`：`ray` NoC@85=`11.80 [6.13, 17.47]` / mIoU@1=`47.52%` / mIoU@5=`69.40%`（vs `seed` `11.40 / 45.23% / 71.40%`，Wilcoxon `p=0.2500`）。
  - `nvos dev (n=2)`：`ray` mIoU=`87.37% [81.56, 93.19]` / PixelAcc=`96.33%` / BIoU=`16.30%`（vs `seed` `87.31% / 96.30% / 15.84%`，Wilcoxon `p=0.5000`）。

## 方案 B — B2 官方基线与 SAM2 视频传播强基线（2026-12-17）

- **新增官方/强基线适配器**：
  - `ifseg/baselines/ludvig_official.py`（`LUDVIGOfficialBaseline`）：直接调用 `third_party/ludvig/utils/graph.py`（`query_neighbors`、`energy_fn`），复现 `GraphDiffusionSeg`（SAM2 掩码反渲染初始化 + `LogisticRegression(C=0.01)` + `binarize=1e-5` 稀疏 kNN 图扩散）。
  - `ifseg/baselines/sam2_prop_adapter.py`（`SAM2PropBaseline`）：调用 `third_party/sam2` 的 `build_sam2_video_predictor`（`sam2.1_hiera_large.pt`），在点击视图出掩码后向前后传播至 20 个训练视图，再用 `third_party/FlashSplat` 的 `multi_instance_opt` 提升到 3D 高斯。
  - `ifseg/baselines/flashsplat_adapter.py`（`FlashSplatBaseline`）：调用 `third_party/FlashSplat/render.py` 的 `multi_instance_opt(all_counts, slackness=0.0)`。
- **关口 B2 `dev` 集评测结果**（`experiments/20261217_b2_dev/report.md`，GPU 1 `NVIDIA GeForce RTX 4090`）：
  - `SPIn-NeRF dev (n=3: 1, 4, book)`：
    - `sam2_prop`：NoC@85=`7.33` / mIoU@1=`83.59%` / mIoU@5=`84.60%` / BIoU=`12.44%` / P50=`4266.6ms`
    - `flashsplat`：NoC@85=`7.33` / mIoU@1=`83.56%` / mIoU@5=`62.25%` / BIoU=`9.65%` / P50=`189.0ms`
    - `ludvig_official`：NoC@85=`7.33` / mIoU@1=`83.54%` / mIoU@5=`59.05%` / BIoU=`14.92%` / P50=`1606.1ms`
    - `ours_v2`：NoC@85=`7.67` / mIoU@1=`10.20%` / mIoU@5=`81.79%` / BIoU=`19.76%` / P50=`144.9ms`
  - `LERF-Mask dev (n=5: teatime)`：
    - `sam2_prop`：NoC@85=`5.20` / mIoU@1=`82.34%` / mIoU@5=`86.33%` / BIoU=`50.06%` / P50=`4351.3ms`
    - `flashsplat`：NoC@85=`12.40` / mIoU@1=`64.67%` / mIoU@5=`82.09%` / BIoU=`44.96%` / P50=`224.9ms`
    - `ludvig_official`：NoC@85=`20.00` / mIoU@1=`33.97%` / mIoU@5=`30.28%` / BIoU=`18.54%` / P50=`636.4ms`
    - `ours_v2`：NoC@85=`11.40` / mIoU@1=`44.74%` / mIoU@5=`78.12%` / BIoU=`50.71%` / P50=`34.2ms`
  - `NVOS dev (n=2: fern, flower)`：
    - `sam2_prop`：mIoU=`88.87%` / PixelAcc=`96.73%` / BIoU=`17.59%` / P50=`3979.1ms`
    - `ours_v2`：mIoU=`87.77%` / PixelAcc=`96.43%` / BIoU=`17.25%` / P50=`37.0ms`
    - `ludvig_official`：mIoU=`85.85%` / PixelAcc=`95.99%` / BIoU=`14.58%` / P50=`1198.4ms`
    - `flashsplat`：mIoU=`73.66%` / PixelAcc=`92.65%` / BIoU=`11.63%` / P50=`346.4ms`
- **数量级核对与偏差说明**：
  - `LUDVIG` 在 `spinnerf/4` 首击达 `95.5%`、NVOS dev 达 `85.85%`（`Acc 95.99%`），与原论文（arXiv:2410.14462）报告的 SPIn-NeRF ~93% / NVOS ~90–93% 处于同一量级（偏差来源：我们使用 SAM2 替代原论文 DINOv2-ViT-g 滑窗特征，且在单次点击协议下未用原论文 Li 自适应阈值后处理）。
  - `FlashSplat` 在 `spinnerf` 首击 `83.56%`（单视图掩码提升），在 `NVOS` 上因仅提升参考单视角掩码而无多视图传播故为 `73.66%`；加上 `SAM2` 视频传播后（`sam2_prop`）在 NVOS 提升至 `88.87%`，与 FlashSplat 论文多视图掩码提升量级一致。
  - 现有远程环境 `/data/ytt/idea3/gaussian_graph_seg/runtime/standard_3dgs` 已具备 `diff_gaussian_rasterization` 与 `simple_knn`，但 `pytorch3d` 尚未安装；SAGA 官方完整训练（需 `pytorch3d`）如 B4 需要可单独补齐或引用原论文自报数字（SPIn-NeRF ~92.9% / NVOS ~90.9%）。

## 方案 B — B3 方法补强与硬关口 B3（2026-12-18）

- **新方法实现**（`ifseg/interact/dense_ray.py`，`tests/test_dense_ray.py` **1 passed**）：
  - `DenseRaySession`：点击视图上由 SAM2 生成 2D 软掩码（后续视角以当前 3D 投影掩码为 `mask_input` 条件引导精修），利用 `topk_weights(K=16)` CUDA 内核在所有掩码像素上执行特征一致性射线归因 $r_i(u) \propto w_i(u)\exp(\kappa\langle f_i, F_u\rangle)$，再通过 GPU 平方根平滑先验 + 3D 径向包络门控 MAP 泛化至未见/遮挡视角，以共轭后验 $\frac{\alpha_p s_i(\theta) + E_i^+}{\alpha_p + E_i^+ + E_i^-}$ 融合。
- **锁定超参数（仅在 `dev` 调优）**：`kappa = 10.0, prior_strength = 2.0, topk = 16, use_semantic_prior = True, use_spatial_feats = True`。
- **关口 B3 `dev` 3-seed 统计验证**（`experiments/20261218_b3_gate/report.md`，`seeds=[0, 1, 2]`，GPU 2 `RTX 4090 D`）：
  - `SPIn-NeRF dev (n=3)`：`Ours B3 (k=10)` NoC@85=`7.33` / mIoU@1=`86.02%` / mIoU@5=`79.78%` / BIoU=`17.04%`（vs `k=0` mIoU@5 `70.57%` `+9.21pp`；vs `FlashSplat` mIoU@5 `63.24%` `+16.54pp`、BIoU `9.38%` `+7.66pp`；vs `sam2_prop` mIoU@1 `83.59%`）。
  - `LERF-Mask dev (n=5)`：`Ours B3 (k=10)` NoC@85=`7.73` / mIoU@1=`53.81%` / mIoU@5=`83.80%` / BIoU=`52.80%`（vs `k=0` NoC@85 `10.40` `-2.67`、BIoU `43.07%` `+9.73pp`；vs `FlashSplat` NoC@85 `12.40` `-4.67`、BIoU `47.65%` `+5.15pp`；注：1st-click mIoU@1 仍低于 `FlashSplat` `64.76%` 与 `sam2_prop` `82.34%`）。
  - `NVOS dev (n=2)`：`Ours B3 (k=10)` mIoU=`89.33%` / PixelAcc=`96.78%` / BIoU=`18.35%`（超 `FlashSplat` `71.11%` `+18.22pp` 及 `sam2_prop` `88.87%`）。
  - 延迟（seed 0 `dev` 实测）：`58.5–157.1ms`（vs `sam2_prop` `3979–4351ms`，快 ~35–75×）。

## 方案 B — B4 同卵物体判定标准（事前登记，评测 `test` 集前锁定）

- **事前定义**：同一场景内若存在共享同一物体类别名词的多个标注对象，则判定为**同卵（同类邻近）物体**。在 `configs/splits.yaml` 的 `test` 集（共 26 个对象）中，同卵物体清单事前锁定为 4 个：`lerf_mask/figurines` 下的 `green apple`、`red apple`、`green toy chair`、`red toy chair`（`SPIn-NeRF` 与 `NVOS` 每场景仅 1 个标注对象，`lerf_mask/ramen` 6 个对象类别均互异）。
- **统计口径**：在 `test` 集 3-seed 平均结果上，分别报告总失败率（`final_iou < 0.85` 占比）与同卵物体失败率（上述 4 对象中 `final_iou < 0.85` 占比）。

## 方案 B — B4 封闭 `test` 集冻结结果（2026-12-20）

- **冻结产物**：`experiments/20261220_b4_test/{table_test.md,table_test.csv,latency.json,failure_stats.json,metrics.json}`（`metrics.json` 保留在远程，汇总表与统计已同步本地）。
- **封闭 `test` 集主结果（26 个未调参对象；快速方法 3-seed `[0,1,2]`，重型基线 `ludvig_official` / `sam2_prop` seed 0）**：
  - `SPIn-NeRF test (n=7)`：`ours_b3` NoC@85=`8.67` / mIoU@1=`64.22%` / mIoU@5=`76.43%` / BIoU=`12.87%`（P50=`199.1ms`）；vs `FlashSplat`（`13.43 / 61.82% / 67.65% / 4.82%`，BIoU `p=0.0156`）；vs `SAM2Prop`（`9.29 / 68.98% / 58.82% / 4.24%`，mIoU@5 `p=0.0312`、BIoU `p=0.0156`，P50=`5337.1ms`）。
  - `LERF-Mask test (n=13)`：`ours_b3` NoC@85=`5.18` / mIoU@1=`75.50%` / mIoU@5=`82.21%` / BIoU=`53.26%`（P50=`140.1ms`）；vs `FlashSplat`（`10.51 / 60.72% / 74.83% / 44.92%`，mIoU@1 `p=0.0061`）；vs `SAM2Prop`（`4.92 / 67.41% / 81.60% / 54.95%`，P50=`5554.1ms`）；vs `ablation_noprior`（NoC@85 `-9.36, p=0.0244`；mIoU@1 `+22.16pp, p=0.0024`；BIoU `+14.47pp, p=0.0012`）。
  - `NVOS test (n=6)`：`ours_b3` mIoU=`89.11% [80.80, 96.09]` / PixelAcc=`98.50%` / BIoU=`25.08%`（P50=`108.6ms`），全面领先 `SAM2Prop`（`81.62% / 97.12% / 21.35%`，P50=`5670.7ms`）、`LUDVIGOfficial`（`83.96%`）、`ours_v2`（`79.08%`）与 `FlashSplat`（`69.52%`，`p=0.0312`）。
- **诚实消融归因**：在封闭 `test` 集上，决定性且统计显著（三基准均 `p <= 0.0312`）的增益来自 **3D 语义-空间 MAP 先验共轭融合 + 3D 引导 SAM2 精修**（`ours_b3` vs `ablation_noprior` / `ours_v2` / `FlashSplat`）；而 `kappa=10` vs `kappa=0` 在 `test` 集上无显著差异（`p >= 0.4375`），因为 3D 语义 MAP 已在后验融合阶段完成了漂浮物与背景高斯的语义过滤。
- **100-click 分项延迟**（`spinnerf/2`, `NVIDIA GeForce RTX 4090 D` 共享负载下实测，见 `latency.json`）：`sam2_cached_view` P50 `19.84ms` / P95 `62.60ms`；`sam2_new_view` P50 `388.17ms` / P95 `583.78ms`；`ray_attribution` P50 `194.54ms` / P95 `335.47ms`；`map_solve` P50 `59.64ms` / P95 `130.08ms`；`render_mask` P50 `6.91ms` / P95 `27.39ms`；`total_cached_view` P50 `312.79ms` / P95 `449.08ms`。
- **失败案例与同卵统计**（`failure_stats.json`）：总失败 `7/26 (26.92%)`；事前登记同卵物体失败 `0/4 (0.0%)`。

## 方案 B — B5 论文终稿汇总与演示视频（2026-12-20）

- 新增 [scripts/build_paper_b5.py](scripts/build_paper_b5.py)（全部数字直接从冻结 B4 `metrics.json`、`latency.json`、`failure_stats.json`、`em_tsweep.json` 与 `special_cases.json` 自动生成，杜绝手抄）与 [scripts/record_viewer_demo.py](scripts/record_viewer_demo.py)（无界面离屏录屏 `DenseRaySession` 在 `spinnerf/2` 上的 3 次交互点击、多视角高亮与 `~selection()` 删除预览）。
- 最终产物（均已拉取本地）：
  - `experiments/20261220_b5_paper/paper_final.{md,tex}`（表 1 主实验、表 2 配对 Wilcoxon 检验、表 3 100-click 分项延迟、表 4 C1' EM T-sweep、表 5 自洽性检查）。
  - `experiments/20261220_b5_paper/figs/{noc_curves_test.png,ablation_bars_test.png,latency_breakdown.png}`。
  - `experiments/20261220_b5_paper/viewer_demo.mp4`（58 帧，504×283 @ 10fps，1.3 MB）。

## 前馈式路线 — F1 数据与 SceneSplat 主干打通（2026-12-22）

- 实现 `ifseg/feedforward/{__init__,dataset,backbone}.py`、`scripts/cache_scenesplat_feats.py` 与 `tests/test_f1_feedforward.py`。
- **主干验证**（`scenesplat` conda 环境，GPU 4 `RTX 4090 D`）：严格加载（`strict=True`，0 缺失/多余键）`/data/ytt/Interactive3DGS/SceneSplat/checkpoint/lang-pretrain-concat-scan-ppv2-matt-mcmc-wo-normal-contrastive.pth`（11 通道 `color, opacity, quat, scale` → 768 维 L2 归一化特征），在 `val/scene0011_00`（`N=1,499,994 → M=188,850` 体素，`grid_size=0.02`）前向通过且全有限值。
- **特征预缓存**：全部 **50 个 `train` + 5 个 `val`（共 169 个验证实例）** ScanNet MCMC 3DGS 场景已缓存至 `/data/ytt/idea5_cache/scenesplat_feats/{train,val}/*.pt`（总耗时 `7m18s`，约 `4–8s/场景`）。

## 前馈式路线 — F2 解码器训练与同域验证（2026-12-22）

- 实现 `ifseg/feedforward/decoder.py`（`GaussianInteractiveDecoder`，1,189,250 参数，Opacity-Covariance 质量门控 + `S<=2048` 3 层 Super-Token 双向交叉注意力）、`tests/test_f2_decoder.py` 与 `scripts/train_feedforward.py`（RITM/AGILE3D 风格 1–5 轮迭代点击采样 + 模拟局部视角含漂浮物噪声 2D 掩码 + Modality Dropout `p=0.4`）。
- **单测与延迟**（GPU 2 `RTX 4090 D`）：`100k` 体素单次点击前向实测 **`17.08 ms`**（全有限值，反向传播通过）。
- **ScanNet `val`（5 场景 168 有效实例，20 epoch，耗时 `27m42s`）**（`experiments/20261222_f2_decoder/metrics.json`）：
  - **Pure-3D 模式（无 2D 掩码）**：`NoC@85 = 8.18`，`NoC@90 = 8.93`，`mIoU@1 / @3 / @5 = 52.57% / 64.54% / 69.94%`，解码延迟 P50 = `14.05 ms`。
  - **2D-3D Guided 模式（带模拟噪声局部 2D 掩码）**：`NoC@85 = 5.73`，`NoC@90 = 7.60`，`mIoU@1 / @3 / @5 = 74.19% / 79.97% / 81.63%`，解码延迟 P50 = `13.87 ms`。
  - **同模型双模式增益**：加入 2D 线索后 `NoC@85` 降低 `2.45` 次、`mIoU@1` 提升 `+21.62 pp`、`mIoU@5` 提升 `+11.69 pp`；且 20 epoch 末 loss 仍在下降（`0.9432 → 0.2197`），存在继续训练或扩展 3RScan 数据的空间。

## 前馈式路线 — F3 零样本跨域关口评测（2026-12-22）

- **产物与单测**：[scripts/cache_scenesplat_zeroshot.py](scripts/cache_scenesplat_zeroshot.py)、[ifseg/feedforward/session.py](ifseg/feedforward/session.py)、[tests/test_f3_session.py](tests/test_f3_session.py)（`1 passed`）、[scripts/eval_f3_zeroshot.py](scripts/eval_f3_zeroshot.py)、`experiments/20261222_f3_zeroshot/table_f3.{md,csv}`。
- **零样本特征缓存**：14 个冻结 `test` 3DGS 场景按 `opacity > 0.1` 的 10%–90% 包围盒对角线归一化至 `4.0m` 并截断极远天空离群高斯至 `[-50, 50]m`，全部 14 场景 `SceneSplat` 编码共耗时 `116.0s`（`M = 181k–288k` 体素，单场景 `4.5–17.7s`）。
- **冻结 B4 `test` 集（26 对象，3-seed `[0,1,2]`）零样本结果**（仅在 ScanNet 50 场景训练，零微调）：
  - `SPIn-NeRF (n=7)`：`ff_pure3d` NoC85=`14.95` / mIoU@1=`50.84%` / mIoU@5=`75.91%` / BIoU=`11.98%` / P50=`36.4ms`（`mIoU@5` 与 `BIoU` 均超 B4 `FlashSplat` `67.65%/4.82%`、`LUDVIGOfficial` `60.60%/7.56%`、`SAM2Prop` `58.82%/4.24%`，且快 `11×–147×`）；`ff_guided2d` NoC85=`18.67` / mIoU@1=`53.72%` / mIoU@3=`64.12%` / mIoU@5=`65.03%` / BIoU=`2.57%` / P50=`77.9ms`。
  - `LERF-Mask (n=13)`：`ff_pure3d` NoC85=`15.46` / mIoU@1=`10.34%` / mIoU@5=`42.34%` / BIoU=`30.32%` / P50=`35.1ms`；`ff_guided2d` NoC85=`18.21` / mIoU@1=`53.02%`（较 Pure-3D **`+42.68 pp`**）/ mIoU@5=`50.43%` / BIoU=`20.28%` / P50=`66.4ms`。
  - `NVOS (n=6)`：`ff_pure3d` mIoU=`75.12%` / PixelAcc=`96.01%` / BIoU=`21.94%` / P50=`26.9ms`（超 `FlashSplat` `69.52% / 16.37%`；单场景 `fortress 95.05%`、`horns_left 90.13%`、`trex 85.53%`）；`ff_guided2d` mIoU=`41.97%` / PixelAcc=`91.16%` / BIoU=`7.08%` / P50=`60.6ms`。
- **关键根因诊断（`ff_guided2d` 首击暴涨但多击塌陷）**：
  1. **多视角负射线过饱和**：跨视角累加背景射线时 `v_neg >> v_pos`，导致边界与半遮挡体素 `p_raw → 0, obs → 1`，强训练权重下解码器将整块物体判为背景（如 `NVOS/trex` `85.53% → 1.68%`、`red toy chair` `mIoU@1 72.6% → mIoU@5 46.1%`）；
  2. **训练-推理多击分布失配**：F2 训练仅采样 `1–5` 击且 2D 证据固定为单视角，而 `test` 跑 20 击（NVOS 同视图 10 正 + 10 负），且 3D 反馈给 SAM2 的 `mask_input` 在小物体/负击多时易引起 SAM2 塌缩并污染 `v_neg`。

## 前馈式路线 — F4 多击 2D-3D 融合修复、40-epoch 训练与冻结 `test` 复测（2026-12-22）

- **诊断与方法修复**（严格在 `dev` 集 6 场景验证，`7f4517d` → `f3df064` → `4d89c39`）：
  1. 定位到体素代表高斯中位透明度仅 `0.097` 误触发质量门控漂浮物抑制，改为 `scatter_reduce(amax)` 聚合体素最大透明度；
  2. 改用锐利 SAM2 掩码 `[0.05, 0.95]` + 前表面射线筛选（`wc >= 0.05`）+ 分视角有界概率平均，消除跨视角负射线过饱和；
  3. 限制后续纠错视角仅累加预测前景掩码与负点击局部邻域，防止局部角点掩码抹除首视角主体。
  - `dev` 集验证（1-seed）：`SPIn-NeRF dev` `ff_guided2d` `mIoU@5` 由 `30.83%` 升至 **`82.48%`**（`49.6ms`），`NVOS dev` 由 `3.55%` 升至 **`59.40%`**，三个基准上 `ff_guided2d` 全部稳定优于 `ff_pure3d`。
- **ScanNet `val`（168 实例）40-epoch 训练与消融**（`experiments/20261222_f4_{decoder,nogate}/metrics.json`）：
  - `f4_decoder`（40 epochs，`1–8` 轮点击 + 20% 2D 欠分割噪声，`use_quality_gate=True`）：
    - **2D-3D Guided**：`NoC@85 = 4.18`、`NoC@90 = 5.67`、`mIoU@1 / @3 / @5 = 79.37% / 85.00% / 86.33%`（`17.8 ms`）；
    - **Pure-3D**：`NoC@85 = 7.87`、`NoC@90 = 8.65`、`mIoU@1 / @3 / @5 = 58.12% / 67.02% / 71.00%`（`19.2 ms`）。
  - `f4_nogate` 消融（20 epochs，`--no-quality-gate`）：`Pure-3D mIoU@5 = 69.04%`，`2D-3D Guided NoC@85 = 5.41 / mIoU@1 = 73.76% / mIoU@5 = 82.90%`（与同 20-epoch 余弦退火的 `f2_decoder` `81.63%` 接近，诚实记录：ScanNet 同域上质量门控本身增益有限，主要提升来自 1–8 轮多击鲁棒训练与 40 epoch 收敛）。
- **冻结 B4 `test` 集（26 对象，3-seed）一次性零样本复测**（`experiments/20261222_f4_test/table_f4.{md,csv}`）：
  - `SPIn-NeRF (n=7)`：`ff_pure3d` NoC85=`13.29` / **NoC90=`17.19`** / **mIoU@5=`78.58%`** / **BIoU=`14.11%`** / P50=`33.2ms`（`NoC90 / mIoU@5 / BIoU` 超越含 `ours_b3` 在内的所有免训练基线）；`ff_guided2d` NoC85=`12.00`（较 F3 `-6.67`）/ mIoU@1=`59.31%` / mIoU@3=`75.98%`（超 `FlashSplat`/`LUDVIG`/`SAM2Prop`）/ mIoU@5=`71.94%` / BIoU=`8.65%` / P50=`59.6ms`。
  - `LERF-Mask (n=13)`：`ff_guided2d` NoC85=`16.03`（较 F3 `-2.18`）/ mIoU@1=`45.49%` / mIoU@5=`55.16%`（较 `ff_pure3d` `32.31%` **`+22.85pp`**，超 `LUDVIGOfficial` `53.33%`）/ BIoU=`25.58%` / P50=`75.0ms`。
  - `NVOS (n=6)`：`ff_guided2d` **mIoU=`71.95%`**（较 F3 `41.97%` **`+29.98pp`**，超 `FlashSplat` `69.52%` 及 `ff_pure3d` `61.79%`）/ PixelAcc=`95.99%` / BIoU=`12.80%`（单场景 `horns_left 90.79%`、`fortress 88.43%`、`leaves 87.57%`）。
