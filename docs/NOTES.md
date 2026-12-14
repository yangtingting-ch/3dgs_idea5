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
- 远程 GitHub SSH（`ssh -T git@github.com`）：待用户将远程生成的 Deploy Key 公钥（`/data/ytt/.ssh/id_ed25519.pub`）添加到 GitHub 仓库。
- 远程目录状态：`/data/ytt/idea5` 存在且为空目录；`/data/ytt/idea5_cache` 尚未创建。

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

（待 Task 1 第 4 步环境安装后补充：`gsplat.rasterization` 签名与行为、`SAM2ImagePredictor` 特征形状及单图编码耗时。）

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
