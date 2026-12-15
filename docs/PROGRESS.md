# 进度

| Task | 状态 | 完成日期 | 关键结果 / 产物 |
|---|---|---|---|
| 1 环境、数据和文献核对 | 已完成 | 2026-12-15 | 环境 `ifseg`、20 场景 3DGS 重建、3 个数据适配器、`related_work.md`、`tests/test_data.py` 与 `tests/test_render.py` 全部通过（4 passed） |
| 2 教师特征、原型和 LUDVIG 基线 | 已完成 | 2026-12-15 | `accumulate`/`ray_weights`、SAM2 PCA 缓存、GPU k-means 原型与 LUDVIG 提升完成；`spinnerf/1` LUDVIG 耗时 `6.71s`（RTX 4090）；全部 8 项测试通过 |
| 3 EM 混合蒸馏 | 已完成 | 2026-12-15 | `lift_em` 实现完成；`spinnerf/1` (`T=10, downscale=2`) 耗时 `30.92s`（RTX 4090）；全部 12 项测试通过 |
| 4 评测框架和前提验证关口 | 未开始 | | |
| 5 射线级点击似然 | 未开始 | | |
| 6 交互查看器 | 未开始 | | |
| 7 统一视角推导和验证 | 未开始 | | |
| 8 基线、基准和消融 | 未开始 | | |
| 9 可选精确 E 步和写作缓冲 | 未开始 | | |

## 关口记录
（Task 4 的结论和用户的决定写在这里）

## 问题与决定
- 2026-12-14：远程缺少 Replica 与 ScanNet++ 数据集，用户决定暂不使用，先使用现有数据集（SPIn-NeRF、NVOS、LERF-Mask）。
- 2026-12-14：远程访问 GitHub 采用 Deploy Key 方案。
