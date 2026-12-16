# 执行指导：基于终止概率的射线级点击似然——3DGS 多轮交互分割（v2）

> 本文件给执行智能体使用。每次开始工作前请先读第 0 节，然后只做 `docs/PROGRESS.md` 中标为"进行中"的 Task。
>
> **版本说明（v2，2026-12-16）**：根据 Task 4 前提验证关口（结果 FAIL）、提前完成的精确 E 步验证（原 Task 9 的一部分，现记为 Task 4b）和 SAM2 多尺度特征消融修订。v1 的核心主张 C1（终止概率混合模型加 EM 蒸馏优于线性平均）已被实验否定。v2 的主线是：用 LUDVIG 式的连续特征加权平均作为高斯表示，以射线级点击似然（C2）作为核心贡献；C1 相关的结果改为分析和消融。修订依据见 1.4 节。v1 原文可以在 git 历史中找到。

## 0. 执行规则

### 0.1 总规则
- 一次只做一个 Task。Task 完成后先更新 `docs/PROGRESS.md`，然后停下来向用户汇报以下四项：完成内容、测试结果、演示产物的路径、遇到的问题。得到用户确认后，才能开始下一个 Task。
- **关口规则。** Task 4（已完成，结果 FAIL，见 1.4 节）和 Task 5 是关口。关口不通过时，不能自行继续下一个 Task，必须带着数据和用户讨论。
- 所有 Python 代码、测试和实验都在远程服务器上运行。本地 Windows（`e:\3dgs_idea\idea5`）只用于编辑代码和查看回传的结果。连接、同步和运行方式见 0.5 节。
- 只修改本项目内的文件。远程上只允许写入 `/data/ytt/idea5`、`/data/ytt/idea5_cache` 和 conda 环境目录。不要执行破坏性命令（`rm -rf`、`git reset --hard`、强制推送）。删除任何已生成的实验结果之前，先问用户。
- 下载需要申请权限的数据集（例如 ScanNet++）或者体积超过 20GB 的数据之前，先问用户。
- 第三方 API 的签名（gsplat、SAM2）以实际安装的版本为准。第一次使用前，先写一个最小脚本验证签名，并把结论记到 `docs/NOTES.md`。
- 每个实验都要可复现：固定随机种子；配置写成 YAML；输出目录 `experiments/<日期>_<名称>/` 中保存 `config.yaml`、`metrics.json`、`git_commit.txt`。
- 遵循 YAGNI 原则：不要实现本文没有要求的模块。标为"可选"的模块，只有在对应条件满足、并且用户同意之后才做。

### 0.2 代码规范
- Python 3.10 或 3.11，PyTorch 2.x（CUDA 12.x），使用类型注解。
- 公共函数必须写 docstring，注明张量的形状和 dtype。形状写法示例：`[N, M]`。
- 测试框架用 pytest，放在 `tests/` 下。GPU 测试用 `@pytest.mark.gpu` 标记。
- 配置用 dataclass 加 YAML（pyyaml），不引入 hydra。
- 不在代码里硬编码绝对路径。路径从三个环境变量读取：`IFSEG_DATA`（只读的数据集根目录）、`IFSEG_CACHE`（3DGS 重建结果、教师特征缓存、模型权重）、`IFSEG_EXP`（实验输出）。取值见 0.5 节的 `scripts/env.sh`。

### 0.3 版本控制
- 远程仓库为 `git@github.com:yangtingting-ch/3dgs_idea5.git`，只使用 `main` 分支。初始化步骤见 Task 1 第 2 步。
- `.gitignore` 排除 `data/`、`experiments/`、`checkpoints/`、`third_party/`、`*.pt`、`*.pth`、`*.ply`、`*.log`、`.env`。`third_party/` 中各仓库的 commit hash 记录在 `docs/NOTES.md`。
- 开发过程中可以随时提交，提交信息前缀为 `wip:`。每个 Task 完成时提交一次，提交信息格式为 `TaskN: <摘要>`。
- 每次提交后执行 `git push origin main`，再在远程执行 `git pull --ff-only`。禁止强制推送，禁止在 GitHub 上改写历史。
- 任何文件（包括 `docs/`、脚本、配置）都不能写入服务器密码或其他凭据，因为仓库会推送到 GitHub。

### 0.4 PROGRESS.md 模板
```markdown
# 进度

| Task | 状态 | 完成日期 | 关键结果 / 产物 |
|---|---|---|---|
| 1 环境、数据和文献核对 | 已完成 | | |
| 2 教师特征、原型和 LUDVIG 基线 | 已完成 | | |
| 3 EM 混合蒸馏（对照） | 已完成 | | |
| 4 评测框架和前提验证关口 | 已完成（关口 FAIL） | | |
| 4b 精确 E 步与特征层补充验证 | 已完成 | | |
| 5 连续特征上的射线级点击似然（关口） | 未开始 | | |
| 6 交互查看器 | 未开始 | | |
| 7 统一视角与混合 EM 分析 | 未开始 | | |
| 8 基线、基准和消融 | 未开始 | | |
| 9 写作缓冲 | 未开始 | | |

## 关口记录
（Task 4、Task 5 的结论和用户的决定写在这里）

## 问题与决定
（日期、问题、决定）
```

### 0.5 远程环境和工作方式

| 项目 | 值 |
|---|---|
| 主机 | `192.10.84.72`，端口 `1222`，用户 `ytt` |
| SSH 别名 | `idea5`（见下方配置） |
| 项目目录（git 工作副本） | `/data/ytt/idea5` |
| 数据目录（只读） | `/data/datasets/3dgs_dataset` |
| 缓存目录 | `/data/ytt/idea5_cache`（`gs/`、`teacher/`、`checkpoints/` 等子目录） |
| 实验目录 | `/data/ytt/idea5/experiments`（被 git 忽略） |
| Git 仓库 | `git@github.com:yangtingting-ch/3dgs_idea5.git` |

**登录方式：只用 SSH 密钥。**
- 密码不写进任何文件，也不出现在命令行里。不要用 `sshpass`，也不要在脚本中自动输入密码。
- 前置条件（由用户完成一次）：本机 `C:\Users\<用户>\.ssh\config` 中有下面的配置，并且本机公钥已加入远程的 `~/.ssh/authorized_keys`。
  ```
  Host idea5
      HostName 192.10.84.72
      Port 1222
      User ytt
      ServerAliveInterval 60
  ```
- 每次开始工作时，先执行 `ssh -o BatchMode=yes idea5 "echo ok"`。如果失败或要求输入密码，立即停下来请用户配置密钥。

**环境脚本 `scripts/env.sh`（提交到仓库，不含任何凭据）：**
```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ifseg
export IFSEG_ROOT=/data/ytt/idea5
export IFSEG_DATA=/data/datasets/3dgs_dataset
export IFSEG_CACHE=/data/ytt/idea5_cache
export IFSEG_EXP=/data/ytt/idea5/experiments
cd "$IFSEG_ROOT"
```

**执行命令**（在本地 PowerShell 中调用，外层用单引号，避免 PowerShell 展开变量）：
```powershell
ssh idea5 'bash -lc "source /data/ytt/idea5/scripts/env.sh && pytest -q tests"'
```
- 实践经验（Task 1–4）：从 PowerShell 传多行 bash 脚本时，先把脚本按 UTF-8 做 base64 编码，再执行 `ssh -o BatchMode=yes idea5 "echo <b64> | base64 -d | bash -s"`，避免引号和换行被 PowerShell 改写。
- 单条 ssh 命令只用于两分钟内能结束的操作。
- 训练、特征提取、批量评测等长任务必须放进 tmux 后台运行，日志写入 `$IFSEG_EXP/logs/`，然后用 `tail` 轮询。远程没有 tmux 时改用 `nohup`。
  ```bash
  tmux new -d -s train_gs 'source /data/ytt/idea5/scripts/env.sh && python scripts/train_gs.py ... 2>&1 | tee $IFSEG_EXP/logs/train_gs.log'
  ```

**代码同步：本地是唯一的编辑副本。**
- 流程：本地修改 → `git commit` → `git push origin main` → `ssh idea5 'cd /data/ytt/idea5 && git pull --ff-only'`。
- 不在远程直接修改代码。如果远程 `git status` 显示有未提交的改动，或者 `pull --ff-only` 失败，停下来问用户。
- 远程访问 GitHub 不稳定时（2026-12 实测 22 和 443 端口间歇超时），改用 bundle 同步：本地先 `git push origin main`，再 `git bundle create experiments\sync.bundle main`，`scp` 到远程的 `/data/ytt/idea5/experiments/sync.bundle`；远程执行 `git fetch <bundle 路径> main:refs/remotes/origin/main && git merge --ff-only origin/main`，最后删除两端的 bundle 文件。不修改远程的代理设置。

**数据目录只读。** 不在 `/data/datasets/3dgs_dataset` 下创建、改名或删除任何文件。每个数据集的实际根路径写在 `configs/data.yaml`，默认值为 `${IFSEG_DATA}/<数据集目录名>`，目录名以 Task 1 的实际检查结果为准。缺失的数据集需要下载时，先问用户放在哪里。

**GPU 是共享资源。**
- 每次运行 GPU 任务前执行 `nvidia-smi`，选一张空闲的卡，用 `CUDA_VISIBLE_DEVICES` 指定。只使用一张卡（与单卡约束一致），需要多卡时先问用户。
- 先设置 `export CUDA_DEVICE_ORDER=PCI_BUS_ID` 再选卡，否则 PyTorch 的卡号和 `nvidia-smi` 不一致。远程有多种型号（RTX 4090 48GB、RTX 4090 D、RTX 3080），优先选空闲显存 ≥ 10GB 的 RTX 4090。
- 不终止其他用户的进程。没有空闲卡时，告诉用户并等待。
- GPU 型号记录在 `docs/NOTES.md`。如果型号不是 RTX 4090，所有耗时和延迟的验收标准都按实际 GPU 测量，并在结果中注明型号。

**网络。** Task 1 中检查远程能否访问 PyPI、`download.pytorch.org`、GitHub 和 SAM2 权重的下载地址。如果不能访问，问用户是否有代理或镜像，不要自行修改系统或全局的代理设置。

**结果回传。**
- 小文件（`report.md`、`metrics.json`、图片、单个目录小于 50MB）用 `scp -r idea5:/data/ytt/idea5/experiments/<目录> e:\3dgs_idea\idea5\experiments\` 复制到本地，供用户查看。本地 `experiments/` 同样被 git 忽略。
- 3DGS 模型、特征缓存、权重等大文件只留在远程。
- 向用户汇报演示产物时，同时给出远程路径和本地副本路径。

**交互查看器。** viser 运行在远程（默认端口 8080）。用户在本地执行 `ssh -N -L 8080:localhost:8080 idea5`，然后在浏览器中打开 `http://localhost:8080`。

---

## 1. 研究背景和核心主张

### 1.1 要解决的问题
现有的 3DGS 特征蒸馏（Feature 3DGS、LangSplat、SAGA、LUDVIG 等）把像素特征当成沿光线各高斯特征的加权平均：F(p) = Σ_i w_i(p)·f_i。

多轮交互分割在此之上还要回答一个问题：用户在像素 p_k 上点了一下，这条信息应该交给光线上的哪些高斯？常见做法是交给终止权重最大的若干高斯（下称 seed 式），或者只在 2D 掩码层面处理再提升。这样容易把信息交给前方的半透明漂浮物或边界上的混合高斯，导致选区边界不干净、漂浮物残留。

### 1.2 v1 的假设及其验证结论
v1 认为"像素属于哪个物体是光线终止处的一次选择，线性蒸馏会把边界高斯和漂浮物拉成混合特征"，因此提出终止概率混合模型加 EM 蒸馏（v1 的 C1）。Task 4 和 Task 4b 否定了这个假设：在 SAM2 教师特征下，线性加权平均得到的连续特征在边界子集和漂浮物子集上的可分性最好，多步 EM 反而变差。数据见 1.4 节。

### 1.3 核心主张（v2）
- **C2（主贡献）**：把用户点击建模为射线级的多示例观测。一次点击由点击光线上的某一个高斯"解释"，每个高斯的责任由两部分决定：终止概率 w_i(p_k)，以及该高斯的特征与点击像素教师特征的一致程度。点击信息按责任分配，而不是只交给权重最大的高斯。物体模型是高斯连续特征上的逻辑回归，每次点击后用 LBFGS 重新求解，不做网络训练。公式见 2.5 节。
- **表示**：用 LUDVIG 式的终止概率加权平均，把 SAM2 连续特征（64 维 PCA，L2 归一化）提升到高斯上，记为 LUDVIG(cont)，公式见 2.4c 节。依据：Task 4 的 oracle 线性探针中，LUDVIG(cont) 在 SPIn-NeRF、LERF-Mask、NVOS 上的全体平衡准确率分别为 99.79%、98.78%、95.90%，线性物体模型已经够用；它也是所有被测表示里边界子集最好的。
- **C1'（分析性贡献）**：系统说明"为什么终止概率混合 EM 不比线性平均好"。EM 的第一步等于 LUDVIG（已有数值测试）；之后的迭代会把多视角不一致的教师特征（64×64 上采样）锐化成错误的硬分配。离散原型、M 和 β、Dirichlet 先验、KL 目标、精确 Top-K E 步、更高分辨率的特征都不能扭转这一点。这部分写成论文的分析章节和消融，不作为方法主张。
- **C3**：LUDVIG 是混合 EM 的一步特例（已验证）。FlashSplat、B³-Seg 等方法的特征提升方式和点击分配方式是否是本框架的特例，由 Task 7 推导并验证；只是近似成立时，论文中如实写成近似。
- 评测采用多视图 3D NoC 协议（第 9 节）。

### 1.4 已完成实验的结论（v2 修订依据）
所有数字为 5 折 oracle 线性探针的平衡准确率（%），格式为 全体 / 边界子集 / 漂浮物子集；GPU 为 RTX 4090。详细记录见 `docs/NOTES.md`、`docs/PROGRESS.md` 和 `experiments/20261215_gate/report.md`。

**Task 4 关口（41 个物体，M=64，β=20，T=10）：FAIL，没有任何数据集达标。**

| 数据集 | 物体数 | LUDVIG(π) | LUDVIG(cont) | EM(π) | 边界差 EM−LUDVIG(π) | 漂浮物差 |
|---|---:|---:|---:|---:|---:|---:|
| SPIn-NeRF | 10 | 98.37 / 77.47 / 97.92 | 99.79 / 88.32 / 99.16 | 95.46 / 68.43 / 91.82 | −9.04 | −6.10 |
| LERF-Mask | 23 | 95.24 / 69.14 / 92.99 | 98.78 / 72.53 / 97.41 | 87.16 / 67.25 / 85.22 | −1.89 | −7.77 |
| NVOS | 8 | 94.96 / 65.38 / 91.17 | 95.90 / 64.81 / 92.48 | 92.40 / 63.33 / 85.98 | −2.06 | −5.19 |

- M ∈ {32, 64, 128} × β ∈ {10, 20, 40} 共 9 组扫描（spinnerf/1 和 lerf_mask/figurines），EM(π) 相对 LUDVIG(π) 的边界差全部为负（−4.94 到 −0.46）。
- spinnerf/1 上的 EM 消融（边界子集）：T=1 时与 LUDVIG(π) 相同（83.09），T=2、3、5、10 依次为 72.97、69.48、64.97、65.54；a0 ∈ {1.01, 1.05, 1.2, 2.0} 时为 71.06–73.86，同时漂浮物子集跌到 64.65–90.24；β=5、10 时为 69.03、68.90（LUDVIG(π) 为 85.75、83.82）；换成 KL 目标后 T=10 为 64.58。
- Task 4 中用原型相似度阈值做的单击 seed 打分只是简单探测（SPIn-NeRF 单击 Boundary IoU 约 1%），不代表交互方法的效果，不作为结论使用。

**Task 4b：连续特征上的精确 E 步（Top-K CUDA，K=16，T=10）**

| 场景 | LUDVIG(π) | LUDVIG(cont) | ExactEM κ=5，无先验 | ExactEM κ=5，prior_weight=5 | ExactEM κ=10 / 20，无先验（边界） |
|---|---:|---:|---:|---:|---:|
| spinnerf/1 | 99.35 / 83.11 / 98.99 | 99.86 / 92.62 / 99.79 | 99.66 / 83.18 / 99.31 | 99.84 / 92.75 / 99.74 | 78.39 / 73.79 |
| lerf_mask/figurines | 92.98 / 68.48 / 90.13 | 99.67 / 73.91 / 98.36 | 97.99 / 69.41 / 96.75 | 99.36 / 72.65 / 99.03 | 68.42 / 68.46 |

- 精确 E 步消除了离散 EM 的大幅退化，但无先验时仍明显低于 LUDVIG(cont)，并且 κ 越大越差；只有用先验把结果拉回 LUDVIG(cont) 初值时才与它持平。
- 耗时：spinnerf/1（60 视图）约 24–29 秒；lerf_mask/figurines（299 视图）146–1069 秒，主要花在逐轮 CPU 和 GPU 之间搬运 Top-K 缓存。
- 真实场景上 Top-K 权重与 `ray_weights` 的最大误差为 6.8e-5 到 1.3e-3。

**Task 4b：SAM2 特征层消融（spinnerf/1）**

| 特征源 | LUDVIG(cont) | LUDVIG(π) | EM(π) | ExactEM κ=5，无先验 |
|---|---:|---:|---:|---:|
| image_embed，64×64，64 维 | 99.86 / 92.61 / 99.79 | 99.29 / 80.50 / 99.03 | 95.66 / 73.03 / 93.19 | 99.66 / 83.18 / 99.31 |
| high_res_feats[1]，128×128，64 维 | 98.17 / 76.75 / 96.08 | 87.89 / 73.37 / 85.16 | 76.73 / 64.32 / 69.32 | 95.99 / 72.57 / 93.47 |
| high_res_feats[0]，256×256，32 维 | 90.53 / 65.99 / 87.79 | 83.10 / 65.40 / 82.45 | 70.44 / 58.62 / 67.89 | 88.52 / 64.80 / 84.19 |
| 三尺度拼接后 PCA 到 64 维，256×256 | 99.80 / 88.47 / 99.64 | 97.28 / 77.24 / 96.19 | 91.29 / 67.40 / 86.02 | 99.52 / 79.18 / 98.98 |

- high_res_feats 是浅层纹理特征，语义可分性不如 image_embed；拼接后也比单用 image_embed 差。结论：教师特征继续用 image_embed。
- 在四种特征源上，EM(π) 和无先验 ExactEM 都低于对应的 LUDVIG(cont)。

**由此得到的决定**：默认表示改为 LUDVIG(cont)；方法贡献集中到 C2；EM(π)、ExactEM、LUDVIG(π) 保留为对照和消融；不再继续优化特征蒸馏本身。

### 1.5 约束
- 4 个月，单卡。目标规格为 RTX 4090（24GB），远程服务器的实际 GPU 型号在 Task 1 中记录，始终只用一张卡。
- 准备阶段只允许闭式计算或 EM，不做梯度训练（默认表示 LUDVIG(cont) 是闭式的）。3DGS 重建本身视为输入。
- 教师特征用 SAM2 图像编码器的 image_embed。
- 光栅化用 gsplat。已有的 Top-K CUDA 内核（`ifseg/cuda/`）可以复用；除非用户同意，不再新增 CUDA 代码。

---

## 2. 符号和数学

### 2.1 渲染权重
- 高斯 i 在像素 p 处的不透明度为 α_i(p)，按深度排序后的透射率为 T_i(p) = Π_{j<i}(1 − α_j(p))。
- 终止概率为 w_i(p) = α_i(p)·T_i(p)，像素不透明度为 α_p = Σ_i w_i(p) ≤ 1。
- 背景的终止概率为 1 − α_p。
- 全程使用 gsplat 的 classic 光栅化模式，不开启 antialiased，保证所有地方的 w 一致。

### 2.2 梯度技巧（核心工具）
gsplat 用任意 D 维 `colors` 渲染时（`sh_degree=None`，背景为 0），输出 R_x(p) = Σ_i w_i(p)·x_i，对 x 是线性的。

令 x = 0（形状 `[N, D]`，requires_grad=True），定义 L = Σ_p ⟨R_x(p), g(p)⟩，那么：

  ∂L/∂x_i = Σ_p w_i(p)·g(p)

所以对任意像素函数 g，都能用一次前向渲染加一次反向传播得到"按终止概率加权的逐高斯累计量"。

```python
def accumulate(scene, cams, g_fn, D, downscale=1) -> Tensor:  # 返回 [N, D]
    acc = zeros(N, D)
    for cam in cams:
        x = zeros(N, D, requires_grad=True)
        R, alpha, _ = rasterize(scene, cam, colors=x, sh_degree=None, backgrounds=None)
        g = g_fn(cam)                     # [H, W, D]
        (R * g).sum().backward()
        acc += x.grad
    return acc
```

几个特殊情况：
- g ≡ 1 时，结果是 W_i = Σ_p w_i(p)。
- 只在单个像素 p* 处 g = 1、其他处为 0 时，结果是该像素的 w_i(p*)，用于处理点击。

### 2.3 原型和像素软分配
> v2 中原型和 π 只用于离散对照（LUDVIG(π)、EM(π)），默认表示不再使用它们。
- 教师特征：SAM2 的 `image_embed`，形状 `[256, 64, 64]`。先用 PCA 降到 64 维，再双线性上采样到渲染分辨率。
- 原型 c_1..c_M：在所有训练视图的特征中采样约 100 万个，用 k-means 聚类，默认 M = 64，并做 L2 归一化。
- 像素软分配：π_pm = softmax_m(β·cos(F_p, c_m))，默认 β = 20。π_p 位于单纯形 Δ^M 上。
- 存储：只把 64×64 分辨率的 PCA 特征存到磁盘（fp16）。π 在需要时现场上采样计算，不要落盘全分辨率的 π。

### 2.4 EM 混合蒸馏（v1 的 C1，已被否定，保留为对照）
> 本节模型已实现（`lift/em.py`），在 Task 4 中被否定。v2 中只用于 Task 7 的分析和 Task 8 的消融，不再作为默认表示。
- 每个高斯有一个分布 q_i ∈ Δ^M，像素的似然为 p(F_p | 高斯 i) ∝ ⟨q_i, π_p⟩。
- 背景分量的似然取均匀分布 1/M。
- 目标函数（MAP 形式）：

  L(q) = Σ_p log( Σ_i w_i(p)⟨q_i, π_p⟩ + (1 − α_p)/M ) + (a0 − 1)·Σ_{i,m} log q_im，其中 a0 ≥ 1

- 对数里是 q 的仿射函数，所以第一项是凹的；a0 ≥ 1 时先验项也是凹的。约束集是单纯形的乘积，因此这是凸优化问题。

每次迭代分三步：
1. 渲染 R(p) = Σ_i w_i(p) q_i，形状 `[H, W, M]`；计算 Z_p = ⟨π_p, R(p)⟩ + (1 − α_p)/M。
2. 用 `accumulate`，取 g(p) = π_p / Z_p，得到 A_im = Σ_p w_i(p)·π_pm / Z_p。
3. M 步：q_im ← (q_im·A_im + a0 − 1) / Σ_m'(q_im'·A_im' + a0 − 1)。

辅助量：
- 证据量 N_i = Σ_m q_im·A_im，表示高斯 i 获得的总责任。N_i 低说明证据不足。
- 初始化：均匀分布 q_i = 1/M。默认迭代 T = 10 次。每一轮都要记录 L(q)，它必须单调不减，可以作为测试。

**LUDVIG 特例（Task 3 测试，Task 7 写入论文）**：取 a0 = 1、不含背景项、从均匀分布出发做一步时，Z_p = α_p/M，于是 q_im^(1) ∝ Σ_p w_i(p) π_pm / α_p。在 α_p ≡ 1 时，这恰好等于 LUDVIG 对 π 的加权平均 Σ_p w_i π_pm / Σ_p w_i。

### 2.4b 连续特征上的精确 E 步（ExactEM，对照）
- 已实现：`lift/exact_em.py` 加 `cuda/topk.py`（Task 4b）。
- 每个高斯有单位特征 f_i。像素似然为 p(F_p | 高斯 i) ∝ exp(κ⟨F_p, f_i⟩)，背景似然为常数 c_bg（默认 1）。
- 目标函数：L(f) = Σ_p log( Σ_{k∈TopK(p)} w_pk·exp(κ⟨F_p, f_{i_pk}⟩) + (1 − Σ_k w_pk)·c_bg ) + prior_weight·Σ_i ⟨f_i, f_i⁰⟩，其中 f⁰ 为 LUDVIG(cont)。
- E 步用 CUDA 内核记录的每像素前 K 个高斯（K=16）精确计算责任；M 步 f_i ∝ Σ_p r_pi·F_p + prior_weight·f_i⁰，再归一化。
- 结论（1.4 节）：prior_weight=0 时 κ 越大边界越差；prior_weight=5 时与 LUDVIG(cont) 持平。只作为消融。

### 2.4c 默认表示：连续特征的加权平均提升（LUDVIG(cont)）
- f_i = normalize( Σ_{v,p} w_i(p)·F_p / Σ_{v,p} w_i(p) )。F_p 是上采样到渲染分辨率的 64 维 PCA 教师特征，用 `accumulate` 一次求出，对应 `lift_ludvig_features`，默认 downscale=2。
- W_i = Σ_{v,p} w_i(p) < 1e-3 的高斯没有可靠特征，记为未观测；它们的特征为 0，交互打分时视为证据不足。
- spinnerf/1 上耗时约 6.7 秒（RTX 4090）。

### 2.5 射线级点击似然（C2，主贡献）
- 第 k 次点击：在视图 v_k 的像素 p_k 处，标签 ℓ_k ∈ {0, 1}（1 为正点击）。
- 点击光线权重 w_i(p_k)：用 `ray_weights`（修改内参主点，只渲染以 p_k 为中心的 16×16 小图）求出，只保留 w_i(p_k) > 1e-4 的高斯。也可以用 `cuda/topk.py` 的前 K 个高斯（K=16）加速，两者在真实场景上最大误差约 1e-3。
- 点击像素的教师特征 F_{p_k}（单位化）有两种来源：
  - 默认 `feat_source="teacher"`：对点击视图运行 SAM2 并用场景 PCA 投影，按相机缓存（`load_features` 已支持未缓存视图的即时编码）。
  - 消融 `feat_source="rendered"`：F_{p_k} ≈ normalize(R_f(p_k) / α_{p_k})，即渲染出的高斯特征。
- 责任（只在光线上的高斯之间归一化，不计背景）：
  r_ik = w_i(p_k)·exp(κ⟨f_i, F_{p_k}⟩) / Σ_j w_j(p_k)·exp(κ⟨f_j, F_{p_k}⟩)，κ 默认 5。
  - κ = 0 时退化为只按终止概率分配（消融）。
  - 直观作用：前方的漂浮物即使有一定权重，只要它的特征和点击像素不一致，责任就很小；后方真正被点中的物体高斯拿到大部分责任。
- 物体模型：s_i(θ) = σ(θᵀ[f_i; 1])，θ ∈ R^{D+1}，D = 64。
- 点击似然：P_k(θ) = Σ_i r_ik·s_i(θ)。
- 目标函数：−Σ_k [ℓ_k log P_k + (1 − ℓ_k) log(1 − P_k)] + λ‖θ − θ0‖²。
  - θ0 = (0, …, 0, logit ρ)，ρ 是先验的物体占比，默认 0.05。
  - λ 默认 1e-2。
- 每次点击后，用全部点击历史从 θ0 重新求解，LBFGS 最多 50 步。
- 输出：
  - 3D 选择：s_i > 0.5 的高斯集合。
  - 2D 掩码：把 s 作为单通道渲染，m(p) = R_s(p) / max(α_p, 1e-6) > 0.5。
- 对照方法 `credit="seed"`：只把点击交给 w_i(p_k) 最大的若干高斯（累计权重到 50%），这些高斯按 w 归一化作为责任。物体模型、目标函数和 LBFGS 设置与 `credit="ray"` 完全相同，保证两者唯一的差别在于点击信息怎么分配。
- 离散对照（消融）：把 f_i 换成 q_i（LUDVIG(π) 或 EM(π)），责任里的 exp(κ⟨f_i, F_{p_k}⟩) 换成 ⟨q_i, π_{p_k}⟩，即 v1 的公式。

---

## 3. 环境

在远程服务器的 `/data/ytt/idea5` 下搭建。先记录系统版本（`cat /etc/os-release`）、驱动和 CUDA 版本（`nvidia-smi`、`nvcc --version`）。
- 远程没有 conda 时，把 Miniconda 装到 `/data/ytt/miniconda3`（home 目录空间通常较小），并记录到 `NOTES.md`。
- PyTorch 的 CUDA 版本要与驱动兼容。gsplat 的 JIT 编译需要 `nvcc`；如果系统没有 `nvcc`，在 conda 环境中安装 `cuda-toolkit`，或者安装 gsplat 的预编译 wheel。

```bash
conda create -n ifseg python=3.10 -y && conda activate ifseg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # 以实际驱动支持的 CUDA 版本为准
pip install gsplat          # 首次调用会 JIT 编译，或安装预编译 wheel
git clone https://github.com/facebookresearch/sam2 third_party/sam2 && pip install -e third_party/sam2
# 权重：sam2.1_hiera_large.pt → $IFSEG_CACHE/checkpoints/
pip install numpy scipy pyyaml opencv-python imageio tqdm pytest scikit-learn viser nerfview plyfile
```

安装后要验证三件事，并把结果写入 `docs/NOTES.md`：
- `gsplat.rasterization` 的参数签名和返回值，特别是 `colors` 是否支持任意 D 维、`sh_degree=None` 和 `backgrounds` 的行为。
- 调用 SAM2ImagePredictor 的 `set_image` 之后，`_features["image_embed"]` 的形状应为 `[1, 256, 64, 64]`，`high_res_feats` 的形状应为 `[1, 32, 256, 256]` 和 `[1, 64, 128, 128]`。
- 远程 GPU 上（注明型号）SAM2 单张图编码的耗时。

（以上已在 Task 1 验证。）`ifseg/cuda/topk_kernel.cu` 用 `torch.utils.cpp_extension.load` 即时编译，构建目录为 `$IFSEG_CACHE/torch_ext`，需要 conda 环境中的 `nvcc` 和 `ninja`（已具备）。

---

## 4. 目录结构

```
idea5/
  docs/  EXECUTION_GUIDE.md  PROGRESS.md  NOTES.md  related_work.md
  ifseg/
    __init__.py
    config.py            # dataclass 配置 + YAML 读写
    data/                # 数据集适配器，统一输出 Scene
      base.py  spinnerf.py  nvos.py  lerf_mask.py  replica.py  scannetpp.py   # replica/scannetpp 暂无数据，不使用
    gs/                  # 3DGS 加载与渲染封装
      model.py           # GaussianModel: means, quats, scales, opacities, sh
      render.py          # rasterize(), crop_camera()
      accumulate.py      # 梯度技巧 accumulate()
    teacher/
      sam2_features.py   # 提取并缓存 PCA 特征
      prototypes.py      # torch k-means, soft_assign()
    lift/
      ludvig.py          # 加权平均提升：lift_mean / lift_ludvig_features（默认表示）/ lift_ludvig_pi
      em.py              # 原型上的混合 EM（v1，对照）
      exact_em.py        # 连续特征 Top-K 精确 E 步 EM（对照）
    cuda/
      topk.py  topk_kernel.cu   # 每像素前 K 个高斯的 id 和 w（即时编译）
    interact/
      clicks.py          # Click 数据类, ray_weights(), responsibilities()
      model.py           # 射线似然, θ 的 MAP 求解, 打分
      session.py         # InteractiveSession：维护点击历史，对外的唯一入口
    eval/
      gt_lift.py         # 真值掩码提升到高斯
      click_sim.py       # 点击模拟器
      metrics.py         # IoU, Boundary IoU, NoC, mIoU@k
      subsets.py         # 边界带 / 漂浮物子集
      probe.py           # 用于关口的 oracle 线性探针
      runner.py          # 统一评测入口
    baselines/           # 每个基线一个适配器
    viewer/app.py        # viser 查看器
  scripts/               # 命令行入口：train_gs.py, extract_teacher.py, lift.py, eval.py, gate.py ...
  tests/
  configs/               # 默认配置 YAML；data.yaml 记录各数据集的实际根路径
  third_party/           # sam2 与基线仓库（不修改其源码，被 git 忽略）
  scripts/env.sh         # 远程环境脚本，见 0.5 节
```

本地和远程各有一份上面的代码目录，通过 git 同步。远程另外有以下不进入 git 的目录：
```
/data/datasets/3dgs_dataset/     # 只读数据集
/data/ytt/idea5_cache/
  gs/<数据集>/<场景>/             # 3DGS 重建结果
  teacher/<数据集>/<场景>/        # SAM2 PCA 特征缓存
  checkpoints/                   # SAM2 等模型权重
  lift/<数据集>/<场景>/          # 提升结果缓存（如 ludvig_cont.pt）
  torch_ext/                     # CUDA 扩展的编译产物
/data/ytt/idea5/experiments/     # 实验输出，含 logs/
```

---

## 5. 数据规范

```python
@dataclass
class Camera:
    name: str
    K: Tensor          # [3,3] float32
    viewmat: Tensor    # [4,4] world→camera, float32
    width: int; height: int
    image_path: str
    split: str         # "train" | "test"

@dataclass
class ObjectGT:
    object_id: str
    masks: dict[str, Tensor]   # camera.name → [H,W] bool；只包含有标注的视图

@dataclass
class Scene:
    name: str; dataset: str
    cameras: list[Camera]
    objects: list[ObjectGT]
    gs_path: str               # 训练好的 3DGS ply/ckpt
```

| 数据集 | 内容 | 状态 | 评测用法 |
|---|---|---|---|
| SPIn-NeRF | 10 个场景，多视图物体掩码 | 已重建（30k 步，600k 高斯） | 主基准：在训练视图中点击，在测试视图上计算 IoU；注：`valid.txt` 为去物体 RGB，掩码与训练物体一致 |
| NVOS | 7 个基础场景 / 8 个物体掩码（`horns` 含 2 物体） | 已重建（4K 场景用 `downscale=4`） | 只在参考视图上点击，在唯一的目标视图上评测 |
| LERF-Mask | figurines、ramen、teatime（共 23 个物体） | 已重建（30k 步，600k 高斯） | 每个查询物体在带标注视图上划分点击与评测视图 |
| Replica | Semantic-NeRF 预处理版，含实例 ID | 远程缺失，用户决定暂不使用 | 后续补充数据时按 4–6 场景启用 |
| ScanNet++ | 含 3D 实例真值 | 远程缺失，用户决定暂不使用 | 需申请权限，后续按需启用 |

3DGS 重建：用 `scripts/train_gs.py`（基于 gsplat `MCMCStrategy(cap_max=600000)`、`classic` 模式、`packed=True`，30k 步）在 tmux 中重建并保存至 `$IFSEG_CACHE/gs/<数据集>/<场景>/`（现有 20 个基础场景已全部完成，PSNR 见 `docs/NOTES.md`）。

---

## 6. 模块接口规范

```python
# gs/render.py
def rasterize(gs: GaussianModel, cam: Camera, colors: Tensor | None = None,
              downscale: int = 1, render_depth: bool = False) -> RenderOut
    # colors=None 时渲染 RGB（用 SH）；否则 colors 为 [N,D]，sh_degree=None，背景为 0
    # RenderOut: image [H,W,D], alpha [H,W,1], depth [H,W,1] | None
def crop_camera(cam: Camera, center_xy: tuple[int,int], size: int = 16) -> Camera

# gs/accumulate.py
def accumulate(gs, cams: list[Camera], g_fn: Callable[[Camera], Tensor], D: int,
               downscale: int = 1, chunk_D: int = 64) -> Tensor   # [N,D] float32
def ray_weights(gs, cam: Camera, pixel_xy: tuple[int,int]) -> Tensor  # [N]，绝大多数为 0

# teacher/sam2_features.py
def extract_and_cache(scene: Scene, out_dir: str, pca_dim: int = 64) -> None
def load_features(scene, cam, size_hw) -> Tensor   # [H,W,64]，上采样后的结果
# teacher/prototypes.py
def fit_prototypes(scene, M: int = 64, n_samples: int = 1_000_000, seed: int = 0) -> Tensor  # [M,64]
def soft_assign(F: Tensor, protos: Tensor, beta: float = 20.0) -> Tensor  # [H,W,M]

# cuda/topk.py（Task 4b 已实现）
@dataclass
class TopKWeights: ids: Tensor; ws: Tensor; alpha: Tensor   # [H,W,K] int32/float32, [H,W]
def topk_weights(gs: GaussianModel, cam: Camera, K: int = 16, downscale: int = 1) -> TopKWeights

# lift/ludvig.py
def lift_mean(gs, scene, g_fn, D, downscale=1, chunk_D=64) -> Tensor       # [N,D]，Σ w g / Σ w
def lift_ludvig_features(gs, scene, pca_dim=64, downscale=2, teacher_dir=None) -> Tensor  # [N,64]，默认表示
def lift_ludvig_pi(gs, scene, protos, beta=20.0, downscale=2, teacher_dir=None) -> Tensor # [N,M]，对照
# lift/em.py（对照）
@dataclass
class EMResult: q: Tensor; N: Tensor; loglik: list[float]; seconds: float
def lift_em(gs, scene, protos, beta=20.0, a0=1.0, T=10, use_bg=True, downscale=2) -> EMResult
# lift/exact_em.py（对照）
@dataclass
class ExactEMResult: f: Tensor; N: Tensor; loglik: list[float]; seconds: float
def lift_exact_em(gs, scene, kappa=5.0, T=10, K=16, use_bg=True, prior_weight=5.0, downscale=2) -> ExactEMResult

# interact/session.py（v2 主接口）
class InteractiveSession:
    def __init__(
        self,
        gs: GaussianModel,
        scene: Scene,
        feats: Tensor,                                 # [N,D] 连续特征（默认）或 [N,M] 离散分布
        cfg: InteractCfg,
        mode: str = "continuous",                      # "continuous" | "discrete"
        protos: Tensor | None = None,                  # mode="discrete" 时使用
        feat_source: str = "teacher",                  # "teacher" | "rendered"
        credit: str = "ray",                           # "ray" | "seed"
    ): ...
    def add_click(self, cam: Camera, pixel_xy: tuple[int,int], positive: bool) -> None
    def undo(self) -> None
    def scores(self) -> Tensor                         # [N]，s_i
    def selection(self) -> Tensor                      # [N] bool
    def render_mask(self, cam: Camera, downscale: int = 1) -> Tensor  # [H,W] bool

# eval/click_sim.py
def next_click(pred_masks: dict[str,Tensor], gt_masks: dict[str,Tensor],
               candidate_views: list[str], first: bool) -> tuple[str, tuple[int,int], bool]
# eval/runner.py
def run_noc(method_factory, scene, obj: ObjectGT, max_clicks=20, eval_views=...) -> dict
```

所有方法（包括基线）都实现同一个协议：
```python
class InteractiveMethod(Protocol):
    def reset(self, scene: Scene) -> None
    def add_click(self, cam, pixel_xy, positive) -> None
    def render_mask(self, cam) -> Tensor
    def setup_seconds(self) -> float
```

---

## 7. 配置默认值（configs/default.yaml）

```yaml
teacher: {model: sam2.1_hiera_large, feature: image_embed, pca_dim: 64}
proto: {M: 64, beta: 20.0, n_samples: 1000000}          # 仅离散对照使用
em: {T: 10, a0: 1.0, use_bg: true, downscale: 2}      # 仅离散 EM 对照使用
exact_em: {K: 16, kappa: 5.0, T: 10, prior_weight: 5.0, use_bg: true, downscale: 2}  # 仅精确 E 步对照使用
interact:
  representation: ludvig_cont                          # ludvig_cont | exact_em | ludvig_pi | em_pi
  kappa: 5.0                                           # 连续特征射线责任温度（κ=0 退化为纯权重）
  rho: 0.05
  lam: 0.01
  lbfgs_steps: 50
  feat_source: teacher                                 # teacher | rendered
  credit: ray                                          # ray | seed
  crop: 16
  min_ray_weight: 1.0e-4
eval: {max_clicks: 20, iou_thresholds: [0.85, 0.90], boundary_dilation: 3, k_list: [1,3,5]}
seed: 0
```

---

## 8. 任务详述

每个 Task 由以下几部分组成：目标、步骤、产出、测试、验收标准、演示。没有达到验收标准，就不能把 Task 标为完成。

### Task 1：环境、数据和文献核对（第 1 到 2 周）`[已完成]`
- **目标**：环境可用；所有场景的 3DGS 重建完成；数据适配器统一输出 `Scene`；完成相关工作的观测模型对照。
- **步骤**：
  1. **远程检查**：按 0.5 节逐项检查，包括 SSH 免密登录、`nvidia-smi`（型号、显存、占用情况）、`df -h /data`、系统和 CUDA 版本、conda 是否可用、外网访问、远程能否访问 GitHub（`ssh -T git@github.com`）。结果写入 `docs/NOTES.md` 的"远程环境"一节。任何一项不满足，停下来问用户。
  2. **初始化仓库**：
     - 用 `git ls-remote git@github.com:yangtingting-ch/3dgs_idea5.git` 检查 GitHub 仓库是否为空。不为空时，先问用户是以远程内容为基础，还是另作安排。
     - 本地：`git init -b main`，`git remote add origin git@github.com:yangtingting-ch/3dgs_idea5.git`，添加 `.gitignore`、第 4 节的目录骨架、`scripts/env.sh` 和现有的 `docs/`，提交 `wip: init` 并推送。
     - 远程：如果 `/data/ytt/idea5` 不存在或为空，克隆到这个目录。如果目录已存在且有内容，停下来问用户，不覆盖。
     - 远程无法访问 GitHub 时，向用户说明两种做法，由用户选择：在 GitHub 上为该仓库添加远程服务器的 deploy key，或者使用 `ssh -A` 转发本机的 SSH agent。
  3. **数据盘点**：查看 `/data/datasets/3dgs_dataset` 的目录结构（深度 2 到 3 层）和各目录大小，写入 `NOTES.md`，并与第 5 节的数据集表格对照。把实际路径写进 `configs/data.yaml`。缺失的数据集列出来问用户。
  4. 按第 3 节安装环境，完成三项 API 验证并写入 `docs/NOTES.md`。
  5. 实现 `ifseg/data/base.py` 和 SPIn-NeRF、NVOS、LERF-Mask、Replica 的适配器。ScanNet++ 先问用户。
  6. 用 `scripts/train_gs.py` 封装 gsplat 的训练器，在 tmux 中重建所有场景，记录测试视图的 PSNR。
  7. 实现 `gs/model.py` 和 `gs/render.py`，能加载训练好的高斯并渲染 RGB。
  8. 文献核对：找到并精读 Beyond Averages（2025 年 9 月，arXiv）、LUDVIG（arXiv 2410，naver）、FlashSplat（ECCV 2024）和 B³-Seg（2026 年 2 月，arXiv）。另外检索 2026 年的 EcoLGS、VCAR 和 Training-Free Target-Aware Refinement of 3D Gaussian Language Map。在 `docs/related_work.md` 中写一张表，包括每篇工作的观测模型（像素和高斯的关系怎么建模）、是否线性混合、是否支持多轮交互、和本工作的差异。**如果发现有工作已经提出"终止概率混合似然加 EM 蒸馏"，立刻停下来报告用户。**
  9. 查找各基线的开源代码地址，记录到 `docs/NOTES.md`。
- **产出**：`.gitignore`、`scripts/env.sh`、`configs/data.yaml`、`ifseg/data/*`、`ifseg/gs/model.py`、`ifseg/gs/render.py`、`scripts/train_gs.py`、`docs/NOTES.md`、`docs/related_work.md`，以及远程 `$IFSEG_CACHE/gs/` 下重建好的场景。
- **测试**：`tests/test_data.py` 检查每个适配器的相机数量、内参形状、掩码尺寸与图像一致，以及 train 和 test 划分不为空。`tests/test_render.py` 在一个场景上渲染一个测试视图，要求 PSNR 不低于该场景训练日志的值减 0.5 dB。
- **验收**：所有测试通过；每个场景的 PSNR 写入 `docs/NOTES.md`；`related_work.md` 完成。
- **演示**：`scripts/show_scene.py --scene <名称> --view <视图>` 输出渲染图与真值掩码的叠加图。

### Task 2：教师特征、原型和 LUDVIG 基线提升（第 2 到 3 周）`[已完成]`
- **目标**：实现 `accumulate`、SAM2 特征缓存、原型和软分配，以及 LUDVIG 式的均值提升。
- **步骤**：
  1. 实现 `gs/accumulate.py` 的 `accumulate` 和 `ray_weights`。D 较大时按 `chunk_D` 分块渲染。
  2. 实现 `teacher/sam2_features.py`：对每个训练视图提取 `image_embed`，在全场景采样拟合 PCA（256 维降到 64 维），保存 64×64 的 fp16 结果和 PCA 参数。
  3. 实现 `teacher/prototypes.py`：在 GPU 上用 torch 实现 k-means（k-means++ 初始化），以及 `soft_assign`。
  4. 实现 `lift/ludvig.py`。提供两种用法：对 π 求均值（与 EM 公平比较），以及对 64 维连续特征求均值（作为参考）。
  5. 实现 `scripts/lift.py --method ludvig`，结果保存为 `.pt` 文件。
- **测试**（`tests/test_accumulate.py`）：
  - 构造约 50 个高斯、一个 32×32 相机的玩具场景，用 Python 循环显式计算每个像素的 w_i(p)，排序和 α 计算按 gsplat classic 的规则。与 `accumulate` 的结果比较，要求最大绝对误差小于 1e-4。如果因为 gsplat 的截断（例如 α 下限、3σ 半径）出现差异，在测试里复现相同的截断。
  - g ≡ 1 时，Σ_i W_i 等于各视图 Σ_p α_p 之和。
  - `ray_weights` 的结果之和等于该像素的 α_p。
  - `soft_assign` 每行之和为 1。k-means 在可分的合成数据上能恢复出聚类中心。
- **验收**：测试全部通过；在一个 SPIn-NeRF 场景上，LUDVIG 提升耗时不超过 30 秒，并记录结果。
- **演示**：`scripts/vis_lift.py --method ludvig` 在测试视图上渲染 argmax_m q 的伪彩色图，与该视图的教师 argmax π 并排保存。

### Task 3：EM 混合蒸馏（第 3 到 4 周）`[已完成，v2 保留为对照]`
- **目标**：按 2.4 节实现 `lift_em`。
- **步骤**：
  1. 在 `lift/em.py` 中实现 2.4 节的三步迭代，同时记录 L(q)、N_i 和耗时。
  2. Z_p 加 1e-8 的下限防止除零。q 用 float32，每次迭代后重新归一化。
  3. `scripts/lift.py --method em` 支持所有 EM 超参数。
- **测试**（`tests/test_em.py`）：
  - **单调性**：在玩具场景上随机生成 π，跑 10 次迭代，L(q) 序列单调不减（容差 1e-6）。
  - **LUDVIG 特例**：令 a0 = 1、`use_bg=False`，构造 α_p ≡ 1 的玩具场景（最后放一个不透明的大高斯），做一步 EM，结果与 `lift_mean(π)` 一致，误差小于 1e-5。
  - **解释消除**：两个高斯前后排列，前面的高斯不透明度高，有一半视图只看到后面的高斯。设定"前面的高斯对应原型 a，后面的高斯对应原型 b"，生成 π，要求 EM 后两个高斯的 argmax 分别是 a 和 b，而 LUDVIG 至少会把一个高斯弄混。
  - **凹性**：在小规模问题上，从三个不同的随机初始化出发，收敛后的 L(q) 差别小于 1e-4。
- **验收**：测试全部通过；在一个 SPIn-NeRF 场景上 T = 10 的耗时不超过 60 秒（downscale=2），记录到 `NOTES.md`。
- **演示**：`scripts/vis_lift.py --method em` 输出 LUDVIG 与 EM 的 argmax 对比图、逐高斯熵的热力图渲染，以及边界区域放大 4 倍的对比图。

### Task 4：评测框架和前提验证关口（第 4 到 5 周）`[已完成，关口 FAIL]`
- **目标**：完成第 9 节的评测协议；用数据检验"混合模型比线性平均更适合分割"这一前提。
- **步骤**：
  1. `eval/metrics.py`：实现 IoU、Boundary IoU（默认膨胀 3 像素）、NoC@85/90（最多 20 次点击，达不到阈值记为 20）、mIoU@k。
  2. `eval/click_sim.py`：按 9.2 节实现。
  3. `eval/gt_lift.py`：对每个物体，在有标注的视图上用 `accumulate` 计算 y_i = Σ w·mask / Σ w，以 0.5 为阈值得到标签。Σ w 小于 1e-3 的高斯标为 ignore。
  4. `eval/subsets.py`：
     - **边界带**：在每个有标注的视图里，取真值轮廓两侧各 3 像素的区域。累计到高斯上，边界带权重占比超过 0.5 的高斯属于边界子集。
     - **漂浮物**：在可见高斯（W_i > 1e-3）中取 W_i 最低的 20%，再要求高斯中心的相机深度与它所贡献像素的加权平均渲染深度的相对偏差大于 5%（按各视图的 W 加权）。同时满足两个条件的属于漂浮物子集。
  5. `eval/probe.py`：oracle 线性探针。对每个物体，用该物体全部非 ignore 高斯的 q 和真值标签训练逻辑回归，用 5 折交叉验证，报告在边界子集、漂浮物子集和全部高斯上的平衡准确率。
  6. `scripts/gate.py`：在 SPIn-NeRF、LERF-Mask 和 Replica 上比较三种表示：LUDVIG(π)、LUDVIG（连续特征）、EM(π)。另外记录单次点击下各自的 Boundary IoU：LUDVIG 搭配 `credit=seed`，EM 搭配 `credit=seed`，这一步只需要一个简单的原型相似度打分。
- **测试**（`tests/test_eval.py`）：
  - 用合成掩码检查点击模拟器：第一次点击落在距离变换最大处；FN 区域更大时给出正点击，FP 区域更大时给出负点击。
  - 永远达不到阈值时，NoC 记为 20。
  - Boundary IoU 在已知答案的掩码对上结果正确。
  - 在玩具场景上，gt_lift 能恢复出已知的标签。
- **关口（必须停下来）**：
  - **通过条件**：至少两个数据集上，EM(π) 在边界子集上的平衡准确率比 LUDVIG(π) 高至少 5 个百分点，并且漂浮物子集上没有变差。
  - **结论写入**：`docs/PROGRESS.md` 的"关口记录"，同时提供 `experiments/<日期>_gate/report.md`，包括表格、可视化，以及 M 和 β 的小范围扫描（M ∈ {32, 64, 128}，β ∈ {10, 20, 40}）。
  - **不通过时**：列出可能的原因，例如原型过粗、SAM2 分辨率低、前提本身不成立。给出备选方案：方向 B（把点击花在提升问题无法确定的区域上），或者在 Task 9 中提前写 CUDA 精确 E 步。由用户决定。
- **演示**：`report.md`（实际产物：`experiments/20261215_gate/report.md`，结论 FAIL，见 1.4 节）。

### Task 4b：精确 E 步与 SAM2 特征层补充验证 `[已完成]`
- **背景**：Task 4 关口未通过后，用户决定先排查两个备选原因：（1）离散原型过粗导致的坍缩；（2）SAM2 `image_embed`（64×64）边缘模糊。
- **已完成产出**：
  - `ifseg/cuda/topk_kernel.cu`、`ifseg/cuda/topk.py`：前向光栅化记录每像素前 K 个高斯（默认 K=16）的 ID 与终止权重，真实场景与 `ray_weights` 最大偏差 `6.8e-5` 到 `1.3e-3`。
  - `ifseg/lift/exact_em.py`、`tests/test_exact_em.py`：连续单位特征上的精确 Top-K vMF 混合 EM（20 项单测全部通过）。
  - `spinnerf/1` 与 `lerf_mask/figurines` 上的 `ExactEM` 消融，以及 `spinnerf/1` 上的 SAM2 4 种特征源（`image_embed`、`hr_s8`、`hr_s4`、`hr_fused`）消融。
- **结论**：两个备选原因均已排除，确认采用 v2 主线（默认表示 `LUDVIG(cont)`，核心贡献聚焦 C2）。数据见 1.4 节与 `docs/NOTES.md`。

### Task 5：连续特征上的射线级点击似然和查询模型（第 6 到 7 周，新关口）
- **前提**：Task 4 / 4b 已完成，用户确认按 v2 执行指导进入 Task 5。
- **目标**：按 2.5 节实现以连续特征 `LUDVIG(cont)` 为默认表示（同时兼容离散表示对照）的 `InteractiveSession`，接入评测流程，并验证核心主张 **C2（`credit=ray` 优于 `credit=seed`）**。
- **步骤**：
  1. `interact/clicks.py`：实现 `Click` 数据类、基于 `crop_camera` 的稀疏 `ray_weights`（过滤 `w < 1e-4`，并支持与 `topk_weights` 对照）、`responsibilities`（支持连续模式 `w_i·exp(κ⟨f_i, F_{p_k}⟩)` 与离散模式 `w_i·⟨q_i, π_{p_k}⟩`，`credit ∈ {"ray", "seed"}`、`feat_source ∈ {"teacher", "rendered"}`），以及按相机缓存 SAM2 PCA 特征。
  2. `interact/model.py`：实现 2.5 节中 θ ∈ R^{D+1} 的 MAP 目标、从 θ0 出发的 LBFGS 求解（最多 50 步）、以及全高斯打分 `scores`。
  3. `interact/session.py`：实现 2.5 节的 `InteractiveSession` 对外接口（`add_click`、`undo`、`scores`、`selection`、`render_mask`），并实现 `InteractiveMethod` 协议。
  4. `eval/runner.py` 与 `scripts/eval.py`：实现多视图 3D NoC 评测循环，输出 NoC@85/90、mIoU@1/3/5、Boundary IoU、准备时间、单次点击延迟（P50/P95）及曲线图。
- **测试**（`tests/test_interact.py`）：
  - **合成射线（连续特征）**：前方是半透明漂浮物（特征 f_a），后方是目标物体高斯（特征 f_b ⊥ f_a），点击像素的教师特征 F = f_b。要求 `credit="ray"`（κ=5）时分给后方高斯的责任 > 0.8；而 `credit="seed"` 在漂浮物权重更高时会把责任错误分给漂浮物（作为对照保留）。
  - **退化检验**：κ = 0 时，`credit="ray"` 退化为纯终止权重归一化；离散模式下的责任公式与 v1 一致。
  - **只有正点击时**：先验 ρ = 0.05 能防止所有高斯被全选，选中比例 < 0.5。
  - **撤销**：多次点击后 `undo()`，θ 与撤销前完全一致（误差 < 1e-5）。
  - **延迟（GPU）**：300 万个高斯（`[3_000_000, 64]`）上，`add_click` 加 `scores` 的耗时小于 100 毫秒（在远程 GPU 上测量并注明型号，记录 P50 和 P95）。
- **关口（必须停下来向用户汇报）**：
  - 在 SPIn-NeRF（全部 10 场景）与 LERF-Mask（全部 23 物体）上对比以下四组核心曲线：
    1. `LUDVIG(cont) + credit=ray`（v2 默认主方法）
    2. `LUDVIG(cont) + credit=seed`（无射线特征归因对照）
    3. `EM(pi) + credit=ray`（v1 离散 EM 对照）
    4. `ExactEM(k=5, pw=5) + credit=ray`（或 `LUDVIG(pi) + credit=ray`，特征表示对照）
  - **通过条件**：`LUDVIG(cont) + credit=ray` 在至少一个主基准上相比 `LUDVIG(cont) + credit=seed` 在 NoC@85/90、mIoU@1/3/5 或 Boundary IoU 上有清晰提升（尤其在含漂浮物或边界点击的物体上），且不出现明显退化；同时整体显著优于 `EM(pi)`。
  - **不通过时**：停下来分析失败案例（例如 `credit=ray` 与 `credit=seed` 差距微小，或线性模型在复杂多部件物体上欠拟合），讨论备选改进（调优 κ / 引入点击邻域核函数或原型混合查询头 / 引入空间局部性或主动选点）。
- **演示**：`scripts/eval.py --method ours` 输出的 `experiments/<日期>_task5/report.md`、NoC/mIoU 曲线图和 `metrics.json`。

### Task 6：交互查看器，串起整个流程（第 8 周）
- **前提**：Task 5 关口通过并得到用户确认。
- **目标**：用 viser 或 nerfview 做一个只调用 v2 `InteractiveSession`（默认 `LUDVIG(cont) + credit=ray`）的查看器。
- **功能**：自由浏览；左键正点击，右键（或加修饰键）负点击；选区半透明高亮；撤销；导出选中高斯为 ply；删除选中高斯后预览。
- **测试**：`tests/test_viewer_e2e.py` 不启动 UI，直接驱动 session：加载场景，模拟三次点击，导出 ply，检查导出数量等于 `selection().sum()`。
- **验收**：在一个真实场景上流畅交互（目视每次点击响应小于 0.2 秒），并录一段屏幕视频。
- **演示**：在远程的 tmux 中运行 `python -m ifseg.viewer.app --scene <名称> --port 8080`，用户按 0.5 节建立端口转发后在本地浏览器访问。另外提供录屏文件。

### Task 7：统一视角推导、混合 EM 失效分析与数值验证（第 8 到 9 周）
- **目标**：完成论文的理论与分析部分：（1）写出 LUDVIG、FlashSplat 和 B³-Seg 在特征提升与点击归因上作为本框架特例（或近似特例）的条件并做数值验证；（2）系统整理 **C1'（为何终止概率混合 EM 在真实 3DGS + SAM2 特征上弱于线性平均）** 的数学推导与实验归因。
- **步骤**：
  1. 根据 `related_work.md` 写出 LUDVIG、FlashSplat、B³-Seg 的观测模型与点击分配方式，在 `docs/derivations.md` 中给出它们对应本框架的设置（特征/π 形式、背景项、迭代次数、高斯耦合、点击归因）。
  2. 在 `ifseg/lift/special_cases.py` 中用对应设置复现并在同一场景上与官方实现对比，报告逐高斯皮尔逊相关系数或掩码 IoU；无法严格对应的部分标明近似及偏差来源。
  3. 在 `docs/derivations.md` 中增加 **C1' 分析节**：给出 `EM(T=1) = LUDVIG` 的严格推导，并结合 Task 4 / 4b 的全部实验数据（`EM(pi)`、`KL-EM`、`ExactEM`、`high_res_feats`）定量分析多步逆渲染为何在低分辨率视角不一致特征上放大误差。
- **测试**：`scripts/verify_special_case.py --target ludvig|flashsplat|b3seg`。LUDVIG 相关系数应 > 0.99；其余两个方法如实报告。
- **验收**：`docs/derivations.md` 完成并附数值验证表与 C1' 失效分析表。
- **演示**：论文"统一视角"表格与 C1' 诊断图表的初稿。

### Task 8：基线复现、完整基准和消融（第 10 到 12 周）
- **目标**：在现有全部 3 个数据集（SPIn-NeRF、LERF-Mask、NVOS；如用户后续补充 Replica/ScanNet++ 则一并纳入）上完成同一协议下的基线对比与消融实验。
- **步骤**：
  1. 在 `ifseg/baselines/` 下为 SAGA、FlashSplat、LUDVIG（官方版本）写适配器；B³-Seg 和 DivAS 若开源则接入，未开源则在论文中注明。适配器调用 `third_party/` 原代码，不改源码。
     - 不支持多轮点击的基线，按统一协议转换点击提示（例如 SAGA 用点提示；FlashSplat 先用 SAM2 按点击生成各视图掩码再提升），转换方式写入 `NOTES.md`。
     - SAGA 需逐场景训练，单独报告准备时间作为参考。
  2. 主实验：全数据集报告 NoC@85/90、mIoU@1/3/5、Boundary IoU、准备时间、单次点击延迟（P50/P95）。
  3. 消融（聚焦 v2 主线，并引用 Task 4 / 4b 已完成的表征消融）：
     - **点击归因消融（核心）**：`credit ∈ {ray, seed}`；温度 `κ ∈ {0, 2, 5, 10, 20}`；`feat_source ∈ {teacher, rendered}`；权重来源 `ray_weights` vs `topk_weights(K=16)`；先验 `ρ` 与正则 `λ`。
     - **高斯表示消融（串联 C1'）**：`LUDVIG(cont)` vs `ExactEM(k=5, pw=0/5)` vs `LUDVIG(pi)` vs `EM(pi)` 在最终多轮交互 NoC / Boundary IoU 上的差异（补充 Task 4/4b 的线性探针结论，含已完成的 M/β、T、a0、`high_res_feats` 消融汇总）。
  4. 失败案例统计：特别统计同卵物体（相同类别、互相靠近）的失败比例。比例超过 20% 时，向用户提议加入可选的 kNN 空间连通性模块，用户同意后再实现。
- **测试**：每个基线适配器至少在一个场景上跑通，并与原论文数量级核对，偏差大时记录原因。
- **验收**：`experiments/<日期>_main/` 中有完整主结果表与消融表（Markdown 和 CSV），作图脚本放在 `scripts/plots/`。
- **演示**：主结果表、NoC 曲线、点击归因可视化对比图，以及删除物体前后的渲染对比（展示漂浮物残留差异）。

### Task 9：写作缓冲与可选扩展（第 13 到 16 周）
- **说明**：v1 规划的 Top-K CUDA 精确 E 步已于 Task 4b 提前实现并完成验证，本阶段转为写作与实验缓冲。
- **目标**：补齐论文图表、失败案例可视化与跨数据集汇总；若 Task 8 中发现同卵物体失败率 > 20% 或用户决定新增数据集（Replica/ScanNet++）或局部非线性查询头，在获得用户同意后于此阶段实现并评测。

---

## 9. 评测协议

### 9.1 划分
- 点击只在训练视图（也就是候选视图）上进行，IoU 只在不参与点击的测试视图上计算，以此衡量 3D 一致性。
- NVOS 只在参考视图上点击，只在目标视图上评测。

### 9.2 点击模拟
1. **第一次点击**：选择真值掩码面积最大的候选视图，点在真值掩码的距离变换最大处，作为正点击。
2. **后续点击**：在所有候选视图上计算 FN 区域（漏选）和 FP 区域（误选），找出面积最大的连通误差区域。点击位置是该区域内到区域边界距离最大的像素。FN 区域给正点击，FP 区域给负点击。
3. **终止**：测试视图上的平均 IoU 达到阈值，或者点击次数达到 20。

### 9.3 指标
- NoC@85、NoC@90。
- 第 k 次点击后的测试视图平均 IoU（mIoU@k）。
- Boundary IoU（默认膨胀 3 像素）。
- 准备时间：从拿到 3DGS 和图像开始计时，包括教师特征提取和提升。
- 单次点击延迟：P50 和 P95。

---

## 10. 风险和回退

| 风险 | 监测点 | 状态 / 回退方案 |
|---|---|---|
| 已有工作提出了相同的混合似然 | Task 1 文献核对 | 已核对（见 `docs/related_work.md`），无完全重复工作 |
| C1 前提不成立（EM 未能提升边界纯度） | Task 4 关口 | **已触发（FAIL）**：已按 Task 4b 排查并正式转向 v2（`LUDVIG(cont)` + C2 + C1' 分析） |
| 原型离散化丢失细节 | Task 4 扫参与 Task 4b | **已验证**：`ExactEM` 消除离散坍缩但仍不及 `LUDVIG(cont)`，已改用连续特征 |
| SAM2 分辨率低导致边界粗糙 | Task 4b 特征层消融 | **已验证**：`high_res_feats`（stride 4/8）语义更弱，继续保留 `image_embed` |
| `credit=ray` 相对 `credit=seed` 提升不明显 | Task 5 关口 | 停下来分析误差来源：调优 κ / 对比边界与漂浮物点击子集 / 讨论是否加入空间局部性或主动选点 |
| 线性模型在多部件复杂物体上欠拟合 | Task 5 与 Task 8 的 NoC@90 | 在保留低延迟前提下，讨论改用基于点击集合的核方法（RBF/余弦核）或混合查询头 |
| 未观测区域的高斯特征不确定（`W_i < 1e-3`） | Task 5 选区与删物体预览 | 将未观测高斯特征置 0 并依赖先验 `ρ` 抑制；必要时在交互中按 `W_i` 降权 |
| 同卵物体分不开 | Task 8 的失败统计 | 写进论文的局限，或比例 > 20% 时在用户同意后加入可选的 kNN 空间连通性模块 |
| 点击延迟超标（> 100ms） | Task 5 的延迟测试 | crop 渲染或复用 `topk_weights`；缓存 SAM2 特征；减少 LBFGS 步数 |
| 基线代码无法运行 | Task 8 | 用原论文报告的数字，并注明差异与协议 |

---

## 11. 术语表
- **终止概率 w_i(p)**：光线在像素 p 上终止于高斯 i 的概率，等于 α_i·T_i。
- **LUDVIG(cont)**：按终止概率对 SAM2 64 维 PCA 连续特征做加权平均并 L2 归一化得到的高斯特征 f_i，为 v2 默认表示。
- **责任 r_ik**：后验概率，表示第 k 次点击由点击光线上的高斯 i 解释的程度；`credit=ray` 同时结合终止概率与特征相似度，`credit=seed` 仅取累计权重前 50% 的高斯。
- **证据量 N_i / 累计权重 W_i**：分别表示 EM 中高斯获得的总责任与训练视图上高斯的累计终止权重 Σ w_i(p)。
- **原型**：教师特征 k-means 聚类的中心（v2 中仅用于离散对照）。
- **边界子集、漂浮物子集**：见 Task 4 步骤 4 的定义。
- **NoC@x**：达到 IoU ≥ x 所需的点击次数（上限 20）。

## 12. 参考文献（引用前需要核实出处和年份）
- Feature 3DGS（CVPR 2024）；LangSplat（CVPR 2024）；SAGA；Gaussian Grouping（ECCV 2024）；Click-Gaussian（ECCV 2024）
- LUDVIG：Learning-Free Uplifting of 2D Visual Features to Gaussian Splatting Scenes（arXiv 2410，v2 2025 年 7 月）
- FlashSplat（ECCV 2024）；GaussianCut（NeurIPS 2024）；Dr. Splat（CVPR 2025）；Occam's LGS
- Beyond Averages: Open-Vocabulary 3D Scene Understanding with Gaussian Splatting and Bag of Embeddings（arXiv，2025 年 9 月）
- B³-Seg: Camera-Free, Training-Free 3DGS Segmentation via Analytic EIG and Beta-Bernoulli Bayesian Updates（arXiv，2026 年 2 月）
- DivAS: Interactive 3D Segmentation by Depth-Weighted Voxel Aggregation（arXiv，2026 年）
- Online Segment 3D Gaussians via Launching Virtual Drones（arXiv，2026 年 7 月）
- ArtisanGS: Interactive Tools for Gaussian Splat Selection with AI and Human in the Loop（arXiv，2026 年 2 月）
- Panoptic Lifting（CVPR 2023，类别概率线性渲染）；RITM（交互分割的点击模拟协议）
- SAM2（Meta，2024）；gsplat（nerfstudio）

---

## 13. 方案 B 补强路线（v3，2026-12-17 确认）

在 Tasks 1–9 全部完成后，经 2026-12-17 自评确认当前结果尚不足以支撑 CVPR/ICCV 投稿，用户选择执行**方案 B**（详见 [docs/PLAN_B.md](PLAN_B.md)），并确认以下约束：
- **目标**：CVPR / ICCV 顶会。
- **数据集**：暂不扩充，使用现有 `SPIn-NeRF`、`LERF-Mask`、`NVOS`；通过 `configs/splits.yaml` 严格隔离 `dev` 与 `test`，所有超参数仅在 `dev` 上调优。
- **算力**：B4 延迟测量独占单张 RTX 4090。
- **B3 首选方法方向**：2D 掩码证据的射线级似然（将 SAM2 在点击视图上的掩码作为稠密软观测，按射线责任分配至高斯）。
- **执行纪律**：B0–B5 每阶段设关口，须汇报并获用户确认后再进入下一阶段；文档数字一律由脚本 JSON 产出。
