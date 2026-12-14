# 执行指导：基于终止概率混合模型的 3DGS 特征蒸馏与多轮交互分割

> 本文件给执行智能体使用。每次开始工作前请先读第 0 节，然后只做 `docs/PROGRESS.md` 中标为"进行中"的 Task。

## 0. 执行规则

### 0.1 总规则
- 一次只做一个 Task。Task 完成后先更新 `docs/PROGRESS.md`，然后停下来向用户汇报以下四项：完成内容、测试结果、演示产物的路径、遇到的问题。得到用户确认后，才能开始下一个 Task。
- **Task 4 是前提验证关口。** 关口不通过时，不能自行继续 Task 5，必须带着数据和用户讨论。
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
| 1 环境、数据和文献核对 | 未开始 | | |
| 2 教师特征、原型和 LUDVIG 基线 | 未开始 | | |
| 3 EM 混合蒸馏 | 未开始 | | |
| 4 评测框架和前提验证关口 | 未开始 | | |
| 5 射线级点击似然 | 未开始 | | |
| 6 交互查看器 | 未开始 | | |
| 7 统一视角推导和验证 | 未开始 | | |
| 8 基线、基准和消融 | 未开始 | | |
| 9 可选精确 E 步和写作缓冲 | 未开始 | | |

## 关口记录
（Task 4 的结论和用户的决定写在这里）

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
- 单条 ssh 命令只用于两分钟内能结束的操作。
- 训练、特征提取、批量评测等长任务必须放进 tmux 后台运行，日志写入 `$IFSEG_EXP/logs/`，然后用 `tail` 轮询。远程没有 tmux 时改用 `nohup`。
  ```bash
  tmux new -d -s train_gs 'source /data/ytt/idea5/scripts/env.sh && python scripts/train_gs.py ... 2>&1 | tee $IFSEG_EXP/logs/train_gs.log'
  ```

**代码同步：本地是唯一的编辑副本。**
- 流程：本地修改 → `git commit` → `git push origin main` → `ssh idea5 'cd /data/ytt/idea5 && git pull --ff-only'`。
- 不在远程直接修改代码。如果远程 `git status` 显示有未提交的改动，或者 `pull --ff-only` 失败，停下来问用户。

**数据目录只读。** 不在 `/data/datasets/3dgs_dataset` 下创建、改名或删除任何文件。每个数据集的实际根路径写在 `configs/data.yaml`，默认值为 `${IFSEG_DATA}/<数据集目录名>`，目录名以 Task 1 的实际检查结果为准。缺失的数据集需要下载时，先问用户放在哪里。

**GPU 是共享资源。**
- 每次运行 GPU 任务前执行 `nvidia-smi`，选一张空闲的卡，用 `CUDA_VISIBLE_DEVICES` 指定。只使用一张卡（与单卡约束一致），需要多卡时先问用户。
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
现有的 3DGS 特征蒸馏（Feature 3DGS、LangSplat、SAGA、LUDVIG 等）都默认像素特征等于沿光线各高斯特征的加权平均：F(p) = Σ_i w_i(p)·f_i。

但像素属于哪个物体，是光线终止处的一次选择，不能取平均。线性蒸馏拟合的是特征的期望，导致两个后果：边界高斯的特征被拉到两个物体之间；漂浮物也会被分到混合特征。这正是交互分割中边界不干净和漂浮物的来源。

### 1.2 核心主张
- **C1**：把特征蒸馏建模为以终止概率 w_i(p) 为混合权重的混合模型，用 EM 求解。目标函数对 q 是凹的，求解不需要梯度训练，单卡几十秒内完成。
- **C2**：把用户点击放进同一个模型，作为射线级的多示例观测。点击的信息按责任分给能解释该像素的高斯。
- **C3**：LUDVIG（加权平均提升）是 C1 的一步特例。FlashSplat 和 B³-Seg 是否也是特例，由 Task 7 推导并验证，如果只是近似成立，论文中要如实写成近似。
- 评测采用多视图 3D NoC 协议（第 9 节）。

### 1.3 约束
- 4 个月，单卡。目标规格为 RTX 4090（24GB），远程服务器的实际 GPU 型号在 Task 1 中记录，始终只用一张卡。
- 准备阶段只允许 EM 或闭式计算，不做梯度训练。3DGS 重建本身视为输入。
- 教师特征用 SAM2 图像编码器。
- 光栅化用 gsplat。默认不写 CUDA，CUDA 只在可选的 Task 9 中出现。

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
- 教师特征：SAM2 的 `image_embed`，形状 `[256, 64, 64]`。先用 PCA 降到 64 维，再双线性上采样到渲染分辨率。
- 原型 c_1..c_M：在所有训练视图的特征中采样约 100 万个，用 k-means 聚类，默认 M = 64，并做 L2 归一化。
- 像素软分配：π_pm = softmax_m(β·cos(F_p, c_m))，默认 β = 20。π_p 位于单纯形 Δ^M 上。
- 存储：只把 64×64 分辨率的 PCA 特征存到磁盘（fp16）。π 在需要时现场上采样计算，不要落盘全分辨率的 π。

### 2.4 EM 混合蒸馏（C1）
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

### 2.5 射线级点击似然（C2）
- 第 k 次点击：在视图 v_k 的像素 p_k 处，标签 ℓ_k ∈ {0, 1}（1 为正点击）。
- 用 `accumulate` 的单像素形式求 w_i(p_k)。优化方法：修改内参的主点，只渲染以 p_k 为中心的 16×16 小图。
- 点击像素的 π_{p_k} 有两种来源：
  - 默认 `pi_source="teacher"`：对点击视图运行 SAM2，并按相机缓存结果。
  - 消融 `pi_source="rendered"`：π ≈ R(p_k)/α_{p_k}。
- 责任：r_ik = w_i(p_k)⟨q_i, π_{p_k}⟩ / Σ_j w_j(p_k)⟨q_j, π_{p_k}⟩，即在射线上的高斯之间归一化，不计背景。
- 物体模型：s_i(θ) = σ(θᵀ[q_i; 1])，θ ∈ R^{M+1}。
- 点击似然：P_k(θ) = Σ_i r_ik·s_i(θ)。
- 目标函数：−Σ_k [ℓ_k log P_k + (1 − ℓ_k) log(1 − P_k)] + λ‖θ − θ0‖²。
  - θ0 = (0, …, 0, logit ρ)，ρ 是先验的物体占比，默认 0.05。
  - λ 默认 1e-2。
- 每次点击后，用全部点击历史从 θ0 重新求解，LBFGS 最多 50 步。
- 输出：
  - 3D 选择：s_i > 0.5 的高斯集合。
  - 2D 掩码：把 s 作为单通道渲染，m(p) = R_s(p) / max(α_p, 1e-6) > 0.5。
- 对照方法 `credit="seed"`：只把点击交给 w_i(p_k) 最大的若干高斯（累计权重到 50%），用来证明射线似然的作用。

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

---

## 4. 目录结构

```
idea5/
  docs/  EXECUTION_GUIDE.md  PROGRESS.md  NOTES.md  related_work.md
  ifseg/
    __init__.py
    config.py            # dataclass 配置 + YAML 读写
    data/                # 数据集适配器，统一输出 Scene
      base.py  spinnerf.py  nvos.py  lerf_mask.py  replica.py  scannetpp.py
    gs/                  # 3DGS 加载与渲染封装
      model.py           # GaussianModel: means, quats, scales, opacities, sh
      render.py          # rasterize(), crop_camera()
      accumulate.py      # 梯度技巧 accumulate()
    teacher/
      sam2_features.py   # 提取并缓存 PCA 特征
      prototypes.py      # torch k-means, soft_assign()
    lift/
      ludvig.py          # 加权平均基线
      em.py              # EM 混合蒸馏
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

| 数据集 | 内容 | 获取 | 评测用法 |
|---|---|---|---|
| SPIn-NeRF | 10 个场景，多视图物体掩码 | 公开 | 主基准：在训练视图中点击，在测试视图上计算 IoU |
| NVOS | LLFF 场景，参考视图加目标视图掩码 | 公开 | 只在参考视图上点击，在目标视图上评测 |
| LERF-Mask | figurines、ramen、teatime | Gaussian Grouping 仓库提供 | 每个查询物体在测试视图上有掩码 |
| Replica | Semantic-NeRF 预处理版，含实例 ID | 公开 | 选 4 到 6 个场景，每个场景取若干实例 |
| ScanNet++ | 含 3D 实例真值 | **需要申请，先问用户** | 选 4 到 6 个场景，可选 |

3DGS 重建：用 gsplat 自带的 `simple_trainer.py` 默认配置（如 30k 步），在 tmux 中运行，结果保存到 `$IFSEG_CACHE/gs/<数据集>/<场景>/`。如果数据集自带官方的训练和测试划分，就按官方划分；没有的话，每 8 张取 1 张作为测试视图。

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

# lift/ludvig.py
def lift_mean(gs, scene, g_fn, D) -> Tensor                    # [N,D]，Σ w g / Σ w
# lift/em.py
@dataclass
class EMResult: q: Tensor; N: Tensor; loglik: list[float]; seconds: float
def lift_em(gs, scene, protos, beta=20.0, a0=1.0, T=10, use_bg=True, downscale=2) -> EMResult

# interact/session.py
class InteractiveSession:
    def __init__(self, gs, q: Tensor, protos, cfg: InteractCfg, pi_source="teacher", credit="ray"): ...
    def add_click(self, cam: Camera, pixel_xy: tuple[int,int], positive: bool) -> None
    def undo(self) -> None
    def scores(self) -> Tensor                       # [N]，s_i
    def selection(self) -> Tensor                    # [N] bool
    def render_mask(self, cam: Camera) -> Tensor     # [H,W] bool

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
proto: {M: 64, beta: 20.0, n_samples: 1000000}
em: {T: 10, a0: 1.0, use_bg: true, downscale: 2}
interact: {rho: 0.05, lam: 0.01, lbfgs_steps: 50, pi_source: teacher, credit: ray, crop: 16}
eval: {max_clicks: 20, iou_thresholds: [0.85, 0.90], boundary_dilation: 3, k_list: [1,3,5]}
seed: 0
```

---

## 8. 任务详述

每个 Task 由以下几部分组成：目标、步骤、产出、测试、验收标准、演示。没有达到验收标准，就不能把 Task 标为完成。

### Task 1：环境、数据和文献核对（第 1 到 2 周）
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

### Task 2：教师特征、原型和 LUDVIG 基线提升（第 2 到 3 周）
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

### Task 3：EM 混合蒸馏（第 3 到 4 周）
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

### Task 4：评测框架和前提验证关口（第 4 到 5 周）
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
- **演示**：`report.md`。

### Task 5：射线级点击似然和查询模型（第 6 到 7 周）
- **前提**：Task 4 关口已通过，并得到用户确认。
- **目标**：按 2.5 节实现 `InteractiveSession`，并接入评测流程。
- **步骤**：
  1. `interact/clicks.py`：实现 `Click` 数据类、用 `crop_camera` 加速的 `ray_weights`、`responsibilities`，并按相机缓存 SAM2 特征。
  2. `interact/model.py`：实现 θ 的 MAP 目标和 LBFGS 求解，以及 `scores`。
  3. `interact/session.py`：实现 2.5 节的对外接口，支持 `pi_source` 和 `credit` 两个开关。
  4. 让 `eval/runner.py` 能跑 `InteractiveSession`，输出 NoC 和 IoU 曲线。
- **测试**（`tests/test_interact.py`）：
  - **合成射线**：前方是一个低权重漂浮物，原型为 a；后方是物体高斯，原型为 b；点击像素的 π 指向 b。`credit=ray` 时，分给后方高斯的责任大于 0.8。`credit=seed` 时，如果漂浮物的权重更大，就会出错，这个用例作为对照保留。
  - **只有正点击时**：先验 ρ 能防止所有高斯都被选中，被选比例小于 0.5。
  - **撤销**：撤销后 θ 与撤销前一致。
  - **延迟（GPU）**：300 万个高斯时，`add_click` 加上 `scores` 的耗时小于 100 毫秒（在远程 GPU 上测量并注明型号，记录 P50 和 P95）。
- **验收**：测试通过；在 SPIn-NeRF 上得到四条 NoC 曲线，对应 {LUDVIG, EM} × {seed, ray} 四种组合。
- **演示**：`scripts/eval.py --method ours` 输出的曲线图和 `metrics.json`。

### Task 6：交互查看器，串起整个流程（第 8 周）
- **目标**：用 viser 或 nerfview 做一个只调用 `InteractiveSession` 的查看器。
- **功能**：自由浏览；左键正点击，右键（或加修饰键）负点击；选区半透明高亮；撤销；导出选中高斯为 ply；删除选中高斯后预览。
- **测试**：`tests/test_viewer_e2e.py` 不启动 UI，直接驱动 session：加载场景，模拟三次点击，导出 ply，检查导出数量等于 `selection().sum()`。
- **验收**：在一个真实场景上流畅交互（目视每次点击响应小于 0.2 秒），并录一段屏幕视频。
- **演示**：在远程的 tmux 中运行 `python -m ifseg.viewer.app --scene <名称> --port 8080`，用户按 0.5 节建立端口转发后在本地浏览器访问。另外提供录屏文件。

### Task 7：统一视角的推导和数值验证（第 8 到 9 周）
- **目标**：写出 LUDVIG、FlashSplat 和 B³-Seg 作为本框架特例（或近似特例）的条件，并做数值验证。
- **步骤**：
  1. 根据 `related_work.md` 写出每个方法的观测模型，在 `docs/derivations.md` 中给出它对应本框架的哪种设置：π 的形式、是否有背景项、迭代次数、高斯之间是否耦合、点击怎么分配。
  2. 在本代码中用对应的设置复现它们（`ifseg/lift/special_cases.py`），并在同一场景上与官方代码的输出比较，指标为逐高斯输出的皮尔逊相关系数，或者输出掩码的 IoU。
  3. 无法严格对应的地方，写明是近似，并说明偏差来源。
- **测试**：每个特例一个对比脚本（`scripts/verify_special_case.py --target ludvig|flashsplat|b3seg`）。LUDVIG 的相关系数应大于 0.99；其他两个方法如实报告。
- **验收**：`derivations.md` 加上对比结果表。
- **演示**：论文"统一视角"表格的初稿。

### Task 8：基线复现、完整基准和消融（第 10 到 12 周）
- **目标**：所有方法在同一协议下评测，并完成消融实验。
- **步骤**：
  1. 在 `ifseg/baselines/` 下为 SAGA、FlashSplat、LUDVIG（官方版本）写适配器。B³-Seg 和 DivAS 如果开源也要写，不开源的在论文中注明。适配器调用 `third_party/` 中的原始代码，不修改其源码。
     - 不支持多轮点击的基线，要把点击转成它们支持的提示：例如 SAGA 用点提示；FlashSplat 先用 SAM2 按点击生成各视图掩码，再提升。转换方式写入 `NOTES.md`。
     - SAGA 需要逐场景训练，报告它的准备时间，作为精度上限的参考。
  2. 主实验：所有数据集，指标为 NoC@85/90、mIoU@1/3/5、Boundary IoU、准备时间、单次点击延迟（P50 和 P95）。
  3. 消融：M ∈ {32, 64, 128}；β；EM 迭代次数 T ∈ {1, 3, 10, 20}；a0；`use_bg`；`credit` ∈ {seed, ray}；`pi_source` ∈ {teacher, rendered}；SAM2 主特征与 high_res_feats（stride 4 或 8）对比。
  4. 失败案例统计：特别统计同卵物体（相同类别、互相靠近）的失败比例。比例超过 20% 时，向用户提议加入可选的 kNN 连通性模块，用户同意后再实现。
- **测试**：每个适配器都要在一个场景上跑通，并与原论文报告的结果比较数量级，偏差大时记录原因。
- **验收**：`experiments/<日期>_main/` 中有主结果表和消融表（Markdown 和 CSV），图表脚本放在 `scripts/plots/`。
- **演示**：主结果表、NoC 曲线，以及删除物体前后的渲染对比（用于展示漂浮物残留）。

### Task 9：可选的精确 E 步和写作缓冲（第 13 到 16 周）
- **条件**：Task 4 关口已通过，并且 Task 8 显示 M（离散化）是性能瓶颈，例如 M 从 64 增加到 128 时还在明显提升。同时用户同意投入 2 到 3 周。
- **目标**：写一个 CUDA 内核，在前向光栅化时记录每个像素贡献最大的 K 个高斯（id 和 w），K 默认 16。用它实现连续特征上的精确 E 步，似然为 p(F_p | f_i) ∝ exp(κ·cos(F_p, f_i))，并与原型版本比较。
- **否则**：这段时间用于补实验、出图和写论文。
- **测试**：前 K 个高斯的 w 与 `ray_weights` 的对应项一致；精确 E 步在玩具场景上 L 单调不减。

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

| 风险 | 监测点 | 回退方案 |
|---|---|---|
| 已有工作提出了相同的混合似然 | Task 1 文献核对 | 停下来和用户重新定位贡献 |
| 前提不成立（EM 没有提升边界纯度） | Task 4 关口 | 转向方向 B，或者提前做 Task 9，由用户决定 |
| 原型离散化丢失细节 | Task 4 和 Task 8 的 M 扫描 | Task 9 的精确 E 步 |
| SAM2 分辨率低导致边界粗糙 | Task 8 的特征层消融 | 换用 high_res_feats |
| 未观测区域的 q 不确定 | N_i 的分布 | 增大 a0；在交互中给低 N_i 的高斯降权 |
| 同卵物体分不开 | Task 8 的失败统计 | 写进论文的局限，或者加入可选的 kNN 模块 |
| 点击延迟超标 | Task 5 的延迟测试 | crop 渲染；缓存 SAM2 特征；减少 LBFGS 步数 |
| 基线代码无法运行 | Task 8 | 用原论文报告的数字，并注明 |

---

## 11. 术语表
- **终止概率 w_i(p)**：光线在像素 p 上终止于高斯 i 的概率，等于 α_i·T_i。
- **责任 r**：后验概率，表示"像素或点击由高斯 i 解释"的程度。
- **证据量 N_i**：高斯 i 获得的总责任。
- **原型**：教师特征 k-means 聚类的中心。
- **边界子集、漂浮物子集**：见 Task 4 步骤 4 的定义。
- **NoC@x**：达到 IoU ≥ x 所需的点击次数。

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
