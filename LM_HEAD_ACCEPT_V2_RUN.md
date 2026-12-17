# H100 冻结版运行手册（`LH-K-ACCEPT-v2.1`）

本手册为 `design/lm-head-only-20261114` 分支在 4×H100 上的**唯一操作指南**。前置验证已在 Colab L4 旧开发池通过；H100 首次正式确认使用全新未见的 `P-confirm-v2`。

---

## 1. 运行前检查

不要直接在旧 `G` 时代的 `58c7511` 代码目录运行（该目录不含 `v2.1` 冻结脚本）。请使用第 2 节命令克隆/更新到全新代码目录后执行，并确认以下条件：

- 4 张 H100 空闲，且同目录无并发作业在运行；
- 环境中的 `python` 已安装项目依赖（含 PyTorch、Triton、SwanLab）；第 2 节命令已附带常见环境 `/data/260010171/envs/nanogpt-py311/bin` 的自动兼容检测；
- 正式输入包已登记在 `/data/260010171/inputs-v1.8`；
- 已完成旧 `G clean` 结果位于 `/data/260010171/results/lm-head-m16-20261125`（全程只读，不会被修改）；
- 平台任务环境已注入 `SWANLAB_API_KEY`；
- `/data/260010171/results/` 下预留足够磁盘空间用于新 `T/K` 训练、曲率产物与合并输出。

---

## 2. 启动与断点恢复

> **重要**：开始或续跑前，必须确认前一次作业已完全退出并释放 GPU，严禁对同一目录并发提交。

### 首次启动（一键拉取最新代码 + 环境校验 + 运行）

以下命令会在独立目录 `/data/260010171/nanogpt-lm-head-v21` 拉取 `design/lm-head-only-20261114` 最新提交（不动旧代码目录与旧 `G` 结果目录），完成依赖检查后直接启动：

```bash
set -euo pipefail

CODE_DIR=/data/260010171/nanogpt-lm-head-v21
if [ ! -d "$CODE_DIR/.git" ]; then
  git clone -b design/lm-head-only-20261114 \
    https://github.com/ZZZ-020069/nanogpt-noise-experiments.git \
    "$CODE_DIR"
fi
cd "$CODE_DIR"
git fetch origin design/lm-head-only-20261114
git checkout design/lm-head-only-20261114
git pull --ff-only origin design/lm-head-only-20261114

if [ -d /data/260010171/envs/nanogpt-py311/bin ] && ! python -c "import torch, triton, swanlab" >/dev/null 2>&1; then
  export PATH="/data/260010171/envs/nanogpt-py311/bin:$PATH"
fi
python -c "import torch, triton, swanlab; print('deps OK:', torch.__version__, triton.__version__)"

bash scripts/run_lm_head_h100_frozen.sh 2>&1 | tee -a /data/260010171/lh-k-accept-v21-20261216.log
```

### 中断 / 超时后续跑（保持同一提交）

若作业因平台墙钟超时或抢占中断，代码已在 `$CODE_DIR` 就绪，后续可直接进入同一目录执行同一入口继续（已完成阶段和候选会自动跳过）：

```bash
set -euo pipefail
cd /data/260010171/nanogpt-lm-head-v21
if [ -d /data/260010171/envs/nanogpt-py311/bin ] && ! python -c "import torch, triton, swanlab" >/dev/null 2>&1; then
  export PATH="/data/260010171/envs/nanogpt-py311/bin:$PATH"
fi
bash scripts/run_lm_head_h100_frozen.sh 2>&1 | tee -a /data/260010171/lh-k-accept-v21-20261216.log
```

全部参数与路径已统一冻结在 `scripts/lm_head_accept_v2.env.example` 中，无需手工配置环境变量：

- **旧 `G` 只读目录**：`/data/260010171/results/lm-head-m16-20261125`
- **新 `T/K` 训练目录**：`/data/260010171/results/lh-k-accept-v21-20261216-tk`
- **曲率产物目录**：`/data/260010171/results/lh-k-accept-v21-20261216-curvature`
- **三目标合并目录**：`/data/260010171/results/lh-k-accept-v21-20261216-comparison`

### 脚本自动执行顺序

1. **身份预检（H0）**：核验正式 `input_id`、旧 `G` 记录以及 15 个受保护训练文件哈希与 `58c7511` 一致。
2. **固定预算 `prepare-k`**：`131072` tokens，拟合每布局 `10` 块、`P-confirm-v2` 每布局 `5` 块；仅当 `fit` 通过才读取确认池；无扩样/扩块分支。
3. **`T smoke` → `K smoke`**：按固定 `micro=16` 布局运行短测并校验本地通过凭证。
4. **`T clean` → `K clean`**：通过 `resume` 路由启动或续跑（已完成的合法候选按原身份自动复用）。
5. **只读合并 `compare-runs`**：校验旧 `G` 与新 `T/K` 的完整候选与身份，在独立比较目录输出 `comparison.csv`、`comparison.json`、`comparison_manifest.json` 并打印汇总。

---

## 3. 退出码与异常处理

- **退出码 `0`**：全部阶段完成，三目标比较表已生成。
- **退出码 `3`（K 科学拒绝）**：`prepare-k` 未通过科学门槛时，脚本自动跳过 `K`，继续跑完 `T smoke` 与 `T clean`，随后以 `3` 退出。此时回传 `T` 结果与科学拒绝报告即可（三目标对比缺 `K`）。
- **退出码 `75` 或基础设施中断**：如缺少 `SWANLAB_API_KEY`、Triton 预检失败、平台抢占或墙钟超时，修复环境后保持同一提交与路径，直接重新执行第 2 节命令续跑。
  - 已完整落盘的曲率阶段通过 manifest 校验后自动复用；未完成的曲率阶段从阶段开头重算。
  - 若已提交的报告或 manifest 损坏/不完整，请保留现场目录并回传日志，不要手工删除文件。

---

## 4. 完成后需回传的文件

只需回传以下轻量文件（模型权重、Hessian 张量与完整 checkpoint 保留在原路径即可，便于核验或续跑）：

- **总日志**：`/data/260010171/lh-k-accept-v21-20261216.log`
- **曲率与确认报告**（`lh-k-accept-v21-20261216-curvature/` 下）：
  - `fit` 与确认目录各自的 `report.json`、`identity.json`、`artifact-manifest.json`、`fixed-gradients.json`
  - 已生成的 `confirmation-v2-claim.json`
- **训练记录**（`lh-k-accept-v21-20261216-tk/` 下）：
  - 根目录 `lm_head_run.json`
  - 实际执行目标的 `smoke/<T|K>/` 下全部 JSON
  - `T/jobs/job_*/` 与 `K/jobs/job_*/` 各自的 `search.json`，及各候选的 `status.json`、`metadata.json`、`evaluations.json`
- **三目标对比结果**（`lh-k-accept-v21-20261216-comparison/` 下）：
  - `comparison.csv`、`comparison.json`、`comparison_manifest.json`（若某阶段失败，附退出码与对应日志）

---

## 5. 常用只读检查与监控参考

### 查看进度 / 主动请求暂停

```bash
set -euo pipefail
cd /data/260010171/nanogpt-lm-head-v21
if [ -d /data/260010171/envs/nanogpt-py311/bin ] && ! python -c "import torch, triton, swanlab" >/dev/null 2>&1; then
  export PATH="/data/260010171/envs/nanogpt-py311/bin:$PATH"
fi
source scripts/lm_head_accept_v2.env.example
bash scripts/run_lm_head_v2.sh status   # 只读查看当前 T/K 进度
# bash scripts/run_lm_head_v2.sh pause  # 写入暂停标志，待安全检查点后退出（退出码 75）
```

### SwanLab 核心指标（项目名 `nanogpt-lm-head`）

| 字段 | 说明 |
| :--- | :--- |
| `config.objective / optimizer / peak_lr / node` | 按 `T/K`、优化器、峰值 LR 与噪声节点筛选 |
| `progress/step / progress/tokens` | 实际训练步数与 token 数（横轴以 `progress/step` 为准） |
| `evaluation/train / evaluation/val` | 固定评估池的真实交叉熵（主排序口径） |
| `diagnostic/train_objective / diagnostic/val_objective` | `T/K` 各自代理目标值 |
| `diagnostic/gradient_norm / diagnostic/update_norm` | 梯度范数与参数更新范数 |
| `status/completed / status/numerical_failure` | 完成与数值失败标志 |

> 缓存位于 `$LH_RUN_ROOT/swanlab/`；云端上报异常不会中断训练，以本地 JSON 为准。

### 新训练目录结构速查（相对 `lh-k-accept-v21-20261216-tk/`）

| 路径 | 内容 |
| :--- | :--- |
| `lm_head_run.json` | 代码、输入与 `micro=16` 运行身份 |
| `smoke/<T\|K>/passed.json` | 对应目标的 32 步 smoke 本地通过凭证 |
| `logs/<T\|K>-job-0000.log` | 正式搜索 worker 日志 |
| `<T\|K>/summary.json` | 对应目标已完成搜索汇总 |
| `<T\|K>/jobs/job_0000/search.json` | 单优化器 8 候选搜索结果与赢家 |
| `<T\|K>/jobs/job_0000/candidate_00/` | 单候选 `metadata.json`、`status.json`、`progress.json`、`evaluations.json` |
