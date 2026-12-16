> **历史说明，非 v2 执行入口。** LH-K-ACCEPT-v2 已采用固定曲率预算、旧 G 只读复用及新 T/K 目录；当前命令见 [v2 操作手册](LM_HEAD_ACCEPT_V2_RUN.md)。下文旧扩样门槛与 G/T/K 全跑流程不适用于 v2。

> LH-K-ACCEPT-v2.1 的 H100 运行与恢复命令以[冻结版操作手册](LM_HEAD_ACCEPT_V2_RUN.md)为准。

# LM Head-only：Clean 阶段接续执行指导（T / K 补全）

本文档用于在 **`G clean` 已验收完成** 的基础上，直接接续完成剩余的 **`T clean`、`prepare-k`、`K smoke`、`K clean` 与最终汇总 `report`**，避免重复执行已完成的 12 小时 `G clean` 任务。

> **重要说明（不更新运行目录代码）**：现有 H100 运行目录的代码已锁定在 `58c7511`（`code_identity`: `cd055a8dcdc9dcb363c8b8cf919bbdc62656a9c6fc2fab1e73f4ad5fef9e4127`）。本文档仅补充接续操作流程，不涉及任何训练代码修改；**请继续保持既有运行目录锁定在 `58c7511`，无需也不要在运行目录内执行 `git pull`**。

---

## 1. 当前进度与锁定约束

### 已完成（无需重跑）
- **锁定代码提交**：`58c7511d589da0a9370c978ce8d7359e8ff91a5a`（分支 `design/lm-head-only-20261114`）
- **既有结果目录**：`LH_RUN_ROOT=/data/260010171/results/lm-head-m16-20261125`
- **已完成阶段**：
  - `G smoke`（4 优化器，32 步，`passed=True`）
  - `T smoke`（4 优化器，32 步，`passed=True`，H100 稳态单次约 36s，快于 G 约 20%）
  - `G clean`（`node=0`，3815 步，4 优化器 × 8 候选 = 32/32 全部 `completed`，4 条搜索边界均闭合，4 卡墙钟约 12.2 小时）

### 待补全（本轮接续目标）
- `T clean`（4 卡，`node=0`，3815 步，4 优化器 × 8 候选）
- `prepare-k`（1 卡，生成并通过留出校验的 `K-approved.pt`）
- `K smoke`（1 卡，4 优化器 × 32 步）
- `K clean`（4 卡，`node=0`，3815 步，4 优化器 × 8 候选）
- `report`（生成最终三目标对比表 `$LH_RUN_ROOT/comparison.csv`）

### 必须遵守的三条约束
1. **沿用同一个结果目录**：后续全部 `T`、`K` 与 `report` 任务必须继续指向 `LH_RUN_ROOT=/data/260010171/results/lm-head-m16-20261125`。不要新建结果目录，也不要重跑 `G clean`。
2. **同一结果目录严禁并发**：写入 `LH_RUN_ROOT` 的任务（`T clean`、`K smoke`、`K clean`、`report`）必须等前一个作业完全退出并释放 GPU 后再提交下一个。
3. **固定协议参数不变**：保持 `MICRO_BATCH=16`、`GPUS=0,1,2,3`（`prepare-k` 与 `smoke` 仅用第 1 张卡）、`NANOGPT_SWANLAB=1`、`SWANLAB_PROJ_NAME=nanogpt-lm-head` 及原 `SWANLAB_API_KEY`。

---

## 2. 接续执行路线图（单作业顺序提交）

为适配平台单次作业时长限制与单 `Action` 提交封装，以下将剩余工作拆为 5 个独立作业。每个作业均可通过现有 `scripts/run_lm_head_h100.sh` 或外层平台提交脚本按表内环境变量触发：

| 顺序 | 作业 | 核心参数（均保持同一 `LH_RUN_ROOT`） | 卡数 | H100 校准预估耗时 | 前置依赖 | 通过标准 |
|---|---|---|---|---|---|---|
| 1 | `T clean` | `OBJECTIVE=T`，Action=`clean` | 4 卡 | 约 9.7–10.3 小时 | 无（`T smoke` 已通过） | `completed_jobs=4`，退出码 `0` |
| 2 | `prepare-k` | `LH_TOKENS=32768`，`LH_BLOCKS=5`，Action=`prepare-k` | 1 卡 | 视是否扩样，数分钟至数十分钟 | 无（写入独立曲率目录） | 退出码 `0`，生成 `K-approved.pt` |
| 3 | `K smoke` | `OBJECTIVE=K`，`K_STATISTICS=<K-approved.pt>`，Action=`smoke` | 1 卡 | 约 3 分钟 | 步骤 2 通过 | `smoke/K/passed.json` 存在，SwanLab 见 K 的 4 条 32 步曲线 |
| 4 | `K clean` | `OBJECTIVE=K`，`K_STATISTICS=<K-approved.pt>`，Action=`clean` | 4 卡 | 约 8.5–10.3 小时 | 步骤 3 通过 | `completed_jobs=4`，退出码 `0` |
| 5 | `report` | Action=`report` | 无需 GPU | 1 分钟内 | 步骤 1 与 4 均完成 | 生成 `comparison.csv`（12 行完整三目标结果） |

> **顺序说明**：步骤 1（`T clean`，写 `LH_RUN_ROOT`）与步骤 2（`prepare-k`，写独立的 `LH_CURVATURE_ROOT`）互不依赖、写路径互不重叠，因此可先跑 `T clean` 也可先跑 `prepare-k`；如果在同一组 4 张 GPU 上提交，请等待前一个作业彻底退出后再启动下一个。
>
> **可选连续模式**：若已先完成步骤 2（`prepare-k`）并配置好 `K_STATISTICS`，且平台单次作业时长允许连续运行约 20 小时，也可直接按 [LM_HEAD_RUN.md](LM_HEAD_RUN.md) 执行 `smoke-all`（自动跳过已完成的 `G/T smoke`，仅跑 `K smoke`）→ `clean-all`（自动跳过已完成的 `G clean`，顺序跑完 `T clean → K clean` 并自动执行 `report`）。

---

## 3. 分步执行命令

以下命令块默认使用当前既有结果根目录 `/data/260010171/results/lm-head-m16-20261125`；**若运行目录路径或 `.env` 路径与示例不同，请替换为当前机器上的实际路径**（并确保 `LH_RUN_ROOT` 与 `G clean` 完全一致）。

若通过外层平台封装脚本提交作业，只需将每步开头列出的环境变量与 `Action` 传入对应提交参数即可。

### 步骤 1：运行 `T clean`（4 卡，约 10 小时，可立即启动）

- **关键参数**：`Action=clean`，`OBJECTIVE=T`，`LH_RUN_ROOT=/data/260010171/results/lm-head-m16-20261125`，`GPUS=0,1,2,3`，`MICRO_BATCH=16`
- **依赖说明**：`T smoke` 凭证已在 `LH_RUN_ROOT/smoke/T/passed.json` 就绪，本步不依赖 `K_STATISTICS`。

```bash
set -euo pipefail
cd "${LH_CODE_DIR:-/data/260010171/nanogpt-lm-head-h100-m16-20261116-r1}"
if [ -n "${LH_ENV_FILE:-}" ] && [ -f "$LH_ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$LH_ENV_FILE"
fi
export INPUT_ROOT="${INPUT_ROOT:-/data/260010171/inputs-v1.8}"
export LH_RUN_ROOT="/data/260010171/results/lm-head-m16-20261125"
export GPUS="${GPUS:-0,1,2,3}"
export MICRO_BATCH=16
export OBJECTIVE=T
bash scripts/run_lm_head_h100.sh clean
```

**验收标准**：命令退出码为 `0`，输出 JSON 显示 `"status": "completed"`、`"objective": "T"`、`"completed_jobs": 4`。

---

### 步骤 2：准备并校验 K 统计量 `prepare-k`（1 卡）

- **关键参数**：`Action=prepare-k`，`LH_CURVATURE_ROOT=/data/260010171/results/lm-head-curvature-m16-20261125`，`LH_TOKENS=32768`，`LH_BLOCKS=5`
- **先查后跑**：先检查 `/data/260010171/results/` 下是否已存在既有曲率目录及已通过的 `K-approved.pt`。若已有同输入、同代码（`58c7511`）生成的 `K-approved.pt`，可直接记录其绝对路径并跳至步骤 3；若尚未生成，执行下方命令：

```bash
set -euo pipefail
cd "${LH_CODE_DIR:-/data/260010171/nanogpt-lm-head-h100-m16-20261116-r1}"
if [ -n "${LH_ENV_FILE:-}" ] && [ -f "$LH_ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$LH_ENV_FILE"
fi
export INPUT_ROOT="${INPUT_ROOT:-/data/260010171/inputs-v1.8}"
export LH_CURVATURE_ROOT="${LH_CURVATURE_ROOT:-/data/260010171/results/lm-head-curvature-m16-20261125}"
export GPUS="${GPUS:-0,1,2,3}"
export MICRO_BATCH=16
LH_TOKENS=32768 LH_BLOCKS=5 bash scripts/run_lm_head_h100.sh prepare-k
```

**验收标准**：
- 命令退出码为 `0`，末尾 `=== PREPARE-K SUMMARY ===` 显示 `fit: passed=True`、`check: passed=True`，并生成 `K-approved.pt`（默认位于 `$LH_CURVATURE_ROOT/init-check-32768-fit-b5/K-approved.pt`）。
- 若 `.env` 存在且配置了 `LH_ENV_FILE`，脚本会自动回写 `export K_STATISTICS=...`；若后续在不同进程或独立作业中运行步骤 3/4，请显式传入该 `K_STATISTICS` 路径（或在原 shell 中重新 `source "$LH_ENV_FILE"`）。

**若本步退出非零（未通过），严禁跳过检查继续跑 K，请按 `fit_scale.action` 处理**：
1. 仅提示 `fit_scale.action=expand_tokens`（且数值/结构/梯度检查通过）：先改用 `LH_TOKENS=65536 LH_BLOCKS=5` 重跑；若仍仅此项未通过，再改用 `LH_TOKENS=131072 LH_BLOCKS=5`（本轮上限）。
2. 仅提示 `fit_scale.action=expand_blocks`（数据已稳定但块间二阶谱矩 CV > 0.30）：保持当前 `LH_TOKENS` 不变，改用 `LH_BLOCKS=10` 重跑（详见 [LM_HEAD_REFERENCE.md · 拟合扩块](LM_HEAD_REFERENCE.md#拟合扩块)）。
3. 出现其余失败（数值/结构/梯度检查不通过、`review_undefined_moments`、`unresolved_at_block_limit`、`131072` 仍未通过，或留出 `check` 未通过）：**立即停止 K 流程**，保留 `$LH_CURVATURE_ROOT/*/report.json` 与本次终端日志回传排查。

---

### 步骤 3：运行 `K smoke`（1 卡，约 3 分钟）

- **关键参数**：`Action=smoke`，`OBJECTIVE=K`，`K_STATISTICS=<步骤 2 生成的 K-approved.pt 绝对路径>`，`LH_RUN_ROOT=/data/260010171/results/lm-head-m16-20261125`
- **注意**：请先确认步骤 1（若先跑了 `T clean`）已完全退出，再启动本步。

```bash
set -euo pipefail
cd "${LH_CODE_DIR:-/data/260010171/nanogpt-lm-head-h100-m16-20261116-r1}"
if [ -n "${LH_ENV_FILE:-}" ] && [ -f "$LH_ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$LH_ENV_FILE"
fi
export INPUT_ROOT="${INPUT_ROOT:-/data/260010171/inputs-v1.8}"
export LH_RUN_ROOT="/data/260010171/results/lm-head-m16-20261125"
export K_STATISTICS="${K_STATISTICS:?请设置为步骤 2 生成的 K-approved.pt 绝对路径}"
export GPUS="${GPUS:-0,1,2,3}"
export MICRO_BATCH=16
export OBJECTIVE=K
bash scripts/run_lm_head_h100.sh smoke
```

**验收标准**：退出码为 `0`，输出 `"passed": true` 并生成 `$LH_RUN_ROOT/smoke/K/passed.json`；SwanLab 项目 `nanogpt-lm-head` 中可见 `K` 的 4 个优化器均到达 step `32`。

---

### 步骤 4：运行 `K clean`（4 卡，约 9–10 小时）

- **关键参数**：`Action=clean`，`OBJECTIVE=K`，`K_STATISTICS=<与步骤 3 完全一致的 K-approved.pt 绝对路径>`，`LH_RUN_ROOT=/data/260010171/results/lm-head-m16-20261125`

```bash
set -euo pipefail
cd "${LH_CODE_DIR:-/data/260010171/nanogpt-lm-head-h100-m16-20261116-r1}"
if [ -n "${LH_ENV_FILE:-}" ] && [ -f "$LH_ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$LH_ENV_FILE"
fi
export INPUT_ROOT="${INPUT_ROOT:-/data/260010171/inputs-v1.8}"
export LH_RUN_ROOT="/data/260010171/results/lm-head-m16-20261125"
export K_STATISTICS="${K_STATISTICS:?请设置为与步骤 3 一致的 K-approved.pt 绝对路径}"
export GPUS="${GPUS:-0,1,2,3}"
export MICRO_BATCH=16
export OBJECTIVE=K
bash scripts/run_lm_head_h100.sh clean
```

**验收标准**：退出码为 `0`，输出 JSON 显示 `"status": "completed"`、`"objective": "K"`、`"completed_jobs": 4`。

---

### 步骤 5：生成三目标汇总表 `report`（1 分钟内，无需 GPU）

步骤 1（`T clean`）与步骤 4（`K clean`）全部完成后执行，将同一目录下的 `G` / `T` / `K` 结果汇总为 `comparison.csv` 与 `comparison.json`：

```bash
set -euo pipefail
cd "${LH_CODE_DIR:-/data/260010171/nanogpt-lm-head-h100-m16-20261116-r1}"
export LH_RUN_ROOT="/data/260010171/results/lm-head-m16-20261125"
bash scripts/run_lm_head_h100.sh report
cat "$LH_RUN_ROOT/comparison.csv"
```

**完成边界**：汇总完成后**到此暂停**，等待 `G / T / K` 的 `clean` 排序对比结果审阅，**暂不提交 `grid` 阶段任务**。

---

## 4. 中断恢复与进度核查

若 `T clean` 或 `K clean` 因平台超时、抢占或主动暂停（退出码 `75`）中途退出，确认原进程与 GPU 已完全释放后，使用对应单目标 `resume` 命令接着跑剩余候选/步数（已完成候选自动跳过，未完成候选从最近检查点续跑）：

**恢复 `T clean`**：
```bash
set -euo pipefail
cd "${LH_CODE_DIR:-/data/260010171/nanogpt-lm-head-h100-m16-20261116-r1}"
export INPUT_ROOT="${INPUT_ROOT:-/data/260010171/inputs-v1.8}"
export LH_RUN_ROOT="/data/260010171/results/lm-head-m16-20261125"
export GPUS="${GPUS:-0,1,2,3}"
export MICRO_BATCH=16
export OBJECTIVE=T
export LH_PHASE=clean
bash scripts/run_lm_head_h100.sh resume
```

**恢复 `K clean`**：
```bash
set -euo pipefail
cd "${LH_CODE_DIR:-/data/260010171/nanogpt-lm-head-h100-m16-20261116-r1}"
export INPUT_ROOT="${INPUT_ROOT:-/data/260010171/inputs-v1.8}"
export LH_RUN_ROOT="/data/260010171/results/lm-head-m16-20261125"
export K_STATISTICS="${K_STATISTICS:?请设置为与 K smoke 一致的 K-approved.pt 绝对路径}"
export GPUS="${GPUS:-0,1,2,3}"
export MICRO_BATCH=16
export OBJECTIVE=K
export LH_PHASE=clean
bash scripts/run_lm_head_h100.sh resume
```

**随时查看进度（只读）**：
```bash
set -euo pipefail
cd "${LH_CODE_DIR:-/data/260010171/nanogpt-lm-head-h100-m16-20261116-r1}"
export LH_RUN_ROOT="/data/260010171/results/lm-head-m16-20261125"
bash scripts/run_lm_head_h100.sh status
```

---

## 5. 完成后需回传的最小产物

- **必传**：`/data/260010171/results/lm-head-m16-20261125/comparison.csv`（以及 `comparison.json`）
- **必传**：`$LH_CURVATURE_ROOT/*/report.json`（确认 K 统计量的拟合规模与留出校验结果；若 `prepare-k` 失败则优先回传该文件及作业日志）
- **按需**：若出现报错或中断，附对应作业输出日志（或 `$LH_RUN_ROOT/logs/` 中报错文件的末尾日志）
