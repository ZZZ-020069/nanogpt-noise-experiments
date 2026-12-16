# NanoGPT LM Head-only (`LH-K-ACCEPT-v2.1`)

本分支维护 NanoGPT **LM Head-only** 对比实验（训练协议 `LH-QP-20261114-draft2`，K 验收协议 `LH-K-ACCEPT-v2.1`）：冻结随机初始化 backbone，仅训练完整 `50304 × 768` LM Head，对比真实交叉熵目标 **G**、初始化处二阶泰勒目标 **T** 与 Kronecker 二次代理 **K**，最终统一按固定评估池的真实 validation CE 排序。

训练配方保持 `last-k` 基础对齐：`micro=16`、单卡累积 `32` 次、`3815` 步、`B=8` 搜索、4 个既定优化器及 weight decay、`grad_clip=0`。Colab L4 已在旧开发池上完成 `v2.1` 全链路前置验证（`P-confirm-v2` 未启封）。

## H100 执行入口

唯一操作手册见 **[LM_HEAD_ACCEPT_V2_RUN.md](LM_HEAD_ACCEPT_V2_RUN.md)**（含单命令启动、断点恢复、监控指标与回传清单）。

执行流程采用 **选项 A**（旧 `G clean` 结果严格只读复用，仅补齐 `T / K` 并跨目录只读合并）：

1. **H0 核验**：自动核对正式 `inputs-v1.8`、旧 `G` 身份与 15 个受保护训练文件哈希。
2. **固定预算 `prepare-k`**：每池 `131072` tokens，拟合每布局 `10` 块、全新未见确认池 `P-confirm-v2` 每布局 `5` 块；无扩样/扩块分支。
3. **`T / K smoke`**：各跑 4 优化器短测，检查 SwanLab 上报与本地凭证。
4. **`T clean → K clean`**：4 卡顺序执行并支持原命令断点续跑；若 `prepare-k` 科学拒绝（退出码 `3`），仅跳过 `K`、`T` 照常完成。
5. **`compare-runs`**：只读校验并合并旧 `G` 与新 `T/K`，输出三目标 `comparison.csv` 后停止（本分支入口不启动 `G` 或 `grid`）。

## 权威文档与基线证据

- **[完整实验设计文档](docs/nanogpt_experiment_design.md)**（第 14 章，含 `LH-K-ACCEPT-v2.1` 冻结规范与 Colab L4 验证记录）
- **[Colab L4 v2.1 前置验证摘要](docs/experiments/lm-head-only/20261215-accept-v2.1/colab-l4-verification.json)**
- **[旧 `G` 受保护源码基线 (`58c7511`)](docs/experiments/lm-head-only/20261209-accept-v2/reference-code-58c7511.json)**
- **[实现与文件校验清单](docs/experiments/lm-head-only/implementation-manifest.json)**

历史探索记录与旧版手册均已保留在 Git 历史中，当前分支不再并存多套过时入口。
