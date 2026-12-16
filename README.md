# NanoGPT LM Head-only

当前本地候选协议为 **LH-K-ACCEPT-v2.1**，训练协议为 `LH-QP-20261114-draft2`。Colab L4 已完成旧开发池的 v2.1 前置验证。实验规范见[设计快照 §14.27](docs/experiments/lm-head-only/20261215-accept-v2.1/EXPERIMENT_DESIGN.md)，执行包位于工作区 `Gemin-AGY/colab-prepare-k-v21/`。

**历史 RTX v2 的 B 原始分半差为 7.0132%，超过 v2 的 5% 门槛。** v2.1 统一用半差刻度，同时输出原差。Colab L4 的 fit、旧 check 和单组 K 冒烟均通过。历史失败证据见[v2 验证记录](docs/experiments/lm-head-only/20261209-accept-v2/VALIDATION.md)。

冻结随机初始化 backbone，只训练完整 `50304 × 768` Head。比较真实交叉熵目标 G、初始化处二次目标 T，以及 Kronecker 二次代理 K；最终都按真实 validation CE 排名。micro=16、累积32、3815步、B=8、四优化器配方及 decay、grad_clip=0 保持 last-k 基础对齐。

## 后续 H100 流程

[冻结版 H100 操作手册](LM_HEAD_ACCEPT_V2_RUN.md) 提供启动与恢复的统一入口。发布授权后，H100 按下列顺序运行。

1. H0：核对正式 inputs-v1.8 与代码身份。
2. 固定预算 `prepare-k`：每池131072 tokens，fit每布局10块、confirm每布局5块。
3. T/K smoke，检查 SwanLab。
4. T clean → K clean，每目标完成后检查退出状态。
5. `compare-runs` 只读校验、合并旧 G 与新 T/K，随后停止。

K 验收失败只停止 K，T 可继续。谱矩精度不足仅作诊断，不阻断训练。旧 G 目录严格只读；新入口 `scripts/run_lm_head_v2.sh` 不提供 G 或 grid 启动动作。

## 协议与证据

- [主设计 v2.1 导出快照](docs/experiments/lm-head-only/20261215-accept-v2.1/EXPERIMENT_DESIGN.md) 与[历史 v2 快照](docs/experiments/lm-head-only/20261209-accept-v2/EXPERIMENT_DESIGN.md)。工作区权威原文是 `VSCode下载/New/nanogpt_experiment_design.md`。
- [v2 验证记录](docs/experiments/lm-head-only/20261209-accept-v2/VALIDATION.md)：区分 CPU 回归、RTX pilot 和待执行的 H100 确认，不把历史结果当作本轮通过证据。
- [旧 G 源码基线](docs/experiments/lm-head-only/20261209-accept-v2/reference-code-58c7511.json)：跨目录比较用的代码哈希，不修改旧 G 元数据。
- [历史实现记录](docs/experiments/lm-head-only/IMPLEMENTATION_VALIDATION.md)：旧版验证，不能代替 v2 验收。

RTX 只允许显式 `--pilot-legacy-input` 和旧开发池；新确认池 `P-confirm-v2` 留给冻结后的 H100。`K-pilot.pt` 和带 `diagnostic_only=True` 的统计不允许正式训练加载。当前预检不改变正式输入或训练预算。
