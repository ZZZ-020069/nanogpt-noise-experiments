# LM Head-only 操作入口

> LH-K-ACCEPT-v2.1 的 H100 运行与恢复命令以[冻结版操作手册](LM_HEAD_ACCEPT_V2_RUN.md)为准。

当前本地候选版采用 **LH-K-ACCEPT-v2 / 选项 A**。请使用 [完整 v2 操作手册](LM_HEAD_ACCEPT_V2_RUN.md)：身份核对 → prepare-k → T/K smoke → T clean → K clean → 只读跨目录合并。

旧 G 已有结果保持只读。不要按历史 `smoke-all / clean-all` 流程重跑 G；新版固定曲率预算，不再根据 CV 动态扩样。每步完整命令、预计用时、SwanLab 检查、退出码与断点恢复均在上述手册。

本轮尚未推送 GitHub，H100 执行需等待 R0–R3 复核和用户发布授权。
