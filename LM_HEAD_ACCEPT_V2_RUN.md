# H100 冻结版运行手册

协议为 LH-K-ACCEPT-v2.1。Colab L4 已完成旧池 pilot 验证。H100 的首次正式确认使用未见的 P-confirm-v2。

## 启动与恢复

在授权发布后，进入冻结提交的仓库根目录。确认四张 H100 空闲，环境中的 python 已安装项目依赖，正式输入包已登记在 /data/260010171/inputs-v1.8，并通过平台任务环境提供 SWANLAB_API_KEY。预留正式训练与曲率产物所需磁盘空间。

启动和断点恢复都用同一条命令，前一次作业退出后才可再次提交。

~~~bash
set -euo pipefail
bash scripts/run_lm_head_h100_frozen.sh 2>&1 | tee -a /data/260010171/lh-k-accept-v21-20261216.log
~~~

参数和路径由 scripts/lm_head_accept_v2.env.example 统一提供。启动器先核对正式 input ID 与已有 G 的记录，以及 15 个受保护文件的哈希。旧 G 只读目录为 /data/260010171/results/lm-head-m16-20261125。新 T/K 输出、曲率产物和比较结果写到三个独立目录，名称均以 lh-k-accept-v21-20261216 开头。

1. 固定 131072 tokens，fit 每布局 10 块，P-confirm-v2 每布局 5 块。fit 通过才读取确认池。确认声明绑定冻结 fit 和固定输出目录，无扩样或扩块分支。
2. T smoke，随后 K smoke。两条分支的 smoke 均按固定布局运行，并验证本地证明文件。
3. T clean，随后 K clean。同一入口用 resume 路由开始或恢复 clean，已有合法候选按原身份复用。
4. compare-runs 读旧 G 和新 T/K，核验双方身份与完整候选记录。在独立比较目录生成 comparison.csv、comparison.json 和 comparison_manifest.json，并打印汇总。

prepare-k 返回 3 时，仅跳过 K。入口继续完成 T smoke 与 T clean，随后返回 3。此路径回传 T 结果和科学拒绝报告，三目标比较缺少 K。其他非零错误应保留日志和现场。对可重试中断，使用同一版本、路径与命令恢复。已完整落盘的曲率阶段通过 manifest 校验后复用。未完成的曲率阶段从阶段开头计算。若已提交的报告或 manifest 不完整，保留目录并回传错误，由复核方确定原身份的恢复方案。

## 回传文件

- 总运行日志 lh-k-accept-v21-20261216.log。
- 曲率 fit 及确认目录各自的 report.json、identity.json、artifact-manifest.json、fixed-gradients.json，及已生成的 confirmation-v2-claim.json。
- 新 T/K 根目录的 lm_head_run.json，实际执行目标的 smoke 下所有 JSON，以及 T/K clean 各任务的 search.json 和各候选的 status.json、metadata.json、evaluations.json。
- 已生成的 comparison.csv、comparison.json、comparison_manifest.json。失败时附失败阶段的退出码和错误日志。

权重、Hessian 张量及完整训练 checkpoint 留在原路径，以便续跑与核验。
