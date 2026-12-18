# P／D性能分析与当前优化计划

更新：2026-12-18

- [模型执行对标：0.34 vs A5，0.32作基线](model_comparison.html)
- [AgentX业务场景：两轮压测与优化方向](business_comparison.html)
- [最新4P2D报告：12月16→17日均衡前后P／D对比](../dsv41_4p2d_20261217/README.md)
- [本轮Excel：P／D模块变化](../dsv41_4p2d_20261217/pd_modules.xlsx)
- [0.32 → 0.34 → A5模块对比与复测工具](index.html#module-comparison)
- [本轮分模块、空挡与采集边界](../dsv41_4p2d_20261217/details.html)
- [12月16日未强制均衡基线](../dsv41_4p2d_20261216/README.md)
- [历史D／A5基线：实际B12](../dsv41_a3_a5_pd_latest/report.html#decode)

## 当前投入

- **先排除同步Trace扰动**（P · 采集／框架）：已定位40层后约248ms全流无任务区间与logging.flush重合。固定路由和接受模式做Trace关闭对照，再用有界异步队列／批量写替代执行线程同步写；记录丢弃数。 台账：A02 / A04。
- **把均衡收益落实到真实路由**（P · 专家部署／框架）：诊断实验中同形状MoE从1005.51降至376.69ms，热点MAC最忙／平均接近1倍。下一步采expert_tokens并验证保持路由语义的专家复制／放置；强制改top-k的结果不直接作为上线收益。 台账：B05。
- **按实际历史KV工作量均衡DP**（P · 调度／分流）：均衡后L20索引仍为4.53～109.02ms。按step采样各DP有效query、历史KV长度、命中及replay范围，先解释差异，再评估成本感知分流／chunk调度。 台账：B04 / D10 / C03。
- **metadata复用与保存完成依赖**（P · 框架／KV流水）：同形状主窗口中约72ms无任务区间与metadata重合；step间约28ms与wait_for_previous_save重合。复用同build等价视图，核对PUT完成与下一轮admission；PCP4保持collective顺序。 台账：A05 / F02。
- **拆开均衡、接受率与D等待收益**（P／D · 端到端观测）：D主模型图仅34.07→32.28ms，本轮同时固定接受长度3.51；需每轮实际输出数才能解释TPOT降至2/3。Trace与profiling错轮，先补本轮请求链路、KV-ready与客户端指标。 台账：G01 / F01 / F02 / A10。

P同形状B1样本：Device窗口1521.86→895.27ms，融合MoE1005.51→376.69ms；DP16×TP1×PCP4／EP64。
D主模型图34.07→32.28ms；本轮14个真实B1。固定接受长度同时改为3.51，TPOT下降不能全部归给均衡。
先排除同步Trace扰动，再落实真实路由EPLB、DP历史工作量及框架准备；Trace与profiling错轮，TTFT原因尚未闭环。

[完整可筛选台账](index.html#task-list) · [全部任务CSV](tasks.csv) · [融合差异](../dsv41_a3_a5_fusions/index.html) · [历史归档](archive_20261207.html)
