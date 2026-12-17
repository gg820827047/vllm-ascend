# P／D性能分析与当前优化计划

更新：2026-12-17

- [最新4P2D报告：P／D分段与负载不均](../dsv41_4p2d_20261216/README.md)
- [本轮Excel：P／D两页](../dsv41_4p2d_20261216/pd_modules.xlsx)
- [0.32 → 0.34 → A5模块对比与复测工具](index.html#module-comparison)
- [MAC指标与expert_tokens观测](../dsv41_4p2d_20261216/details.md)
- [历史D／A5基线：实际B12](../dsv41_a3_a5_pd_latest/report.html#decode)

## 当前投入

- **真实专家负载与EPLB**（P · 专家部署／框架）：MoE覆盖约1006ms，L8 MAC热点约7.31倍。先采expert_tokens，确认真实EPLB状态，再评估专家重排及单专家热点副本；force保持关闭。 台账：B05。
- **按历史KV工作量均衡DP**（P · 调度／分流）：L2/8/14/20的Indexer差异驱动约42～99ms到达差，PCP组内仅约1ms。先补CPU历史长度/块布局，再改成本感知分流与组batch。 台账：B04 / D10 / C03。
- **全域无ready工作时减少空轮**（D · 框架候选）：48轮中44轮无真实query；先补KV-ready/inflight证据，评估全DP一致跳过空模型执行并保留KV轮询。不能逐rank删除dummy。 台账：A10 / F02。
- **PCP4下的metadata复用**（P · 框架）：首层前163ms、Host prepare_attn约123ms。复用同build相同坐标/floor的派生数据，保持PCP4通信顺序，后于主要负载问题。 台账：A05。
- **排队、KV-ready与实际输出闭环**（P／D · 端到端观测）：8个完成P响应请求平均排队77.7秒；D仅4个真实B1，当前不能判断满载TPOT。补两端span和接受/输出计数，以无profiler吞吐与延迟验收。 台账：F01 / F02 / G01。

本轮P：DP16×TP1×PCP4／EP64，完整Device窗口1521.232ms，融合MoE覆盖1005.705ms；已融合共享专家。
本轮D：仅4个真实B1图对，均值60.747ms；48轮中44轮无真实query，不能代表满载TPOT。
当前先处理专家负载与不同DP历史工作量，再评估空轮和metadata；不能把旧A5差额或MAC比例登记为优化收益。

[完整可筛选台账](index.html#task-list) · [全部任务CSV](tasks.csv) · [融合差异](../dsv41_a3_a5_fusions/index.html) · [历史归档](archive_20261207.html)
