# P／D性能分析与当前优化计划

更新：2026-12-07

- [最新P：0.34 MegaMoE与metadata复核](../dsv41_a3_prefill_034/report.html)
- [最新D：实际B12分模块对照](../dsv41_a3_a5_pd_latest/report.html#decode)
- [P／A5完整模块基线：此前TP1](../dsv41_a3_a5_prefill_1207/report.html#modules)

## 当前投入

- **共享专家与Engram Gate融合**（P · 已观测）：0.34已见共享权重进入MegaMoE及A3 Gate核；先做同配置验收，不重复开发。旧0.32单独核对。 台账：B11 / B12。
- **metadata剩余准备开销**（P · 框架）：RepeatInterleave已21→2。补完整prepare_attn范围和首消费者依赖，查剩余准备任务；已有长度复用不重复回移。 台账：A05。
- **Indexer工作量与EP等待**（P · 归因）：旧TP1样本见历史筛选长短转化为Mega等待；新TP4重新核对实际Q/K及replay工作量，再决定调度改动。 台账：B04 / B05 / D10。
- **图外提交、元数据与采样**（D · 框架）：沿用实际B12样本，先拆提交／依赖与采集波动；对采样链检查已有融合命中，以完整step验收。 台账：A05 / B03。
- **Indexer Q/W、Compressor与KV写回**（P／D · 兼容融合）：逐项核对A3 INT8／BF16兼容接口，再接入已有融合；Attention核心、HC已有融合，核内改写后置。 台账：B13 / B14 / B10。

新P已见共享专家及A3 Engram Gate融合，metadata重复展开减少；完整prepare_attn范围待补。
新P与此前TP1拓扑、query及profiler配置不同，不能用差额登记收益。新P的融合状态不外推到旧P／D。

[完整可筛选台账](index.html#task-list) · [全部任务CSV](tasks.csv) · [融合差异](../dsv41_a3_a5_fusions/index.html) · [历史归档](archive_20261207.html)
