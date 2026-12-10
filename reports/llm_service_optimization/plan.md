# P／D性能分析与当前优化计划

更新：2026-12-10

- [最新P：0.34 MegaMoE与metadata复核](../dsv41_a3_prefill_034/report.html)
- [最新D：实际B12分模块对照](../dsv41_a3_a5_pd_latest/report.html#decode)
- [P／A5完整模块基线：此前TP1](../dsv41_a3_a5_prefill_1207/report.html#modules)

## 当前投入

- **KV Store保存栅栏**（P · 框架）：A3 0.34边界30.62ms中，保存等待重叠29.03ms，后端PUT占28.21ms。提前无KV副作用的准备，设计按冲突block等待；不是直接删wait。 台账：A06。
- **首层前metadata与提交**（P · 框架）：首层前任务空档85.09ms：DP padding同步31.91、Attention/replay准备47.67ms。复用派生数组／producer依赖，追同步最后到达者；旧repeat修复不重复做。 台账：A05。
- **Indexer历史工作量与DP分发**（P · 框架）：强制专家均衡6400次已确认；前段Mega起跑仍差17～25ms。先补实际Q/K与历史，再改新请求分发／chunk预算。 台账：B04 / B05 / D10。
- **Engram查表多流验收**（P · 现成能力）：Gate已融合；查表8.44ms尚未被同step计算掩盖。核对multistream_engram_overlap=true及V2接线，验收首消费者event与退休join。 台账：B12。
- **图外提交、元数据与采样**（D · 框架）：沿用实际B12样本，拆提交／依赖与采集波动；检查已有采样融合命中，以完整step验收。 台账：A05 / B03。
- **先核对A3接口，再开发新核**（P／D · 兼容融合）：Mega共享与Engram Gate已转验收。当前Q/W、Compressor的A5接口不是A3可直接打开的开关；缺INT8/BF16后端时后置新核。 台账：B11 / B13 / B14。

新P已见共享专家及A3 Engram Gate融合，metadata重复展开减少；完整prepare_attn范围待补。
新P与此前TP1拓扑、query及profiler配置不同，不能用差额登记收益。新P的融合状态不外推到旧P／D。

[完整可筛选台账](index.html#task-list) · [全部任务CSV](tasks.csv) · [融合差异](../dsv41_a3_a5_fusions/index.html) · [历史归档](archive_20261207.html)
