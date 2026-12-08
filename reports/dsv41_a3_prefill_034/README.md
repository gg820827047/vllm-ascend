# A3 P侧0.34复核

[报告](report.html)只核验MegaMoE共享融合与metadata准备，不替代此前TP1分模块基线。

- 原始文件：`/home/gengc/Downloads/vllm-prof-p.tar.gz`，SHA见summary.json。
- `analyze.py`只读原始SQLite与kernel_details，按提交范围归属准备任务，并保留1条缺Host关联的MegaMoE记录；数据在evidence.json。
- `summary.json`记录同定义区间与采集配置差异；完整prepare_attn函数耗时未采，不作同配置收益归因。
- `python3 reports/dsv41_a3_prefill_034/build.py`从summary.json与sources.json重建页面。
- sources.json为固定0.34分支参考，不能冒充nightly镜像的精确SHA。

`fusion_capabilities.json`区分两项采集已确认的新增融合与条件性的TopK＋EPLB映射融合；`engram_layer_evidence.csv`保存layer1／14的96个Gate任务。
