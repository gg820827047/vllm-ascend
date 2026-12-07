# P侧模块比对（1207归档）

原包：`/home/gengc/Downloads/p10_1207.tar.gz`，实际采集于2026-12-05。

仅提取数据库、kernel_details.csv、profiler元数据到 `/tmp/dsv41-p1207-20261207`；原包及运行代码不修改、不发布。主表为DP0六个相同shape执行的均值；A5来自已保留的配套P侧账本。其余DP首步用于旁证，不混入主表平均。

复算与渲染：

```bash
python3 reports/dsv41_a3_a5_prefill_1207/analyze.py
python3 reports/dsv41_a3_a5_prefill_1207/derive_report.py
python3 reports/dsv41_a3_a5_prefill_1207/build_report.py
python3 reports/dsv41_a3_a5_prefill_1207/verify.py --raw /tmp/dsv41-p1207-20261207
```

`analyze.py`复用既有模块归属器，但改为完整物理任务键关联，且将Host读取范围限定在选中执行内。其他step的任务不扩大本step的Device窗口；前序设备积压通过单独证据说明。无需原始包即可用report_data.json、analysis.json及源码快照重建页面；derive_report.py的作用域复核和完整任务校验需要外部analysis_cache，物理任务验证另需本地原始数据库。

用户补充本轮配置应基本沿用、应已开启强制专家均衡，尚缺启动日志核实；不把新旧变化归因于此开关。源码快照来自用户指定的当前仓目录，作为接口参考，不冒充采集镜像SHA。
