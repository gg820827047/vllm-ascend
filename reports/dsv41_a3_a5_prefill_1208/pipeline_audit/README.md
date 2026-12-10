# P侧step内外空档复核

当前对照使用12月8日 **A3 0.34 / TP1 / EP32** 和旧 **A5 MRV1 / TP1 / EP8**；不是旧A3 0.32。A5用户记为0.27，精确采集SHA未知。固定0.34源码只解释捕获到的调用链，不冒充采集版本。

- A3连续性范围：32DP × 5 real step，128个相邻边界；保留1个B2。
- A5连续性范围：8DP，共24 real、26 dummy，42个相邻边界。每个目标模型调用均包含40层；真实query不统一。
- 现有模块主表仍是159个A3 B1，以及原先的A5 DP0/step2；未替换其任务窗口。

每张卡独立计算，使用同一profiling时钟的整数ns。用Host connection及实际提交线程归属step；以Device任务首末界定窗口。任务跨stream取时间并集。先计算本step的洞，再检查其他step和所有捕获流的覆盖。后台CANN-only任务不凭时间接近归入模型。任务驻留覆盖不等于算术单元利用率。

`analyze_gaps.py`只读A5原始SQLite/CSV并重建real/dummy所有权。`analyze_a3_device.py`读取此前A3因果任务账本，再核对全部捕获流。`analyze_a3_host.py`读取原始Python scopes，计算保存等待及准备阶段与Device空档的交集；嵌套scope不重复累计。`analyze_store_tail.py`进一步核对边界内后端PUT的28.21ms交集，不将其重复加到29.03ms保存等待上。脚本中的`/tmp`路径是本次原包解压和分析缓存，原始包没有上传。

原始A5包：`vllm_profile_prefill-c192-bs12.zip`，SHA256：`47f5a050136bd76c6cff65f80e297607427af20558a01f13e52546de4df677d6`。A3原包hash沿用主报告；专项校验另存8个A5数据库hash。

复核入口：

```bash
python3 reports/dsv41_a3_a5_prefill_1208/verify_pipeline.py
python3 reports/dsv41_a3_a5_prefill_1208/build.py
```

保存栅栏的边界重叠29.03ms是定位证据，不是已测净收益。它保护KV block寿命；不能直接跳过。A5慢小Host调用尚未区分CPU调度、GIL与采集扰动，报告不将其写成已确认根因。
