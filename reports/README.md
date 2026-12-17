# vLLM Ascend：30 → 31 → 32 演进报告

- [最新4P2D／并发256性能分析](dsv41_4p2d_20261216/README.md)：2026-12-16采集；P／D可加和模块表、DP／EP不均衡证据、MAC与expert_tokens说明；[P／D Excel](dsv41_4p2d_20261216/pd_modules.xlsx)。已同步至[性能专项主页](llm_service_optimization/index.html)。

- [三版本 HTML 总览](index.html)：逐阶段统计、性能机制演进矩阵、关键代码符号追踪。
- [DeepSeek 优化专题](deepseek_summary/report.html)：37 项直接优化、20 项性能使能、适用条件及代码量；[PR 明细 CSV](deepseek_summary/prs.csv)。
- [DeepSeek-V4.1 Profiling 实战](dsv41_profiling_30_32/report.html)：0.30/0.32 执行机制验证、交互时间线、60 项 PR 证据状态和系统教学；[复现说明](dsv41_profiling_30_32/README.md)。
- [DeepSeek-V4.1 A3/A5 Prefill 对比](dsv41_a3_a5_prefill/report.html)：实际硬件与拓扑核对、融合算子证据、输入准备、全 EP 卡间对比和 A3 优化路线；[复现说明](dsv41_a3_a5_prefill/README.md) · [离线包](dsv41_a3_a5_prefill.zip)。
- [12月3日最新 P／D 模型执行对照](dsv41_a3_a5_pd_latest/report.html)：D 侧筛选实际12请求、72／60 query，与 A5 同 batch 比较；P 包仅见 dummy，单列 A5 前后20层、Engram 边界、MQ-SMLA 与 KV 精度证据；[P侧复采与离线验收](dsv41_a3_a5_pd_latest/capture_prefill.html)。
- [D侧模型执行优化跟踪表](dsv41_a3_a5_pd_latest/optimization_tracking.html)：已填A3基线和A5参考，逐轮记录特性、模块与阶段耗时，自动核对总耗时、单轮和累计收益；支持填写保存及CSV／JSON导出。
- [MindIE复核D侧性能差距](dsv41_a3_a5_pd_latest/mindie_review.html)：以MindIE profiler复核224个A3和59个A5本地窗口，并交叉读取固定修订知识条目；保留原耗时方向，明确未覆盖时间、条件差异和未实测优化收益。
- [A3/A5 融合差异简表](dsv41_a3_a5_fusions/index.html)：P／D 共有项去重，单列阶段差异与 Attention 前后处理边界，区分已有接口、精度／格式限制及 A3 已融合事项；[CSV](dsv41_a3_a5_fusions/fusion_comparison.csv)。
- [Chat Template → AsyncLLM → EngineCore → NPU 代码流程](llm_execution_code_walkthrough/report.html#frontend)：聊天渲染、分词、请求入队、两次跨进程通信与返回路径，衔接原有 Scheduler／Ascend／DeepSeekV4.1 流程图，附固定版本源码。
- [LLM 服务全局视图与性能任务台账](llm_service_optimization/index.html)：将同步、算子/引擎、快慢卡、切分配置四类工作挂到请求全流程，补充网关排队与 KV 传输观测，含已有证据、35 项子事项、责任角色、预期收益与验收；[任务表 CSV](llm_service_optimization/tasks.csv) · [Markdown 计划](llm_service_optimization/plan.md)。
- [NPU 推理学习地图与性能实践](npu_inference_learning/index.html)：部署、模型、vLLM/Ascend 源码、容量、profiling 与优化闭环；含交互知识地图、Roofline 教学图和实验模板；[Markdown 手册](npu_inference_learning/guide.md)。
- [30 → 31 报告说明](v0.31.0rc_vs_v0.30.0rc2/README.md) · [HTML](v0.31.0rc_vs_v0.30.0rc2/report.html)。
- [31 → 32 报告说明](v0.32.0rc_vs_v0.31.0rc/README.md) · [HTML](v0.32.0rc_vs_v0.31.0rc/report.html)。
- [演进矩阵 CSV](evolution_matrix.csv) · [总览数据 JSON](overview_data.json)。

HTML 报告需下载后在浏览器打开，支持离线筛选、分页和 CSV 导出。

三个快照：

| 发布分支 | 固定 SHA |
| --- | --- |
| v0.30.0rc2 | `7d825229c77025cfb185a010c25819c1214b9450` |
| v0.31.0rc | `5e40bc723165bfc8d8b1ec245ce5908a45dfd9d2` |
| v0.32.0rc | `d08fa9d4380684b64fd7a45a876fc080ecbd1d22` |

30 → 31：364 条新侧独有提交，44 条补丁等价、6 条同源适配；31 → 32：260 条新侧独有提交，3 条补丁等价。直接计算 30 → 32 得到 621 条新侧独有提交、1779 个净变更文件，不能把两个阶段的计数直接相加。

报告中的性能数字来自逐项注明条件的作者数据。本次未运行 NPU 性能测试，优化机制数量与 PR 数量不同，阶段百分比不能累加。

重建总览：在当前仓库执行 `python reports/build_overview.py`。重建阶段详报见各目录 README；重新采集移动后的分支需重新审阅人工分类。
