# P / D 模块耗时对比与后续复测

先打开 **性能对比_P_D.xlsx**：只有 **P、D 两个工作表**。CSV 本身没有多页，所以同时提供 `P_模块耗时.csv`、`D_模块耗时.csv`。CSV 使用 **UTF-8 BOM、Windows 换行**，可用 Windows Excel 打开。

表内单位均为 **ms / 本地 worker 的一个 step**。主列是 A3 0.32、A3 0.34、A5；差值为前者减后者，负数表示耗时下降。**D 0.34 尚未采集，保留空白，不能当成 0。** 每个工作表下方有测试条件；另附 `P_测试条件.csv`、`D_测试条件.csv`。

## 怎么读时间账

- 每段的“独占模块时间 + 跨模块重叠一次 + 未覆盖间隔”严格等于该段 Device 窗口。并行算子的原始 duration 不直接相加。
- P：40 层前 + 第 0～19 层 + 第 20～39 层 + 40 层后 = 完整窗口。前 20 层边界为第 0 层 HcPre 到第 20 层 HcPre；后 20 层到第 39 层 HC post 结束。其他流跨边界的任务按时间裁剪。
- D：主模型图之前 + 主模型图 + 两图之间 + 草稿图 + 草稿图之后 = 完整窗口。通过图的 model ID、重放标记和 host connection 关联，不能只按时间附近猜属于哪个 step。
- “完整窗口分模块”和“各分段分模块”是同一批时间的不同视图，不再相加。“阶段总计”也不与本段各行重复相加。
- 同一小模块多流任务先求并集。两个及以上小模块同时活动归入“跨模块重叠”；最后再按展示模块合并。历史小模块边界保持不变，不能把融合后独占时间变化直接当成单算子加速。
- P 的“本 step 任务未覆盖间隔”是没有当前归属任务覆盖，**其他 step / 后台流仍可能在运行**。D 已把可识别的其他轮次/未关联任务单列，剩余间隔仍不证明所有硬件引擎空闲。此工具不统计跨 step 的整卡空闲率。
- 0 只代表这个桶没有独立占时，功能可能融合在别的桶内。整块融合的 MoE 无法从 profiling 准确拆出共享专家、分发、计算各占多少，脚本不伪造拆分。
- Device 窗口不含完整 Host 执行、服务排队或传输阶段，**不是请求端到端延迟，也不是 TPOT**。

## 这次用了哪些数据

| 项目 | A3 0.32 | A3 0.34 | A5 |
|---|---|---|---|
| P 来源 | p10_1207.tar.gz，DP0 六步 | 10p_1208.tar.gz + dp11_1208.tar.gz，32 workers 共 159 步 | vllm_profile_prefill-c192-bs12.zip，保留的一步 |
| P 拓扑 | DP32 × TP1 / EP32 | DP32 × TP1 / EP32 | DP8 × TP1 / EP8 |
| P 本步实际请求数 / 首层 query | 1 / 12284 | 1 / 12288 | 6 / 11791 |
| P 第 20 层 / 第 39 层 query | 12284 / 128 | 128 / 128 | 11791 / 768 |
| P MoE | 路由融合、共享分离 | mode3，包含共享专家 | 包含共享专家 |
| D 来源 | vllm_profile_ascend_pt_7.150.2.170.tar.gz，一台 D 的 16 workers 共 224 步 | 未采集 | dsv4.1_prof.rar 的 A5 DP0，59 步 |
| D 拓扑 | DP32 × TP1 / EP32 | 未采集 | DP8 × TP1 / EP8 |
| D 实际请求数 / 目标图 query / 草稿图 query | 12 / 72 / 60 | 未采集 | 12 / 72 / 60 |

P 从 0.32 到 0.34 **CANN、采样群体及第 20 层 query 工作量也变了**。表是实测差异，不是单独版本升级或 mode3 的受控收益。旧 P 的长停留步保留，没有按耗时删除异常值。主表未混入 12/10 的同步 Store load 实验或早期 TP4 数据。

D 采用最新的实际 B12 数据；不使用更早的 B2 / B6。A3 D 完整窗口均值约 **92.049 ms**，A5 约 **45.302 ms**。更早出现的 69.44 ms 不属于此处的样本口径。

A3/A5 硬件、EP 范围、量化、Runner 不同。相同 query shape 也**不证明历史 KV 长度相同**。实际接受 token 数未知，不能由 synthetic 3.51 配置推导实测 TPOT。精确镜像 digest、源码 SHA 或脚本 SHA 缺失处保持“未提供/未复核”，固定参考源码不能代替采集 SHA。

## 以后如何使用

**保留整个工具文件夹**：`profiling_modules.py` 依赖同目录的 `profile_lib`，无需安装 vLLM / torch / NPU 环境。使用 Python 3.10 及以上。

1. 分别复制 `run_config_P.template.json` / `run_config_D.template.json`，填本轮实际配置。模板里注明“未复核”的值不是已经验证的启动配置，必须与实测脚本核对。
2. 输入新的原始 profiling，生成本次 `run.json` 和模块 CSV。
3. 把生成的 `run.json` 追加到基线，自动重新输出 P/D 对比页。

以下命令在 PowerShell、cmd、Linux 均可一行执行。路径按实际目录修改，不需要 NPU：

```text
python profiling_modules.py analyze --side P --input "D:\profiles\p10.tar.gz" "D:\profiles\p11.tar.gz" --label A3_034_opt1 --metadata run_P.json --batch 1 --target-query 12288 --tail-query 128 --output "D:\results\p_opt1"
python profiling_modules.py analyze --side D --input "D:\profiles\d.tar.gz" --label A3_034_opt1 --metadata run_D.json --batch 12 --target-query 72 --draft-query 60 --output "D:\results\d_opt1"
python profiling_modules.py compare --run "D:\results\p_opt1\run.json" "D:\results\d_opt1\run.json" --output "D:\results\compare_opt1"
```

`analyze` 仅使用 Python 标准库。生成 Excel 时另装 `python -m pip install XlsxWriter`；不装也可用 `compare --no-xlsx` 只生成 CSV / JSON。固定依赖见 `requirements-xlsx.txt`。

只分析已经解压的一张卡时，`--input` 也可传 worker 目录或 `.db` 路径。`.db` 旁必须有 `kernel_details.csv`；D 还需 `task_time.csv`。有多个 worker 时务必保留各自目录，不要覆盖同名导出文件。

支持 `.tar.gz`、`.zip` 和解压目录；压缩包仅提取 DB、必要 CSV、profiler 配置，不提取巨大的 Chrome trace。RAR 请先用 7-Zip 解压。压缩包会在结果目录的 `extracted_*` 下解出所需文件，可能需数 GB 空间；重复运行请用新的输出目录。

## 固定筛选与统计口径

P 默认选择实际 B1、首层 Q12288 的非 dummy 完整 40 层 step，不跳过前几步。建议显式加 `--tail-query 128`，保证尾部工作量一致。实际 B 来自 `_prepare_prefill_inputs_kernel` 的输入 shape，不从 max_num_seqs 推断。

D 默认选择非 dummy、完整目标/草稿图对、实际 B12、目标 Q72、草稿 Q60，跳过原始本地 index < 5 的 step。实际 B 来自未填充请求张量：A3 的 `_combine_sampled_and_draft_tokens_kernel` 或 A5 的 `sample_recovered_tokens_kernel` 的首维；**不是**仅用 HcPre 的图容量除 6 来猜。图容量和实际 B 分开核验。

P 默认 `step_mean`，所有入选本地 step 等权。D 默认 `worker_mean`，先对每个 worker 的入选 step 求均值，再对 worker 等权，与历史表一致。不是多张卡耗时相加，也不代表整个 DP 组的最慢卡端到端耗时。可显式 `--aggregate` 修改，但修改后不能与旧口径直接归因比较。

`--skip-first` 修改固定预热排除范围；`--worker-regex` 限定 worker；`--batch`、`--target-query`、`--draft-query`、`--tail-query` 选择其他同形状样本。**不按耗时筛选快步**。没有符合样本时脚本报错，查看 `step_selection.csv`，不要为了得到结果放松到混合 shape。

新结果的列名使用 `--label`，例如 `A3_034_engram_gate_on`；同侧同名不能覆盖已有实测基线。第一次补采 D 0.34 时可用 `--label A3_0.34` 填入原空列。追加列的差值比较本侧 A3 0.34；该列未采集时比较 A3 0.32。若本轮同时改变 shape、拓扑、图模式或量化，需在实验备注中写清，差值不能称为单一优化收益。

## 后续采集须保持什么不变

| 类别 | 每轮保存 |
|---|---|
| 压测 | 工具版本、完整命令、请求文件 SHA256、输入/输出长度、并发、请求顺序/seed、冷/热缓存和预热方式 |
| 拓扑 | 全局 DP/TP/EP/PCP、每节点卡数、采了哪些 worker；不能用单节点卡数代替全局 EP |
| 模型 | 模型/权重版本、量化、KV dtype、DSpark 候选数、采样方式及实际接受/输出量 |
| 框架 | 镜像 tag+digest、vLLM 和 vLLM-Ascend SHA、CANN/torch_npu、Runner、完整启动脚本及 SHA256 |
| 开关 | async scheduling、prefix caching、SWA replay、图模式/static kernel、MegaMoE mode、force/dynamic EPLB、Engram 与多流开关 |
| 采集 | 所有 worker 的 start/stop 是否覆盖稳定真实请求、采集 active/delay、with_stack/with_modules/额外 Trace、实际 B/query 分布 |

先预热，再在压测持续运行时覆盖稳定窗口采集；不能仅凭 `Running requests` 或吞吐打印证明采到了真实 forward。检查本次 `step_selection.csv` 中 `selected=True`、`dummy=False`、实际 B 和 query；也检查没有样本的 worker 是否符合预期。

## 输出与限制

- `run.json`：新一轮数据、条件、源文件哈希和逐 worker 证据。
- `modules.csv`：该次各模块 ms/step；`per_step.csv`：每步 Device 总计与分段；`step_selection.csv`：所有识别到的 step 的纳入/排除情况。
- `validation.json`：模块/分段加总检查。对比输出还有 `comparison_validation.json`。
- `baseline_runs.json`：本次历史基线；`historical_evidence` 保存原报告小表，`analysis_provenance.json` 记录统计实现来源。无需原工作目录即可运行。
- 脚本针对本次 **DeepSeek V4.1 40 层、已观测 HC 锚点与 DSpark 图结构**。新版本改变模型/图结构、算子 shape 或缺少 DB/Python module 边界时，会停止或保留未解析项，需要审核分类规则。**不能拿缺少这些边界的孤立 kernel CSV 准确猜模块。**
- 已用实际 A3 P 0.32 / 0.34、A3 D 0.32 和 A5 D profiling 复算，与历史同一 worker 的窗口和各模块均值一致；没有 D 0.34 原始数据，因此其新图结构尚未实测验证。新增 fused-MoE 桶只表示无法拆分的真实融合任务，不声称已验证 D 0.34 整条路径。

## 主要模块如何对应任务

P 的细分规则见 `profile_lib/prefill_semantics.py`，依赖任务 host connection 及提交线程上的函数祖先。D 的图内规则见 `profile_lib/decode_budget.py`，依赖图重放边界、HC 锚点、类型和 shape；**不是**图中每个 kernel 都有 Python 逐层栈。

| 模块 | 主要任务/归属依据 |
|---|---|
| Attention 核心 | SparseFlashMla / MqsmlaKernel |
| Attention 投影 | Attention 函数路径内的矩阵乘、投影相关处理；D 同时核对 region 与 shape |
| HC | HcPre / HcPost / MhcPost 及对应混合处理 |
| Indexer | LightningIndexer / QuantLightningIndex 等与其投影、准备任务 |
| KV / RoPE | 压缩、KvCompressEpilog、RoPE、Scatter 写回及对应投影 |
| MoE | MegaMoe/DispatchFFNCombine，或分离的 Dispatch、GroupedMatmul、共享专家、Combine；不猜融合内各分量 |
| 路由/边界 | gate/topk、路由准备、专家算子之外的布局/边界处理 |
| Engram | 查表与 Gate/投影计算；P 查表单列，D 按原报告合并 |
| 其他计算与准备（D） | attention准备、gate/边界、分离共享专家、DMA/元数据、草稿上下文等；底层小模块仍保留规则 |

此文件夹中的时间表是分析账本，**未执行或修改任何 NPU 运行代码**。
