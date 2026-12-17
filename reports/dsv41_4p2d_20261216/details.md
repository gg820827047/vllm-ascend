# 统计口径、边界与后续实现位置

主结论、分段和优先事项见[报告](README.md)。原始归档保持不变；这里只处理本地副本。

## 样本和拓扑

| 侧别 | 主机 | 全局配置 | 覆盖 |
|---|---|---|---|
| P | P-node-1、P-node-2、P-node-3、P-node-4 | DP16 × TP1 × PCP4，EP64；PP1 | 64 workers；5轮40层 |
| D | D-node-1、D-node-2 | DP32 × TP1 × PCP1，EP32；PP1 | 32 workers；48轮主模型＋草稿模型 |

目录中的P端`rank0～3`是PCP rank，不能据此认作TP4。以profiler元数据中的`parallel_group_info`为准。

P端64×5中排除两个HC锚点不完整的rank-step：EP10/step1缺少一处L12 HcPre；EP19/step2只有79个HC post锚点。其余318个用于完整窗口和分模块均值。排除依据是结构完整性，不是速度快慢。每个P rank的200个物理MegaMoE任务仍完整，因此跨rank比较使用全部5轮。318不是318次相互独立的流量实验，而是5轮中的rank样本。

P的318个样本中：295个B1（本地query4096、L39尾部128），23个B2（query4098、尾部256）。16个EngineCore各记录5步，每步总调度token数16384。数据集叫“1m”不等于已证明每条prompt为1048576 token；当前trace的逐请求token列表为空，不能从此反推实际长度或前缀命中率。

D端共1536个完整图对：1532个dummy、4个真实B1。另有22个非dummy execute_model调用没有模型图，逐一核对设备任务数为0；不能把这些算作22个真实forward。真实图对在全域图序列第3、19、32、35轮（从0计数）；前三个DP合计4次，其余29个DP无真实query图对。

## 时间窗口与加法

1. 先用PyTorch连接ID、Python模块scope和原生TASK表定位实际设备任务；物理任务以startNs/streamId/taskId匹配。按host提交的因果关系归属step，不仅凭设备时间最近的CPU调用归属。
2. P：最早选中设备任务→L0首个HcPre→L20首个HcPre→L39最后HcPost→最后选中任务。四段无重叠，合计完整窗口。第20层仍是完整query；第21～39层才紧缩。
3. D：最早设备任务→主图开始／结束→草稿图开始／结束→最后设备任务。主图40层；草稿模型3层。图外任务、间隔也保留，因此主图＋草稿图不等于完整窗口。
4. 同一功能模块多条流同时执行时取时间并集；多个模块重叠只计一次。表中模块值是墙钟预算，不是各kernel duration简单相加。
5. PCP的AllGather等AICPU控制任务会跨越很多计算任务。本次展示分摊中，控制与计算重叠时优先计入计算；仅控制独占的部分另列。剩余计算模块之间的重叠保留一行。因此MoE在展示表约1005.705ms，而原始全互斥表的MoE独占值约86.540ms；差额919.165ms原来位于“MoE＋PCP控制重叠”，不是新增耗时。
6. 原始口径的Cross-module overlap约1182.925ms很大，主要由PCP控制跨越计算造成，不能理解成可省掉1.18秒，也不能再把通信控制总跨度加到计算总和。原始互斥CSV和展示CSV均保留，转换算法见`build_deliverables.py:pcp_control_last`。
7. “本step任务未覆盖间隔”仅指选中step任务没有覆盖该时间，不直接证明整卡无工作。对P单独联合所有物理任务再核对，窗口内未覆盖约107.435ms；选中step口径约157.746ms。设备任务区间覆盖也不等于算术单元满载，MegaMoE可以在等待通信。
8. P连续step之间252对有效相邻样本，平均32.197ms，全部任务未覆盖31.772ms；未发现AI_CORE／AI_VECTOR计算任务覆盖这些间隔。这是本rank间隔，不是经过跨卡时钟校正后的整机空闲。

原始分类、展示分类和分段加法最大浮点误差低于1e-6ms。显示保留3位小数，个别多行求和可能有末位舍入差。

## 模块对应哪些任务

| 模块 | 主要设备任务或归属依据 |
|---|---|
| 融合MoE | MegaMoe／DispatchFFNCombine；带共享权重输入的signature，并且未观察到独立共享专家MLP设备任务 |
| Indexer／DSA | VllmAscendQuantLightningIndexerV2及相应Indexer上下文准备、选择任务 |
| Attention投影 | Attention模块内Q/KV/O等投影矩阵乘，依scope归属，不把所有MatMul都叫Attention |
| Attention核心、KV/RoPE | 稀疏／窗口Attention核心，以及缓存写入和位置编码相关任务 |
| Engram | 查表／UVA gather/dequant及gate、相关投影，不把所有Engram耗时都叫查表 |
| MHC／HC | HcPre、HcPost／MhcPost等 |
| 元数据 | 模型前设备元数据任务；Host prepare_attn用另一张视角统计，不叠加进Device加法表 |
| PCP控制 | rankSize4的显式通信任务及allgatherAicpuKernel等控制跨度；EP传输包含于MegaMoE内 |

P每步特定QuantLightningIndexerV2任务耗时之和均值约88.186ms；展示表Indexer模块约92.599ms还包含相关准备任务，两个值的统计范围不同。

## 如何区分DP工作不均与专家计算不均

跨rank对齐使用同EP域、完整40层／43层任务顺序和共同区间校验；不把不同进程的local_exec编号直接视为同一轮。P每个对应MoE调用在64个rank间都有共同时间交集；D的微小空任务存在亚毫秒时钟边界差，因此不拿D跨机的亚毫秒差作硬件结论。

| 层 | 同一DP内4个PCP的最大到达跨度均值ms | 同一host内最大跨度均值ms | 全64rank跨度均值ms |
|---|---:|---:|---:|
| L2 | 1.127 | 38.440 | 41.655 |
| L8 | 1.276 | 38.642 | 41.946 |
| L14 | 1.228 | 38.628 | 41.942 |
| L20 | 1.112 | 91.487 | 99.140 |

所以目前优先查DP之间，而不是把主要原因归给PCP内部切分不均。有效seq_lens、历史compressed KV数量／布局还没捕获到；它们是优先验证的解释，不是已经证明的唯一原因。

专家负载证据使用MegaMoE的`aic_mac_time(us)`，换算ms后比较同层同轮rank的最大值／平均值。它是MAC活跃时间指标，不等于专家token计数，也不等于端到端可回收时间。所有P卡记录频率均为1850MHz。以全域第2轮为例：

| 层 | Indexer最快／最慢ms | MAC热点EP | MAC最大／平均ms |
|---|---|---:|---|
| L8 | 1.646 / 35.475 | 45 | 21.17 / 2.91 |
| L14 | 1.652 / 35.250 | 48 | 17.58 / 2.91 |
| L20 | 3.515 / 84.189 | 51 | 19.56 / 2.90 |

同层5轮中热点EP位置稳定，不同层热点不同。Indexer慢rank与专家MAC热点并不一致，这两类因素不能合并叫“某张慢卡”。物理stream/task编号、CSV行号和shape哈希见本地报告包的`P_MoE物理任务证据.csv`；12800条记录可定位回kernel_details.csv。详细逐层、逐rank统计也附在CSV中。

<a id="mac-expert"></a>

### MAC与expert_tokens分别怎么看

MAC指矩阵乘加单元。`kernel_details.csv`中的`aic_mac_time(us)`是矩阵乘加流水线的PMU统计时间，`Duration(us)`是整个任务持续时间。前者反映矩阵流水线工作，不能直接当作精确FLOPs或token计数；后者还包含数据搬运、通信、控制和等待。[官方字段说明](https://github.com/Ascend/msinsight/blob/master/docs/zh/user_guide/system_tuning.md)

以第2轮L8为例，EP45的MegaMoE：Duration=86.154ms，aic_mac_time=21.166ms，aic_mac_ratio=0.246；同轮64个rank的MAC指标均值2.906ms，因此这一轮的最大／平均约7.28倍。报告的7.31倍是5轮各自比值的均值。86.154减去21.166不能当成纯通信时间，因为其他流水线可重叠，统计口径也不同。

`expert_tokens`是MoE算子返回的设备张量，每个元素为本卡一个物理路由专家接收的token分配计数；top-k=6时一个有效token通常会计入6个专家。它衡量专家收到的工作，不是本DP的请求数。MegaMoE路径当前以group_list_type=1表示直接计数；累计格式的其他路径需先差分。

当前参考源码已有返回值和负载记录入口，无需增加新的MoE kernel。已启用真实EPLB且镜像支持时，可以临时打开`log_balancedness`与合适的`log_balancedness_interval`，获得avg_tokens/max_tokens/balancedness汇总。它不是逐层逐专家明细；未启用真实EPLB时单加日志字段通常不会采集。

保持原运行行为的定位方案是在现有返回路径加只观测采样，记录轮次关联、layer、EP、各物理专家计数及有效token信息，并按层比较rank总量最大／平均、单专家热点。计数应在设备侧累积，低频、事件完成后导出；不在每层使用`.cpu().tolist()`阻塞forward。保留有效掩码／dummy信息，本rank本地dummy也可能接收其他rank的真实专家工作，不能直接把该rank全部计数清零。

## Trace能说什么，不能说什么

P EngineCore数据在profiler窗口内取80条，不把日志中数小时前的其他压测混入。16个DP各自5步；Running均值1～1.2，waiting均值5～14.2；KV使用率均值约8.0%～18.2%，最少仍记录35648个free block。未见容量耗尽证据，精确token-budget配置仍需启动脚本确认。

8个请求的P生命周期以同一请求的首次API到达、首次waiting、首次进入running、最终P响应做差。日志工具原有含义可在本地`tools/trace/parse_logs.py`核对：“success add to seq groups”映射为“成功加入running队列”。这些样本只代表窗口内完成P响应的8个请求，不代表全256请求的无偏延迟分布。

P API收到请求→进入waiting前的2.367秒可以包含tokenization、IPC等，不认定全是tokenizer。进入running→P响应的25.712秒可以包含多chunk、调度及异步等待，不等于单次forward。P响应→释放KV的5.269秒不等于Store GET时间。D端没有配套trace，尚不能拆出真正KV接收、ready等待及首token输出。

P全worker共同完整采集窗口约9.17秒，D约5.51秒，交集约3.69秒。不同host的绝对时钟没有另行校准；P同host比较及请求内生命周期避免了该问题。

## 具体代码入口和要改什么

以下是**本地参考源码**，不是采集镜像SHA，不能据此声称运行镜像已经有某修复。

| 方向 | 参考入口 | 具体动作 |
|---|---|---|
| 专家统计／真实EPLB | MegaMoE返回expert_tokens、EPLB配置 | 利用已有输出和EPLB控制器收集真实负载；避免每层`.item()`触发同步。检查动态均衡是否启用、是否有部署调整，再比较专家重排。重复热点可能需要冗余副本，受内存及EP整除约束，不能只换个rank就解决 |
| 全域空轮 | EngineCore空轮逻辑、Ascend dummy | has_unfinished_requests和有ready工作不同。评估增加全局ready／inflight一致判断，所有DP一起省掉空模型执行；继续KV事件轮询，不能跳过未退休执行或通信轮次 |
| FULL图约束 | skip_attn约束 | 当前参考源码不允许FULL图直接skip_attn；不能推荐设置一个现成flag就删除dummy Attention |
| DP调度 | 请求分流器、每DP scheduler组batch；先补已有CPU seq_lens／num_computed_tokens／query计数 | 建立有效历史KV工作量估算，按预期执行成本和缓存亲和性分配；考虑刚到达请求与已长时间运行请求不同。不能无代价把带大量KV的运行请求搬家 |
| Metadata | prepare_attn／replay元数据构建；PCP通信调用保持顺序 | 同一build内复用相同query坐标／floor的CPU视图和派生数据；不同floor、后续submission分开。先测正确性与123ms Host时间减少多少，不把PCP1 producer-stream改动直接开到PCP4 |

真实EPLB和force EPLB不同。真实EPLB可以移动／复制专家并保留逻辑路由；force会改路由，用于上限实验，不应作为当前真实性能优化的默认方案。功能、开销与目标模型支持须核对实际镜像：[官方说明](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html)。此文档是最新文档，不能替代采集镜像的验证。

在前两项补齐真实计数后，拓扑实验可以具体这样设计，均是待验证方案：

| 实验 | 固定什么、修改什么 | 要回答的问题 |
|---|---|---|
| 缩小EP等待域 | 仍用64张P卡；对照当前一个DP16/PCP4/EP64域与两个独立DP8/PCP4/EP32服务域，各自保留16K预算 | 降低跨DP等待传播能否提高有效吞吐；先核对每rank专家权重翻倍后的内存、代理分流及KV connector映射。不能仅改EP参数就当作完成 |
| PCP／chunk对照 | 仍用64张P卡和EP64；PCP4/DP16/每DP16K与PCP2/DP32/每DP8K对照，全域单步query预算均262144 | 更细调度粒度能否缓和历史工作量差异；同时检查chunk变多、SWA replay和metadata重复成本，不预设一定变快 |
| 并发扫描 | 固定资源、数据和输出约束，依次64/128/256并发 | 找到同吞吐但排队更少的点；不能把限制排队得到的低TTFT解释为模型容量提升 |

这些实验必须以无profiler的客户端指标验收。现有日志的输入输出长度、请求组合不同，不能用旧A5或旧A3直接当作实验对照。

## 解析与来源

- 原始RAR：`vllm_profile_collect_20261216.rar`；SHA256 `cf157301e6dad75dd719a35de2b3dbea5dfe01c5e053130eab2e3f45baf355b7`。
- 采集记录：CANN 9.3.0.P257、torch_npu 2.10.0.post7、MRV2。具体镜像tag／源码SHA未提供，不能仅凭对话背景把运行版本写死为某个commit。
- Profiler：CPU+NPU、Level1、AI Core pipe metrics、with_modules=true、profile_memory=true、record_shapes=false、with_stack=false。CANN导出的Input Shapes仍可核对算子shape；profiling有开销，当前数字不是关闭profiler的最终基准。
- 离线解析：本机CANN 9.3.0工具中的msprof组件，官方torch_npu.profiler.analyse；解析环境torch 2.10.0+cpu／torch_npu 2.10.0.post4。采集与解析为同2.10系列但post版本不同，96份全部成功，原生TASK/CSV物理键及模块加法已核验。内存记录有不完整提示，不影响已核验的这些完整模型窗口；不据此提供内存峰值结论。
- 未运行模型、NPU workload或远程服务；没有把trace内容上传知识库。MindIE知识服务因本地systemd版本不支持而不可用，本报告采用原始任务、trace和本地源码证据。
- msprof位于`CANN-9.3.0/tools/profiler/bin/msprof`。仅在报告子进程内设置环境及兼容库名链接，不修改系统CANN安装。
- 生成的trace_view已无损压缩为trace_view.json.gz，原始输入包保持不变；无需为本报告携带所有几十GB的解析产物。
- 参考vllm-ascend SHA：`2f366edafaa2fca33b1f2c8617d9c072a3839503`；参考vLLM SHA：`de5288c690f70872de0bf3be58e6498661351c51`。二者均非采集源码证明。

后续真正比较优化收益时，保留相同请求清单与顺序、实际输入／输出长度、DP/TP/PCP/EP规模、chunk和并发、缓存预热状态、DSpark实际接受数及输出质量。每次只改一项，关闭profiler跑主指标，再取短profile解释变化。D端先采到稳定满载真实请求，否则B1样本只能用于定位，不能代表最大吞吐或与旧A5做受控性能比。

## 线上表格来源与重建

[P模块CSV](p_modules.csv) · [D模块CSV](d_modules.csv) · [逐层rank比较](p_layer_balance.csv) · [各轮MoE比较](p_moe_rank_comparison.csv) · [P调度与缓存](p_dp_load.csv) · [D活动分布](d_dp_activity.csv)。公开表中主机以节点别名标识；原始trace和逐worker数据库保留在本地。

HTML由`build.py`读取本目录Markdown与`module_times.json`生成；依赖`markdown-it-py`。先运行`python build.py`，再核对各模块、分段总和及相对链接。此构建仅渲染本次已核验的分析结果，不重新解析原始NPU数据。
