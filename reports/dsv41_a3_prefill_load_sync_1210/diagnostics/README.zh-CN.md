# 0.34 P侧：KV保存与DP同步诊断补丁

这是诊断补丁，默认关闭；没有修复保存等待，也没有宣称性能收益。目标是本次0.34／MRV2／TP1／PCP1、整块AscendStore＋Mooncake、eager的P侧。固定参考基线为`852d739ceb2ca83982bce2dddd9751fe5fe3d1c5`，不是用户采集镜像的精确SHA。

## 1. 应用和启用

在两台P的容器中，先记录Ascend及Core版本，然后校验补丁。使用实际运行源码目录；此前栈为`/vllm-workspace/vllm-ascend`。

```bash
git -C /vllm-workspace/vllm-ascend rev-parse HEAD
git -C /vllm-workspace/vllm rev-parse HEAD
cd /vllm-workspace/vllm-ascend
git apply --check /path/to/kv-pipeline-034.patch
git apply /path/to/kv-pipeline-034.patch
```

有冲突就保留`--check`输出，不要强制覆盖或重置运行分支。补丁仅改Python，不改csrc／CANN算子，不需要重编whl；需要重启两台P服务，让新Worker加载修改。若实际导入的是site-packages里的wheel，先核对运行源码路径，改另一个checkout不会生效。

将下面字段**合并进原有additional-config**，保留fused3、EPLB等原配置：

```json
{
  "kv_pipeline_diagnostics": {
    "output_dir": "/tmp/p-kv-diag",
    "max_events": 20000
  }
}
```

服务Ready后，两台P分别执行：

```bash
mkdir -p /tmp/p-kv-diag
touch /tmp/p-kv-diag/ENABLE
```

然后开始同一轮压测。先跑20～30秒，保持当前load_async、并发、输入长度、路由等不变；第一轮可不打开Torch profiler。记录额外的CPU线程和日志开销仍可能扰动Host，建议与诊断关闭时对照，不承诺零开销。

采20～30秒后，两台分别移除标记并打包；保留服务运行，让已开始的scope和后台写入退出，不必等整轮长请求结束：

```bash
rm /tmp/p-kv-diag/ENABLE
sleep 2
tar -czf /tmp/p-kv-diag.tar.gz -C /tmp/p-kv-diag .
```

两台包分别命名，避免覆盖。目录可以每轮换一个；不要混入旧轮次JSONL。
采集首尾可能截到跨窗口的保存批次，汇总会标出不完整项；只比较链路完整的中间批次，不把窗口截断当成保存故障。

## 2. 需要回传什么

- 两台P各自的JSONL包，覆盖DP0～31的scheduler和worker。新补丁不依赖每个rank导出完整Torch profiler。
- 两台启动日志，以及上面的两个git SHA；有本轮代码diff也一起保留。
- 同一轮压测的输入长度、并发和大致起止时间；不需要上传prompt内容。

可在有源码的机器离线汇总，无需NPU：

```bash
python3 tools/diagnostics/summarize_kv_pipeline.py \
  /path/to/unpacked-p10 /path/to/unpacked-p11 \
  --output /tmp/kv-pipeline-summary
```

输出：

| 文件 | 用途 |
| --- | --- |
| `executions.csv` | 每个本地执行的保存等待、padding同步、metadata与replay同步；不要把嵌套项相加。 |
| `batches.csv` | 保存代次：从哪步入队、哪步等待、PUT耗时和字节数、PUT后收尾及signal→主线程返回。 |
| `jobs.csv` | 单个保存请求在队列里的等待、原有设备event等待、PUT量与耗时。 |
| `transfers.csv` | 实际backend GET／PUT入口、返回状态、字节数和KV组；不是按Device算子名猜测。 |
| `lookups.csv`、`loads.csv` | 外部命中长度、需要分配长度，以及Worker的can_load／本地及外部cached长度。 |
| `padding_status.json` | 原有CPU all-reduce的输入／结果、成员和进出时间，辅助核对同一轮。 |
| `summary.json` | 区分只有启动文件的DP、真正采到执行的DP（active_worker_dp）及有padding记录的DP；另报丢记录／截断span。有丢失时不能把缺少记录解释成没有调用。 |

## 3. 如何读结果

先找保存完成最晚的可见rank，再沿`save_batch_enqueue → save_request → save_event_wait → backend_put → save_batch_signal → save_fence_wait结束 → cpu_all_reduce`看差异在哪形成。

- 队列等待长：查保存线程积压或CPU调度。
- 原有event等待长：数据尚未就绪；不是网络PUT本身慢。
- 相同组／相近字节数的PUT仍明显不同：查后端、CPU、网络；不同字节数时先按工作量比较。
- 最后PUT结束到批次signal长：查KV事件／收尾和线程调度。
- signal到主线程返回长：检查CPU唤醒调度。只有主线程确实跨过signal等待时才计算该列，已经done的快速返回不拿来解释唤醒。

`cpu_all_reduce`是padding状态协调；`replay_dp_sync`是另一处replay协调。两者分别记录，且replay同步已包含在metadata父scope中。

不要将约900ms的Host保存等待直接算成Device空档，大部分可能与上一轮计算重叠。要定量核实Device空档和优化收益，再补同条件的小段profiling。不同机器的wall clock需校准，不能仅按本地execution编号对齐全组collective。

## 4. 边界、开销和回滚

- 不新增`Event.synchronize`、`torch.npu.synchronize`或collective；只包围已有调用，返回值和异常继续透传。
- CPU all-reduce只记录小CPU tensor，绝不对NPU tensor执行`.tolist()`、`.cpu()`或`.item()`。
- 宏观阶段记录，不逐层打印。有上限的非阻塞队列由后台线程写JSONL；满队列／达到预算会丢记录并报告，不阻塞Worker等日志。
- 请求ID哈希化，不记录token IDs、prompt、缓存keys或HBM地址。
- 当前没有NPU正确性／性能实测。已有CPU测试检查调用透传、FIFO、配置、采集开关及无新增设备同步。
- 临时诊断结束后删除additional-config中的`kv_pipeline_diagnostics`并重启P；需要完全回滚时在停服后执行`git apply -R /path/to/kv-pipeline-034.patch`。

补丁中的CPU协调包装是临时诊断接线，完成保存尾部定位后应移除；不是更换Gloo/HCCL算法，也不是删除KV安全栅栏。
