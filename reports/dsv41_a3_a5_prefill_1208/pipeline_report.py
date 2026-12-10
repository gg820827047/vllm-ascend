"""Render the current P pipeline audit without changing model-module budgets."""

# ruff: noqa: E501
from __future__ import annotations

import gzip
import json
from pathlib import Path


def render_pipeline(here: Path) -> str:
    """Keep cohort differences, critical waits and the four definitions visible."""
    data = json.loads(gzip.decompress((here / "pipeline_analysis.json.gz").read_bytes()))
    a = data["a3"]["summary"]
    b = data["a5"]["summary"]
    host = data["a3_host"]["summary"]
    trans = host["transitions"]
    prep = host["prep"]
    real = b["real_full"]
    src = data["proofs"]["source_references"]
    return f"""
<section id="pipeline"><h2>step内外空档：A3 0.34与旧A5</h2>
<p class="small">新增：<a href="../dsv41_a3_prefill_load_sync_1210/report.html">12月10日同步load实验与最新保存等待分析</a>；本节保留12月8日对照及四项概念。</p>
<p><b>A3本轮仍暴露两条框架路径：step间等KV Store保存，step内首层前等DP同步和metadata准备。</b>这里使用12月8日的A3 0.34／MRV2，绝不是旧A3 0.32；A5为旧MRV1版本（用户记为0.27，精确采集SHA未知）。较新的版本仍可能有暴露等待，不能单凭版本号判断流水是否连续。</p>
<div class="scroll"><table><tr><th>检查项／同一卡上统计</th><th>A3 0.34</th><th>旧A5</th><th>如何理解</th></tr>
<tr><td>① step边界间隔均值</td><td>{a["transitions"]["signed_gap_ms"]["mean"]:.2f} ms<br>范围20.34～80.83</td><td>{b["transitions"]["signed_gap_ms"]["mean"]:.2f} ms<br>范围0.01～44.69</td><td>上一step最后任务结束→下一step首任务开始，尚未扣后台任务。</td></tr>
<tr><td>② 边界内全流均无任务</td><td>{a["transitions"]["no_task_ms"]["mean"]:.2f} ms</td><td>{b["transitions"]["no_task_ms"]["mean"]:.2f} ms</td><td>查看所有采集到的stream；后台传输能填一小部分，边界内均未见计算核。</td></tr>
<tr><td>③ 真实step内部：本step任务未覆盖</td><td>{a["per_step_full"]["own_gap_ms"]["mean"]:.2f} ms</td><td>{real["own_gap_ms"]["mean"]:.2f} ms<br>中位数{real["own_gap_ms"]["median"]:.2f} ms</td><td>在本step首末任务之间，将它所有stream合并后，仍未被它覆盖的时间。</td></tr>
<tr><td>④ 内部空档被其他step填充／仍全流无任务</td><td>其他step：0<br>仍无任务：{a["per_step_full"]["no_captured_task_ms"]["mean"]:.2f} ms</td><td>其他step：0<br>仍无任务：{real["no_task_ms"]["mean"]:.2f} ms</td><td>后台或未归属活动另计。两轮均未发现相邻已识别step填上内部空档。</td></tr>
</table></div>
<p class="small">A3：32DP、160个real step、128个边界；为连续性核对保留了1个B2，模块主表仍是159个B1。A5：8DP、24个real和26个dummy、42个边界；③④仅用24个real。A5真实query从199到24512不等，KV历史也未对齐；这些均值描述各自采集，不是控制变量的版本性能比。</p>
<p><b>A5并非整轮没有空档。</b>24个real中15个内部全流无任务少于1ms，中位{real["no_task_ms"]["median"]:.2f}ms；少数Host下发很慢的step拉高均值。此前模块表所用DP0／step2为0.15ms，只代表该样本。仅看real→real边界，A5为3.15ms（8次，其中7次约0.01～0.02ms、1次25.12ms）；A3的128次均为real→real。</p>
<details><summary>四项的定义、例子和async scheduling的关系</summary>
<ol><li><b>边界间隔：</b>一个step是一个DP worker的一次执行，可只处理一个请求的一个chunk。A最后任务100ms结束，B首任务130ms开始，①就是30ms。它不等于整卡空闲，后台任务可能在运行。</li>
<li><b>全流均无任务：</b>在上面30ms内，若后台任务覆盖3ms，②就是27ms。不同stream同时运行的时间取并集，不能相加。②是①的一部分，不能再把①②相加。</li>
<li><b>step内部未覆盖：</b>A自身任务覆盖0～10、20～30、40～50ms，窗口50ms，③为20ms。若stream47没任务但stream39上A仍在运行，那段不算空档。表内“本step任务未覆盖间隔”是时间差，不是某个算子。</li>
<li><b>其他step能否填洞：</b>若A的10ms洞里，B运行6ms，则只剩4ms；再分别检查后台活动。本轮A3的85.66ms中其他step填充0，后台或未归属活动约0.025ms，仍无任务85.63ms。它们是③的拆分，不能当额外开销累加。</li></ol>
<p>async scheduling允许Host提前处理下一步；不保证下一步的Device任务已就绪。A3下一次Runner平均提前857.48ms进入，却被保存依赖挡住。全段任务驻留覆盖率A3为{a["any_task_coverage_pct"]:.2f}%、A5为{b["any_task_coverage_pct"]:.2f}%；这不是AI Core利用率，MegaMoE等任务内部仍可能等通信。结论限定为profiling任务表覆盖的活动。</p></details>
<h3>A3差在哪：已能落到调用链</h3>
<div class="scroll"><table><tr><th>位置</th><th>本轮实测</th><th>已确认的路径</th><th>具体优化方向</th></tr>
<tr><td>step间</td><td>边界30.62ms中，主线程等保存与其重叠{trans["save_wait_boundary_overlap_ms"]["mean"]:.2f}ms，占94.83%</td><td>V2 execute_model → MultiConnector.handle_preemptions → AscendStoreConnector → wait_for_previous_save → Event.wait</td><td>边界中28.21ms对应Store put；将无KV副作用的CPU准备提前。若继续缩小保存栅栏，必须保留待保存block的引用，按冲突block等待，不能直接删wait。</td></tr>
<tr><td>step内首层前：DP padding同步</td><td>与任务空档重叠{prep["dp_padding_overlap_prep_gap_ms"]["mean"]:.2f}ms</td><td>dispatch_cg_and_sync_dp → sync_cudagraph_and_dp_padding → cpu_all_reduce_／Gloo等待</td><td>对齐各DP保存完成、同步进入／退出，找到最晚者。优化其上游保存或准备；不能把32个rank的等待相加为收益。</td></tr>
<tr><td>step内首层前：Attention／replay准备</td><td>与任务空档重叠{prep["attention_metadata_overlap_prep_gap_ms"]["mean"]:.2f}ms</td><td>prepare_attn → build_attn_metadata；decoder_replay_state.prepare → DP协调／compact metadata</td><td>继续做同batch派生数组复用、有效范围复用及producer顺序；保留不同replay floor隔离、首消费者wait和退休join。旧21→2次repeat问题不重复修。</td></tr>
</table></div>
<p class="small">上表首层前两项可与输入准备1.80ms、其余3.71ms相加，得到85.09ms的首层前任务空档。Attention／replay的47.67ms内又包含目标metadata 9.58ms、compact metadata 22.48ms、replay DP协调13.62ms及少量其他时间，不能重复累计。这里只计算Host scope与Device任务空档的交集，不把完整Host函数墙钟当作Device空闲。</p>
<details><summary>保存为什么会挡住下一步；源码与时间证据</summary>
<p>0.34固定参考中，wait_for_save在当前NPU stream记录事件，再把请求和批次完成标记放进保存队列；后台线程等设备就绪、执行保存，处理完该批次后设置done。下一步入口的handle_preemptions等待done，目的是阻止尚在保存的KV block被复用／清零。函数名带preemptions不代表这一步真的发生了抢占。若下一步确实要覆盖同一SWA槽位，即使改成按block等待也不能跳过；需要快照／双缓冲时，还要测额外拷贝和内存成本。</p>
<p>DP0／step0→1：下一Runner提前786.64ms进入；主线程wait持续810.89ms，其中24.27ms落在上一步Device结束之后；边界总共25.68ms。全128次平均wait为886.49ms，但大部分与上一步Device计算重叠，不能说每步空闲886ms。全128次边界中，Mooncake后端put平均占28.21ms，其中batch_put_from_multi_buffers为28.11ms（嵌套，不能再相加）；DP0该次put为23.41ms。这说明栅栏后确有保存操作未完成，并非全是Python框架开销。PUT内部的CPU、通信与等待还不能继续分开。29.03ms也不是已验证可回收收益，优化后可能暴露其他DP依赖。</p>
<p>保存线程和异步输出线程上的长SynchronizeEvent是后台等待；主执行线程这里等的是CPU Event。根据TID和Python栈区分，未把所有同步API都算成主线程阻塞。</p>
<p><a href="{src[0]["url"]}">V2入口保护</a> · <a href="{src[1]["url"]}">Store栅栏目的</a> · <a href="{src[2]["url"]}">等待批次done</a> · <a href="{src[3]["url"]}">记录设备事件并入队</a> · <a href="{src[4]["url"]}">保存队列及完成标记</a>。这些是固定0.34参考，不冒充采集SHA；当前本地11月3日源码没有这个同名函数，运行证据来自这轮0.34抓到的真实调用栈。</p></details>
<details><summary>A5的空档具体在哪里；哪些原因还没证实</summary>
<p><b>step间：</b>A5的real→dummy平均19.85ms，dummy→real约0.018ms，dummy→dummy平均2.39ms。最大44.69ms发生在DP1／real→dummy，下一dummy的Host入口已比前一步Device结束晚42.99ms；这段首先应查EngineCore到worker的调度／RPC就绪，不能归罪于慢Device算子。trace未见A3同名的wait_for_previous_save，不能据此断言A5不存在任何保存等待。</p>
<p><b>step内：</b>DP0第一个real的一处15.25ms空档，前后为Index（stream61／task5473338／connection30128）和Range（task5473339／connection30134），同期Host在_private_circle_attention → _get_cached_win_indices → _get_window_topk_idxs／Tensor.to。DP2小query562的step内部累计362.30ms空档，由2450个间隔构成，71个超过1ms，最长14.73ms；同期可见metadata生成和unsqueeze／where／empty等Host调用迟迟未完成。不是一个362ms的大算子。</p>
<p>这些说明旧A5也有Host准备／提交不足，不能一概归为A3或新版本专有问题。CPU调度、GIL竞争、分配、首次构建及profiler扰动尚未区分；下一轮用同负载的低开销采集配合CPU调度证据确认。不能凭一个慢view／unsqueeze就宣布框架算法有bug。</p></details>
<p><b>实施顺序：</b>① Store保存尾部与栅栏粒度；② 首层前metadata复用及producer依赖，并追DP同步最后到达者；③ Indexer负载／Engram重叠。先做正确性受保护的框架改动，再考虑兼容融合与内核改写。</p>
<p class="small"><a href="pipeline_transitions.csv">170个边界逐项数据</a> · <a href="pipeline_analysis.json.gz">全部统计与每DP明细</a> · <a href="pipeline_proofs.json">调用栈／任务ID／源码证据</a> · <a href="pipeline_audit/README.md">口径、只读脚本与复核</a> · <a href="pipeline_validation.json">专项校验</a></p>
</section>
"""
