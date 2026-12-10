#!/usr/bin/env python3
"""Build a concise, scoped comparison of the 0.34 synchronous-load capture."""

# ruff: noqa: E501
from __future__ import annotations

import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    """Compare only common workers and retain the no-GET limitation prominently."""
    data = json.loads(gzip.decompress((HERE / "evidence.json.gz").read_bytes()))
    old = data["comparison"]["cohorts"]["previous_034"]["b1"]
    new = data["comparison"]["cohorts"]["load_sync_034"]["b1"]
    labels = [
        ("step边界间隔", "boundary_ms"),
        ("边界内全流无任务", "boundary_no_task_ms"),
        ("边界与保存等待重叠", "save_wait_boundary_ms"),
        ("边界与Store PUT重叠", "put_boundary_ms"),
        ("step内部全流无任务", "inside_no_task_ms"),
    ]
    rows = "".join(
        f"<tr><td>{label}</td><td>{old[key]['mean']:.2f}</td><td>{new[key]['mean']:.2f}</td><td>{new[key]['mean'] - old[key]['mean']:+.2f}</td></tr>"
        for label, key in labels
    )
    phases = [
        ("首层前", "before_layers"),
        ("第0～19层", "layers_0_19"),
        ("第20～39层", "layers_20_39"),
        ("40层后", "after_layers"),
        ("完整Device窗口", "full"),
    ]
    phase_rows = "".join(
        f"<tr><td>{label}</td><td>{old['windows'][key]['mean']:.2f}</td><td>{new['windows'][key]['mean']:.2f}</td><td>{new['windows'][key]['mean'] - old['windows'][key]['mean']:+.2f}</td></tr>"
        for label, key in phases
    )
    arrival_rows = "".join(
        f"<tr><td>{r['step']}</td><td>{r['save_wait_end_span_ms']:.2f}</td><td>{r['sync_entry_span_ms']:.2f}</td><td>{r['sync_exit_span_ms']:.2f}</td></tr>"
        for r in data["arrivals"]["summary"]
        if r["step"]
    )
    summary = dict(
        date=data["date"],
        verdict="No observed improvement; captured steps have no backend GET, so this is not a test of actual synchronous external KV loading",
        common_dps=data["comparison"]["common_dps"],
        cohorts=data["comparison"]["cohorts"],
        load=data["load"]["summary"],
        arrivals=data["arrivals"]["summary"],
        inputs=data["inputs"],
    )
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    for cohort in [old, new]:
        assert (
            abs(sum(cohort["windows"][key]["mean"] for _, key in phases[:-1]) - cohort["windows"]["full"]["mean"])
            < 1e-6
        )
    body = f"""<h1>P侧同步load实验：step间空档有没有减少</h1>
<nav><a href="../llm_service_optimization/index.html">优化主页</a><a href="#result">对比结果</a><a href="#cause">实际调用路径</a><a href="#next">下一步</a><a href="../dsv41_a3_a5_prefill_1208/report.html#pipeline">上一轮A3／A5说明</a></nav>
<section id="result"><h2>结论：本轮没有看到step间收益</h2><p><b>同为A3 0.34、fused mode 3。同步load配置已设置，但150个可分析step未见后端GET；上一轮定位到的保存等待仍在。</b>不能把本轮变化解释成同步load使性能下降，因为没有采到真正的同步读，历史KV长度和请求阶段也未严格对齐。</p>
<div class="scroll"><table><tr><th>平均耗时，ms</th><th>上一轮0.34</th><th>本轮load_async=false</th><th>变化</th></tr>{rows}</table></div>
<p class="small">取两轮共同的30个DP（排除DP18／19）。step内部表用B1、主query12288、尾query128：旧149步／新122步；step边界进一步要求前后均满足该条件：旧119次／新83次。表中保存等待、PUT是边界内部的交集，互相包含，不能相加。全样本120个边界的间隔则为30.75→35.92ms，全流无任务29.75→34.87ms。</p>
<details><summary>前后20层与完整Device窗口</summary><div class="scroll"><table><tr><th>阶段，ms</th><th>上一轮0.34</th><th>本轮</th><th>变化</th></tr>{phase_rows}</table></div><p>四段之和等于完整Device窗口，显示值可能有0.01ms舍入差。两轮同为12K query不代表相同历史KV；这里只记录跨采集现象，不把模型区间变化归因于load开关。</p></details></section>
<section id="cause"><h2>为什么改load没有消除save等待</h2>
<p>本轮32个启动配置均为<code>load_async=False</code>，同时保留<code>async_scheduling=True</code>、DP32／TP1、fused3、force EPLB、token budget12288、max-num-seqs16，且本地prefix caching关闭。这里改的是Store的读路径；保存仍然由<code>wait_for_save → 保存线程 → PUT → 批次done</code>完成，下一步入口仍会等待<code>wait_for_previous_save</code>。</p>
<p><b>真正的load没有出现在采集窗口：</b>30个完整DP共150步，Store start_load_kv全部发生在主模型Host forward返回后，平均0.0246ms、最大0.0813ms；未见Mooncake Store backend get／batch_get调用。DP0第2步的load仅0.0201ms，在forward Host返回后约4.05ms才调用。因此这些step走的是没有实际KV读的延迟调用，不能说它们已在forward前等完同步加载。</p>
<p>固定0.34参考中，pool_worker.start_load_kv会跳过没有load_spec／can_load为false的请求；只有构造出待取key才调用backend get。对真正命中外部KV的请求，同步配置才会走实际读取；上轮共同30DP的采集窗口也未见Store backend GET，因此这两份数据都不能评价真实同步／异步读的收益。</p>
<details><summary>源码、日志和采集边界</summary><p><a href="https://github.com/vllm-project/vllm-ascend/blob/852d739ceb2ca83982bce2dddd9751fe5fe3d1c5/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1566">start_load_kv的跳过／同步get路径</a> · <a href="https://github.com/vllm-project/vllm-ascend/blob/852d739ceb2ca83982bce2dddd9751fe5fe3d1c5/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1731">保存事件与入队</a> · <a href="https://github.com/vllm-project/vllm-ascend/blob/852d739ceb2ca83982bce2dddd9751fe5fe3d1c5/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L409">下一步保存栅栏</a>。这些是实现参考，不冒充采集镜像SHA；实际路径以本轮Python栈为准。</p><p>两份日志各有16个rank，配置均在约第209行起。采集附近08:43:20～08:43:43共86条吞吐记录，84条外部前缀命中率为0%，另两条为累计20%／16.7%；累计指标不证明当前step发生GET。多数Running=1、Waiting约8～9，12K长prefill能吃满token预算，max-num-seqs16不保证同时运行16条。</p><p>原包保留本地。DP18处理数据库缺少目标模型Host scope，DP19没有处理后的数据库，不能强行归属；两轮对比同时排除它们。两轮CANN均9.3.0.P257、torch_npu均2.10.0.post7，with_modules和profile_memory均开启。日志还有profiling线程注册错误及daemon不能自动解析提示；不能把这些提示直接当成MoE／服务故障，也不能承诺采集零扰动。</p></details></section>
<section><h2>DP同步等待的上游也更清楚了</h2><p>后四轮可见30个DP的保存等待结束相差30.83～79.19ms，进入padding同步相差30.65～79.14ms，而同步退出仅相差0.30～0.46ms。保存退出到同步入口平均只有3.28～4.09ms：到达差主要在保存完成之前已形成，应先追保存完成最晚的线程，而不是先改Gloo本身。</p><div class="scroll"><table><tr><th>轮次</th><th>保存等待结束跨度，ms</th><th>同步进入跨度，ms</th><th>同步退出跨度，ms</th></tr>{arrival_rows}</table></div><p class="small">这些是30个可见rank的跨度，DP18／19不完整，不能宣布找到了EP32全组最后到达者。对应轮次第0层Mega结束跨度0.21～0.41ms，支持相同轮次关联；也不能据此判定物理慢卡。</p></section>
<section id="next"><h2>下一步具体做什么</h2><ol>
<li><b>先隔离Store保存，再设计重叠。</b>若压测只需要P→D直传、允许不测外部缓存复用，可做一次仅保留MooncakeHybridConnector、去掉AscendStoreConnector的单因素隔离；这会改变缓存功能，不是等价生产优化。必须保留Store时，继续在wait_for_save／保存线程／wait_for_previous_save处对齐设备就绪、各组PUT、批次done及实际block复用；把无KV副作用的CPU准备提前，按冲突block保留引用并等待。不得直接删除栅栏；同一SWA槽仍需等或引入快照／双缓冲并计入拷贝成本。</li>
<li><b>metadata复用继续做，但先处理同步最后到达者。</b>B1首层前空档里，padding同步交集31.97→43.37ms，Attention/replay准备47.80→43.08ms；metadata Host本身60.24→55.55ms，反而稍短。仍有619个准备任务／步，优先复用同batch query／seq派生数组和有效范围，保持replay floor隔离与producer／消费者事件依赖。</li>
<li><b>验收Engram查表多流。</b>本轮B1查表均值9.79ms，与同step其他任务重叠0；Gate融合核已存在。优先核对multistream_engram_overlap及V2 producer接线、首消费者wait和退休join，不重复迁移Gate；9.79ms是驻留预算，收益须完整step验证。</li>
</ol><p>本轮把load改同步没有切中保存栅栏。下一轮若专门测同步／异步读，应先预热Store并确认worker出现真实backend GET，再固定历史KV、请求阶段和采集选项做A/B；不要只确认配置里load_async的布尔值。</p></section>
<details><summary>统计数据与复核</summary><p><a href="summary.json">对比摘要</a> · <a href="transitions.csv">240个边界明细</a> · <a href="evidence.json.gz">每步／调用栈／配置证据</a> · <a href="validation.json">校验结果</a>。来源为用户提供的两个1210压缩包及两份日志；输入SHA列在摘要中。数值与调用时序校验完成，没有修改服务运行代码或做NPU优化实测。</p></details>"""
    css = "body{max-width:1120px;margin:auto;padding:24px;background:#f4f7fa;color:#183344;font:15px/1.75 system-ui,sans-serif}h1{font-size:29px}h2{font-size:21px}section,details{background:white;border:1px solid #d9e3eb;border-radius:10px;padding:20px;margin:20px 0}nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#146780}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:9px;border-bottom:1px solid #d9e3eb;text-align:left}th{background:#eaf2f7}.scroll{overflow:auto}.small{font-size:12px;color:#526b7c}summary{cursor:pointer}code{overflow-wrap:anywhere}li{margin:12px 0}a:focus-visible,summary:focus-visible{outline:3px solid #d39731}@media(max-width:600px){body{padding:12px}section,details{padding:13px}h1{font-size:25px}table{min-width:560px}}"
    (HERE / "report.html").write_text(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>P侧0.34同步load实验与step空档</title><style>{css}</style><body>{body}</body></html>'
    )
    print("Built synchronous-load report: common 30DP, 150 steps, matched B1 boundaries 119/83")


if __name__ == "__main__":
    main()
