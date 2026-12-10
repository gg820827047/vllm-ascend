#!/usr/bin/env python3
"""Derive additive 1208 P tables and render a concise report."""

# ruff: noqa: E501
from __future__ import annotations

import collections
import csv
import gzip
import html
import json
import statistics
from pathlib import Path

from pipeline_report import render_pipeline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = Path("/tmp/dsv41-p1208/analysis_cache")
GROUPS = [
    ("MegaMoE（含共享专家）", ["MoE-Fused"]),
    ("Attention 核心", ["Attn-Core"]),
    ("Attention 投影", ["Attn-Proj"]),
    ("HC 隐藏状态混合", ["MHC/HC"]),
    ("Indexer 历史筛选", ["Indexer/DSA"]),
    ("Engram 计算", ["Engram"]),
    ("KV 压缩／RoPE／写回", ["KV/RoPE"]),
    ("Norm／量化", ["Norm/Quant"]),
    ("MoE 路由与边界", ["MoE-Gate", "MoE-Boundary/TP"]),
    ("Engram 查表", ["Engram-Lookup"]),
    ("输入与 Attention 元数据", ["Device-Metadata"]),
    ("DSpark 上下文准备／草稿", ["Draft-Context", "DSpark-Draft"]),
    ("主模型输出与采样", ["Sampling/Head"]),
    ("Embedding", ["Embedding"]),
    (
        "其他布局与边界",
        ["Layout/Boundary", "MoE-SharedExpert", "MoE-RoutedExpert", "MoE-Dispatch/Combine", "Unresolved"],
    ),
    ("跨模块重叠（只计一次）", ["Cross-module overlap"]),
    ("本 step 任务未覆盖间隔", ["Task gap"]),
]


def read(p):
    b = p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix == ".gz" else b)


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n")


def csvfile(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fmt(v):
    return f"{v:,.2f}"


def upgrade_tables(data):
    """Keep the two layer segments readable with one consistent column order."""
    header = "<tr><th>模块</th><th>A3 0.32</th><th>A3 0.34</th><th>变化 34−32</th><th>A5</th></tr>"
    sections = []
    for title, name in [("第0～19层", "layers_0_19"), ("第20～39层", "layers_20_39")]:
        rows = []
        for row in data["tables"][name]:
            if max(row["a3_032_ms"], row["a3_034_ms"], row["a5_ms"]) < 0.01:
                continue
            rows.append(
                f"<tr><td>{html.escape(row['module'])}</td><td>{fmt(row['a3_032_ms'])}</td>"
                f"<td>{fmt(row['a3_034_ms'])}</td><td>{row['change_ms']:+,.2f}</td><td>{fmt(row['a5_ms'])}</td></tr>"
            )
        total = next(row for row in data["phases"] if row["window"] == name)
        rows.append(
            f'<tr class="total"><td>合计</td><td>{fmt(total["a3_032_ms"])}</td>'
            f"<td>{fmt(total['a3_034_ms'])}</td><td>{total['change_ms']:+,.2f}</td><td>{fmt(total['a5_ms'])}</td></tr>"
        )
        sections.append(f'<h3>{title}</h3><div class="scroll"><table>{header}{"".join(rows)}</table></div>')
    sensitivity = "".join(
        f"<tr><td>{html.escape(row['label'])}</td><td>{row['count']}</td>"
        f"<td>{fmt(row['moe_experts_ms'])}</td><td>{fmt(row['moe_with_routing_ms'])}</td></tr>"
        for row in data["same_dp_sensitivity"]
    )
    sections.append(
        "<details><summary>同DP复核与旧样本长停留的影响</summary><p>主表保持此前样本：旧版DP0六步、新版32DP共159步；"
        "旧step3长停留保留在主表。下表另外固定DP0、只看前20层，显示单列长停留后的变化，不能将主表差额全算作融合收益。</p>"
        '<div class="scroll"><table><tr><th>样本</th><th>步数</th><th>MoE专家合计</th><th>再加路由与边界</th></tr>'
        f"{sensitivity}</table></div><p>两版CANN分别为9.2.1／9.3.0.P257；框架也有变化。只有固定镜像、输入与拓扑，"
        "单独切mode2／mode3，才能量化共享融合的净收益。</p></details>"
    )
    return "".join(sections)


def main():
    """Build additive interval tables and keep source and capture limits visible."""
    data = read(HERE / "analysis.json.gz")
    allrows = [r for w in data["a3"] for r in w["steps"]]
    a = [
        r
        for r in allrows
        if not r["dummy"]
        and r["requests"] == 1
        and r["hc_query"]["0"] == [12288, 12288]
        and r["hc_query"]["21"] == [128, 128]
    ]
    b = data["a5"]
    assert len(allrows) == 160 and len(a) == 159 and len(data["a3"]) == 32
    assert all(r["force_eplb_scope_calls"] == 40 and r["independent_shared_compute"] == 0 for r in allrows)
    phase_names = [
        ("40层之前", "before_layers"),
        ("第0～19层", "layers_0_19"),
        ("第20～39层", "layers_20_39"),
        ("40层之后", "after_layers"),
        ("完整 Device 窗口", "full"),
    ]
    phases = []
    tables = {}
    checks = 0
    for label, n in phase_names + [
        ("第20层", "layer_20"),
        ("第21～39层", "layers_21_39"),
        ("40层合计", "target_layers"),
    ]:
        av = statistics.mean(r["windows"][n]["wall_ms"] for r in a)
        bv = b["windows"][n]["wall_ms"]
        phases.append(dict(label=label, window=n, a3_ms=av, a5_ms=bv, delta_ms=av - bv))
        rows = []
        for title, keys in GROUPS:
            aa = statistics.mean(sum(r["windows"][n]["ms"].get(k, 0) for k in keys) for r in a)
            bb = sum(b["budgets"][n]["ms"].get(k, 0) for k in keys)
            rows.append(dict(module=title, a3_ms=aa, a5_ms=bb, delta_ms=aa - bb))
        assert abs(sum(r["a3_ms"] for r in rows) - av) < 1e-6
        assert abs(sum(r["a5_ms"] for r in rows) - bv) < 1e-6
        tables[n] = rows
        checks += 2
    for r in allrows:
        for w in r["windows"].values():
            assert abs(sum(w["ms"].values()) - w["wall_ms"]) < 1e-6
            checks += 1
    ranks = []
    for step in range(5):
        rr = [r for r in allrows if r["step"] == step]
        assert len(rr) == 32
        for i in range(40):
            ls = [r["layers"][i] for r in rr]
            ranks.append(
                dict(
                    round=step,
                    layer=i,
                    start_spread_ms=(max(r["mega_start_ns"] for r in ls) - min(r["mega_start_ns"] for r in ls)) / 1e6,
                    end_spread_ms=(max(r["mega_end_ns"] for r in ls) - min(r["mega_end_ns"] for r in ls)) / 1e6,
                    mega_min_ms=min(r["mega_ms"] for r in ls),
                    mega_max_ms=max(r["mega_ms"] for r in ls),
                    indexer_min_ms=min(r["indexer_ms"] for r in ls),
                    indexer_max_ms=max(r["indexer_ms"] for r in ls),
                )
            )
        assert ranks[-40]["end_spread_ms"] < 2, ("round alignment", step)
        if step < 4:
            assert max(r["layers"][0]["mega_end_ns"] for r in rr) < min(
                r["layers"][0]["mega_start_ns"] for r in allrows if r["step"] == step + 1
            )
    csvfile(HERE / "phase_comparison.csv", phases)
    csvfile(HERE / "module_comparison.csv", [dict(window=n, **r) for n, rs in tables.items() for r in rs])
    csvfile(HERE / "rank_rounds.csv", ranks)
    csvfile(
        HERE / "step_summary.csv",
        [
            dict(
                dp=r["dp"],
                step=r["step"],
                requests=r["requests"],
                query=r["hc_query"]["0"][0],
                tail_query=r["hc_query"]["21"][0],
                full_ms=r["windows"]["full"]["wall_ms"],
                before_ms=r["windows"]["before_layers"]["wall_ms"],
                front_ms=r["windows"]["layers_0_19"]["wall_ms"],
                rear_ms=r["windows"]["layers_20_39"]["wall_ms"],
                after_ms=r["windows"]["after_layers"]["wall_ms"],
                prepare_attn_host_ms=r["prep"]["prepare_attn_host_ms"],
                gloo_ms=r["prep"]["gloo_ms"],
            )
            for r in allrows
        ],
    )
    proofs = []
    prep_families = collections.defaultdict(list)
    fusion_counts = collections.Counter()
    context_times = []
    for r in allrows:
        tasks = read(CACHE / f"dp{r['dp']}_step{r['step']}.json.gz")["tasks"]
        for t in tasks:
            if (
                t["type"] in ["MegaMoe", "HcPre", "_prepare_prefill_inputs_kernel", "_engram_gate_a3_kernel"]
                or "LightningIndex" in t["type"]
            ):
                proofs.append(
                    dict(
                        dp=r["dp"],
                        step=r["step"],
                        layer=t["layer"],
                        type=t["type"],
                        start_ns=t["s"],
                        end_ns=t["e"],
                        stream=t["stream"],
                        task=t["task"],
                        connection=t["connection"],
                        csv_line=t["csv_line"],
                        shape=t["shape"],
                        dtype=t["dtype"],
                    )
                )
            if t["phase"] == "worker_prepare":
                prep_families[t["type"]].append((r["dp"], r["step"], (t["e"] - t["s"]) / 1e6))
            if any(k in t["type"].lower() for k in ["prologue", "compressor", "epilog", "engram_gate"]):
                fusion_counts[t["type"]] += 1
        context_times.append(sum((t["e"] - t["s"]) / 1e6 for t in tasks if t["module"] == "Draft-Context"))
    csvfile(HERE / "task_proofs.csv", proofs)
    plan = [
        dict(
            priority=1,
            title="首层前 metadata 与提交路径",
            type="框架分析后实施",
            evidence="40层前110.02ms，其中本step任务未覆盖85.03ms；prepare_attn Host均值60.08ms，Gloo13.28ms。这些区间有重叠，不能相加。",
            action="在V2 prepare_attn与metadata builder中按语义缓存批内相同的query/seq派生数组；保留不同replay floor隔离。将无依赖的metadata放到已有producer stream，首消费者wait，退休join。先定位约620个准备任务的真实依赖，不重做已21→2的repeat修复。",
            acceptance="同Q/历史/采集选项做A/B；首层前窗口下降，metadata任务数和Host准备下降，结果正确且无跨step缓存污染。",
            tasks=["A05"],
        ),
        dict(
            priority=2,
            title="Indexer工作量与DP请求分发",
            type="先补观测，再改框架调度",
            evidence="第2层32DP的Mega起跑跨度17.1～25.4ms；第20层0.53～0.75ms。6400次force-EPLB调用已确认，专家均衡不能消除历史扫描量差异。",
            action="在现有CPU请求状态记录每步实际请求、query段、num_computed_tokens、replay floor与压缩模式，关联Indexer与Mega。确认历史量驱动后，给新请求入口增加历史工作量估算；已有请求保持KV驻留，另评估chunk预算，不增加每层D2H或全局collective。",
            acceptance="同样总工作量下最慢DP的Indexer和全组step下降；不得把所有rank的等待简单相加为收益。",
            tasks=["B04", "B05", "D10"],
        ),
        dict(
            priority=3,
            title="Engram查表接入已有多流路径",
            type="现成框架能力验收",
            evidence="查表均值8.44ms，与本step其余任务重叠0；Gate核已生效，不能再把Gate迁移列为缺失。",
            action="核对additional-config的multistream_engram_overlap=true及V2是否调用prepare_engram_inputs。当前本地仓已有辅助stream、首个Engram消费者wait与retire join；优先接线和验收，保留CPU offload及数值语义。",
            acceptance="看到独立producer stream和层1/14消费依赖；查表与前段计算产生重叠，完整step下降。8.44ms仅是查表驻留，不是承诺收益。",
            tasks=["B12"],
        ),
        dict(
            priority=4,
            title="兼容融合与算子内核后置",
            type="接口核对；新核低优先级",
            evidence="未见Indexer Q/W、Compressor、KV epilogue融合核；已见Mega共享融合与320次Engram Gate。",
            action="现有0.34固定参考Q/W融合要求A5 packed/MXFP8接口，不是A3上设一个环境变量就能启用。先寻找A3 INT8/BF16兼容后端再接入；没有兼容实现时，Q/W、Compressor/K写回进入独立算子开发，排在框架之后。Attention核心与HC已有融合，不登记硬件/精度差额为可回收收益。",
            acceptance="明确输入精度、scale/缓存布局、实际命中核与数值验证后，再用完整step验收。",
            tasks=["B13", "B14"],
        ),
    ]
    plan.insert(
        0,
        dict(
            priority=1,
            title="KV Store保存尾部与下一步入口栅栏",
            type="已定位框架依赖；设计最小改动",
            evidence="A3 0.34的128个step边界均有保存等待；30.62ms边界中约29.03ms与主线程wait_for_previous_save重叠，28.21ms对应后端PUT。",
            action="先拆保存就绪、PUT、批次done与下一步block复用；把无KV副作用的CPU准备提前。若减小栅栏粒度，须固定待保存block引用并只在实际冲突复用前等待；不能跳过handle_preemptions或直接删除wait。",
            acceptance="同负载低开销A/B；保存完整且无block复用竞争，step间全流空档与整组吞吐同时改善，不能仅把等待挪到后面。",
            tasks=["A06"],
        ),
    )
    for index, item in enumerate(plan, 1):
        item["priority"] = index
    save(HERE / "optimization_plan.json", plan)
    provenance = []
    for line in Path("/tmp/dsv41-p1208/archive_sha256.txt").read_text().splitlines():
        h, p = line.split(None, 1)
        provenance.append(dict(path=p, sha256=h, bytes=Path(p).stat().st_size))
    summary = dict(
        date="2026-12-08",
        archives=provenance,
        a3=dict(
            dp=32,
            tp=1,
            ep=32,
            workers=32,
            steps=160,
            selected_steps=159,
            query=12288,
            requests=1,
            tail_query=128,
            excluded=dict(dp=0, step=4, requests=2, tail_query=215),
            cann="9.3.0.P257",
            torch_npu="2.10.0.post7",
            force_eplb_calls=6400,
            mega_tasks=6400,
            fused_shared=True,
            engram_gate_tasks=320,
            repeat_tasks_per_step=2,
        ),
        a5=dict(metadata=b["metadata"], requests=6, query=11791, layer20_query=11791, tail_query=768, selected_steps=1),
        phases=phases,
        tables=tables,
        background_tasks_excluded=True,
        prepare_attn_host_mean_ms=statistics.mean(r["prep"]["prepare_attn_host_ms"] for r in a),
        gloo_mean_ms=statistics.mean(r["prep"]["gloo_ms"] for r in a),
        lookup_mean_ms=statistics.mean(r["lookup"]["union_ms"] for r in a),
        lookup_overlap_ms=sum(r["lookup"]["overlap_ms"] for r in a),
        context_residence_mean_ms=statistics.mean(context_times),
        fusion_kernel_counts=dict(fusion_counts),
        physical_tasks_verified=sum(w["physical_tasks"] for w in data["a3"]),
        unlinked_tasks=sum(w["unlinked_tasks"] for w in data["a3"]),
        additive_checks=checks,
        plans=plan,
    )
    save(HERE / "summary.json", summary)
    upgrade = read(HERE / "upgrade_comparison.json")
    phase_html = "".join(
        f"<tr><td>{html.escape(p['label'])}</td><td>{fmt(p['a3_032_ms'])}</td><td>{fmt(p['a3_034_ms'])}</td>"
        f"<td>{p['change_ms']:+,.2f}</td><td>{fmt(p['a5_ms'])}</td></tr>"
        for p in upgrade["phases"][:5]
    )
    module_html = upgrade_tables(upgrade)
    front = phases[1]
    plans_html = "".join(
        f"<tr><td><b>{p['priority']}．{html.escape(p['title'])}</b><br>{html.escape(p['type'])}</td><td>{html.escape(p['evidence'])}</td><td>{html.escape(p['action'])}</td></tr>"
        for p in plan
    )
    rank_html = "".join(
        f"<tr><td>{i}</td><td>{min(r['start_spread_ms'] for r in ranks if r['layer'] == i):.2f}～{max(r['start_spread_ms'] for r in ranks if r['layer'] == i):.2f}</td><td>{min(r['mega_min_ms'] for r in ranks if r['layer'] == i):.2f}～{max(r['mega_max_ms'] for r in ranks if r['layer'] == i):.2f}</td></tr>"
        for i in [0, 2, 8, 14, 20, 39]
    )
    body = f"""<p class="small">更新 2026-12-08 · A3 0.32 → 0.34，保留A5对照 · 单位均为ms</p><h1>P侧升级0.34后的分模块耗时变化</h1>
<nav><a href="../llm_service_optimization/index.html">优化主页</a><a href="#modules">前后20层</a><a href="#pipeline">step内外空档</a><a href="#next">下一步</a><a href="#ranks">快慢DP</a><a href="../dsv41_a3_prefill_034/report.html#fusions">版本融合能力</a></nav>
<p><b>12K已打满，MegaMoE共享专家融合已生效。</b>本轮主要耗时在前20层；先处理首层前准备与Indexer引起的DP工作量差异。已有共享融合、Engram Gate与长度复用不再重复开发。</p>
<section id="scope"><h2>比较条件</h2><div class="scroll"><table><tr><th>条件</th><th>A3 本轮</th><th>A5 配套样本</th></tr><tr><td>拓扑／精度</td><td>DP32×TP1／EP32；W8A8；投影含BF16路径，KV为BF16</td><td>DP8×TP1／EP8；MXFP4路由专家、FP8共享专家与投影、混合量化KV</td></tr><tr><td>前段query</td><td>12288；32DP×5步全部确认</td><td>11791；A3多4.2%</td></tr><tr><td>第20层／第21～39层query</td><td>128／128；本次主表为单请求</td><td>11791／768；本步6个请求</td></tr><tr><td>主表样本</td><td>159个B1 step均值；另1个B2尾窗215单列</td><td>沿用已核验的1个完整step</td></tr><tr><td>MegaMoE功能范围</td><td colspan="2">两边均含路由专家、共享专家及分发／合并；功能范围可对照。EP规模、精度、KV历史与后段工作量仍不同。</td></tr></table></div>
<p class="small">B是本step实际请求数，不是配置的max-num-seqs；query是本step送进计算的位置数，不等于完整prompt长度。不能仅凭12K query确认实际历史KV长度一致。A3源码／镜像精确SHA未提供；源码链接均标为参考。<a href="summary.json">范围与校验数据</a></p></section>
<section id="device"><h2>完整 Device 窗口的变化</h2><p>旧A3沿用DP0六个单请求step，query12284；新A3沿用32DP共159个单请求step，query12288。两版均为DP32×TP1／EP32、W8A8。变化列为本轮均值减旧均值；负数表示本轮更短，属于跨采集变化。</p><div class="scroll"><table><tr><th>阶段</th><th>A3 0.32</th><th>A3 0.34</th><th>变化 34−32</th><th>A5</th></tr>{phase_html}</table></div>
<p><b>0.32→0.34：前20层均值减少160.51ms，完整Device窗口减少242.93ms。</b>当前A3前20层仍比A5多{front["delta_ms"]:.2f}ms。后20层的下降还包含裁尾工作量变化，不能全部归因算子加速。</p>
<p class="small">升级后首层前窗口仍增加53.08ms，主要落在本step任务未覆盖间隔；Host准备函数变短不等于这个Device窗口同步变短。旧版第20层仍有12284 query，新版该层已裁尾到128；后段减少还包括工作量变化。</p>
<p class="small">窗口从首个本step关联的Device任务开始，到最后一个关联任务结束；不含此前的纯Host等待。前／后20层按第0／20层首个HcPre切分；层间准备留在实际发生的时段。A3已在第20层之前完成大query的源KV构建，再裁尾运行第20层；该准备没有遗漏。四段相加等于完整窗口，显示值可能有0.01ms舍入差。</p>
<details><summary>尾段范围与后台活动如何处理</summary><p>尾段均值{phases[3]["a3_ms"]:.2f}ms。本轮仍有DSpark上下文合并与KV预计算，未见3层草稿模型执行；不能说DSpark关闭。A5尾段包含草稿执行，尾段不是同工作量比较。</p><p>HIXL等后台任务可能在本步Host调用期间提交、却在很晚才结束。只有CANN时间关联、缺少本step Python调用栈的任务不延长模型窗口；它们可能覆盖表中的任务间隔，但不计入模型模块。不能按“同一时间附近”把后台任务归给当前forward。</p></details></section>
<section id="modules"><h2>前后20层各模块的升级变化</h2><p>每行直接对照旧A3、新A3及A5。按Device时间轴拆分，重叠只计一次；每列加总与上表对应阶段一致。</p><p><b>MoE专家行已统一口径：</b>0.32的MegaMoE、独立共享专家及其自身量化准备合并，0.34与A5则已融合在MegaMoE中；旧共享量化从Norm行移入，避免重复。变化列不是某个融合特性的净收益。</p>{module_html}
<p><b>当前相对A5的前段差额：</b>MoE专家约211ms、Attention核心约129ms。HC、Attention核心都已有融合；硬件、精度与历史长度的影响仍需区分。A5本样本未执行Engram，这部分不是同功能速度差。</p><p class="small"><a href="upgrade_module_comparison.csv">0.32／0.34／A5全部阶段模块表CSV</a> · <a href="upgrade_phase_comparison.csv">分段变化CSV</a> · <a href="upgrade_comparison.json">归并口径及同DP复核</a> · <a href="task_proofs.csv">任务ID、shape与dtype证据</a></p></section>
<details><summary>路由、其他任务和重叠分别是什么</summary><p>MoE路由与边界：路由打分MatMulV3、选专家MoeGatingTopKHash，以及Cast、mask、PadV3等准备；Dispatch／Combine已归入MoE专家行。其他布局与零散计算：TensorMove、GatherV3、边界处MatMulV2与ReduceMean等。跨模块重叠不是独立算子或额外等待；本轮前20层78.13ms中，约70.84ms来自Attention投影与KV／RoPE区间重叠，例如QuantBatchMatmulV3与ScatterNdUpdateSk跨流同时活动。</p></details>
{render_pipeline(HERE)}
<section id="next"><h2>下一步按框架优先排序</h2><p>顺序综合可处理的开销与改动层级；不是按占比机械排序，也不是预计可回收收益。</p><div class="scroll"><table><tr><th>优先项</th><th>本轮证据</th><th>具体做什么</th></tr>{plans_html}</table></div>
<p class="small">Engram现成开关：<code>additional-config: multistream_engram_overlap=true</code>，A3默认不保证开启；需核对运行版本的V2接线与依赖。<a href="source_evidence.json">本地源码与0.34固定参考</a> · <a href="optimization_plan.json">验收条件与任务对应</a>。小优化另查DSpark上下文准备的提前提交与首次消费者依赖；其必要KV历史不能直接删除。</p></section>
<details id="ranks"><summary>强制均衡已经生效，为什么仍有快慢DP</summary><p>每个DP每步40次get_force_eplb_topk，共6400次，直接确认走了强制专家路由。对齐依据还包括32rank共同的Mega结束边界（第0层跨rank结束跨度小于2ms）及轮次之间不重叠，不仅按本地step序号。</p><div class="scroll"><table><tr><th>层号</th><th>5轮Mega起跑跨度</th><th>5轮单rank Mega驻留范围</th></tr>{rank_html}</table></div><p>同层早到的rank通常在Mega中停留更久；融合算子的驻留包含通信与等待，不能全算成专家GEMM。前段Indexer工作量不同仍可能影响全组；记录实际Q/K、历史与候选模式后再决定调度策略。<a href="rank_rounds.csv">逐轮逐层数据</a></p></details>
<details><summary>已具备的融合、来源与复核</summary><p>6400个MegaMoe均有INT8共享权重及UINT64 scale；未见独立共享MLP计算链。320个A3 Engram Gate已执行；RepeatInterleave每步2次，原21次重复展开问题不再作为本轮缺失修复。两次查表均在首层前，与同step任务重叠为0。</p><p>当前0.34固定参考的Indexer Q/W融合要求packed-cache及MXFP8投影，A3 INT8路径不满足该条件；Compressor现有融合也依赖A5后端。<a href="https://github.com/vllm-project/vllm-ascend/blob/852d739ceb2ca83982bce2dddd9751fe5fe3d1c5/vllm_ascend/models/deepseek_v41/indexer.py#L92">Q/W接口条件</a>。不要把A5专用融合直接当成A3可打开的开关。</p><p>A3采集with_modules与profile_memory均开启；Host耗时包含采集影响。原始包保留本地；分析按startNs/streamId/taskId校验物理任务，并以CONNECTION_IDS及提交线程的Python调用栈归属。未将其他step任务计入模型模块。312362个物理任务键核对；只有CANN时间关联、缺少本step Python调用栈的后台活动不归入模型。主表159步均为real。未修改运行源码。</p><p><a href="step_summary.csv">160步摘要</a> · <a href="analysis.json.gz">详细统计</a> · <a href="analyze.py">只读分析脚本</a> · <a href="validation.json">校验结果</a> · <a href="source_evidence.json">源码证据</a> · <a href="../dsv41_a3_a5_prefill_1207/report.html">此前0.32基线</a></p></details>"""
    css = "body{max-width:1180px;margin:auto;padding:25px;color:#183344;background:#f4f7fa;font:15px/1.75 system-ui,sans-serif}h1{font-size:30px}h2{font-size:22px}section,details{background:white;border:1px solid #d9e3eb;border-radius:10px;padding:21px;margin:20px 0}a{color:#146780}nav{display:flex;gap:20px;flex-wrap:wrap}.small{font-size:12px;color:#526b7c}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #d9e3eb;text-align:left;vertical-align:top}th,.total{background:#eaf2f7;font-weight:700}#modules table{min-width:850px}#next table{min-width:900px}#next td:first-child{width:20%}#next td:nth-child(2){width:30%}summary{cursor:pointer}a:focus-visible,summary:focus-visible{outline:3px solid #d39731}@media(max-width:600px){body{padding:13px}section,details{padding:14px}h1{font-size:25px}}"
    (HERE / "report.html").write_text(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>P侧 0.32到0.34分模块耗时变化与A5对照</title><style>{css}</style><body>{body}</body></html>'
    )
    print("Built P1208", len(a), "selected steps;", checks, "additive checks")


if __name__ == "__main__":
    main()
