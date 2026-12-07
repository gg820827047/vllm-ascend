#!/usr/bin/env python3
"""Render a concise additive module comparison and an auditable detail page."""

# ruff: noqa: E501
from __future__ import annotations

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSS = """*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#193344;font:15px/1.7 system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:25px 22px 60px}h1{font-size:29px;line-height:1.35}h2{font-size:21px;margin-top:0}h3{font-size:17px}a{color:#126c83}section{background:white;padding:22px;border:1px solid #dce5eb;border-radius:10px;margin:20px 0}p,td{overflow-wrap:anywhere}.small,footer{font-size:13px;color:#526d7e}nav{display:flex;gap:12px 20px;flex-wrap:wrap}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:20px 0}.card{background:#fff;border:1px solid #dce5eb;border-top:4px solid #237d8b;border-radius:7px;padding:16px}.card b{display:block;font-size:23px}.scroll{overflow:auto}table{width:100%;min-width:760px;border-collapse:collapse;font-size:13px}td,th{padding:9px 10px;text-align:left;vertical-align:top;border-bottom:1px solid #dce5eb}th{background:#eaf2f6}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.total{font-weight:bold;background:#f0f6f8}.delta{color:#9f4b29}.negative{color:#257a64}.note{border-left:4px solid #bd8b35;background:#fff5df;padding:12px 15px}summary{cursor:pointer;color:#126c83}details{margin:13px 0}pre{background:#edf2f5;padding:14px;font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere;max-height:440px;overflow:auto}select{padding:7px;border:1px solid #b7cad4;border-radius:5px;color:#193344;background:white}code{font-size:.92em}@media(max-width:700px){main{padding:16px 12px}.cards{grid-template-columns:1fr}section{padding:16px 12px}h1{font-size:24px}}"""


def esc(value):
    return html.escape(str(value), quote=True)


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{esc(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def page(title, body):
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title><style>{CSS}</style></head><body><main>{body}<footer>仅更新分析文档，未修改线上运行配置／代码，未新增优化后NPU性能实测。原始profiling保留在本地。</footer></main></body></html>'


def module_table(value):
    rows = []
    for r in value["rows"]:
        if r["a3_ms"] == 0 and r["a5_ms"] == 0:
            continue
        delta = r["delta_ms"]
        cls = "delta" if delta > 0 else "negative"
        rows.append(
            f'<tr><td>{esc(r["module"])}</td><td class="num">{r["a3_ms"]:.2f}</td><td class="num">{r["a5_ms"]:.2f}</td><td class="num {cls}">{delta:+.2f}</td><td class="num">{r["a3_pct"]:.1f}%</td></tr>'
        )
    rows.append(
        f'<tr class="total"><td>合计</td><td class="num">{value["a3_ms"]:.2f}</td><td class="num">{value["a5_ms"]:.2f}</td><td class="num">{value["delta_ms"]:+.2f}</td><td class="num">100%</td></tr>'
    )
    return (
        '<div class="scroll"><table><thead><tr><th>模块／时间归属</th><th>A3 ms</th><th>A5 ms</th><th>A3−A5 ms</th><th>A3占比</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )


def main():
    """Render the brief, with long evidence and compatibility notes linked separately."""
    d = json.loads((HERE / "report_data.json").read_text())
    a = json.loads((HERE / "analysis.json").read_text())
    sources = json.loads((HERE / "source_evidence.json").read_text())
    c = d["cost_evidence"]
    full = d["tables"]["full"]
    target = d["tables"]["target_layers"]
    plans = [
        dict(
            id="P1",
            task="A08",
            title="先验证 Engram 多流准备",
            kind="已有框架开关",
            cost_ms=c["lookup_mean_ms"],
            action="在确认运行版本支持后，整个P通信组一致增加 additional-config.multistream_engram_overlap=true；沿用现有辅助流与首个消费者event，保持量化／拓扑／输入不变。",
            acceptance="OFF/ON验证查表确实提前、消费者仍等正确事件、输出与跨step buffer生命周期正确；看完整step和TTFT／吞吐，不能只看流数。",
            limit="当前查表与其他本step任务重叠为0；平均17.02ms是涉及成本，不是保证收益。",
            source="engram-producer",
        ),
        dict(
            id="P2",
            task="B08",
            title="适配共享专家与 MegaMoE 重叠",
            kind="框架代码适配",
            cost_ms=c["shared_mean_ms"],
            action="保留MegaMoE和W8A8。旧0.32／当前RFC会强制关闭该overlap；参照当前指定目录的shared输入就绪、Gate-Up提前提交和消费等待协议适配，再开启multistream_overlap_shared_expert。",
            acceptance="先验证支持矩阵、HCCL顺序、共享结果及事件生命周期，再单因素A/B；比较完整MoE层墙钟，检查并发Cube／带宽竞争。",
            limit="不能只删互斥保护，也不能当作A5那种MegaMoE内共享专家融合；40.35ms独立任务并非全部可隐藏。",
            source="legacy-mutex",
        ),
        dict(
            id="P3",
            task="B12",
            title="迁移 A3 Engram Gate 向量融合",
            kind="复用现成融合候选",
            cost_ms=c["gate_vector_mean_ms"],
            action="从已核对的DeepInfer A3 Gate实现开始：保留旋转GEMM，融合后续FP32归约、gate、mask与残差；先以现成Triton实现验证，再决定自定义算子封装。",
            acceptance="核对Quarot基变换、mask方向、FP32归约和BF16舍入；先真实shape数值回归与NPU微基准，再完整step A/B。",
            limit="38.35ms是68项Gate任务中扣除旋转GEMM后的驻留和；融合仍须完成必要计算，没有实测可回收值。",
            source="engram-gate",
        ),
        dict(
            id="P4",
            task="B05",
            title="并行定位 MoE／Attention 大差额",
            kind="归因分析",
            cost_ms=None,
            action="补齐另一台P和EP32同轮同层的专家token／到达数据，区分MegaMoE计算与等待；Attention补实际query边界、KV长度、缓存格式。HC双方已有融合，先保留同shape单算子证据。",
            acceptance="形成框架等待、负载、量化／缓存和内核实现的可解释拆分；明确是哪段代码能改，再立项。",
            limit="当前量化、EP和KV历史不同，不能把整个模块差额登记成框架优化收益；单算子内部改写后置。",
            source=None,
        ),
        dict(
            id="P5",
            task="A05",
            title="元数据复用作为小优化跟进",
            kind="已有补丁核对／小改动",
            cost_ms=c["helper_total_mean_ms"],
            action="核对#22194是否已包含并实际复用等价组，再评估#24260索引精简。本轮21次RepeatInterleave约0.37ms，整个visible-lens helper约2.73ms。",
            acceptance="不同floor／后续构建不复用；分别核对调用数、数值与完整step，覆盖空请求和恢复。",
            limit="不把全部15.48ms元数据独占时间算成这个helper的收益；当前不再优先于明确暴露的Engram／共享专家路径。",
            source=None,
        ),
    ]
    (HERE / "optimization_plan.json").write_text(json.dumps(plans, ensure_ascii=False, indent=2) + "\n")
    body = '<p class="small">DeepSeek V4.1 · P侧 · p10_1207.tar.gz · 更新2026-12-07</p><h1>P侧模型执行：A3／A5模块对照</h1>'
    body += "<p><b>前段query量已接近；整步仍未完全同shape。</b>A3为16个DP、共112次真实执行。主表使用DP0的6个相同shape step均值；A5沿用原配套P样本。其他15个DP各完整核对1次，作为跨rank旁证。</p>"
    body += '<nav><a href="#modules">模块耗时</a><a href="#phases">前后分段</a><a href="#next">优化点与计划</a><a href="details.html">详细证据</a><a href="../dsv41_a3_a5_pd_latest/report.html#decode">D侧对照</a><a href="../llm_service_optimization/index.html#device-nov27">全局台账</a></nav>'
    body += f'<div class="cards"><div class="card">完整Device窗口 · A3／A5<b>{full["a3_ms"]:.2f}／{full["a5_ms"]:.2f} ms</b><span class="small">A3六步均值；不是硬件速度比</span></div><div class="card">其中主模型40层<b>{target["a3_ms"]:.2f}／{target["a5_ms"]:.2f} ms</b><span class="small">其余为准备、输出、采样及草稿</span></div><div class="card">A3常见完整step<b>约 {d["median_full_ms"]:.2f} ms</b><span class="small">六步范围{d["full_range_ms"][0]:.2f}～{d["full_range_ms"][1]:.2f}ms；均值含较慢step</span></div></div>'
    body += (
        '<section id="shape"><h2>可比到什么程度</h2>'
        + table(
            ["执行条件", "本轮A3", "既有A5"],
            [
                ["第0～20层 query", "12,284", "11,791（A3多4.18%）"],
                ["第21～39层 query", "128", "768"],
                ["本step请求数", "1", "6"],
                ["强制专家均衡", "用户称本轮应已开启，待启动日志确认", "未复核"],
                ["TP／EP", "TP1／EP32，跨两台P", "TP1／EP8"],
                ["量化／缓存", "W8A8专家；主Attention KV为BF16", "MXFP4路由专家；FP8投影／共享专家；混合量化KV"],
            ],
        )
        + '<p class="small">前段线性计算的输入行数更接近；后段行数、每请求KV历史及专家工作量仍不同。不能直接用模块差值判断硬件效率，也不对Attention／MoE做简单除batch折算。</p></section>'
    )
    body += '<section id="modules"><h2>模型执行中的模块耗时</h2><p>每项为独占时间；跨模块重叠与本step任务未覆盖时间另列，合计严格等于窗口，显示舍入可能差0.01ms。差额用于找观察点，不等于可优化收益。</p><label for="window-select">查看范围：</label><select id="window-select">'
    labels = {
        "full": "完整Device窗口",
        "target_layers": "主模型40层",
        "layers_0_19": "第0～19层",
        "layer_20": "第20层",
        "layers_21_39": "第21～39层",
    }
    body += "".join(f'<option value="{k}">{v}</option>' for k, v in labels.items()) + "</select>"
    for key, label in labels.items():
        body += (
            f'<div id="budget-{key}" class="budget"'
            + (" hidden" if key != "full" else "")
            + f"><h3>{label}</h3>"
            + module_table(d["tables"][key])
            + "</div>"
        )
    body += '<p class="note"><b>需要正确读的三行：</b>A5共享专家已经计入MegaMoE；A5该P样本没有执行Engram；两边HC已经有融合。Attn-Proj／Core仍有量化和缓存差异，不能把这些差额全列为缺失融合。</p><p><a href="module_comparison.csv">模块CSV</a> · <a href="details.html#operators">实际算子／融合差异</a> · <a href="details.html#method">计时与归属方法</a></p></section>'
    phasekeys = ["before_layers", "layers_0_19", "layers_20_39", "after_layers", "full"]
    phase_labels = ["40层之前", "第0～19层", "第20～39层", "40层之后：输出／采样／草稿", "完整Device窗口"]
    body += (
        '<section id="phases"><h2>前后分段：与模块表使用同一窗口</h2>'
        + table(
            ["阶段", "A3 ms", "A5 ms", "差额 ms"],
            [
                [
                    label,
                    f"{d['tables'][k]['a3_ms']:.2f}",
                    f"{d['tables'][k]['a5_ms']:.2f}",
                    f"{d['tables'][k]['delta_ms']:+.2f}",
                ]
                for k, label in zip(phasekeys, phase_labels)
            ],
        )
        + '<p>第20层仍使用约12k query，第21层才缩到128／768；后段更短不能直接解释成效率更高。Runner进入后还可能等待前序step设备任务，这段等待另列，未混入本step算子成本。<a href="details.html#pipeline">队列与时间线证据</a></p></section>'
    )
    body += (
        '<section id="next"><h2>下一步：先改可控的框架路径，再做融合适配</h2><p><b>关注成本不是预计收益。</b>先做低成本单因素验证；大额差异并行归因，硬件和既有量化差异不作为可消除目标。</p>'
        + table(
            ["安排／位置", "具体做什么", "交付与验收"],
            [
                [
                    f"<b>{esc(p['title'])}</b><br>{esc(p['kind'])}"
                    + (f"<br>涉及成本 {p['cost_ms']:.2f}ms" if p["cost_ms"] is not None else ""),
                    esc(p["action"]),
                    esc(p["acceptance"]),
                ]
                for p in plans
            ],
        )
        + "<details><summary>限制与收益口径</summary>"
        + "".join(f"<p><b>{esc(p['title'])}</b>：{esc(p['limit'])}</p>" for p in plans)
        + '<p>共享专家多流与未来的共享专家原生融合不能重复计收益；多流资源竞争也可能使总时间变长。所有候选保持原量化／拓扑，最终用A3同配置完整step、TTFT／吞吐、正确性和波动验收。</p></details><p><a href="details.html#plans">源码、旧分支互斥与任务依据</a> · <a href="optimization_plan.json">结构化计划</a></p></section>'
    )
    body += '<script>document.getElementById("window-select").addEventListener("change",function(){document.querySelectorAll(".budget").forEach(el=>el.hidden=el.id!=="budget-"+this.value)});</script>'
    (HERE / "report.html").write_text(page("P侧A3／A5模块耗时与优化计划 · 1207", body))
    detail = '<h1>P侧1207：证据与计算口径</h1><nav><a href="report.html">返回模块简表</a><a href="analysis.json">完整派生数据</a><a href="step_summary.csv">22个已复算step</a><a href="task_proofs.csv">任务shape／dtype锚点</a></nav>'
    detail += (
        "<section><h2>采集与取样</h2><p>归档接收日期12月7日，包内采集日期12月5日。SHA256：<code>"
        + d["archive"]["sha256"]
        + "</code>。只提取数据库、kernel_details及元数据；不修改原包。16个DP均有7次真实目标执行及草稿，未落入_dummy_run。共112次已做完整性目录核对；详细任务账本复算22次：DP0全部7次、其他15个DP各第1次。</p><p>主表使用DP0的step0、1、3、4、5、6，共6次B1／12284→128；B2／12280→256的step2另列，不混入均值。均值逐模块求和仍闭合。它们是同一采集中的相关chunk观测，不是6轮独立压测；另一台P的16个EP ranks未采到。</p><p>用户补充配置应基本不变、本轮应已开启强制专家均衡，旧轮是否开启不确定；尚无启动日志核实。运行镜像SHA及实际KV长度数值未提供。包内可确认MRV2、CANN9.2.1、TP1／EP32、with_modules=true、profile_memory=true、with_stack=false。未观察到prefix-slot padding kernel，不能因此断言完整请求没有缓存命中；本包确有长query及尾窗compact执行。</p></section>"
    )
    detail += (
        '<section id="steps"><h2>DP0每个完整step</h2>'
        + table(
            ["step", "请求数", "query前／后", "完整Device ms", "40层 ms", "Runner→首任务 ms", "本step空档 ms"],
            [
                [
                    r["step"],
                    r["actual_requests"],
                    f"{r['hc_query']['0'][0]}／{r['hc_query']['21'][0]}",
                    f"{r['windows']['full']['wall_ms']:.3f}",
                    f"{r['windows']['target_layers']['wall_ms']:.3f}",
                    f"{r['first_device_delay_ms']:.3f}",
                    f"{r['budgets']['full']['ms'].get('Task gap', 0):.3f}",
                ]
                for r in a["a3"]
                if r["dp"] == 0
            ],
        )
        + "<p>采集首步有较长空档，step3也较慢；两者均保留，没有按速度剔除。其余step的Device窗口几乎被本step任务覆盖，但MegaMoE等任务自身可含等待，不能据busy就认定计算单元满载。</p></section>"
    )
    detail += '<section id="pipeline"><h2>Runner入口等待与相邻step交错</h2><p>完整Device窗口取本step关联的首任务至末任务；Runner入口到首任务的延迟另外报告。DP0 step5的首任务比Runner入口晚1391.954702ms。在这段期间，有step3提交的aclnnMegaMoe仍在设备执行：已用startNs＋streamId＋taskId找回TASK连接，再经CONNECTION_IDS定位提交Host调用和所属step。故这不是tokenizer／Scheduler入队等待，不能把前序step的任务当作step5模型算子。</p><p><a href="pipeline_evidence.json">跨step关联证据</a>。原先按“Runner入口至本轮末任务”裁窗会包含多个step；因此不能对这段总墙钟直接按本step模块重复归因。</p></section>'
    detail += '<section id="method"><h2>计时与归属</h2><p>沿用D侧的因果关联与区间并集口径：PyTorch connection group → CANN connection → 物理任务，再由捕获的Python／Module父作用域归入模块。所有选中任务用startNs＋streamId＋taskId＋connectionId复核；本包实际存在相同startNs的不同流任务，已改用完整物理键，避免仅按时间戳误关联。</p><p>每个时间点仅计一次：一个模块活动计该模块，多个模块活动计跨模块重叠，无本step任务计未覆盖时间。主表将草稿及其准备统一归DSpark；查表从Engram计算中独立拆出。并发的其他step／HixlBatchPut不归入本step模型成本，也不用于扩张本step窗口；若其填充了空档，仍不代表本step有进展。</p><p>准备阶段Host墙钟含同步、提交及等待，不与Device模块相加；算子驻留和只作候选覆盖成本，不等于可回收墙钟。A5元数据部分与模型重叠，不能仅据独占列判断全部元数据成本。</p><p>主模型40层由layer0首HcPre至layer39末HcPost／MhcPost；前后20层在layer20切分，另拆layer20和layer21～39解释尾部行数变化。模块均值、前后分段及全窗口均以整数纳秒计算后转ms。</p><p><a href="mindie_check.json">MindIE profiler独立窗口核对</a> · <a href="validation.json">复算与页面校验</a></p></section>'
    detail += (
        '<section id="operators"><h2>模块内任务与融合边界</h2>'
        + table(["模块", "当前解释"], [[r["module"], esc(r["note"])] for r in full["rows"]])
        + "<p>主表前段A3比A5多4.18% query；后段128／768不同。query_start_loc的shape只证明边界数量，不能恢复每个请求的实际KV历史。SparseFlashMla输入的BF16可确认A3主Attention缓存类型；Indexer K为INT8要单独判断。</p><p>A3仍有独立Q/W投影、RoPE、量化与KV写回；A5部分用Indexer Prologue／Compressor等融合。其packed-cache／MX接口不能直接套到A3 BF16／INT8。Attention核心双方已有融合，不能简单写成A3没有Attention融合。</p></section>"
    )
    detail += '<section id="plans"><h2>计划对应源码与限制</h2>'
    for p in plans:
        detail += f"<h3>{esc(p['title'])}</h3><p>{esc(p['action'])}</p><p>{esc(p['limit'])}</p>"
    detail += '<p>旧0.32／当前RFC对enable_fused_mc2归一化后的1与shared overlap存在互斥，即用户设2开启MegaMoE也可能触发关闭。当前指定目录已有不同的共享提交协议，不能只删除旧保护；需一起核对并适配输入、router及输出就绪关系。W8A8原生共享融合仍是另一接口事项，不混淆两者。</p><p>DeepInfer固定候选：<a href="https://github.com/lang-free/DeepInfer/blob/61eaf4058d5aae1ba61eb725dded86b8117fdc8e/deepinfer/ascend_910c/ops/engram_gate.py">A3 Engram Gate</a>；当前是Triton源码，不是可直接放进csrc编译的AscendC实现。没有本地迁移后NPU实测。</p>'
    for source in sources:
        snippet = "\n".join(line.rstrip() for line in source["snippet"].splitlines())
        detail += f'<details id="src-{source["id"]}"><summary>{esc(source["id"])} · {esc(source["path"])}</summary><p><a href="{esc(source["url"])}">固定参考 {source["revision"][:12]}</a>，来自用户指定目录的Git对象，不冒充采集镜像SHA。文件SHA256：{source["sha256"]}</p><pre>{esc(snippet)}</pre></details>'
    detail += (
        "</section><section><h2>全部DP首个已复算step</h2>"
        + table(
            ["DP", "query前／后", "40层ms", "完整Device ms"],
            [
                [
                    r["dp"],
                    f"{r['hc_query']['0'][0]}／{r['hc_query']['21'][0]}",
                    f"{r['windows']['target_layers']['wall_ms']:.3f}",
                    f"{r['windows']['full']['wall_ms']:.3f}",
                ]
                for r in a["a3"]
                if r["step"] == 0
            ],
        )
        + "<p>半个EP组的相关观测，不能用其确定全组最慢rank；首步表不是主表的跨rank平均。</p></section>"
    )
    (HERE / "details.html").write_text(page("P侧1207：模块对照证据", detail))
    print("Built P1207 module comparison and detail page")


if __name__ == "__main__":
    main()
