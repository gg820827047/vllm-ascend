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


def split_module_table(data):
    front, rear = data["tables"]["layers_0_19"], data["tables"]["layers_20_39"]
    rows = []
    for left, right in zip(front["rows"], rear["rows"]):
        assert left["module"] == right["module"]
        if not any(r[k] for r in (left, right) for k in ("a3_ms", "a5_ms")):
            continue
        rows.append(
            [esc(left["module"])] + [f"{r[k]:.2f}" for r in (left, right) for k in ("a3_ms", "a5_ms", "delta_ms")]
        )
    rows.append(["<b>合计</b>"] + [f"<b>{r[k]:.2f}</b>" for r in (front, rear) for k in ("a3_ms", "a5_ms", "delta_ms")])
    return table(["模块", "前20层 A3", "前20层 A5", "前段差额", "后20层 A3", "后20层 A5", "后段差额"], rows)


def roadmap_sections(roadmap, evidence):
    """Show every large module and legacy fusion item with an explicit disposition."""
    body = '<section id="module-actions"><h2>P侧大额差异：每项都对应下一步</h2><p>沿用上方独占时间口径；MoE在这里合并共享专家以对齐功能边界。差额仅用于选观察点，量化、实际KV历史、尾段shape及EP差异尚未消除。</p>'
    body += table(
        ["模块", "A3／A5 ms", "差额 ms", "下一步入口"],
        [
            [esc(r["module"]), f"{r['a3_ms']:.2f}／{r['a5_ms']:.2f}", f"{r['delta_ms']:+.2f}", esc(r["action"])]
            for r in evidence["module_actions"]
        ],
    )
    body += "<p>Engram在A5该P样本中未执行，单列A3可控项：查表多流A08、Gate融合B12，不把它称为A5融合优势。</p></section>"
    body += '<section id="fusion-coverage"><h2>原融合差异表是否已覆盖</h2><p><b>此前未全部进入P主计划，现逐项补齐。</b>Indexer Q/W、Compressor、Indexer K后处理及KV写回已对应B13／B14；已有融合、格式不兼容和独立候选分开处理。</p>'
    body += table(
        ["模块／原证据", "本轮A3／A5", "覆盖与执行动作"],
        [
            [
                f"<b>{esc(r['module'])}</b><br>{esc(r['coverage'])}",
                f"A3：{esc(r['a3'])}<br>A5：{esc(r['a5'])}",
                f"<a href='../llm_service_optimization/index.html#task-{r['task']}'>{r['task']}</a>：{esc(r['action'])}",
            ]
            for r in roadmap["fusion_coverage"]
        ],
    )
    body += '<p><a href="../dsv41_a3_a5_fusions/index.html">原P／D融合差异与固定候选</a> · <a href="fusion_coverage.csv">覆盖表CSV</a> · <a href="operator_residence.csv">本轮算子任务数与驻留和</a></p><p class="small">算子驻留和可包含等待及重叠，不能与模块独占时间相加。A5的MX缓存／量化ABI不直接作为A3替换目标；无兼容接口的项目才转入最后的算子实现阶段。</p></section>'
    body += '<section id="indexer-workload"><h2>新增框架归因：Indexer工作量与EP等待</h2><p>同样约12k query不代表相同历史KV长度。七轮中，第2／8／14层进入MegaMoE的跨度反复扩大，第20层跨度为43.08～59.99ms；通信又拉齐结束。以下为首轮任务的真实驻留，不是额外收益预算。</p>'
    body += table(
        ["DP", "层", "Indexer ms", "MegaMoE ms"],
        [[r["dp"], r["layer"], f"{r['indexer_ms']:.2f}", f"{r['mega_ms']:.2f}"] for r in evidence["indexer_examples"]],
    )
    body += '<p><b>目前未取得有效K长度数组内容，KV历史不同仍是待验证假设。</b>先补逐请求query、已计算长度、有效K、replay_start和candidate模式；按对应EP轮次关联。若证实工作量驱动差异，再进入D10成本感知路由／chunk预算设计。2k阈值会改变batch与内核效率，仅作为后续单因素试探；现有DPLB与强制专家均衡均不保证Indexer逐step工作量相同。</p><details><summary>重放与工作量观测边界</summary><p>第2／8／14／20层生成长程KV并更新索引；第24／28／32／36层复用第20层KV、重新计算索引；其他相关层复用索引。SWA局部状态与长程KV分开。Prefix恢复若缺SWA窗口，历史重放token会占本step预算；后段Decoder尾窗裁剪则减少执行query。记录时区分新token、历史重放和裁剪后query，不把相同query或buffer容量视为相同工作量。</p><p>CPU进度可能是异步上界，少量定向dump核对设备实参；不要在每层加入device-to-host同步或新collective。C1／C2、候选模式和因果边界均影响成本，Σq×k只作初步指标。</p></details><p><a href="indexer_layer_timing.csv">16DP×7轮Indexer任务</a> · <a href="followup_evidence.json">归因与模块行动证据</a></p></section>'
    return body


def main():
    """Render the brief, with long evidence and compatibility notes linked separately."""
    d = json.loads((HERE / "report_data.json").read_text())
    a = json.loads((HERE / "analysis.json").read_text())
    sources = json.loads((HERE / "source_evidence.json").read_text())
    c = d["cost_evidence"]
    full = d["tables"]["full"]
    target = d["tables"]["target_layers"]
    ranks = json.loads((HERE / "rank_recheck.json").read_text())
    roadmap = json.loads((HERE / "roadmap.json").read_text())
    followup = json.loads((HERE / "followup_evidence.json").read_text())
    plans = [dict(p, cost_ms=c[p["cost_key"]] if p["cost_key"] else None) for p in roadmap["plans"]]
    (HERE / "optimization_plan.json").write_text(json.dumps(plans, ensure_ascii=False, indent=2) + "\n")
    body = '<p class="small">DeepSeek V4.1 · P侧 · p10_1207.tar.gz · 更新2026-12-07</p><h1>P侧模型执行：A3／A5模块对照</h1>'
    body += '<p><b>这是此前2P2D／TP1分模块基线。</b><a href="../dsv41_a3_prefill_034/report.html">最新P：0.34／TP4的共享融合与metadata复核 →</a>。新镜像已观测共享专家及A3 Gate融合，以下旧配置计划不直接当作新部署缺项。</p>'
    body += "<p><b>前段query量已接近；整步仍未完全同shape。</b>A3为16个DP、共112次真实执行。主表使用DP0的6个相同shape step均值；A5沿用原配套P样本。其他15个DP各复算1次完整模块账本；另核对全部112次40层时序及强制均衡调用。</p>"
    body += '<nav><a href="#modules">模块耗时</a><a href="#phases">前后分段</a><a href="#ranks">16DP与均衡</a><a href="#questions">本次追问</a><a href="#next">下一步计划</a><a href="#fusion-coverage">融合覆盖</a><a href="#indexer-workload">Indexer归因</a><a href="details.html">详细证据</a><a href="../dsv41_a3_a5_pd_latest/report.html#decode">D侧对照</a><a href="../llm_service_optimization/index.html#device-nov27">全局台账</a></nav>'
    body += f'<div class="cards"><div class="card">完整Device窗口 · A3／A5<b>{full["a3_ms"]:.2f}／{full["a5_ms"]:.2f} ms</b><span class="small">A3六步均值；不是硬件速度比</span></div><div class="card">其中主模型40层<b>{target["a3_ms"]:.2f}／{target["a5_ms"]:.2f} ms</b><span class="small">其余为准备、输出、采样及草稿</span></div><div class="card">A3常见完整step<b>约 {d["median_full_ms"]:.2f} ms</b><span class="small">六步范围{d["full_range_ms"][0]:.2f}～{d["full_range_ms"][1]:.2f}ms；均值含较慢step</span></div></div>'
    body += (
        '<section id="shape"><h2>可比到什么程度</h2>'
        + table(
            ["执行条件", "本轮A3", "既有A5"],
            [
                ["第0～20层 query", "12,284", "11,791（A3多4.18%）"],
                ["第21～39层 query", "128", "768"],
                ["本step请求数", "1", "6"],
                ["强制专家均衡", "已由16DP全部真实调用栈确认", "未复核"],
                ["TP／EP", "TP1／EP32，跨两台P", "TP1／EP8"],
                ["量化／缓存", "W8A8专家；主Attention KV为BF16", "MXFP4路由专家；FP8投影／共享专家；混合量化KV"],
            ],
        )
        + '<p class="small">前段线性计算的输入行数更接近；后段行数、每请求KV历史及专家工作量仍不同。不能直接用模块差值判断硬件效率，也不对Attention／MoE做简单除batch折算。</p></section>'
    )
    phasekeys = ["before_layers", "layers_0_19", "layers_20_39", "after_layers", "full"]
    phase_labels = ["40层之前", "第0～19层", "第20～39层", "40层之后：输出／采样／草稿", "完整Device窗口"]
    body += (
        '<section id="phases"><h2>完整Device窗口：前后20层分别呈现</h2>'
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
    body += '<section id="modules"><h2>模型执行中的模块耗时</h2><p>功能模块按独占时间列出，跨模块重叠与未覆盖时间另列。前／后20层分别加回各自窗口；两段合计是40层时间，再加上方“40层之前／之后”才是完整Device窗口，舍入可能差0.01ms。差额用于找观察点，不等于可优化收益。</p><label for="window-select">查看范围：</label><select id="window-select">'
    labels = {
        "split": "前后20层并排",
        "full": "完整Device窗口",
        "target_layers": "主模型40层",
        "layers_0_19": "第0～19层",
        "layers_20_39": "第20～39层",
        "layer_20": "第20层",
        "layers_21_39": "第21～39层",
    }
    body += "".join(f'<option value="{k}">{v}</option>' for k, v in labels.items()) + "</select>"
    for key, label in labels.items():
        body += (
            f'<div id="budget-{key}" class="budget"'
            + (" hidden" if key != "split" else "")
            + f"><h3>{label}</h3>"
            + (split_module_table(d) if key == "split" else module_table(d["tables"][key]))
            + "</div>"
        )
    body += '<p class="note"><b>需要正确读的三行：</b>A5共享专家已经计入MegaMoE；A5该P样本没有执行Engram；两边HC已经有融合。Attn-Proj／Core仍有量化和缓存差异，不能把这些差额全列为缺失融合。</p><p><a href="module_comparison.csv">模块CSV</a> · <a href="details.html#operators">实际算子／融合差异</a> · <a href="details.html#method">计时与归属方法</a></p></section>'
    body += '<section id="questions"><h2>尾段、准备与Engram：当前结论</h2><p><b>尾段128／768与本step的1／6条请求完全对应。</b>观测均符合每请求保留128行：源码对可裁剪prefill保留min(query_len,window)行，再合并。A3单条长chunk已接近用完12k预算；max_num_seqs只是上限。A5为何组成6条，要再核对剩余prefill量、长prefill阈值、缓存命中及DP请求到达；不能仅凭总query相近认为batch也相同。</p><p><b>40层前仍有平均56.94ms，并非没有准备成本。</b>首个step约153.61ms，其余同shape step约37～38ms；Host prepare_attn／DP等待与Device成本不能混用。#22194恢复明确列入第一批框架修复／命中验证；Host prepare_attn均值85.98ms（范围80.30～94.45ms），2.73ms仅是helper设备驻留，不代表整个prepare成本，也不是补丁收益上限。</p><p><b>Engram默认与多流是两件事。</b>vLLM0.32会为声明engram_layer_ids的模型自动补EngramConfig，cpu_offload默认true；A3的multistream_engram_overlap默认false。本包查表确实执行，主表均值17.02ms、与本step其他任务重叠0；另有67.79ms的Engram计算。多流开关针对准备／查表，不会自动消除整段层内Gate计算。<a href="details.html#answers">源码与证据</a></p></section>'
    body += '<section id="ranks"><h2>16个DP：七轮时序与强制均衡</h2><p><b>强制专家均衡已确认：</b>每个DP都有301次真实get_force_eplb_topk调用，总计4816次；这是直接分支证据，不依赖耗时反推。</p>'
    body += table(
        ["step", "40层最快～最慢 ms", "跨度 ms", "最后层结束差 ms", "MegaMoE驻留和范围 ms"],
        [
            [
                r["step"],
                f"{r['target_min_ms']:.2f}～{r['target_max_ms']:.2f}",
                f"{r['target_spread_ms']:.3f}",
                f"{r['layer39_exit_spread_ms']:.3f}",
                f"{r['mega_min_ms']:.2f}～{r['mega_max_ms']:.2f}",
            ]
            for r in ranks["rounds"]
        ],
    )
    body += '<p>除首轮跨度27.09ms（约1.97%）外，其余六轮40层跨度仅0.19～0.71ms；但这不能证明没有物理慢卡，因为collective会把完成时刻拉齐。MegaMoE驻留包含计算及等待，也不能把驻留较长的DP直接叫慢卡。</p><p><b>更值得排查的是step3的共同异常：</b>本节点全部DP首层MegaMoE驻留522.29～523.45ms，进入差1.10ms、结束差0.17ms；本节点看不到相应500ms晚到者。需优先补另一台P与融合算子内部通信／等待阶段，不能据此定责某张卡。<a href="details.html#rank-proof">逐轮、逐层证据</a></p></section>'
    body += roadmap_sections(roadmap, followup)
    body += (
        '<section id="next"><h2>下一步：先改可控的框架路径，再做融合适配</h2><p><b>关注成本不是预计收益。</b>首批归因与已有框架修复并行；有兼容接口再做融合适配，无接口的内核改写后置。顺序不是原始差额排序，硬件与既有量化不作为可消除目标。</p>'
        + table(
            ["安排／位置", "具体做什么", "交付与验收"],
            [
                [
                    f"<b>{esc(p['title'])}</b><br>{esc(p['kind'])}"
                    + (f"<br>涉及成本 {p['cost_ms']:.2f}ms" if p["cost_ms"] is not None else ""),
                    esc(p["action"]),
                    esc(p["acceptance"])
                    + f"<br><a href='../llm_service_optimization/index.html#task-{p['task']}'>台账 {p['task']}</a>",
                ]
                for p in plans
            ],
        )
        + "<details><summary>限制与收益口径</summary>"
        + "".join(f"<p><b>{esc(p['title'])}</b>：{esc(p['limit'])}</p>" for p in plans)
        + '<p>共享专家原生融合已有上游实现；与备选多流方案不能重复计收益。多流资源竞争也可能使总时间变长。所有候选保持原量化／拓扑，最终用A3同配置完整step、TTFT／吞吐、正确性和波动验收。</p></details><p><a href="details.html#plans">源码、旧分支互斥与任务依据</a> · <a href="optimization_plan.json">结构化计划</a></p></section>'
    )
    body += '<script>document.getElementById("window-select").addEventListener("change",function(){document.querySelectorAll(".budget").forEach(el=>el.hidden=el.id!=="budget-"+this.value)});</script>'
    (HERE / "report.html").write_text(page("P侧A3／A5模块耗时与优化计划 · 1207", body))
    detail = '<h1>P侧1207：证据与计算口径</h1><nav><a href="report.html">返回模块简表</a><a href="analysis.json">完整派生数据</a><a href="step_summary.csv">22个已复算step</a><a href="task_proofs.csv">任务shape／dtype锚点</a></nav>'
    detail += (
        "<section><h2>采集与取样</h2><p>归档接收日期12月7日，包内采集日期12月5日。SHA256：<code>"
        + d["archive"]["sha256"]
        + "</code>。只提取数据库、kernel_details及元数据；不修改原包。16个DP均有7次真实目标执行及草稿，未落入_dummy_run。共112次已做完整性目录核对；详细任务账本复算22次：DP0全部7次、其他15个DP各第1次。</p><p>主表使用DP0的step0、1、3、4、5、6，共6次B1／12284→128；B2／12280→256的step2另列，不混入均值。均值逐模块求和仍闭合。它们是同一采集中的相关chunk观测，不是6轮独立压测；另一台P的16个EP ranks未采到。</p><p>16DP每步真实调用栈均确认40次主模型与3次草稿get_force_eplb_topk，强制均衡已生效。旧轮是否开启仍不确定；运行镜像SHA及实际KV长度数值未提供。包内可确认MRV2、CANN9.2.1、TP1／EP32、with_modules=true、profile_memory=true、with_stack=false。未观察到prefix-slot padding kernel，不能因此断言完整请求没有缓存命中；本包确有长query及尾窗compact执行。</p></section>"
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
    detail += '<section id="answers"><h2>本次追问的源码与边界</h2><p><b>尾窗行数：</b>decoder_replay_state._build_replay_plan按请求计算kept_lens=min(query_lens,window)，总行数是kept_lens之和。A3的B1→128、B2→256与A5的B6→768符合相同的128行保留窗；具体A5逐请求query边界值尚未记录，因此把它标为与源码及shape一致的解释，不冒充读到了运行配置值。前段batch差异更可能来自剩余prefill量、chunk阈值、prefix命中或DP到达状态；max_num_seqs相同不强制实际batch相同。</p><p><b>metadata修复仍保留：</b>#22194包括共享可见长度、active slot范围及适用配置下的流依赖。当前21次helper仍要检查等价组并回移／验证复用，不宣布已经修复。A3无producer时保持同步准备，不把A5异步producer的收益直接算到A3；本轮Host prepare_attn均值85.98ms（范围80.30～94.45ms）。2.73ms仅是helper设备驻留，不能据此给整个修复的CPU／端到端收益设上限；Host墙钟含别的构建、提交及等待，需单因素回移验证。</p><p><b>Engram默认：</b>已核对vLLM v0.32.0固定tag：VllmConfig._resolve_and_verify_engram_config检测模型engram_layer_ids，缺省时创建EngramConfig，cpu_offload=true。Ascend运行时还检查模型声明与解析后的配置；因此不必在脚本显式写engram-config才有Engram。A3多流开关默认false，与功能是否启用分开。本包六个相同shape step共12次UVA查表，均在主流，和其他本step任务交集为0。</p><p><a href="#src-tail-trim">裁剪源码</a> · <a href="#src-engram-auto">0.32自动补配置</a> · <a href="#src-engram-defaults">默认CPU offload</a> · <a href="#src-engram-config">Ascend多流默认</a></p></section>'
    detail += '<section id="rank-proof"><h2>强制均衡与快慢rank：全部七轮</h2><p>STRING_IDS找到force_eplb.py:get_force_eplb_topk；按PYTORCH_API的type=50003范围逐step归入真实Runner与sample_tokens。16个DP各301次，其中每step主模型40次、草稿3次，共4816次。当前对应调用者只有enable_force_eplb分支会取这张确定性round-robin表；profile-run随机均衡走另一个分支，不是这里的证据。</p><p>112个目标执行的HcPre/Post、MegaMoE与QLI由完整物理任务键关联到Host算子，再按40层作用域归属，未按设备时间最近邻猜层。轮次对齐还核对完整层序与最后层结束离散：七轮为0.081～0.315ms，支持本节点采到了对应的七个轮次；另一台P未采，仍不能找全组最后到达者。</p>'
    detail += table(
        ["step", "40层最小／最大ms", "MegaMoE最小／最大ms", "QLI最小／最大ms", "最后层结束差ms"],
        [
            [
                r["step"],
                f"{r['target_min_ms']:.3f}／{r['target_max_ms']:.3f}",
                f"{r['mega_min_ms']:.3f}／{r['mega_max_ms']:.3f}",
                f"{r['qli_min_ms']:.3f}／{r['qli_max_ms']:.3f}",
                f"{r['layer39_exit_spread_ms']:.3f}",
            ]
            for r in ranks["rounds"]
        ],
    )
    detail += '<p>首轮MegaMoE累计422.64～544.77ms，但QLI为40.36～152.08ms；阶段之间有明显时间转移。某rank更早进入collective，可能在MegaMoE内等待；某rank的上游QLI／输入较慢，进入MegaMoE反而更晚、驻留更短。因此只按MegaMoE总耗时排物理快慢卡会误判。结束时间被同步拉齐，也不证明不存在真正的计算或环境慢点。</p><p>step3首层MegaMoE所有采到的rank约522.29～523.45ms，进／出离散约1.10／0.17ms；这说明异常没有在本节点呈现为500ms的进入离散，优先检查未采P侧rank或融合算子内部阶段，不能直接断言网络、硬件或某张卡故障。强制路由均衡不保证padding、输入到达、通信和设备时间完全一致。</p><p><a href="rank_recheck.json">逐轮／逐层／强制均衡证据JSON</a> · <a href="rank_rounds.csv">112个DP×step统计CSV</a> · <a href="force_eplb_calls.json">4816次调用分布</a> · <a href="#src-force-selector">开关分支</a> · <a href="#src-force-helper">确定性路由表入口</a></p></section>'
    detail += '<section id="plans"><h2>计划对应源码与限制</h2>'
    for p in plans:
        detail += f"<h3>{esc(p['title'])}</h3><p>{esc(p['action'])}</p><p>{esc(p['limit'])}</p>"
    detail += '<p>共享专家更新：上游#22207已于2026-11-23合入main，提供A3 W8A8的enable_fused_mc2=3路径。当前指定目录4ec6dc77仍只接受旧接口，不能直接改参数；先核对mode3前置依赖和CANN ABI。原生共享融合优先核对，B08多流适配作为条件不具备时的备选，两者不重复计收益。<a href="https://github.com/vllm-project/vllm-ascend/pull/22207">PR</a> · <a href="upstream_opportunities.json">固定状态快照</a></p><p>DeepInfer A3 Engram Gate可以适配到ops/triton，由Triton Ascend运行；无需先改写为AscendC或放进csrc。当前尚无本地迁移后的NPU实测。<a href="https://github.com/lang-free/DeepInfer/blob/61eaf4058d5aae1ba61eb725dded86b8117fdc8e/deepinfer/ascend_910c/ops/engram_gate.py">固定候选</a>。</p>'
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
