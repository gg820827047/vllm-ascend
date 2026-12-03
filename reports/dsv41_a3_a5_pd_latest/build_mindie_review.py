#!/usr/bin/env python3
"""Render a bounded MindIE cross-check without inventing optimization gains."""
# ruff: noqa: E501

from __future__ import annotations

import csv
import html
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(head, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{html.escape(str(c))}</th>" for c in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def main():
    """Recheck the durable per-window audit before publishing unchanged baselines."""
    data = json.loads((HERE / "mindie_review.json").read_text())
    rows = list(csv.DictReader((HERE / "mindie_window_checks.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 283
    for platform, expected in (("a3", 224), ("a5", 59)):
        selected = [r for r in rows if r["platform"] == platform]
        assert len(selected) == expected
        workers = sorted({r["rank"] for r in selected})
        for metric, key in (
            ("window_duration_ms", "window_ms"),
            ("busy_union_ms", "busy_ms"),
            ("full_window_uncovered_ms", "full_window_gap_ms"),
        ):
            mean = statistics.mean(
                statistics.mean(float(r[metric]) for r in selected if r["rank"] == rank) for rank in workers
            )
            assert abs(mean - data["native"]["summary"][platform][key]) < 1e-8
        for r in selected:
            assert abs((int(r["end_ns"]) - int(r["start_ns"])) / 1e6 - float(r["window_duration_ms"])) < 1e-6
            assert (
                abs(float(r["busy_union_ms"]) + float(r["full_window_uncovered_ms"]) - float(r["window_duration_ms"]))
                < 1e-8
            )
    native = data["native"]["summary"]
    phase_rows = [
        [r["phase"], f"{r['a3_ms']:.2f}", f"{r['a5_ms']:.2f}", f"{r['delta_ms']:+.2f}"] for r in data["phases"]
    ]
    phase_rows.append(
        [
            "完整Device窗口",
            f"{native['a3']['window_ms']:.2f}",
            f"{native['a5']['window_ms']:.2f}",
            f"{native['a3']['window_ms'] - native['a5']['window_ms']:+.2f}",
        ]
    )
    phase_table = table(["区间", "A3 ms", "A5 ms", "差额 ms"], phase_rows)
    modules = [
        r
        for r in data["modules"]
        if r["module"]
        in {"Attention 投影", "路由专家计算", "HC 隐藏状态混合", "Indexer 历史筛选", "采样与输出头", "Attention 核心"}
    ]
    module_table = table(
        ["模块独占时间", "A3 ms", "A5 ms", "差额 ms"],
        [[r["module"], f"{r['a3_ms']:.2f}", f"{r['a5_ms']:.2f}", f"{r['delta_ms']:+.2f}"] for r in modules],
    )
    native_table = table(
        ["完整窗口的另一种核对", "A3 ms", "A5 ms"],
        [
            [label, f"{native['a3'][key]:.2f}", f"{native['a5'][key]:.2f}"]
            for label, key in [
                ("工具识别的设备事件区间并集", "busy_ms"),
                ("完整窗口内其余时间", "full_window_gap_ms"),
                ("合计", "window_ms"),
            ]
        ],
    )
    sources = "".join(
        f'<li><a href="{html.escape(k["url"], quote=True)}">{html.escape(k["title"])}</a> · {k["tier"]} · revision {k["revision"]} · {html.escape(k["evidence_strength"])} · {html.escape(k["provenance"].get("experiment_status", "未声明组合优化实测"))}</li>'
        for k in data["knowledge"]
    )
    css = "*{box-sizing:border-box}body{margin:0;background:#f1f5f8;color:#1b3446;font:15px/1.8 system-ui,sans-serif}main{max-width:1160px;margin:auto;padding:26px 24px 60px}h1{font-size:29px;line-height:1.4}h2{font-size:21px}section{background:white;border:1px solid #dce5ec;border-radius:8px;padding:20px;margin:20px 0}.scroll{overflow:auto}table{width:100%;min-width:680px;border-collapse:collapse;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dce5ec;text-align:left;vertical-align:top}th{background:#eaf2f6}a{color:#12647f}.small{color:#526d7e;font-size:13px}.note{padding:12px 16px;background:#fff3dc;border-left:4px solid #c38a2b}summary{cursor:pointer;color:#12647f}p,li,td{overflow-wrap:anywhere}code{font-size:12px}@media(max-width:700px){main{padding:16px 12px}section{padding:16px 12px}h1{font-size:25px}}"
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MindIE复核：A3 D侧差距是否仍成立</title><style>{css}</style></head><body><main>
<p class="small">DeepSeek V4.1 · 原采集数据复核 · MindIE profiler＋本地分级知识库</p><h1>A3 D侧：原来的差距仍成立，优化收益需要另行验证</h1>
<p><b>完整Device窗口均值仍是A3 92.05 ms、A5 45.30 ms；主模型图59.94／30.74 ms，草稿图5.24／2.21 ms。</b>没有出现快慢反转。本轮重新核对已有数据，没有新增性能测试或已兑现收益。</p>
<p><a href="report.html#decode">原分模块报告</a> · <a href="optimization_tracking.html">优化跟踪表</a> · <a href="mindie_review.json">复核依据</a> · <a href="mindie_window_checks.csv">逐窗口CSV</a></p>
<section><h2>1 相同筛选、相同窗口，数值保持一致</h2><p>A3覆盖所采节点的16个Worker、224个本地step；A5为DP0、59个step。保留实际12请求、主图72／草稿60 query的完整非dummy图对，不按延迟剔除样本。A3按逐Worker均值等权，A5按该Worker样本均值。</p>{phase_table}<p class="small">均值包含长尾；原样本窗口中位数为A3 69.08 ms、A5 42.40 ms。中位数不与分模块均值拼接相加。本地step编号不作为两次采集之间的配对依据。</p></section>
<section><h2>2 原模块差距没有被知识库推翻</h2>{module_table}<p>Attention投影仍包含BF16／FP8差异；专家计算仍包含W8A8／MXFP4和EP32／EP8差异。HC已有融合。Indexer、采样链继续作为排查候选，但差额不等于可回收收益。</p><p>已有融合证据也保留：A3主图每步40次GroupedMatmulSwigluQuant；A5的Indexer QW、Compressor、KV写回等路径不同。不能把“A3没有相同算子名称”直接当成一个可打开的融合开关。</p></section>
<section><h2>3 MindIE补充了统计口径的约束</h2>{native_table}<p>上面两行是完整窗口的另一种拆分，不与模型图或模块表再次相加。MindIE事件纳入范围与原源码归属表略有区别：A3剩余时间21.58 ms与原表任务间隙21.49 ms相差约0.085 ms，数值上对应原表DMA-Copy独占项。</p><p class="note"><b>host_gap_ms不是已定位的Host耗时。</b>该字段是device_uncovered_ms的旧别名，只表示所统计设备事件未覆盖的内部区间；不能直接归因为Python、Scheduler或可省的框架时间。native wall_ms同样只取观测到的事件首尾，完整输入窗口要看window_duration_ms。</p><p>本轮以CSV复核区间；A5 DB的PMU解析触发行数上限，因此没有给出硬件利用率、带宽瓶颈或理论下界。通用7类算子分类不能替代已有的DSv4.1源码模块归属。</p></section>
<section><h2>4 优化优先级保留，但收紧立项条件</h2>
{table(["顺序", "具体核对／改动方向", "立项前必须看到"], [["1 框架衔接", "检查图前／图间重复metadata构建、可复用buffer和非必要拷贝；有证据后再做复用或跨流衔接。", "关联Host API、Device事件与依赖，排除慢rank到达等待；不把约19 ms未覆盖时间差额承诺为收益。"], ["2 已有融合接口", "Indexer QW／K写回、采样链检查A3兼容接口及当前命中；确认冗余布局转换后再移除拷贝。", "精度、布局和算子接口兼容；原始trace存在对应拆分／拷贝，且当前配置尚未命中。"], ["3 算子实现", "再做HC、Attention或专家GEMM的同shape、同精度基线。", "在A3自身固定条件下测量，不用A5量化或硬件优势直接设定收益。"]])}
<p>当前主图72、草稿60已与实际B12对应，旧的小batch图桶浪费建议继续不适用。新增DSpark去D2H建议需先证实实际设备回读；参考speculator文件未出现知识示例的同名函数，不能把示例函数或参数当成当前仓已有接口。</p>
<details><summary>知识条目本身的证据强度</summary><p>DSpark条目为hypothesis，且标明not_run_source_only。Indexer融合条目虽然标reproduced_empirical，但正文明确说明实测的是基线现象，其三因素组合尚未受控消融。因此它们提供排查方向，未提供可直接套用到本次A3的加速结果。硬件、路径和布局条件仍需逐项确认。</p><ul>{sources}</ul><p>知识文件通过MindIE官方RoutingIndex本地读取；受systemd限制的后台知识接口没有被冒充为已恢复。</p></details></section>
<section><h2>可比性结论</h2><p><b>模块差异定位可以继续，严格同等工作量的硬件／实现归因仍不成立。</b>实际B12、72／60 query和TP1已对齐；历史KV实际长度、EP规模、量化、采样设置和精确采集源码仍有未对齐或未核实项。后续特性收益以同环境A3 B0→B1验证，并回填优化跟踪表。</p><p class="small">自动compare未通过严格门禁；其相同步号配对结果不用于本报告。所有复核均为离线读取，没有操作NPU或运行新的压测。</p></section>
</main></body></html>"""
    (HERE / "mindie_review.html").write_text(page)
    print("Built MindIE review; 283 window closures verified; historical means preserved.")


if __name__ == "__main__":
    main()
