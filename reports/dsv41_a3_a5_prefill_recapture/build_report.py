#!/usr/bin/env python3
"""Build the concise P recapture report and its source/measurement evidence."""
# ruff: noqa: E501

from __future__ import annotations

import csv
import hashlib
import html
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHA = "36b73a9c431d12e7b462f34c89de1da9b18b278d"
SOURCES = [
    (
        "replay",
        "vllm_ascend/models/deepseek_v41/decoder_replay_layers.py",
        80,
        135,
        "在最后一个 KV source 后进入尾部行 replay；不是后半段换了更快的模型。",
    ),
    (
        "rows",
        "vllm_ascend/models/deepseek_v41/decoder_replay_state.py",
        258,
        299,
        "按请求判断 prefill，保留 min(query_len, window) 行；跨 DP 协调后才执行压缩后的 batch。",
    ),
    (
        "engram",
        "vllm_ascend/models/deepseek_v41/model.py",
        1296,
        1325,
        "源码提供 eager／FULL 的异步准备能力；是否真正发生重叠必须查这次设备时间线。",
    ),
    (
        "consumer",
        "vllm_ascend/models/deepseek_v41/model.py",
        1629,
        1655,
        "Engram 消费者支持等待就绪事件，查表完成与消费者依赖必须同时满足。",
    ),
    (
        "shared",
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        338,
        345,
        "本参考实现的共享专家融合同时受 MegaMoE 路径、硬件能力与算子接口约束。A3 不能据此直接强开 A5 分支。",
    ),
    (
        "mega",
        "vllm_ascend/ops/fused_moe/moe_comm_method.py",
        562,
        584,
        "MegaMoE 一次调用传入通信缓冲、专家权重和路由；其驻留时间不能拆成纯 GEMM 时间。",
    ),
    (
        "indexer",
        "vllm_ascend/models/deepseek_v41/indexer.py",
        263,
        280,
        "Q 投影、RoPE、权重投影、query 量化是独立步骤；packed-cache 与普通 INT8 接口另行分支。",
    ),
    (
        "kv",
        "vllm_ascend/models/deepseek_v41/cache_config.py",
        45,
        108,
        "主 Attention KV 与 Indexer cache 分开配置；权重量化不决定 KV dtype。",
    ),
]
GROUPS = [
    ("MegaMoE：路由专家＋发送／回收", ["MoE-Fused"], "先定位通信、等待与计算；不能把整项当作可省的 GEMM。"),
    ("Indexer：历史筛选", ["Indexer/DSA"], "A3 含8次 QLI V2；QW前处理仍分开。"),
    ("Attention 投影", ["Attn-Proj"], "BF16／FP8及当前 query 不同，绝对值不代表同工作量效率。"),
    ("Attention 核心", ["Attn-Core"], "A3 SparseFlashMla／A5 MQ-SMLA，二者均已有融合核心。"),
    ("HC 隐藏状态混合", ["MHC/HC"], "两边均为80次 HcPre＋80次 HcPost／MhcPost。"),
    ("共享专家", ["MoE-SharedExpert"], "A3 独立执行；A5 主模型已并入 MegaMoE。"),
    ("Engram 层内计算", ["Engram"], "查表在本窗口之前；A5 本样本未执行 Engram。"),
    ("MoE 路由／边界处理", ["MoE-Gate", "MoE-Boundary/TP"], "A3 TP=1；此项不代表存在 TP all-gather。"),
    ("Norm／量化", ["Norm/Quant"], "独立归属的规范化与量化任务。"),
    ("KV 压缩／RoPE／写回", ["KV/RoPE"], "与投影重叠的时间记入重叠项，不能按此列判断计算量大小。"),
    (
        "其他任务",
        [
            "Embedding",
            "Device-Metadata",
            "Sampling/Head",
            "Layout/Boundary",
            "Draft-Context",
            "MoE-RoutedExpert",
            "MoE-Dispatch/Combine",
            "Other/unlinked tasks",
        ],
        "当前40层范围内的其他 Device 任务。",
    ),
    ("跨模块重叠", ["Cross-module overlap"], "多个模块同时活动的时间只记一次。"),
    ("任务间隙", ["Task gap"], "未被当前任务覆盖；不等同于纯 Host 时间或可全部消除的收益。"),
]


def esc(value):
    return html.escape(str(value))


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def page(title, body):
    css = """*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#193344;font:15px/1.7 system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:28px 24px 65px}h1{font-size:30px;line-height:1.3}h2{font-size:21px;margin-top:0}h3{font-size:17px}a{color:#126b83}p,td{overflow-wrap:anywhere}section{background:white;border:1px solid #dce5ec;border-radius:9px;padding:22px;margin:20px 0}nav{display:flex;flex-wrap:wrap;gap:10px 22px}.small,footer{font-size:13px;color:#526d7e}.note{background:#fff3dc;border-left:4px solid #bf8b29;padding:12px 16px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:20px 0}.card{padding:15px;border:1px solid #dce5ec;border-top:4px solid #217b8d;background:white;border-radius:6px}.card b{display:block;font-size:24px}.scroll{overflow:auto}table{width:100%;min-width:740px;border-collapse:collapse;font-size:13px}td,th{padding:10px;text-align:left;vertical-align:top;border-bottom:1px solid #dce5ec}th{background:#eaf2f6}td{font-variant-numeric:tabular-nums}summary{cursor:pointer;color:#126b83}details{margin:15px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf2f5;padding:14px;font-size:12px;max-height:440px;overflow:auto}@media(max-width:720px){main{padding:16px 12px}.cards{grid-template-columns:1fr}h1{font-size:25px}section{padding:16px 12px}}"""
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title><style>{css}</style></head><body><main>{body}<footer>仅离线分析，无线上推理配置或运行代码变更。原始数据未发布。</footer></main></body></html>\n'


def source_evidence():
    result = []
    for key, path, start, end, note in SOURCES:
        raw = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{SHA}:{path}"])
        lines = raw.decode().splitlines()
        result.append(
            dict(
                id=key,
                path=path,
                sha=SHA,
                file_sha256=hashlib.sha256(raw).hexdigest(),
                start=start,
                end=end,
                note=note,
                snippet="\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1)),
            )
        )
    (HERE / "sources.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def module_rows(a, b, window):
    av, bv = a["windows"][window]["ms"], b["windows"][window]["ms"]
    assert set(av) | set(bv) <= {k for _, members, _ in GROUPS for k in members}
    result = [
        dict(
            module=label, a3_ms=sum(av.get(k, 0) for k in members), a5_ms=sum(bv.get(k, 0) for k in members), note=note
        )
        for label, members, note in GROUPS
    ]
    for label, sample in (("a3", a), ("a5", b)):
        assert abs(sum(r[f"{label}_ms"] for r in result) - sample["windows"][window]["wall_ms"]) < 1e-6
    return result


def module_table(rows, a, b, window, notes=False):
    rendered = [
        [esc(r["module"]), f"{r['a3_ms']:.2f}", f"{r['a5_ms']:.2f}"] + ([esc(r["note"])] if notes else []) for r in rows
    ]
    rendered.append(
        [
            "<b>合计</b>",
            f"<b>{a['windows'][window]['wall_ms']:.2f}</b>",
            f"<b>{b['windows'][window]['wall_ms']:.2f}</b>",
        ]
        + (["各纳秒只计一次；舍入可能相差0.01ms。"] if notes else [])
    )
    return table(["模块／时间归属", "A3 DP0 ms", "A5 DP0 ms"] + (["说明"] if notes else []), rendered)


def priority_overview(proof):
    old, latest, a5 = proof["old_a3"], proof["current_a3"]["stats"], proof["a5"]
    rows = []
    for label, key, unit in (
        ("输入／元数据准备的设备任务数", "device_tasks", ""),
        ("Host准备阶段，含同步等待", "host_prepare_ms", " ms"),
        ("准备kernel执行时间，重叠去重", "device_kernel_union_ms", " ms"),
    ):
        render = (lambda x: str(int(x))) if not unit else (lambda x: f"{x:.2f}")
        rows.append(
            [
                label,
                render(old[key]) + unit,
                f"{render(latest[key]['minimum'])}～{render(latest[key]['maximum'])}{unit}",
                render(a5[key]) + unit,
            ]
        )
    return (
        "<p><b>两轮共同存在的是准备链路偏重；本轮采到的16个DP都有约1600个准备任务。</b>"
        "下表旧A3为P.rar的DP4×TP4真实执行，本轮为10_p.tar.gz的DP32×TP1、本节点16个DP；A5为既有DP0。"
        "Host时间包含等待，kernel并集不含独立HCCL，两行不能相加，也不用于计算同工作量速度比。</p>"
        + table(["准备阶段指标", "旧A3", "本轮A3各DP范围", "A5 DP0"], rows)
        + '<p class="small"><a href="details.html#priority-proof">各DP、跨轮证据及当前目录源码</a> · <a href="priority_evidence.json">复算数据</a></p>'
    )


def priority_details(proof):
    current = proof["current_a3"]
    rows = [
        [
            r["dp"],
            r["device_tasks"],
            f"{r['host_prepare_ms']:.2f}",
            f"{r['device_kernel_union_ms']:.2f}",
            f"{r['dp_sync_ms']:.2f}",
            f"{r['prepare_attn_ms']:.2f}",
        ]
        for r in current["workers"]
    ]
    body = '<section id="priority-proof"><h2>下一步优先事项的跨轮证据</h2>' + priority_overview(proof)
    body += table(["DP", "准备任务数", "Host准备ms", "准备kernel并集ms", "DP同步调用ms", "prepare_attn调用ms"], rows)
    body += (
        f"<p>旧A3的DP同步调用88.34ms、prepare_attn调用116.94ms；本轮分别为101.53～264.57ms、121.86～150.20ms。"
        f"本节点16个DP同步进入时刻相差{current['same_node_sync_entry_spread_ms']:.2f}ms，退出相差{current['same_node_sync_exit_spread_ms']:.2f}ms。"
        "这支持存在到达不齐，不能将整个同步调用解释成网络传输时间；另一台P的16个rank未采到，全组最后到达者仍需补证。"
        "这些调用位于Host准备阶段内，不能再次累加到该阶段。</p>"
        "<p>两轮A3各42次RepeatInterleave均关联到捕获栈的build_replay_swa_visible_lens：常规metadata构建21次，compact replay构建21次；"
        "A5准备阶段2次。旧A3该算子驻留和7.469544ms，本轮DP0为8.139983ms，A5为0.026997ms。"
        "这说明构建路径和次数不同；各组的长度、窗口、缓存和replay坐标是否等价须先核对，不能直接合并成一次。</p>"
        "<p>旧A3的MegaMoE驻留299.701109ms仅含路由专家及分发／回收，独立共享专家15.344307ms还含TP4相关通信；"
        "A5的305.171800ms已经包含共享专家。本轮A3仍独立执行共享专家，驻留和10.59～16.45ms。"
        "这些驻留和不能直接相加当作MoE墙钟，不能据299.70&lt;305.17判旧A3完整MoE更快。</p>"
        "<p>40层之前的表格区间是首个关联Device任务到layer0首个HcPre。A3 DP0首任务在Runner入口后1.39ms，A5在308.75ms；"
        "两边layer0分别在446.85ms和309.69ms开始。因此445.45／0.94ms只解释各自时间轴，不能直接当作完整准备阶段的耗时差。"
        "A5有些准备任务与模型层执行重叠，上表按提交调用栈归属，而非只截取layer0之前的设备任务。</p>"
        "<details><summary>当前指定目录的共享专家融合入口</summary><p>核对目录为/home/gengc/code/open_source/vllm/。"
        "入口限制W4A8MXFP，并检查MegaMoE、硬件能力与共享接口；A3 W8A8不能通过强开现有分支获得融合。"
        "以下为12月4日的目录快照，当时dsa_v41.py未找到采集栈中的build_replay_swa_visible_lens；"
        '12月7日已进一步核对release／RFC，版本结论见<a href="#progress-proof">最新进展</a>。不是维测新增了该helper。</p>'
    )
    for source in proof["current_sources"]:
        body += f"<p><code>{esc(source['repo'])}/{esc(source['path'])}</code> · 当前HEAD {source['revision'][:12]} · 文件SHA256 {source['file_sha256']}</p><pre>{esc(source['snippet'])}</pre>"
    return (
        body
        + "<p>这些源码快照来自当前目录，不冒充采集镜像的精确SHA。原始调用栈与统计文件的SHA保存在priority_evidence.json。</p></details></section>"
    )


def progress_details(progress):
    body = '<section id="progress-proof"><h2>12月7日：版本核对与小步实施依据</h2>'
    body += f"<p>{esc(progress['status'])}</p><p>{esc(progress['version_note'])}</p>"
    body += table(
        ["分支快照", "固定SHA／源码", "同batch可见长度复用", "单次helper仍有repeat_interleave"],
        [
            [
                esc(r["label"]),
                f'<a href="{esc(r["source_url"])}">{r["sha"][:12]}</a>',
                "已有" if r["batch_visibility_cache"] else "缺少",
                "是" if r["helper_still_uses_repeat_interleave"] else "否",
            ]
            for r in progress["versions"]
        ],
    )
    body += (
        '<p><a href="https://github.com/vllm-project/vllm-ascend/pull/22194">#22194</a>已进入0.32，'
        '<a href="https://github.com/vllm-project/vllm-ascend/pull/24094">#24094</a>将对应release改动带入当前RFC。'
        '回移以release适配为起点，先核对依赖；不要整包移植<a href="https://github.com/vllm-project/vllm-ascend/pull/20508">#20508</a>中的A5专用planner／packed-cache接口。'
        "通用batch缓存与CPU视图复用可作用于A3；A5的producer／stream路径有硬件与cache格式条件，不能据此承诺A3异步规划收益。</p>"
        '<p><a href="https://github.com/vllm-project/vllm-ascend/pull/24260">#24260</a>截至本次核对仍未合入。'
        "它减少单次构建中的高级索引，与跨组复用分开验证；已有CPU等价性验证不能代替A3 NPU正确性与性能。"
        '<a href="https://github.com/vllm-project/vllm-ascend/pull/19286">#19286尾部图执行</a>属于另一个更大范围的候选，暂不与前两项混测。</p>'
    )
    audit = progress["dp_entry_audit"]
    body += table(
        ["本节点同步到达差的拆解", "ms"],
        [
            ["DP15相对DP6的Runner入口差", f"{audit['worker_entry_difference_ms']:.5f}"],
            ["两者Runner入口至同步前的耗时差", f"{audit['local_pre_sync_difference_ms']:.5f}"],
            ["两者同步到达差（上两项之和）", f"{audit['arrival_difference_ms']:.5f}"],
            ["本机16DP同步退出时刻离散", f"{audit['exit_spread_ms']:.5f}"],
        ],
    )
    body += (
        "<p>本轮顺序：请求状态更新 → DP同步 → 输入准备 → Attention／replay metadata → 40层。"
        "metadata位于同步之后，不能解释同一轮同步前的晚到；优化它可能改善本轮后续或后续轮次，须用时间线验证。"
        "Runner入口差也尚未分成EngineCore下发、RPC排队与CPU调度，另一台P未采，仍不确定全组最后到达者。</p>"
        f"<p>{esc(progress['historical_diagnostics'])}</p>"
        "<details><summary>固定版本源码片段与验证计划</summary>"
    )
    runner = progress["runner_source"]
    body += f'<h3>Core调用顺序</h3><p>{esc(runner["note"])} <a href="{esc(runner["source_url"])}">{runner["sha"][:12]} · GPUModelRunner.execute_model</a></p>'
    body += "".join(f"<pre>{esc(snippet)}</pre>" for snippet in runner["snippets"])
    for version in progress["versions"]:
        body += f"<h3>{esc(version['label'])}</h3><p>{esc(version['source_path'])} · 文件SHA256 {version['source_sha256']}</p><pre>{esc(version['snippet'])}</pre>"
    for plan in progress["plans"]:
        body += f"<h3>{esc(plan['label'])}：{esc(plan['title'])}</h3><p>{esc(plan['action'])}</p><p>验收：{esc(plan['validation'])}</p><p>状态：{esc(plan['status'])}</p>"
    body += '</details><p><a href="progress_20261207.json">完整版本快照、PR状态与计划JSON</a> · <a href="report.html#next">返回计划简表</a></p></section>'
    return body


def main():
    data = json.loads((HERE / "analysis.json").read_text())
    priorities = json.loads((HERE / "priority_evidence.json").read_text())
    progress = json.loads((HERE / "progress_20261207.json").read_text())
    a, b = data["a3"][0], data["a5"]
    sources = source_evidence()
    ref = lambda name, label: f'<a href="details.html#src-{name}">{label}</a>'
    body = '<div class="small">DeepSeek V4.1 · P侧复采 · 10_p.tar.gz · 更新2026-12-07</div><h1>A3 P侧进展与小步优化计划</h1>'
    body += '<p class="note">本页保留10_p.tar.gz的历史分析。新包前段已达到约12k query，<a href="../dsv41_a3_a5_prefill_1207/report.html">最新P模块对照与优化顺序请看这里</a>。</p>'
    body += "<p><b>16个 DP 各采到1次完整真实执行，其后各4次为 dummy；这次可以核对真实执行路径和模块分布。</b>前段 query 只有1792～2816，与 A5 的11791仍不一致，不能据此给出同工作量性能比或预计优化收益。</p>"
    body += '<nav><a href="#progress">最新进展</a><a href="#next">优化点与计划</a><a href="#time">整体与前后20层</a><a href="#modules">模块对照</a><a href="#findings">采集结论</a><a href="details.html">详细证据</a><a href="../dsv41_a3_a5_pd_latest/report.html#decode">D侧报告</a><a href="../dsv41_a3_a5_fusions/index.html#deepinfer">DeepInfer迁移候选</a></nav>'
    body += '<section id="progress"><h2>最新进展</h2><ul>'
    body += "".join(f"<li>{esc(fact)}</li>" for fact in progress["findings"])
    body += '</ul><p><b>本次新增的是代码与版本核对，性能基线未变，尚无优化后收益。</b>先做两个有现成方案的小改动，DP晚到与MegaMoE放大并行定位。<a href="details.html#progress-proof">版本、源码与PR依据</a></p></section>'
    body += f'<div class="cards"><div class="card">完整真实40层<b>16次</b><span class="small">每个 DP 一次；不是16轮独立重复实验</span></div><div class="card">DP0 主模型40层<b>{a["windows"]["target_layers"]["wall_ms"]:.2f} ms</b><span class="small">已有 A5：{b["windows"]["target_layers"]["wall_ms"]:.2f} ms，工作量未对齐</span></div><div class="card">DP0 MegaMoE 驻留<b>{a["windows"]["target_layers"]["ms"]["MoE-Fused"]:.2f} ms</b><span class="small">约占40层窗口71.6%；包含发送、专家计算与回收</span></div></div>'
    body += '<section id="time"><h2>整体与前后20层</h2><p class="small">主表固定使用两边已有的 DP0；A3 的全部16个 DP 已核对，40层窗口为949.60～979.45ms。仅采到 EP32 中本节点的16个 ranks，不能定位全组最慢 rank。</p>'
    phase_keys = [
        ("40层之前的任务及间隙", "before_layers"),
        ("第0～19层", "layers_0_19"),
        ("第20～39层", "layers_20_39"),
        ("40层之后：输出头、采样、草稿与收尾", "after_layers"),
        ("Device任务窗口合计", "full"),
    ]
    body += table(
        ["范围", "A3 DP0 ms", "A5 DP0 ms"],
        [
            [name, f"{a['windows'][key]['wall_ms']:.2f}", f"{b['windows'][key]['wall_ms']:.2f}"]
            for name, key in phase_keys
        ],
    )
    body += f"<p>完整窗口由当前执行关联的首个 Device 任务至末个任务完成界定；不是纯算子和，也不含 tokenizer／scheduler 排队。A3 DP0 全窗口的任务间隙共{a['windows']['full']['ms']['Task gap']:.2f}ms，其中绝大部分位于40层之前，单列处理。</p>"
    body += "<details><summary>为什么还要单看第20层和第21～39层</summary>"
    body += table(
        ["范围", "A3 DP0 query／ms", "A5 DP0 query／ms"],
        [
            [
                "第0～19层",
                f"2048／{a['windows']['layers_0_19']['wall_ms']:.2f}",
                f"11791／{b['windows']['layers_0_19']['wall_ms']:.2f}",
            ],
            [
                "第20层",
                f"2048／{a['windows']['layer_20']['wall_ms']:.2f}",
                f"11791／{b['windows']['layer_20']['wall_ms']:.2f}",
            ],
            [
                "第21～39层",
                f"1024／{a['windows']['layers_21_39']['wall_ms']:.2f}",
                f"768／{b['windows']['layers_21_39']['wall_ms']:.2f}",
            ],
        ],
    )
    body += (
        "<p>代码在最后一个 KV source 之后压缩后续执行行；这次 A3 的第21层起确实进入 decoder replay，不能把后20层的更短时间解释成每层效率更高。"
        + ref("replay", "调用入口")
        + " · "
        + ref("rows", "行选择与DP协调")
        + "</p></details></section>"
    )
    rows = module_rows(a, b, "target_layers")
    body += '<section id="modules"><h2>主模型40层：每项相加等于窗口</h2><p class="small">这是各自样本的绝对耗时排布。独占时间＋跨模块重叠＋任务间隙相加等于40层窗口；不把重叠重复分摊给模块。</p>'
    body += module_table(rows, a, b, "target_layers", notes=True)
    body += "<p><b>当前40层窗口相差379.12ms；MegaMoE 驻留相差380.38ms，观测差额主要落在这一项。</b>但 EP32／EP8、专家负载、W8A8／MXFP4及跨节点到达等待都不同，尚不能把它定性成 A3 算子实现慢。采集窗口内部分ranks还出现AICPU通道初始化，当前数据还不能视为稳定态基准。其他模块耗时较低也不能据此判定效率更高。</p>"
    body += (
        "<details><summary>前20层／后20层各模块</summary><h3>第0～19层</h3>"
        + module_table(module_rows(a, b, "layers_0_19"), a, b, "layers_0_19")
        + "<h3>第20～39层</h3>"
        + module_table(module_rows(a, b, "layers_20_39"), a, b, "layers_20_39")
        + "</details></section>"
    )
    body += '<section id="findings"><h2>这次新确认的事项</h2>'
    body += table(
        ["事项", "本次真实 A3 P 证据", "结论"],
        [
            [
                "Engram 查表是否被掩盖",
                "16个 DP 各2次 UVA gather/dequant，合计0.69～1.11ms；与其他 Device 任务重叠为0，均在首个 HcPre 前完成。",
                "本窗口的查表没有被模型计算掩盖；DP0约0.81ms。层内 Engram 计算另为11.18ms，不能与查表混为一项。",
            ],
            [
                "共享专家是否已并入 MegaMoE",
                "A3每层独立2次 QuantBatchMatmulV3＋1次 DequantSwigluQuant；A5主模型共享专家已并入 MegaMoE。",
                "融合路径差异仍成立；A3当前接口能力需适配，不能直接强开A5分支。",
            ],
            [
                "Indexer／KV压缩前后处理",
                "A3：独立Q投影、量化、RoPE及pool/cache_update；A5：8次QW前处理融合、3次CompressorV2及融合KV写回。",
                "保留为兼容性核对和接线候选；不能直接复用A5的packed-cache／MX格式接口。",
            ],
            [
                "MQ-SMLA",
                "A3每层SparseFlashMla；A5为MQ-SMLA。",
                "两边均有融合Attention核心。MQ指混合量化，不应列为A3完全缺失Attention融合。",
            ],
            [
                "A3 KV精度",
                "真实SparseFlashMla中，q、窗口KV和存在的压缩KV输入均为BF16。Indexer K独立为INT8。",
                "主Attention KV为BF16；与W8A8权重量化分别判断。",
            ],
        ],
    )
    body += (
        "<p>"
        + ref("engram", "Engram准备能力")
        + " · "
        + ref("consumer", "消费者等待")
        + " · "
        + ref("shared", "共享专家融合条件")
        + " · "
        + ref("indexer", "Indexer分支")
        + " · "
        + ref("kv", "KV格式")
        + ' · <a href="task_proofs.csv">实际任务shape／dtype证据</a></p></section>'
    )
    body += '<section id="next"><h2>下一步：两个小改动，两个并行定位项</h2>'
    body += "<p>顺序按已有方案的确定性、改动范围和验证成本安排；不是按A3／A5绝对差额推算收益。前两项主要作用于缓存命中／replay路径。</p>"
    body += table(
        ["顺序／位置", "具体动作", "计划与完成标准"],
        [
            [
                '先做 · 元数据准备<br><a href="../llm_service_optimization/index.html#task-A05">A05</a>',
                '接入已有replay元数据复用：旧0.32／旧RFC以<a href="https://github.com/vllm-project/vllm-ascend/pull/22194">#22194</a>为回移候选；当前RFC已包含，只核对是否命中。复用同batch可见长度和CPU query／seq视图，无需新增融合算子。',
                "①确认运行SHA与缺失项；②最小回移并做数值／生命周期回归；③同配置A/B，交付实际构建次数、准备时间和完整step变化。上游已合入，A3收益待测。",
            ],
            [
                '随后 · 单次索引构建<br><a href="../llm_service_optimization/index.html#task-B03">B03</a>',
                '在复用生效后评估<a href="https://github.com/vllm-project/vllm-ascend/pull/24260">#24260</a>：先按请求算基值，再展开到token，减少四次高级索引。属于框架张量计算改写，不改Attention／MoE内核。',
                "①先取得复用后的新基线；②覆盖变长、空请求、replay floor及整数dtype；③做A3 NPU输出回归，再核对Index／Check任务数和完整step。PR尚未合入，硬件收益待验证。",
            ],
            [
                '并行定位 · DP晚到<br><a href="../llm_service_optimization/index.html#task-A04">A04／C03</a>',
                "本机同步到达差163.13ms，其中141.26ms已出现在Runner入口差。补EngineCore调度完成→RPC发送／接收→Runner入口→状态更新完成→同步前后打点，先定位入口前的延迟。",
                "两台P按同一collective轮次交付32DP时间线及全组最后到达者；不新增NPU同步／barrier。查实后才改下发、排队或本地处理。定位本身不计优化收益。",
            ],
            [
                '并行定位 · 层内MegaMoE<br><a href="../llm_service_optimization/index.html#task-B05">B05</a>',
                "暖机后补齐EP32同轮同层的有效／接收token、专家负载与阶段时间，拆Dispatch、专家计算、Combine和等待；通信掩盖不足仍待证实。",
                "交付框架到达、负载、通信或计算的归因，再明确改哪段代码。共享专家先核对A3 W8A8接口；当前W4A8MXFP分支不能直接强开。算子内实现修改后置。",
            ],
        ],
    )
    body += "<details><summary>统一实验顺序、暂缓项与收益口径</summary><ol>"
    body += "".join(f"<li>{esc(step)}</li>" for step in progress["experiment_steps"])
    body += f"</ol><p>{esc(progress['deferred'])}</p><p>{esc(progress['limits'])}</p><p>交付表固定列：基线、仅复用、复用＋索引精简；每列记录准备Host／Device时间、40层与完整step、TTFT／吞吐、正确性和重复运行波动。收益只登记A3同配置A/B的实测差。</p></details>"
    body += '<details id="mega-next"><summary>本轮新增放大项：MegaMoE，单列定位，不当作跨轮共同慢点</summary><p>旧A3为EP16、MegaMoE约299.70ms，A5为EP8、约305.17ms且已含共享专家；本轮跨两台P的EP32为570.71～730.37ms。EP规模和跨节点拓扑会改变通信、负载与等待，但尚未证实主要差额就是通信未被计算掩盖。</p><p><b>P0 · B05：</b>补齐32个EP rank、同轮同层的有效／接收token和专家负载，拆Dispatch／Combine暴露通信、专家计算及等待；内部阶段不可见时使用算子诊断或可控路由微基准。交付框架到达／路由问题、通信重叠问题或内核问题的归因，再决定实施点。</p></details>'
    body += "<p>本包有prefix-cache replay的执行证据，属于缓存复用后的尾部prefill／重算，不能当作完整无缓存128k长chunk。用于长chunk的下一轮需排除本地prefix及Store外部缓存命中、保留P→D交接，并核对实际调度token数。DP0可确认8条请求合计2048 query，不能仅凭shape认定每条都为256；逐请求长度须读取边界值。</p></section>"
    body += '<p class="small"><a href="worker_summary.csv">16个DP汇总CSV</a> · <a href="modules.csv">40层模块CSV</a> · <a href="analysis.json">全部派生数据</a> · <a href="mindie_check.json">MindIE独立窗口核对</a></p>'
    (HERE / "report.html").write_text(page("A3 P侧进展与小步优化计划", body))

    detail = '<h1>P侧复采：证据与边界</h1><nav><a href="report.html">返回简表</a><a href="worker_summary.csv">DP汇总</a><a href="task_proofs.csv">任务锚点</a><a href="sources.json">源码快照</a></nav>'
    detail += (
        "<section><h2>采集与可比性</h2><p>归档SHA256：<code>"
        + data["archive"]["sha256"]
        + "</code>。16个Worker均为TP0，元数据中的EP／MC2成员为0～31。每个Worker共5次目标模型调用：第1次不在dummy scope内，后4次在同线程的_dummy_run／execute_dummy_batch内；真实调用均有80次HcPre、80次HcPost和完整40层模块。总计16次真实、64次dummy，不把dummy的专家任务算到主表。</p>"
    )
    detail += table(
        ["条件", "A3本次", "A5既有样本"],
        [
            ["拓扑", "DP32×TP1／EP32；仅本节点DP0～15", "DP8×TP1／EP8；本表使用DP0"],
            ["每步请求／query", "7～11请求；0～20层1792～2816，21～39层896～1408", "6请求；0～20层11791，21～39层768"],
            ["量化／缓存", "W8A8专家；主KV为BF16", "MXFP4路由专家；FP8投影和共享专家；混合量化packed KV"],
            ["Runner／CANN", "MRV2／9.2.1", "MRV1／9.3.0"],
            ["样本量", "每DP仅1次真实step；同一EP组的相关观测", "沿用既有单次P执行账本"],
            ["输入历史", "用户描述128k；此包不含逐请求seq_len数值", "实际历史长度值未复核"],
            [
                "采集附加开销",
                "with_modules=true、profile_memory=true、with_stack=false",
                "见原始报告元数据；未构造相同采集开销对照",
            ],
        ],
    )
    detail += "<p>各DP的设备任务采集跨度约3.72～3.93秒，不代表完整请求耗时。real调用的query=request_count×256，replay段为request_count×128；这是batch总量与请求数的关系，未记录逐请求长度值，不能反推出每个请求所有历史token。</p><p>默认验收脚本的min-query=4096门槛不通过，但这里的“没有完整大query样本”不能翻译成“没有真实prefill”。完整性、是否dummy和query门槛分别判定。本报告对16个真实执行逐一校验40层完整性。</p></section>"
    detail += (
        "<section><h2>全部Worker</h2>"
        + table(
            ["DP", "请求数", "0～20层query", "21～39层query", "40层ms", "查表ms／重叠ms"],
            [
                [
                    r["dp"],
                    r["actual_requests"],
                    r["hc_query"]["0"][0],
                    r["hc_query"]["21"][0],
                    f"{r['windows']['target_layers']['wall_ms']:.3f}",
                    f"{r['lookup']['union_ms']:.3f}／{r['lookup']['overlap_other_ms']:.3f}",
                ]
                for r in data["a3"]
            ],
        )
        + "<p>16个DP的MegaMoE主模型驻留总和范围570.71～730.37ms。每层进度与任务驻留受同组其他ranks影响；这些数值不构成16次独立快慢卡实验。</p></section>"
    )
    detail += (
        "<section><h2>计时与关联方法</h2><p>使用PyTorch connection group→CANN connection→TASK的关联，再按同线程完整Python／nn.Module父作用域确定阶段、层和功能模块。另对每个A3选中任务的startNs＋streamId＋taskId与connectionId精确交叉校验。主表DP0和A5窗口均无未关联任务；其他A3 ranks的少量RunAicpuChannelInitV3没有Host关联，保留在未关联任务桶，不误记成空闲或模型计算。未用Host返回时刻代替NPU完成。</p><p>RunAicpuChannelInitV3出现在部分rank的40层之前，例如DP6的CSV第15、25、146、199行。这证明窗口包含AICPU通道初始化活动，不能证明MegaMoE慢的全部原因就是初始化，也不能据此计算稳态性能。</p><p>40层从layer0首个HcPre开始，到layer39末个HcPost完成；第20层开始处分前后20层，第21层开始处进一步隔开行收缩。每个纳秒按活动模块集合划分：单模块记独占，多个记跨模块重叠，无已归属任务记间隙。算子驻留求和只作为热点证据，不与独占预算混加。</p><p>完整窗口包含前置Device准备、主模型、输出头、采样与草稿任务；若窗口内无任务，记录间隙。A3 DP0从Worker runner入口到末关联任务完成为1421.07ms；首Device任务比入口晚1.39ms，故Device任务窗口为1419.68ms。完整窗口的430.17ms空白不能全部称为Host开销或保证可省收益。</p><p>MindIE profiler以同一份DP0 CSV的精确窗口离线核对：1419.680105ms窗口、989.515040ms任务并集、430.165065ms未覆盖时间，与独立账本一致。工具没有证明跨rank时钟校准／全局轮次对齐，也没有提供685.55ms中的纯计算拆分。"
        + ref("mega", "MegaMoE调用边界")
        + "</p></section>"
    )
    detail += "<section><h2>Engram查表与层内计算分别计时</h2><p>DP0的两次_engram_host_uva_gather_dequant_kernel总并集0.806356ms，与本窗口其他Device任务并集的交集为0；最后一次查表比layer0首个HcPre早0.306286ms结束。其余15个DP同样没有重叠。因而本批样本不能声称“查表已被掩盖”。这只检查当前关联任务，没有用跨rank活动推断本rank依赖被隐藏。</p><p>这两次查表以外，DP0在40层窗口内还有11.179944ms独占Engram计算。A5所选P执行未出现Engram计算或查表，不将A3有而A5未执行的功能算作同功能差额。</p></section>"
    detail += progress_details(progress)
    detail += priority_details(priorities)
    detail += "<section><h2>固定参考源码</h2><p>以下是固定参考SHA，解释调用职责和接口约束；两边采集镜像的精确SHA未提供，不能将参考SHA冒充采集版本。实际是否执行某路径，以任务和捕获的调用栈为准。</p>"
    for s in sources:
        url = f"https://github.com/gg820827047/vllm-ascend/blob/{s['sha']}/{s['path']}#L{s['start']}-L{s['end']}"
        detail += f'<details id="src-{s["id"]}"><summary>{esc(s["note"])}</summary><p><a href="{url}">{esc(s["path"])} · {s["sha"][:12]}</a></p><pre>{esc(s["snippet"])}</pre></details>'
    detail += "</section><section><h2>复算</h2><pre>python3 analyze.py --raw /tmp/dsv41-p-10-20261203\npython3 build_report.py\npython3 verify.py</pre><p>原始DB／CSV、完整调用栈缓存和工具原始输出均在本地；公开analysis.json、task_proofs.csv、worker_summary.csv及源码快照足以审查本表数值和边界。源码和profiling均未改写。</p></section>"
    (HERE / "details.html").write_text(page("A3 P侧复采：详细证据", detail))
    with (HERE / "modules.csv").open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
