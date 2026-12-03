#!/usr/bin/env python3
"""Publish additive Device budgets and explicit comparability limits."""
# ruff: noqa: E501

from __future__ import annotations

import csv
import gzip
import hashlib
import html
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "5df63a7203cdb9328d824a27b682e77c7b9928be"
ASCEND_SHA = "36b73a9c431d12e7b462f34c89de1da9b18b278d"
GROUPS = {
    "Attention 投影": ["Attn-Proj"],
    "路由专家计算": ["MoE-RoutedExpert"],
    "HC 隐藏状态混合": ["MHC/HC"],
    "Indexer 历史筛选": ["Indexer/DSA"],
    "采样与输出头": ["Sampling/Head"],
    "Attention 核心": ["Attn-Core"],
    "KV 缓存与 RoPE": ["KV/RoPE"],
    "MoE 发送与回收": ["MoE-Dispatch", "MoE-Combine"],
    "Norm 与量化": ["Norm/Quant"],
    "词表 Embedding": ["Embedding"],
    "Engram": ["Engram"],
    "其他计算与准备": [
        "Attn-Prepare",
        "Aux/Replay-Copy",
        "DMA-Copy",
        "Device-Metadata",
        "Draft-Context",
        "Layout/Unresolved",
        "MoE-Boundary",
        "MoE-Gate",
        "MoE-SharedExpert",
    ],
    "跨模块重叠": ["Cross-module overlap"],
    "任务间隙": ["Task gap"],
    "其他轮次或未关联任务": ["Other-step/unlinked tasks"],
}
NOTES = {
    "Attention 投影": "BF16／FP8 路径不同；不把更换精度列为优化。",
    "路由专家计算": "W8A8／MXFP4、EP32／EP8不同，不能把差额全算成实现问题。",
    "HC 隐藏状态混合": "已有 HC 融合；单算子实现优化放在框架与现成融合之后。",
    "Indexer 历史筛选": "A5 已见 QW／K 写回融合；A3 接口及 INT8 格式兼容是接线前提。",
    "采样与输出头": "区分输出头 GEMM 与采样链；先核对采样参数和现有融合的命中。",
    "Attention 核心": "A3 SparseFlashMla／A5 MQ-SMLA；已有融合核心，cache ABI 不同。",
    "KV 缓存与 RoPE": "A3 主 Attention KV 为 BF16；A5 使用混合量化打包格式。",
    "MoE 发送与回收": "不同 EP 通信范围；耗时还受其他 ranks 到达时间影响。",
    "Norm 与量化": "A3 本项独占时间更低，不优先投入。",
    "词表 Embedding": "量级很小，暂缓。",
    "Engram": "A5 本样本未执行；功能差异，不能当作同功能性能差额。",
    "其他计算与准备": "Gate、共享专家、Device 元数据等；明细下载可展开。",
    "跨模块重叠": "多个模块同时活动的时间单列一次，不再分摊到各模块。",
    "任务间隙": "窗口内无归属任务；含提交／依赖等待，不能当作可省的算子时间。",
    "其他轮次或未关联任务": "保留原始关联边界，避免把它们误记成当前模型或空闲。",
}
SOURCES = [
    (
        "request-count",
        "core",
        "vllm/v1/worker/gpu/input_batch.py",
        466,
        501,
        "实际请求数来自 idx_mapping.shape[0]，不同于图的 padding 容量。",
    ),
    (
        "cache",
        "ascend",
        "vllm_ascend/models/deepseek_v41/cache_config.py",
        45,
        108,
        "A3 长 KV 明确为 BF16；Indexer K 另为 INT8。A5 物理 uint8 存储 packed FP8／FP4 与 scale。",
    ),
    (
        "a3-attention",
        "ascend",
        "vllm_ascend/attention/dsa_v41.py",
        670,
        747,
        "A3 一次 SparseFlashMla 同时接收原始窗口 KV 与压缩 KV；不是拆开的普通 QK、Softmax、PV。",
    ),
    (
        "a5-attention",
        "ascend",
        "vllm_ascend/models/deepseek_v41/mixed_quant_attention.py",
        282,
        324,
        "A5 的 MQ 是 mixed quant；qsmla 调混合量化稀疏 Attention，QKV 投影与输出投影仍在外部。",
    ),
    (
        "mq-dispatch",
        "ascend",
        "vllm_ascend/ops/packaged_attention.py",
        677,
        725,
        "框架包装将原始参数传入外部 CANN／DSL 后端；不能从名称推断更大融合范围。",
    ),
    (
        "engram-dummy",
        "ascend",
        "vllm_ascend/models/deepseek_v41/model.py",
        1184,
        1207,
        "无真实请求行时不做真实 hashing；共享表路径与 DP-sharded collective 路径须区分。",
    ),
    (
        "engram-overlap",
        "ascend",
        "vllm_ascend/models/deepseek_v41/model.py",
        1513,
        1539,
        "支持单独 producer stream 准备 Engram；是否掩盖须用真实 lookup、其他任务交集和 consumer wait 验证。",
    ),
    (
        "decoder-tail",
        "ascend",
        "vllm_ascend/models/deepseek_v41/decoder_replay_layers.py",
        48,
        76,
        "后段 replay 可仅选择尾部行执行；P 前后层不能只按层数比较工作量。",
    ),
]


def escape(value):
    return html.escape(str(value))


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def csv_write(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(workers):
    """Equal-weight worker means, with exactly the same weights for every bucket."""
    result = {}
    result["mean_device_ms"] = statistics.mean(w["mean_device_ms"] for w in workers)
    result["exclusive_ms"] = {
        k: statistics.mean(w["exclusive_ms"].get(k, 0) for w in workers)
        for k in sorted({k for w in workers for k in w["exclusive_ms"]})
    }
    result["phases"] = {
        p: dict(
            mean_ms=statistics.mean(w["phases"][p]["mean_ms"] for w in workers),
            exclusive_ms={
                k: statistics.mean(w["phases"][p]["exclusive_ms"].get(k, 0) for w in workers)
                for k in sorted({k for w in workers for k in w["phases"][p]["exclusive_ms"]})
            },
        )
        for p in ("target", "draft")
    }
    result["coarse_ms"] = {k: statistics.mean(w["coarse_ms"][k] for w in workers) for k in workers[0]["coarse_ms"]}
    return result


def module_rows(a, b):
    seen = {x for values in GROUPS.values() for x in values}
    assert set(a) | set(b) <= seen
    rows = [
        dict(
            module=label,
            a3_ms=sum(a.get(k, 0) for k in members),
            a5_ms=sum(b.get(k, 0) for k in members),
            note=NOTES[label],
        )
        for label, members in GROUPS.items()
    ]
    for r in rows:
        r["delta_ms"] = r["a3_ms"] - r["a5_ms"]
    accounting = {"跨模块重叠", "任务间隙", "其他轮次或未关联任务"}
    return sorted(rows, key=lambda r: (r["module"] in accounting, -r["delta_ms"]))


def module_table(rows, totals):
    rendered = [
        [
            escape(r["module"]),
            f"{r['a3_ms']:.2f}",
            f"{r['a5_ms']:.2f}",
            "功能差异" if r["module"] == "Engram" else f"{r['delta_ms']:+.2f}",
            escape(r["note"]),
        ]
        for r in rows
    ]
    rendered.append(
        [
            "<b>合计</b>",
            f"<b>{totals[0]:.2f}</b>",
            f"<b>{totals[1]:.2f}</b>",
            f"<b>{totals[0] - totals[1]:+.2f}</b>",
            "独占＋跨模块重叠＋其他任务＋间隙；各区间只计一次。",
        ]
    )
    return table(["模块／时间归属", "A3 ms", "A5 ms", "A3−A5 ms", "判断"], rendered)


def source_evidence():
    """Pin reference code independently of the unknown capture image commits."""
    sources = []
    for key, repo, path, start, end, note in SOURCES:
        sha = CORE_SHA if repo == "core" else ASCEND_SHA
        directory = ROOT.parent / ("vllm-core-v032" if repo == "core" else "cann-scheduler-admission")
        raw = subprocess.check_output(["git", "-C", str(directory), "show", f"{sha}:{path}"])
        lines = raw.decode().splitlines()
        domain = "vllm-project/vllm" if repo == "core" else "gg820827047/vllm-ascend"
        sources.append(
            dict(
                id=key,
                repo=repo,
                sha=sha,
                path=path,
                start=start,
                end=end,
                description=note,
                url=f"https://github.com/{domain}/blob/{sha}/{path}#L{start}-L{end}",
                file_sha256=hashlib.sha256(raw).hexdigest(),
                snippet="\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1)),
            )
        )
    (HERE / "sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n")
    return sources


def main():
    """Keep the public brief short; put task, rank and source evidence in details."""
    data = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))
    a3 = aggregate(data["d_workers"])
    a3["pooled_median_device_ms"] = statistics.median(s["device_ms"] for w in data["d_workers"] for s in w["all_steps"])
    a5 = data["a5_d"]
    fusion_evidence = {
        key: [
            r
            for r in data[key]["type_stats"]
            if r["phase"] == "target"
            and any(
                t in r["type"].lower()
                for t in ("prologue", "compressor", "postscatter", "epilog", "groupedmatmulswiglu", "rmsnormdynamic")
            )
        ]
        for key in ("a3_d0", "a5_d")
    }
    (HERE / "fusion_evidence.json").write_text(json.dumps(fusion_evidence, ensure_ascii=False, indent=2) + "\n")
    modules = module_rows(a3["exclusive_ms"], a5["exclusive_ms"])
    target_modules = module_rows(a3["phases"]["target"]["exclusive_ms"], a5["phases"]["target"]["exclusive_ms"])
    for s in (a3, a5):
        assert abs(sum(s["exclusive_ms"].values()) - s["mean_device_ms"]) < 1e-8
        assert abs(sum(s["coarse_ms"].values()) - s["mean_device_ms"]) < 1e-8
    csv_write("d_modules.csv", modules)
    csv_write("d_target_modules.csv", target_modules)
    phase_names = {
        "Before target graph": "主图前任务及间隙",
        "Target graph": "主模型图",
        "Between graphs": "两图间任务及间隙",
        "Draft graph": "草稿图",
        "After draft graph": "草稿图后",
    }
    phases = [
        dict(
            phase=label,
            a3_ms=a3["coarse_ms"][key],
            a5_ms=a5["coarse_ms"][key],
            delta_ms=a3["coarse_ms"][key] - a5["coarse_ms"][key],
        )
        for key, label in phase_names.items()
    ]
    csv_write("d_phases.csv", phases)
    sources = source_evidence()
    ref = lambda key, label: f'<a href="details.html#src-{key}">{label}</a>'
    common = """<style>*{box-sizing:border-box}body{margin:0;background:#f1f5f8;color:#1b3446;font:15px/1.75 system-ui,sans-serif}main{max-width:1250px;margin:auto;padding:28px 24px 65px}h1{font-size:31px;line-height:1.35}h2{font-size:22px;margin-top:0}h3{font-size:17px}p,li,td{overflow-wrap:anywhere}a{color:#12647f}section{padding:22px;background:white;border:1px solid #dce5ec;border-radius:9px;margin:20px 0;scroll-margin-top:20px}nav{display:flex;flex-wrap:wrap;gap:10px 22px}.small,footer{color:#526d7e;font-size:13px}.note{background:#fff3dc;border-left:4px solid #c38a2b;padding:12px 16px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.card{background:white;border:1px solid #dce5ec;border-top:4px solid #227b8c;border-radius:6px;padding:13px}.card b{display:block;font-size:24px;line-height:1.4}.scroll{overflow:auto}table{width:100%;min-width:760px;border-collapse:collapse;font-size:13px}th,td{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid #dce5ec}th{background:#eaf2f6}td:nth-child(2),td:nth-child(3),td:nth-child(4){font-variant-numeric:tabular-nums}code{font-size:12px;overflow-wrap:anywhere}summary{cursor:pointer;color:#12647f}details{margin:15px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eff4f8;padding:14px;font-size:12px;max-height:480px;overflow:auto}svg{max-width:100%;height:auto}@media(max-width:720px){main{padding:16px 12px}.cards{grid-template-columns:repeat(2,1fr)}.card b{font-size:20px}h1{font-size:26px}section{padding:16px 12px}}</style>"""
    header = (
        "<div class=small>DeepSeek V4.1 · 2026-12-03 新采集 · Device 模型执行</div><h1>A3／A5 P 与 D 模型执行对照</h1>"
    )
    header += '<p><b>D 的实际12请求、72／60 query已对齐A5。</b>P已收到另一份复采：<a href="../dsv41_a3_a5_prefill_recapture/report.html">10_p.tar.gz：16次真实prefill、前后20层与模块对照</a>。本页下方P章节保留较早压缩包的dummy审计，不代表最新复采结论。</p>'
    header += '<nav><a href="#decode">D 分模块</a><a href="mindie_review.html">MindIE复核</a><a href="optimization_tracking.html">D侧优化跟踪表</a><a href="#prefill">P 前后 20 层</a><a href="#questions">Engram／MQ-SMLA／KV 精度</a><a href="#next">下一步</a><a href="details.html">证据与口径</a><a href="capture_prefill.html">P侧复采与一键验收</a></nav>'
    header += f"<div class=cards><div class=card>D 实际请求数<b>12 对 12</b><span class=small>主图 72；草稿图 60 query</span></div><div class=card>Device 任务窗口 A3／A5<b>{a3['mean_device_ms']:.2f}／{a5['mean_device_ms']:.2f} ms</b><span class=small>包括图外任务及间隙</span></div><div class=card>主模型图 A3／A5<b>{a3['phases']['target']['mean_ms']:.2f}／{a5['phases']['target']['mean_ms']:.2f} ms</b><span class=small>40 层及图内前后处理</span></div><div class=card>较早 P 包有效长 prefill<b>0 次</b><span class=small>16 Worker，23 次目标执行均为 dummy</span></div></div>"
    decode = '<section id="decode"><h2>D 侧按相同实际 batch 重新比较</h2>'
    decode += f"<p class=small>A3 为所采 D 节点 16 个 Worker 各自均值的等权平均，共 {sum(w['selected_steps'] for w in data['d_workers'])} 个 Worker 本地 step，每 Worker {data['d_worker_ranges']['selected_steps']['min']}～{data['d_worker_ranges']['selected_steps']['max']} 个；A5 为 DP0 的 {a5['selected_steps']} 个 step。不把这些本地 step 视为独立全局轮次或 32 卡均值。</p>"
    decode += table(
        ["执行区间", "A3 ms", "A5 ms", "差额 ms"],
        [[r["phase"], f"{r['a3_ms']:.2f}", f"{r['a5_ms']:.2f}", f"{r['delta_ms']:+.2f}"] for r in phases]
        + [
            [
                "<b>合计</b>",
                f"<b>{a3['mean_device_ms']:.2f}</b>",
                f"<b>{a5['mean_device_ms']:.2f}</b>",
                f"<b>{a3['mean_device_ms'] - a5['mean_device_ms']:+.2f}</b>",
            ]
        ],
    )
    decode += f"<p><b>均值包含长尾：</b>A3 所采224个本地step的中位数为{a3['pooled_median_device_ms']:.2f} ms，A5为{a5['median_device_ms']:.2f} ms；上表仍使用全部有效样本均值，没有按延迟剔除。采集包含请求爬升与等待，不将窗口均值称为稳态纯算子耗时。</p>"
    decode += "<p>图内 query 已对齐，原先 B6 对 B12 的问题已消除；两边草稿图现在也都是 60 query，旧的草稿 35→30 桶建议不适用于这轮。<b>历史 KV 的实际长度仍未由张量数值证明</b>，不能把 block table 容量当作 128k 的证据。</p>"
    decode += '<details><summary>本轮融合路径的新核对</summary><p>A3 D主图仍有40次GroupedMatmulSwigluQuant，不能再把GMM1＋SwiGLU＋量化列为缺项。A5主图仍见8次IndexerPrologueQw、3次CompressorV2、5次PostScatter、44次KV epilogue及40次Norm＋MX量化；新A3 D未出现对应类型。实际batch对齐后，这些路径差异仍存在，但A3兼容接口与精度约束仍需逐项核对。<a href="fusion_evidence.json">新D算子witness与计数</a></p></details>'
    decode += module_table(modules, (a3["mean_device_ms"], a5["mean_device_ms"]))
    decode += '<p class=small>上表按独占时间列模块，并将重叠、其他任务和间隙单列，因此总和等于 Device 任务窗口；四舍五入可能造成末位 0.01 ms 差异。算子持续时间之和不可直接相加替代墙钟时间。<a href="d_modules.csv">模块 CSV</a> · <a href="details.html#target">只看主模型图</a> · <a href="details.html#ranks">各 Worker 分布</a></p></section>'
    prefill = '<section id="prefill"><h2>较早P包的采集审计（历史证据）</h2><p><a href="../dsv41_a3_a5_prefill_recapture/report.html">最新10_p.tar.gz已采到真实执行，查看新报告。</a>以下结论仅对应vllm_profile_ascend_pt_7.150.1.10.tar.gz。</p>'
    prefill += "<p class=note><b>新 P 包的 16 个 Worker 共 23 次目标模型调用，全部包在 _dummy_run 内；目标 query=6、草稿 query=5，真实长 prefill 调用为 0。</b>dummy 仍可能参与 EP 通信和远端 token 的专家计算，因此有 MoE 耗时也不代表本地执行了真实 128k prefill。</p>"
    prefill += table(
        ["P 侧范围", "本轮 A3", "已有 A5", "结论"],
        [
            [
                "前 20 层：0～19",
                "无有效真实 prefill",
                f"{data['a5_p']['windows']['layers_0_19']['mean_ms']:.2f} ms；query=11791",
                "暂不计算 A3−A5 差额",
            ],
            [
                "后 20 层：20～39",
                "无有效真实 prefill",
                f"{data['a5_p']['windows']['layers_20_39']['mean_ms']:.2f} ms；20 层仍为11791，21～39层为768",
                "必须把第 20 层的收缩边界单独核对",
            ],
            [
                "40 层前／后其他任务",
                "本次不发布真实 P 耗时",
                f"{data['a5_p']['windows']['before_layers']['mean_ms']:.2f}／{data['a5_p']['windows']['after_layers']['mean_ms']:.2f} ms",
                f"与两段相加为已有 A5 Device 窗口 {data['a5_p']['device_ms']:.2f} ms",
            ],
        ],
    )
    prefill += '<p>前后 20 层的差距首先包含工作量变化，不能解释成后 20 层算子更快。下一份真实 A3 P 采集仍按 0～19、20～39 分表，并单列 20→21 的 query 收缩边界。<a href="details.html#p-evidence">逐 Worker dummy 证据与 A5 分模块表</a></p></section>'
    questions = '<section id="questions"><h2>P 侧三个问题</h2>'
    questions += table(
        ["问题", "本轮结论", "依据／边界"],
        [
            [
                "Engram 查表是否被掩盖",
                "<b>本轮 P 不能证明。</b>没有采到真实查表 kernel，不能把缺席解释成被重叠掩盖。",
                "真实执行要量 lookup 区间、其他模型任务交集及 consumer 等待；源码虽支持 producer stream，但不代表这轮已掩盖。"
                + ref("engram-overlap", "源码"),
            ],
            [
                "MQ-SMLA 融合是否有区别",
                "A5 为混合量化稀疏 Attention；A3 已有 SparseFlashMla 融合核心。<b>是后端／cache ABI 差异，不是已证实的‘A3 没有融合’。</b>",
                "既有 P 算子详表已把 MQ-SMLA 计入 Attn-Core；缺失融合简表未单列。现在补充区别说明，不据此虚构 P 独有融合事项。"
                + ref("a3-attention", "A3")
                + " · "
                + ref("a5-attention", "A5"),
            ],
            [
                "A3 KV cache 是 BF16 吗",
                "<b>主 Attention 的窗口 KV 和长压缩 KV 是 BF16。</b>Indexer K 则另有 INT8／FP16 scale；不能说所有 cache 都是 BF16。",
                "SparseFlashMla 的 ori_kv／cmp_kv 输入均见 DT_BF16，结合缓存构造代码核对；权重 W8A8 不决定 KV 精度。"
                + ref("cache", "源码与 dtype"),
            ],
        ],
    )
    questions += '<details><summary>P 专属融合是否需要追加</summary><p>保留已有证据：A5 P 的共享专家并入 MegaMoE，旧 A3 P 的共享专家单独执行；该项尚需真实新 A3 P 重核。QW、Compressor、PostScatter、KV 写回等为 P／D 共有项，避免重复立项。新 P 包只有 dummy，不能新增‘真实 P 已缺失某融合’的结论。MQ-SMLA 的区别补入后端说明，而非缺失融合清单。</p><p><a href="../dsv41_a3_a5_fusions/index.html#mq-smla">更新后的融合简表</a> · <a href="details.html#cache">KV dtype witness</a></p></details></section>'
    next_steps = '<section id="next"><h2>下一步按可实施路径推进</h2>'
    next_steps += table(
        ["顺序", "具体工作", "本轮依据与验收"],
        [
            [
                "1 框架执行链",
                "定位主图前的提交空隙：沿 DP 同步 → metadata 构建 → Engram producer → 图提交逐段核对；复用已支持的 metadata／producer 图路径。",
                "图外间隙单独测量，不把它算成某个算子。先确认是否被慢 rank／请求爬升拖住，再改重复构建或串行提交；以固定 B12 的图前窗口缩短且图内不回退验收。",
            ],
            [
                "2 现有融合接线",
                "核对 A3 INT8 兼容的 Indexer QW／K 写回接口及实际开关消费点；兼容后端存在才接入。采样链先对齐 top-k／top-p 等参数，再检查已有融合命中。",
                "Indexer 和采样差额较大，但不承诺整段可省。A5 MX 接口不能直接替换 A3；没有兼容算子时转为后续算子开发。",
            ],
            [
                "3 算子实现",
                "在前两项之后再拆 HC、Attention、专家 GEMM 的实现优化；同 shape、相同 A3 精度做单算子基线。",
                "当前硬件、量化、EP 和实际 KV 工作量仍有差异；本轮差额不是可达收益。",
            ],
            [
                "P 补采",
                "确认真实请求所在 P／DP；采集同时保留 scheduler token 数、非 dummy 标记和层 0／20／21／39 的 query。",
                "采到真实长 chunk 后再刷新 P 耗时与 Engram 掩盖率；同时核对 A3 是否也在相同层边界收缩 query。",
            ],
        ],
    )
    next_steps += "<p><b>可比性：</b>D 的实际 batch、主／草稿 query、TP1 已对齐，比上一轮更适合定位模块差异；仍不是硬件或实现的严格等量对照。P 未采到真实长 prefill，暂不具备新一轮耗时可比性。128k 是请求输入条件，不能代替每步 query 和 Attention 实际历史长度的核对。</p></section>"
    body = header + decode + prefill + questions + next_steps
    footer = '<footer>只比较关联的 Device 任务窗口；不包含前端分词及 Scheduler 排队。任务间隙仍可能含 Host 提交与依赖等待。参考源码固定于提交，不冒充采集镜像 SHA。<p><a href="details.html">完整证据</a> · <a href="../llm_service_optimization/index.html">全局优化视图</a></p></footer>'
    (HERE / "report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A3 A5 最新 P D Device 模型执行对照</title>'
        + common
        + "<body><main>"
        + body
        + footer
        + "</main></body></html>"
    )
    detail = '<h1>采集证据与计时口径</h1><p class=note>P数据是较早压缩包的历史审计；<a href="../dsv41_a3_a5_prefill_recapture/report.html">最新10_p.tar.gz报告</a>已确认真实prefill。</p><p><a href="report.html">返回简版</a> · <a href="analysis.json.gz">完整统计 JSON</a> · <a href="inputs.json">输入归档及 SHA256</a></p>'
    detail += (
        '<section id="target"><h2>主模型图 40 层的可加和预算</h2>'
        + module_table(target_modules, (a3["phases"]["target"]["mean_ms"], a5["phases"]["target"]["mean_ms"]))
        + "<p>图节点归属来自算子类型、shape、HC 锚点与固定参考代码，不伪造每个重放节点的 Python 调用栈。图外任务使用 connection ID 关联。</p></section>"
    )
    ranks = [
        dict(
            rank=w["rank"],
            actual12_steps=w["selected_steps"],
            device_ms=w["mean_device_ms"],
            target_ms=w["phases"]["target"]["mean_ms"],
            draft_ms=w["phases"]["draft"]["mean_ms"],
        )
        for w in sorted(data["d_workers"], key=lambda w: w["rank"])
    ]
    csv_write("d_workers.csv", ranks)
    detail += (
        '<section id="ranks"><h2>D 侧实际 12 请求的各 Worker 统计</h2><p>按实际请求张量长度筛选，排除只填充为 72 query 而实际不足 12 请求的图；保留完整主／草稿图对，local index≥5，不按延迟裁剪。各 Worker 的均值等权聚合；其采集边界和请求爬升不同，所以此表不是同一全局 EP 轮次的快慢卡比较。</p>'
        + table(
            ["DP／EP rank", "实际 B12 step 数", "Device ms", "主图 ms", "草稿图 ms"],
            [
                [
                    r["rank"],
                    r["actual12_steps"],
                    f"{r['device_ms']:.4f}",
                    f"{r['target_ms']:.4f}",
                    f"{r['draft_ms']:.4f}",
                ]
                for r in ranks
            ],
        )
        + "</section>"
    )
    detail += (
        '<section id="batch"><h2>实际请求数与图容量分别核对</h2><p>A3：HcPre 主图 [72,4,5120]、草稿图 [60,4,5120]；_combine_sampled_and_draft_tokens_kernel 的 idx_mapping 长度为12，并见 _probabilistic_rejection_kernel 输出 [12,6]。A5：HcPre 主图同为72、草稿图同为60；sample_recovered_tokens_kernel 的请求向量长度为12。各 step 的原始 witness 保存在 analysis.json.gz 的 batch_proof。</p>'
        + ref("request-count", "请求数计算源码")
        + "<p>A3 D0 仅13个 step 满足实际12；仅按72图容量筛选则是15个，前2个实际10／11，不能混为同 batch。其他 Worker 类似，详见完整统计。主图内72=12×(5候选＋1起始位置)，草稿60=12×5；不是72条请求。</p></section>"
    )
    p_rows = [
        dict(
            rank=w["rank"],
            target_invocations=w["target_invocations"],
            real=w["real_target_invocations"],
            dummy=w["target_invocations"] - w["real_target_invocations"],
            lookup_kernels=w["lookup_kernel_count"],
        )
        for w in sorted(data["p_workers"], key=lambda w: w["rank"])
    ]
    csv_write("p_workers.csv", p_rows)
    detail += (
        '<section id="p-evidence"><h2>P 侧 dummy 审计及 A5 前后层拆分</h2><p>同时要求目标模型 Host scope 完整包含于 _dummy_run scope；不能仅凭短 shape 判断 dummy。新包 P 的23次目标调用全部满足；DP4无目标模型调用。未观察到真实 UVA gather／dequant 查表 kernel；没有以“未见”推断耗时被掩盖。</p>'
        + table(["DP／EP rank", "目标调用", "真实", "dummy", "查表 kernel"], [[r[k] for k in r] for r in p_rows])
    )
    detail += "<p>A5 的0～19时间窗：layer0首HC Pre至layer20首HC Pre；20～39：layer20首HC Pre至layer39末HC Post。边界两侧的活动模块做互斥区间统计；不将并行 kernel 持续时间直接相加。第20层仍是11791 query，第21层起768。</p>"
    cut21 = min(
        r["s"]
        for r in data["a5_p"]["rows"]
        if r["phase"] == "target_layers" and r["layer"] == "21" and r["type"] == "HcPre"
    )
    after20 = data["a5_p"]["windows"]["layers_20_39"]
    detail += f"<p>进一步拆开：第20层至第21层首HC Pre为{(cut21 - after20['start_ns']) / 1e6:.2f} ms，21～39层为{(after20['end_ns'] - cut21) / 1e6:.2f} ms，合计{after20['mean_ms']:.2f} ms。这是实际时间窗，不按query比例外推。</p>"
    p_modules = sorted({k for name in ("layers_0_19", "layers_20_39") for k in data["a5_p"]["windows"][name]["ms"]})
    p_csv = [
        dict(
            module=m,
            a5_layers_0_19_ms=data["a5_p"]["windows"]["layers_0_19"]["ms"].get(m, 0),
            a5_layers_20_39_ms=data["a5_p"]["windows"]["layers_20_39"]["ms"].get(m, 0),
        )
        for m in p_modules
    ]
    csv_write("p_a5_halves_modules.csv", p_csv)
    detail += (
        table(
            ["A5 模块", "0～19层 ms", "20～39层 ms"],
            [[escape(r["module"]), f"{r['a5_layers_0_19_ms']:.4f}", f"{r['a5_layers_20_39_ms']:.4f}"] for r in p_csv],
        )
        + "<p>新 A3 dummy 的锚点窗口仅保留在 analysis.json.gz 的 p_workers[].dummy_anchor_windows，未将其与 A5 真实长 prefill 计算差额。</p></section>"
    )
    cache_samples = []
    for name, role in (("a3_d0_representative.json.gz", "A3 D 实际12请求"),):
        rows = json.loads(gzip.decompress((HERE / name).read_bytes()))
        row = next(
            r
            for r in rows
            if r["type"] == "SparseFlashMla" and r.get("phase") == "target" and r["dtype"].split(";")[2] == "DT_BF16"
        )
        cache_samples.append(
            dict(
                role=role, **{k: row.get(k) for k in ("type", "shape", "dtype", "output", "csv_line", "stream", "task")}
            )
        )
    row = next(w["cache_witness"] for w in data["p_workers"] if w["cache_witness"])
    cache_samples.append(
        dict(
            role="A3 P dummy 接口",
            **{k: row.get(k) for k in ("type", "shape", "dtype", "output", "csv_line", "stream", "task")},
        )
    )
    row = next(r for r in data["a5_p"]["rows"] if "MqsmlaKernel" in r["type"] and r["dtype"].split(";")[2] == "UINT8")
    cache_samples.append(
        dict(
            role="A5 P 已有真实样本",
            **{k: row.get(k) for k in ("type", "shape", "dtype", "output", "csv_line", "stream", "task")},
        )
    )
    (HERE / "cache_evidence.json").write_text(json.dumps(cache_samples, ensure_ascii=False, indent=2) + "\n")
    detail += (
        '<section id="cache"><h2>KV 精度的两条独立依据</h2><p>实际 kernel：A3 的 SparseFlashMla 输入 q、ori_kv、cmp_kv 依次为 DT_BF16、DT_BF16、DT_BF16；一例形状为 q=[6,64,512]、窗口 KV=[22882,128,1,512]、压缩 KV=[22882,64,1,512]。这个 P 例子属于 dummy，只证明缓存接口／分配格式；新 D 的真实72 query witness同样为BF16。块数是分配容量，不是这条请求已用的历史长度。</p><p>代码：make_mla_cache_spec 的非A5分支 dtype=torch.bfloat16；make_index_cache_spec 的非A5分支是 INT8 K／FP16 scale。A5 的 uint8 packed cache，窗口每行544字节存FP8和BF16 scales，压缩每行320字节存FP4和BF16 scales。不能把它解释成A5全是INT8 KV，也不能把W8A8权重量化等同KV量化。</p>'
        + ref("cache", "缓存构造源码")
        + table(
            ["采集样本", "q／窗口KV／压缩KV dtype", "原始 kernel CSV 行", "stream／task"],
            [
                [
                    escape(r["role"]),
                    escape(" / ".join(r["dtype"].split(";")[:3])),
                    r["csv_line"],
                    f"{r['stream']}／{r['task']}",
                ]
                for r in cache_samples
            ],
        )
        + '<p><a href="cache_evidence.json">展开原始shape、dtype与任务标识</a>。dtype位置依据对应算子参数接口核对，不用q或输出的BF16替代KV输入dtype。</p>'
        + "</section>"
    )
    detail += '<section id="method"><h2>时间归属与优化收益边界</h2><p>以当前执行关联的首 Device 任务至末任务完成为窗口；用全部观测任务切分时间轴。一个功能模块活动时记独占，多个功能模块活动时记跨模块重叠，无任务覆盖记间隙；其他轮次／未关联任务保留独立桶。每个纳秒只计一次。主图／草稿图由 replay connection 与 model ID 的 Device 起止确定，Host 返回不能代替 Device 完成。</p><p>窗口首任务可能是提前提交的小任务；之后仍可能在Host做DP同步、metadata准备或等待依赖。因此主图前空隙不是Attention或MoE算子的耗时，也不是已证实可全部消除的收益。当前只采一个D节点的16卡，不能据其局部等待定位32卡的慢rank。</p><p>配置补充：用户确认D侧沿用上一轮配置；P侧已改为2p2d、TP1，其他参数也有变化，因此不沿用历史A3 P的耗时或融合命中结论。输入长度128k沿用用户描述；本包记录了seq_lens等张量形状，没有逐请求历史长度数值。A3／A5 EP32／EP8、W8A8／MXFP4及FP8投影、CANN9.2.1／9.3.0、MRV2／MRV1、两边强制路由与采样设置仍不是逐项同条件。实际batch相同提高了可比性，不能消除这些边界。</p></section>'
    detail += '<section id="sources"><h2>固定参考源码</h2><p>以下提交用于说明调用边界，不冒充本轮或A5采集镜像SHA。profiling的类型、dtype、shape、区间来自原始归档。</p>'
    for s in sources:
        detail += f'<article id="src-{s["id"]}"><h3>{escape(s["description"])}</h3><p><a href="{s["url"]}">{escape(s["path"])}:{s["start"]}</a></p><details><summary>展开源码片段</summary><pre>{html.escape(s["snippet"], quote=False)}</pre></details></article>'
    detail += "</section>"
    (HERE / "details.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A3 A5 最新 P D 对照证据</title>'
        + common
        + "<body><main>"
        + detail
        + footer
        + "</main></body></html>"
    )
    report_data = dict(
        a3_aggregate=a3,
        a5=dict(mean_device_ms=a5["mean_device_ms"], phases=a5["phases"], coarse_ms=a5["coarse_ms"]),
        modules=modules,
        phases=phases,
        p_real_targets=data["p_real_target_invocations"],
        p_dummy_targets=data["p_dummy_target_invocations"],
        a3_actual12_local_steps=sum(w["selected_steps"] for w in data["d_workers"]),
        a5_steps=a5["selected_steps"],
    )
    (HERE / "report_data.json").write_text(json.dumps(report_data, ensure_ascii=False, indent=2) + "\n")
    subprocess.run([sys.executable, str(HERE / "build_tracking.py")], check=True)
    print("Built P/D report; additive A3/A5 windows", a3["mean_device_ms"], a5["mean_device_ms"])


if __name__ == "__main__":
    main()
