#!/usr/bin/env python3
"""Build the standalone Decode Device report and downloadable comparison tables."""
# Narrative text and the self-contained HTML use deliberately long lines.
# ruff: noqa: E501

from __future__ import annotations

import copy
import csv
import gzip
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {
    "Embedding": "Token Embedding",
    "Engram": "Engram",
    "Attn-Proj": "Attention 投影",
    "Attn-Core": "Attention 核心",
    "Indexer/DSA": "Indexer / DSA",
    "KV/RoPE": "KV / RoPE / 压缩",
    "Norm/Quant": "独立 Norm / Quant",
    "MHC/HC": "MHC / HC",
    "MoE-Gate": "MoE Gate",
    "MoE-SharedExpert": "MoE 共享专家",
    "MoE-RoutedExpert": "MoE 路由专家",
    "MoE-Dispatch": "MoE Dispatch",
    "MoE-Combine": "MoE Combine",
    "MoE-Boundary": "MoE 外围布局 / 合并",
    "Device-Metadata": "Device Metadata",
    "Sampling/Head": "输出头 / 采样 / Markov",
    "Layout/Unresolved": "布局 / 未细分",
    "Attn-Prepare": "Attention 未细分准备",
    "Draft-Context": "草稿 Context 准备",
    "Aux/Replay-Copy": "Aux / Replay 复制",
    "DMA-Copy": "DMA 复制（方向未记）",
    "Other-step/unlinked tasks": "其它轮次 / 未关联任务",
    "Cross-module overlap": "跨模块重叠（只计一次）",
    "Task gap": "未归属本范围任务的间隙",
}
NOTES = {
    "MoE-RoutedExpert": "A3：40次GMM1+SwiGLU+Quant融合，另40次GMM2；A5：80次GMM+40次独立SwigluGroupQuant。A3已有融合，不能把A5视作每项融合更多。",
    "MoE-Dispatch": "A3 V2、EP32；A5 V3、EP8。包含算子内部通信/等待，不能把全部差额当计算性能。",
    "Attn-Proj": "A3 Q_a/KV/O有BF16 MatMul，Q_b走INT8；A5投影主要FP8。相同TP1消除了旧P样本的TP通信差异，量化差异仍在。",
    "Indexer/DSA": "A3 8次INT8 QLI V2＋独立Q/权重投影；A5 4次QLI＋4次Sparse QLI，并有8次IndexerPrologueQw。主导差额与小型前处理融合预算分开。",
    "MHC/HC": "主干各80次HC Pre、80次Post；A3 HcPost与A5 MhcPost接口不同。另有独立collapse，草稿头不计为HC。",
    "Attn-Core": "每主干40次：A3 SparseFlashMla，A5 MQ-SMLA。KV布局与量化不同；历史长度无逐步实测值。",
    "KV/RoPE": "A3独立RoPE、Scatter和Triton池化；A5 KvCompressEpilogV2、CompressorV2。Indexer K投影归Indexer，避免把同名MatMul全塞给Attention。",
    "Engram": "A3有hash/lookup与两处图内注入；A5未观察到该分支。属于功能配置差异，A5的空白不能解释为可省掉的等价成本。",
    "MoE-SharedExpert": "两边均为独立共享专家，不是P侧的MegaMoE共享专家融合。已有多流遮盖，优先级依据暴露成本而非矩阵乘总和。",
    "Sampling/Head": "主模型验证采样与草稿头/五轮Markov按实际任务归属；A3配置synthetic接受率，不从3.51推算实测TPOT。",
    "Norm/Quant": "独立Norm和量化单列，已融合在GMM等内的计算不重复拆出。A3已存在RmsNormCast。",
    "Aux/Replay-Copy": "A3有固定560×20480容量的TensorMove，但该项当前独占预算很小；不能因为复制尺寸大就列为最高收益。",
    "Cross-module overlap": "同一纳秒有多个模块任务时记在此行。各模块独占时间＋此行＋间隙＝Device墙钟；它不是待消除开销。",
    "Task gap": "仅本范围任务集合的空隙。主干/草稿图内不等同于硬件Free；全窗口已另计可见其它轮次/未关联节点。原因与可回收比例需验证。",
    "Other-step/unlinked tasks": "A5 Host准备与前轮Device存在交错；完整归属窗口可覆盖前轮任务。此行不算当前模型的计算成本。",
    "Device-Metadata": "准备已记录的KV/slot/索引等设备任务；不包含tokenizer或Scheduler队列等待，也不是Python方法本身的耗时。",
}


def esc(value):
    return html.escape(str(value), quote=True)


def task_plan(data):
    """Rank by a transparent batch-slot reference gap, never call it a speedup."""
    a, b = data["samples"]["A3"], data["samples"]["A5"]
    ratio = a["batch_slots"] / b["batch_slots"]
    specs = [
        (
            "MoE-RoutedExpert",
            "target",
            "路由专家计算 / 融合后端",
            "先按相同INT8/NZ、专家数、实际group_list做单算子基准，区分小M硬件成本与框架选择；确认GMM1融合已启用。再评估可用FFN融合后端。",
            "框架＋CANN（待认领）",
            "fused_switch",
            "大差额若主要落在核心GMM，转CANN协同；不以框架小改承诺覆盖全部差额。",
        ),
        (
            "MoE-Dispatch",
            "target",
            "EP32 Dispatch / 等待",
            "核对每rank有效发送/接收量、mask和容量，再做普通MC2与可用融合后端A/B。必要时补关键peer卡，定位内部等待。",
            "分布式框架＋CANN（待认领）",
            "force",
            "与路由专家融合共用实验，收益不能相加；改变EP前先核算权重与KV内存。",
        ),
        (
            "Attn-Proj",
            "target",
            "Q/KV/O投影",
            "用相同BF16/INT8 Shape与布局跑基准；核对Q/KV流上的Cube/Vector时序，评估可用投影/epilogue融合。涉及权重量化的改动单独做精度与内存验证。",
            "模型＋量化（待认领）",
            "projections",
            "A5原生FP8造成的差异不是A3可直接抹平的收益；先确认可替换的子路径。",
        ),
        (
            "Indexer/DSA",
            "target",
            "Indexer核心＋QW前处理",
            "分别量出QLI核心与QW准备。核心交同Shape INT8基准定位；模型侧评估Q投影/权重投影/RoPE/量化的等价融合，保持候选筛选与TopK语义。",
            "模型＋CANN（待认领）",
            "indexer",
            "A3 QLI核心约4.35ms/主干；已识别的Q/权重投影约0.23ms。不能把整个Indexer差额算作Prologue收益。",
        ),
        (
            "MHC/HC",
            "target",
            "HC Pre / Post / collapse",
            "固定HC=4与输入布局做单算子基准，检查A3可用HC版本及接口；评估collapse周边逐点融合。",
            "模型＋CANN（待认领）",
            "model",
            "80次Pre/Post在双方都存在；不把调用数相同误认为算子成本相同。",
        ),
        (
            "Attn-Core",
            "target",
            "Sparse Attention核心",
            "固定query、真实历史长度、稀疏TopK、KV量化/布局做单算子测试；确认可用算子版本和输入布局。",
            "Attention＋CANN（待认领）",
            "output_proj",
            "硬件与原生KV量化无法完全对齐；算子核心差额若不可由框架改变，就停止无依据的框架调参。",
        ),
        (
            "Sampling/Head",
            "draft",
            "草稿头 / 串行Markov",
            "针对草稿尾的Slice/Add/ArgMax/ViewCopy做等价融合与结果写回优化，先核实AUTOFUSE_SAMPLING导出项是否实际生效；保留五轮Markov的前后依赖。先用真实接受率日志建立服务指标基线。",
            "模型＋采样框架（待认领）",
            "draft_head",
            "草稿图并非只有三层：还包括大词表头和Markov；synthetic配置下不宣称生产TPOT收益。",
        ),
        (
            "KV/RoPE",
            "target",
            "KV / RoPE / 压缩写回",
            "逐项核对A3 RoPE、Scatter、压缩投影与池化，优先评估A3可用写回epilogue和批量缓存更新融合。",
            "模型＋KV算子（待认领）",
            "compressor",
            "A5 CompressorV2/KV epilogue是实现参照；更换缓存ABI或量化需要功能与精度验证。",
        ),
        (
            "MoE-Boundary",
            "target",
            "MoE外围布局 / 合并",
            "检查残差合并、类型转换与路由buffer是否可随融合路径消除；与前两项共用A/B。",
            "框架（待认领）",
            "fused_switch",
            "预算单列以便闭合，不与FFN融合收益重复累计。",
        ),
        (
            "MoE-Gate",
            "target",
            "Gate投影与TopK",
            "核对BF16权重＋FP32输出合同、RmsNormCast的双输出消费者及已有Gate融合接口；强制路由仍会计算Gate。",
            "模型＋量化（待认领）",
            "force",
            "强制均衡不等于Gate免费；接口替换需保留路由精度合同。",
        ),
        (
            "MoE-Combine",
            "target",
            "Combine",
            "核对有效token、权重加权和输出恢复，随Dispatch/FFN融合验证。",
            "框架＋CANN（待认领）",
            "fused_switch",
            "共享实验，不独立相加收益。",
        ),
        (
            "Norm/Quant",
            "target",
            "独立Norm / INT8 Quant",
            "先确认RmsNormCast和GMM1-SwiGLU-Quant现有融合，再核对保留浮点qr的Norm＋INT8量化双输出融合候选。A3 static kernel当前关闭；核实MRV2与模型支持后，做静态kernel／逐点融合A/B，与HC等项共用整图验收。",
            "模型＋融合算子（待认领）",
            "projections",
            "当前暴露预算较小；不能拿A5 MXFP融合接口直接替代INT8接口。",
        ),
        (
            "MoE-SharedExpert",
            "target",
            "共享专家多流",
            "保持现有多流作基线；评估FFN融合时核对自动关闭共享多流的影响，验收整图而非共享分支单项。",
            "模型＋框架（待认领）",
            "shared_mutex",
            "A3共享分支约85%与routed/dispatch/combine重叠；暴露预算小，独立优化后置。",
        ),
    ]
    tasks = []
    for module, phase, title, action, owner, source, note in specs:
        av = a["phases"][phase]["exclusive_ms"].get(module, 0)
        bv = b["phases"][phase]["exclusive_ms"].get(module, 0)
        gap = av - bv * ratio
        tasks.append(
            dict(
                module=module,
                phase=phase,
                title=title,
                action=action,
                owner=owner,
                source=source,
                note=note,
                a3_ms=av,
                a5_ms=bv,
                reference_gap_ms=gap,
                gap_per_slot_ms=av / a["batch_slots"] - bv / b["batch_slots"],
            )
        )
    tasks.sort(key=lambda r: -r["reference_gap_ms"])
    for ix, t in enumerate(tasks, 1):
        t.update(
            id=f"D{ix:02d}",
            rank=ix,
            scenario_ms=0.1 * t["a3_ms"],
            scenario_graph_percent=10 * t["a3_ms"] / a["phases"][t["phase"]]["mean_ms"],
        )
    return tasks


def browser_data(data, metadata, tasks):
    output = {"labels": LABELS, "notes": NOTES, "metadata": metadata, "tasks": tasks, "samples": {}}
    for label, s in data["samples"].items():
        out = copy.deepcopy({k: v for k, v in s.items() if k not in {"representative", "type_stats"}})
        rep = s["representative"]
        rows = []
        ledger = rep["tasks"] + [dict(r, phase="foreign") for r in rep["foreign_tasks"]]
        for r in sorted(ledger, key=lambda r: r["s"]):
            item = {
                k: r.get(k)
                for k in [
                    "phase",
                    "module",
                    "type",
                    "name",
                    "shape",
                    "output",
                    "dtype",
                    "stream",
                    "task",
                    "mid",
                    "csv_line",
                    "task_time_csv_line",
                    "connection",
                    "attribution",
                ]
            }
            item.update(
                start_ms=(r["s"] - s["origin_ns"]) / 1e6,
                end_ms=(r["e"] - s["origin_ns"]) / 1e6,
                step_ms=(r["s"] - rep["device_start"]) / 1e6,
                duration_us=(r["e"] - r["s"]) / 1000,
                epoch_start_ns=str(r["s"]),
            )
            rows.append(item)
        out["representative"] = {
            "index": rep["index"],
            "start_ms": (rep["device_start"] - s["origin_ns"]) / 1e6,
            "end_ms": (rep["device_end"] - s["origin_ns"]) / 1e6,
            "device_ms": rep["device_ms"],
            "tasks": rows,
            "graphs": [
                dict(
                    phase=g["phase"],
                    cid=g["cid"],
                    model=g["mid"],
                    start_ms=(g["s"] - s["origin_ns"]) / 1e6,
                    end_ms=(g["e"] - s["origin_ns"]) / 1e6,
                    backbone_start_ms=(g["backbone_start"] - s["origin_ns"]) / 1e6,
                    backbone_end_ms=(g["backbone_end"] - s["origin_ns"]) / 1e6,
                    roots=copy.deepcopy(g["roots"]),
                )
                for g in rep["graphs"]
            ],
        }
        # Convert absolute nanoseconds to strings before JavaScript sees them.
        for g in out["representative"]["graphs"]:
            for r in g["roots"]:
                r["s"], r["e"] = str(r["s"]), str(r["e"])
        out["type_stats"] = []
        for r in s["type_stats"]:
            item = {k: v for k, v in r.items() if k != "witness"}
            w = r["witness"]
            item["witness"] = {**w, "s": str(w["s"]), "e": str(w["e"]), "session_ms": (w["s"] - s["origin_ns"]) / 1e6}
            out["type_stats"].append(item)
        out["origin_ns"] = str(s["origin_ns"])
        for step in out["all_steps"]:
            for key in ["s", "e", "host_end", "device_start", "device_end"]:
                step[key] = str(step[key])
        output["samples"][label] = out
    return output


def main():
    data = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))
    metadata = json.loads((HERE / "metadata.json").read_text())
    sources = json.loads((HERE / "sources.json").read_text())["sources"]
    tasks = task_plan(data)
    with (HERE / "optimization_tasks.csv").open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(tasks[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(tasks)
    with (HERE / "module_comparison.csv").open("w", encoding="utf-8-sig") as f:
        fields = [
            "scope",
            "module",
            "A3_ms",
            "A3_ms_per_batch_slot",
            "A5_ms",
            "A5_ms_per_batch_slot",
            "reference_gap_A3_batch_ms",
        ]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for scope in ["target", "draft", "full"]:
            a, b = data["samples"]["A3"], data["samples"]["A5"]
            am = a["exclusive_ms"] if scope == "full" else a["phases"][scope]["exclusive_ms"]
            bm = b["exclusive_ms"] if scope == "full" else b["phases"][scope]["exclusive_ms"]
            for m in dict.fromkeys([*am, *bm]):
                av, bv = am.get(m, 0), bm.get(m, 0)
                w.writerow(
                    dict(
                        scope=scope,
                        module=m,
                        A3_ms=av,
                        A3_ms_per_batch_slot=av / a["batch_slots"],
                        A5_ms=bv,
                        A5_ms_per_batch_slot=bv / b["batch_slots"],
                        reference_gap_A3_batch_ms=av - bv * a["batch_slots"] / b["batch_slots"],
                    )
                )
    with (HERE / "operator_types.csv").open("w", encoding="utf-8-sig") as f:
        fields = [
            "hardware",
            "phase",
            "module",
            "type",
            "calls_per_step",
            "resident_ms_per_step",
            "mean_call_us",
            "input",
            "dtype",
            "csv_line",
            "session_ms",
        ]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for label, s in data["samples"].items():
            for r in s["type_stats"]:
                witness = r["witness"]
                w.writerow(
                    {
                        **{k: r[k] for k in fields if k in r},
                        "hardware": label,
                        "input": witness["shape"],
                        "dtype": witness["dtype"],
                        "csv_line": witness["csv_line"],
                        "session_ms": (witness["s"] - s["origin_ns"]) / 1e6,
                    }
                )
    payload = browser_data(data, metadata, tasks)
    (HERE / "report_data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    source_html = "".join(
        f'<details id="source-{esc(s["id"])}"><summary>{esc(s["title"])} · <code>{esc(s["commit"][:9])}</code></summary><p><a href="{esc(s["url"])}" target="_blank" rel="noopener">{esc(s["path"])}:{s["line"]}</a></p><pre>{esc(s["snippet"])}</pre></details>'
        for s in sources
    )
    template = (HERE / "report_template.html").read_text()
    result = template.replace(
        "__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    ).replace("__SOURCES__", source_html)
    result = "\n".join(line.rstrip() for line in result.splitlines()) + "\n"
    (HERE / "report.html").write_text(result)
    print("Built", HERE / "report.html", "bytes", len(result.encode()), "tasks", len(tasks))


if __name__ == "__main__":
    main()
