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
ACTION_DETAILS = {
    "MoE-RoutedExpert": (
        "各专家内部的两次矩阵乘和激活计算",
        "先分析定位",
        "分别统计两次专家矩阵乘；记录每个专家实际收到多少token，再在A3单独运行同样的数据。",
        "两次矩阵乘的耗时表，说明慢在计算还是调用方式。",
        "确认存在更快且结果一致的实现后，更换算子或调整调用；A3第一段已经融合，不能重复计算融合收益。",
    ),
    "MoE-Dispatch": (
        "把token发送到选中的专家所在卡",
        "先分析定位",
        "记录各卡实际发送、接收token数及等待情况；按同样分布做通信测试。",
        "确认主要是通信本身慢，还是在等待其它卡。",
        "如果是不同卡执行不同步，修改同步流程；如果是算子内部通信慢，再优化通信算子。不能直接认为换版本就能解决。",
    ),
    "Attn-Proj": (
        "Attention前后对特征做矩阵变换",
        "先分析定位",
        "将Q、K/V、输出投影分别计时，固定A3的数据类型和矩阵大小，单独运行矩阵乘。",
        "标出最慢的具体矩阵乘，以及可省去的转换或复制。",
        "有等价实现后再替换或融合相邻操作；A5的FP8不能直接作为A3的替换方案。",
    ),
    "Indexer/DSA": (
        "先准备查询，再挑选需要关注的历史token",
        "核心分析＋融合适配预研",
        "分别量核心索引计算和前处理；核对A3是否有可接入的INT8前处理融合接口。",
        "核心算子测试结果，以及A3融合接口可用／不可用的结论。",
        "接口支持后，把Q投影、权重投影等准备步骤接入融合实现并校验结果；这部分预算不能按整个Indexer计算。",
    ),
    "MHC/HC": (
        "每个子层前后混合、整理多路隐藏状态",
        "先分析定位",
        "分别统计HC前处理、后处理及中间复制，固定相同输入布局单独测试。",
        "确定慢在哪个HC算子，哪些整理步骤可以合并。",
        "确认A3支持更快实现后替换，或融合已确认多余的整理步骤；不能直接照搬A5接口。",
    ),
    "Attn-Core": (
        "用当前查询读取历史KV并计算Attention",
        "先分析定位",
        "固定当前query数、历史长度、稀疏选择数量和KV格式，单独测试Attention核心。",
        "确定核心计算差额，排除历史长度及KV格式不同的影响。",
        "如果输入布局或调用方式导致慢，修改相应路径；否则进入Attention算子优化。",
    ),
    "Sampling/Head": (
        "草稿模型把隐藏状态变成后续候选token",
        "融合适配预研",
        "列出草稿尾的切片、加法、选最大值和写回操作，检查已有采样融合是否真的生效。",
        "一份可合并操作清单，以及保持五轮前后依赖的原型方案。",
        "实现等价的小算子融合或减少写回，先校验候选结果，再测完整草稿图耗时。",
    ),
    "KV/RoPE": (
        "位置编码、历史KV压缩与缓存写入",
        "融合适配预研",
        "列出A3独立执行的编码、压缩和写缓存步骤，核对A3可用融合接口。",
        "明确哪几个相邻操作能由一个接口完成。",
        "接口支持后修改模型调用，把已确认步骤合并；保持缓存格式和计算结果正确。",
    ),
    "MoE-Boundary": (
        "专家计算前后的格式整理及结果相加",
        "随MoE实验一起分析",
        "找出路由专家前后的复制、类型转换和相加，检查哪些是后端接口要求。",
        "可消除的外围操作清单。",
        "只删除已证明不必要的转换，或随MoE融合一并合并；不单独重复统计收益。",
    ),
    "MoE-Gate": (
        "计算每个token应该发给哪些专家",
        "后续分析",
        "分别量路由打分和选专家，核对输入输出精度要求。",
        "确认可复用的融合接口和精度要求。",
        "支持等价计算后再替换；强制均衡测试并不代表原来的Gate计算自动消失。",
    ),
    "MoE-Combine": (
        "把各专家的计算结果送回并合并",
        "随通信实验一起分析",
        "与Dispatch一起核对实际token数、返回结果及等待情况。",
        "专家往返通信的完整耗时说明。",
        "随MoE通信或融合实现一起改，按整段MoE验收，不重复叠加收益。",
    ),
    "Norm/Quant": (
        "独立执行的归一化和数值量化",
        "后续融合预研",
        "排除已经融合的部分，列出仍然独立的归一化、量化和逐点操作。",
        "保留原精度要求的融合候选清单。",
        "确认接口及模型支持后实现融合；静态kernel也需先核对支持，不是直接开参数就算优化完成。",
    ),
    "MoE-SharedExpert": (
        "每个token都会经过的公共专家分支",
        "暂后置，保留现有多流",
        "做其它MoE改动时，检查共享分支与主分支的重叠是否下降。",
        "修改前后的共享分支重叠及整图耗时。",
        "当前约85%已被其它MoE任务覆盖，先保持已有能力；有整图实测收益再改变这一分支。",
    ),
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
        meaning, kind, next_step, deliverable, implement_after = ACTION_DETAILS[t["module"]]
        t.update(
            id=f"D{ix:02d}",
            rank=ix,
            a3_share_percent=100 * t["a3_ms"] / a["phases"][t["phase"]]["mean_ms"],
            meaning=meaning,
            next_kind=kind,
            next_step=next_step,
            deliverable=deliverable,
            implement_after=implement_after,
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
