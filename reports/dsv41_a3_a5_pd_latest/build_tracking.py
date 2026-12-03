#!/usr/bin/env python3
"""Build an editable decode optimization ledger from audited Device budgets."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = [
    ("Embedding", "词表 Embedding", ["Embedding"]),
    ("Engram", "Engram", ["Engram"]),
    ("Attn-Proj", "Attention 投影", ["Attn-Proj"]),
    ("Attn-Core", "Attention 核心", ["Attn-Core"]),
    ("Indexer", "Indexer／DSA", ["Indexer/DSA"]),
    ("KV", "KV 缓存与 RoPE", ["KV/RoPE"]),
    ("Norm", "Norm 与量化", ["Norm/Quant"]),
    ("HC", "HC 隐藏状态混合", ["MHC/HC"]),
    ("Gate", "MoE Gate", ["MoE-Gate"]),
    ("Shared", "MoE 共享专家", ["MoE-SharedExpert"]),
    ("Routed", "MoE 路由专家计算", ["MoE-RoutedExpert"]),
    ("Communication", "MoE 发送与回收", ["MoE-Dispatch", "MoE-Combine"]),
    ("Sampling", "采样与输出头", ["Sampling/Head"]),
    ("Metadata", "Device 元数据", ["Device-Metadata"]),
    (
        "Prepare",
        "其他准备与拷贝",
        ["Attn-Prepare", "Aux/Replay-Copy", "DMA-Copy", "Draft-Context", "Layout/Unresolved", "MoE-Boundary"],
    ),
    ("NewFusion", "新增跨模块融合块", []),
    ("Overlap", "跨模块重叠（只计一次）", ["Cross-module overlap"]),
    ("Gap", "任务间隙", ["Task gap"]),
    ("Unlinked", "其他轮次或未关联任务", ["Other-step/unlinked tasks"]),
]
PHASES = [
    ("Before target graph", "主图前任务及间隙"),
    ("Target graph", "主模型图（40层及图内处理）"),
    ("Between graphs", "两图间任务及间隙"),
    ("Draft graph", "草稿图"),
    ("After draft graph", "草稿图后"),
]


def main():
    """Keep source precision for calculations and export explicit empty trials."""
    report = json.loads((HERE / "report_data.json").read_text())
    analysis = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))
    a3, a5 = report["a3_aggregate"], analysis["a5_d"]
    mapped = [key for _, _, keys in GROUPS for key in keys]
    assert len(mapped) == len(set(mapped))
    assert set(mapped) == set(a3["exclusive_ms"]) | set(a5["exclusive_ms"])
    modules = [
        {
            "id": key,
            "label": label,
            "source_modules": members,
            "a3": sum(a3["exclusive_ms"].get(k, 0) for k in members),
            "a5": sum(a5["exclusive_ms"].get(k, 0) for k in members),
        }
        for key, label, members in GROUPS
    ]
    phases = [
        {"id": key, "label": label, "a3": a3["coarse_ms"][key], "a5": a5["coarse_ms"][key]} for key, label in PHASES
    ]
    for side, sample in (("a3", a3), ("a5", a5)):
        assert abs(sum(row[side] for row in modules) - sample["mean_device_ms"]) < 1e-8
        assert abs(sum(row[side] for row in phases) - sample["mean_device_ms"]) < 1e-8
    data = {
        "version": 1,
        "modules": modules,
        "phases": phases,
        "device": {"a3": a3["mean_device_ms"], "a5": a5["mean_device_ms"]},
        "reference": "2026-12-03：A3 单个D节点16 Worker、224个本地step的逐Worker均值等权；A5 DP0、59 step。",
        "conditions": "实际12请求；主图72 query／草稿图60 query；TP1；128k输入，实际历史KV长度未复核。",
    }
    (HERE / "tracking_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    template = (HERE / "tracking_template.html").read_text()
    embedded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    (HERE / "optimization_tracking.html").write_text(template.replace("__TRACKING_DATA__", embedded))
    with (HERE / "d_optimization_template.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["视图", "模块／指标", "A5参考(ms)", "A3 B0基线(ms)", "B1(ms)", "B2(ms)", "B3(ms)"])
        for kind, rows in (("模块", modules), ("阶段（不与模块相加）", phases)):
            for row in rows:
                writer.writerow([kind, row["label"], row["a5"], row["a3"], "", "", ""])
        writer.writerow(["独立实测", "Device窗口", data["device"]["a5"], data["device"]["a3"], "", "", ""])
    print("Decode template: 19 additive module rows, 5 alternative phase rows; no trial results invented.")


if __name__ == "__main__":
    main()
