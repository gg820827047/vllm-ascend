#!/usr/bin/env python3
"""Build a standalone report for the two A3 concurrency-192 worker captures."""
# Source URLs and Chinese report text deliberately retain long lines.
# ruff: noqa: E501

from __future__ import annotations

import csv
import gzip
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "dsv41_a3_a5_decode"
sys.path.insert(0, str(BASELINE))
from build_report import ACTION_DETAILS, LABELS, NOTES  # noqa: E402

SAMPLE_ORDER = ("a3_dp0", "a3_dp16", "a5", "old_a3")
NAMES = {"a3_dp0": "新 A3 · DP0", "a3_dp16": "新 A3 · DP16", "a5": "原 A5 · DP0", "old_a3": "旧 A3 · DP16"}


def priorities(samples):
    """Order diagnostic work by measured A3 exposed cost, not scaled A5 gaps."""
    new = [samples[k] for k in SAMPLE_ORDER[:2]]
    graph_ms = sum(s["phases"]["target"]["mean_ms"] for s in new) / 2
    rows = []
    for module, details in ACTION_DETAILS.items():
        if module == "Sampling/Head":
            continue
        measured = [s["phases"]["target"]["exclusive_ms"].get(module, 0) for s in new]
        cost = sum(measured) / 2
        meaning, kind, action, deliverable, implement_after = details
        if module == "MoE-RoutedExpert":
            action = (
                "沿用已经统计的GMM1／GMM2耗时，补每专家实际有效token数；在A3单独运行同工作量、同INT8/NZ布局的算子基准。"
            )
        elif module == "MHC/HC":
            action = (
                "沿用HC Pre／Post类型统计，固定相同输入布局做A3单算子测试，检查是否存在更快等价接口或可消除的整理操作。"
            )
        elif module == "MoE-SharedExpert":
            implement_after = (
                "本轮约77–78%的共享分支任务已被其它MoE任务覆盖；保留既有多流，只有完整主图实测收益成立后才改变该分支。"
            )
        rows.append(
            dict(
                module=module,
                meaning=meaning,
                kind=kind,
                action=action,
                deliverable=deliverable,
                implement_after=implement_after,
                a3_dp0_ms=measured[0],
                a3_dp16_ms=measured[1],
                two_sample_mean_ms=cost,
                target_share_percent=100 * cost / graph_ms,
                phase="target",
                estimated_gain_ms=None,
            )
        )
    rows.sort(key=lambda row: -row["two_sample_mean_ms"])
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def compact_sample(key, sample):
    """Keep auditable witnesses without duplicating all raw task streams in HTML."""
    keep = [
        "origin_ns",
        "total_executions",
        "complete_graph_pairs",
        "selected_steps",
        "selected_indices",
        "batch_counts",
        "graph_pair_counts",
        "batch_slots",
        "mean_device_ms",
        "median_device_ms",
        "p10_device_ms",
        "p90_device_ms",
        "phases",
        "exclusive_ms",
        "coarse_ms",
        "shared_target_union_ms",
        "shared_target_overlap_ms",
        "shape_evidence",
        "unlinked_types",
    ]
    result = {k: sample[k] for k in keep if k in sample}
    result.update(id=key, name=NAMES[key], origin_ns=str(sample["origin_ns"]))
    result["type_stats"] = []
    for row in sample["type_stats"]:
        witness = row["witness"]
        result["type_stats"].append(
            {
                **{k: v for k, v in row.items() if k != "witness"},
                "witness": {
                    **witness,
                    "s": str(witness["s"]),
                    "e": str(witness["e"]),
                    "session_ms": (witness["s"] - sample["origin_ns"]) / 1e6,
                },
            }
        )
    rep = sample["representative"]
    result["representative"] = dict(
        index=rep["index"],
        device_ms=rep["device_ms"],
        device_start_ns=str(rep["device_start"]),
        device_end_ns=str(rep["device_end"]),
    )
    result["sampling_evidence"] = []
    for row in rep["tasks"]:
        if row["phase"] == "sample" and row["type"] in {
            "_resample_kernel",
            "_get_num_sampled_and_rejected_kernel",
            "IndexPutV2",
        }:
            result["sampling_evidence"].append(
                {k: row.get(k) for k in ["type", "shape", "output", "csv_line", "stream", "task"]}
            )
    for phase in ("target", "draft"):
        result["phases"][phase].setdefault("batch_slots", sample["batch_slots"])
    return result


def main():
    data = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))
    metadata = json.loads((HERE / "metadata.json").read_text())
    source = json.loads((HERE / "source_evidence.json").read_text())
    tasks = priorities(data["samples"])
    with (HERE / "optimization_tasks.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(tasks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)
    with (HERE / "module_comparison.csv").open("w", encoding="utf-8-sig", newline="") as out:
        fields = ["scope", "module", *[f"{k}_ms" for k in SAMPLE_ORDER]]
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for scope in ("target", "draft", "full"):
            budgets = {
                key: s["exclusive_ms"] if scope == "full" else s["phases"][scope]["exclusive_ms"]
                for key, s in data["samples"].items()
            }
            modules = sorted(set(m for b in budgets.values() for m in b))
            for module in modules:
                writer.writerow(
                    dict(scope=scope, module=module, **{f"{k}_ms": budgets[k].get(module, 0) for k in SAMPLE_ORDER})
                )
    with (HERE / "operator_types.csv").open("w", encoding="utf-8-sig", newline="") as out:
        fields = [
            "sample",
            "phase",
            "module",
            "type",
            "calls_per_step",
            "resident_ms_per_step",
            "shape",
            "dtype",
            "csv_line",
        ]
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key in SAMPLE_ORDER:
            for row in data["samples"][key]["type_stats"]:
                writer.writerow(
                    {
                        **{k: row[k] for k in fields if k in row},
                        "sample": key,
                        **{k: row["witness"].get(k) for k in ("shape", "dtype", "csv_line")},
                    }
                )
    payload = dict(
        order=list(SAMPLE_ORDER),
        samples={k: compact_sample(k, data["samples"][k]) for k in SAMPLE_ORDER},
        labels=LABELS,
        notes=NOTES,
        metadata=metadata,
        tasks=tasks,
        source=source,
    )
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    (HERE / "report_data.json").write_text(blob + "\n")
    template = (HERE / "report_template.html").read_text()
    result = template.replace("__DATA__", blob.replace("<", "\\u003c"))
    result = result.replace("__SOURCE__", html.escape(source["snippet"]))
    (HERE / "report.html").write_text("\n".join(line.rstrip() for line in result.splitlines()) + "\n")
    print("Built", HERE / "report.html", "priority order", [r["module"] for r in tasks[:5]])


if __name__ == "__main__":
    main()
