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

SAMPLE_ORDER = ("a3_dp0", "a3_dp16", "a5")
NAMES = {"a3_dp0": "A3 · DP0", "a3_dp16": "A3 · DP16", "a5": "A5参考 · DP0"}
SUMMARY_GROUPS = (
    ("routed", "路由专家计算", ("MoE-RoutedExpert",), "优先定位两次专家矩阵乘"),
    ("projection", "Attention投影", ("Attn-Proj",), "优先定位Q/KV/O矩阵乘"),
    ("communication", "MoE发送与回收", ("MoE-Dispatch", "MoE-Combine"), "优先核对收发量与卡间等待"),
    ("hc", "HC隐藏状态混合", ("MHC/HC",), "核对更快接口及可合并操作"),
    ("indexer", "Indexer历史token筛选", ("Indexer/DSA",), "核心算子测试；前处理融合预研"),
    ("attention", "Attention计算", ("Attn-Core",), "固定KV长度测试核心算子"),
    ("engram", "Engram", ("Engram",), "功能计算成本单列"),
    ("sampling", "采样与输出头", ("Sampling/Head",), "核对草稿尾小算子融合空间"),
    ("kv", "KV缓存与位置编码", ("KV/RoPE",), "编码、压缩、写回融合预研"),
    ("norm", "归一化与量化", ("Norm/Quant",), "优先复用已有融合能力"),
    ("embedding", "词表Embedding", ("Embedding",), "查表与搬运，优先级较低"),
)
ACCOUNTING_ROWS = (
    ("overlap", "并行重叠区间", "Cross-module overlap", "多个模块同时运行，只计一次"),
    ("gap", "任务间隙", "Task gap", "未见归属任务；不等于全部可省"),
    ("unlinked", "其它轮次或归属未确认", "Other-step/unlinked tasks", "保留未知归属，不算当前模型收益"),
)


def make_summary(samples, boundaries):
    """Partition the current A3 Device window, then reconcile the Worker span."""
    current = [samples[k] for k in SAMPLE_ORDER[:2]]
    device_ms = sum(s["mean_device_ms"] for s in current) / 2
    raw_modules = set(m for s in current for m in s["exclusive_ms"])
    seen = set()
    rows = []
    for identifier, label, modules, action in SUMMARY_GROUPS:
        assert not seen.intersection(modules)
        seen.update(modules)
        ms = sum(sum(s["exclusive_ms"].get(m, 0) for m in modules) for s in current) / 2
        rows.append(dict(id=identifier, label=label, modules=list(modules), ms=ms, action=action, kind="module"))
    account_modules = {r[2] for r in ACCOUNTING_ROWS}
    other = sorted(raw_modules - seen - account_modules)
    rows.append(
        dict(
            id="other",
            label="其他计算与准备",
            modules=other,
            ms=sum(sum(s["exclusive_ms"].get(m, 0) for m in other) for s in current) / 2,
            action="含Gate、共享专家及数据整理，见明细",
            kind="module",
        )
    )
    rows.sort(key=lambda r: -r["ms"])
    for identifier, label, module, action in ACCOUNTING_ROWS:
        rows.append(
            dict(
                id=identifier,
                label=label,
                modules=[module],
                ms=sum(s["exclusive_ms"].get(module, 0) for s in current) / 2,
                action=action,
                kind="accounting",
            )
        )
    assigned = [m for row in rows for m in row["modules"]]
    assert len(assigned) == len(set(assigned)) and set(assigned) == raw_modules
    assert abs(sum(r["ms"] for r in rows) - device_ms) < 1e-9
    for row in rows:
        row["percent"] = 100 * row["ms"] / device_ms
    means = {
        field: sum(boundaries["samples"][key]["means"][field] for key in SAMPLE_ORDER[:2]) / 2
        for field in ("before_device_ms", "worker_to_device_end_ms", "prior_graph_overlap_ms")
    }
    assert abs(means["before_device_ms"] + device_ms - means["worker_to_device_end_ms"]) < 1e-9
    return dict(
        device_ms=device_ms,
        **means,
        rows=rows,
        sample_basis="A3 DP0、DP16各65轮；两卡样本均值，非32卡全组均值。",
        target_ms=sum(s["phases"]["target"]["mean_ms"] for s in current) / 2,
        draft_ms=sum(s["phases"]["draft"]["mean_ms"] for s in current) / 2,
    )


def priorities(samples):
    """Order diagnostic work by measured A3 exposed cost, not scaled A5 gaps."""
    new = [samples[k] for k in SAMPLE_ORDER[:2]]
    graph_ms = sum(s["mean_device_ms"] for s in new) / 2
    rows = []
    for module, details in ACTION_DETAILS.items():
        if module == "Sampling/Head":
            continue
        measured = [s["exclusive_ms"].get(module, 0) for s in new]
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
                device_share_percent=100 * cost / graph_ms,
                phase="full",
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
    verification = json.loads((HERE / "verification_source.json").read_text())
    boundaries = json.loads((HERE / "execution_boundaries.json").read_text())
    summary = make_summary(data["samples"], boundaries)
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
        verification_source=verification,
        boundaries={
            "method": boundaries["method"],
            "samples": {
                key: {k: v for k, v in row.items() if k != "records"} for key, row in boundaries["samples"].items()
            },
        },
    )
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    (HERE / "report_data.json").write_text(blob + "\n")
    template = (HERE / "report_template.html").read_text()
    result = template.replace("__DATA__", blob.replace("<", "\\u003c"))
    result = result.replace("__SOURCE__", html.escape(source["snippet"]))
    result = result.replace("__VERIFY_SOURCE__", html.escape(verification["snippet"]))
    (HERE / "details.html").write_text("\n".join(line.rstrip() for line in result.splitlines()) + "\n")
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (HERE / "summary_modules.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=["label", "ms", "percent", "kind", "action"], extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(summary["rows"])
    group_html = []
    for row in summary["rows"]:
        style = "accounting" if row["kind"] == "accounting" else ""
        group_html.append(
            f'<tr class="{style}"><td>{html.escape(row["label"])}</td><td class="num">{row["ms"]:.3f}</td>'
            f'<td class="num">{row["percent"]:.1f}%</td><td><a href="details.html#actions">{html.escape(row["action"])}</a></td></tr>'
        )
    template = (HERE / "brief_template.html").read_text()
    result = template.replace("__ROWS__", "\n".join(group_html))
    for token, field in {
        "DEVICE": "device_ms",
        "PREFIX": "before_device_ms",
        "SPAN": "worker_to_device_end_ms",
        "PRIOR_OVERLAP": "prior_graph_overlap_ms",
        "TARGET": "target_ms",
        "DRAFT": "draft_ms",
    }.items():
        result = result.replace(f"__{token}__", f"{summary[field]:.3f}").replace(
            f"__{token}_SHORT__", f"{summary[field]:.2f}"
        )
    top = [r for r in summary["rows"] if r["kind"] == "module"][:5]
    max_ms = top[0]["ms"]
    result = result.replace(
        "__BARS__",
        "".join(
            f'<div class="bar-row"><span>{html.escape(r["label"])}</span><div class="track"><i style="width:{100 * r["ms"] / max_ms:.2f}%"></i></div><b>{r["ms"]:.2f} ms</b></div>'
            for r in top
        ),
    )
    (HERE / "report.html").write_text("\n".join(line.rstrip() for line in result.splitlines()) + "\n")
    print("Built", HERE / "report.html", "priority order", [r["module"] for r in tasks[:5]])


if __name__ == "__main__":
    main()
