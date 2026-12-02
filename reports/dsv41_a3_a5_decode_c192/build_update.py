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
from build_report import LABELS, NOTES  # noqa: E402

SAMPLE_ORDER = ("a3_dp0", "a3_dp16", "a5")
NAMES = {"a3_dp0": "A3 · DP0", "a3_dp16": "A3 · DP16", "a5": "A5参考 · DP0"}
SUMMARY_GROUPS = (
    ("routed", "路由专家计算", ("MoE-RoutedExpert",), "量化／EP不同；暂不把差额立为开发收益"),
    ("projection", "Attention投影", ("Attn-Proj",), "BF16／FP8不同；不以更换精度作为本轮任务"),
    ("communication", "MoE发送与回收", ("MoE-Dispatch", "MoE-Combine"), "EP32／EP8不同；暂不归为通信代码缺陷"),
    ("hc", "HC隐藏状态混合", ("MHC/HC",), "最后层：单算子调优，暂缓"),
    ("indexer", "Indexer历史token筛选", ("Indexer/DSA",), "框架优先：核对已有QW融合接口及未命中原因"),
    ("attention", "Attention计算", ("Attn-Core",), "KV格式／检索工作量未对齐；暂不立实现任务"),
    ("engram", "Engram", ("Engram",), "A5本样本未见；功能差异单列"),
    ("sampling", "采样与输出头", ("Sampling/Head",), "先查已有采样融合／图覆盖，自研kernel后移"),
    ("kv", "KV缓存与位置编码", ("KV/RoPE",), "先核对现成融合接口；保持A3精度及cache格式"),
    ("norm", "归一化与量化", ("Norm/Quant",), "A3本项更低，保持已有融合"),
    ("embedding", "词表Embedding", ("Embedding",), "差额较小，暂缓"),
)
ACCOUNTING_ROWS = (
    ("overlap", "并行重叠区间", "Cross-module overlap", "多个模块同时运行，只计一次"),
    ("gap", "任务间隙", "Task gap", "未见归属任务；不等于全部可省"),
    ("unlinked", "其它轮次或归属未确认", "Other-step/unlinked tasks", "保留未知归属，不算当前模型收益"),
)


def make_summary(samples, boundaries):
    """Use identical additive groups and unscaled absolute A3 minus A5 costs."""
    current = [samples[k] for k in SAMPLE_ORDER[:2]]
    device_ms = sum(s["mean_device_ms"] for s in current) / 2
    a5 = samples["a5"]
    raw_modules = {m for sample in samples.values() for m in sample["exclusive_ms"]}
    seen = set()
    rows = []
    for identifier, label, modules, action in SUMMARY_GROUPS:
        assert not seen.intersection(modules)
        seen.update(modules)
        rows.append(dict(id=identifier, label=label, modules=list(modules), action=action, kind="module"))
    account_modules = {r[2] for r in ACCOUNTING_ROWS}
    rows.append(
        dict(
            id="other",
            label="其他计算与准备",
            modules=sorted(raw_modules - seen - account_modules),
            action="Gate、共享专家、Device元数据等逐项见明细；不整体立项",
            kind="module",
        )
    )
    for identifier, label, module, action in ACCOUNTING_ROWS:
        rows.append(dict(id=identifier, label=label, modules=[module], action=action, kind="accounting"))
    for row in rows:
        modules = row["modules"]
        row["ms"] = sum(sum(s["exclusive_ms"].get(m, 0) for m in modules) for s in current) / 2
        row["a5_ms"] = sum(a5["exclusive_ms"].get(m, 0) for m in modules)
        row["a5_observed"] = any(m in a5["exclusive_ms"] for m in modules)
        row["accounting_delta_ms"] = row["ms"] - row["a5_ms"]
        row["delta_ms"] = row["accounting_delta_ms"] if row["a5_observed"] else None
        row["percent"] = 100 * row["ms"] / device_ms
    rows.sort(
        key=lambda r: (
            r["kind"] == "accounting",
            r["delta_ms"] is None,
            -(r["delta_ms"] or 0) if r["kind"] == "module" else 0,
        )
    )
    assigned = [m for row in rows for m in row["modules"]]
    assert len(assigned) == len(set(assigned)) and set(assigned) == raw_modules
    assert abs(sum(r["ms"] for r in rows) - device_ms) < 1e-9
    assert abs(sum(r["a5_ms"] for r in rows) - a5["mean_device_ms"]) < 1e-9
    fields = ("before_device_ms", "worker_to_device_end_ms", "prior_graph_overlap_ms")
    means = {field: sum(boundaries["samples"][key]["means"][field] for key in SAMPLE_ORDER[:2]) / 2 for field in fields}
    means.update({f"a5_{field}": boundaries["samples"]["a5"]["means"][field] for field in fields})
    assert abs(means["before_device_ms"] + device_ms - means["worker_to_device_end_ms"]) < 1e-9
    return dict(
        device_ms=device_ms,
        a5_device_ms=a5["mean_device_ms"],
        device_delta_ms=device_ms - a5["mean_device_ms"],
        **means,
        rows=rows,
        sample_basis="A3 DP0、DP16各65轮的均值；A5 DP0为59轮。非全组均值。",
        target_ms=sum(s["phases"]["target"]["mean_ms"] for s in current) / 2,
        draft_ms=sum(s["phases"]["draft"]["mean_ms"] for s in current) / 2,
        a5_target_ms=a5["phases"]["target"]["mean_ms"],
        a5_draft_ms=a5["phases"]["draft"]["mean_ms"],
        outside_ms=sum(sum(r["mean_ms"] for r in v["outside_graph"].values()) for v in current) / 2,
        a5_outside_ms=sum(r["mean_ms"] for r in a5["outside_graph"].values()),
    )


def priorities(samples):
    """Sort absolute gaps; keep immutable differences outside development claims."""
    evidence = json.loads((HERE / "optimization_evidence.json").read_text())
    rows = []
    for identifier, label, modules, _ in SUMMARY_GROUPS:
        if identifier == "engram":
            continue
        measured = [sum(samples[k]["exclusive_ms"].get(m, 0) for m in modules) for k in SAMPLE_ORDER[:2]]
        cost = sum(measured) / 2
        a5 = sum(samples["a5"]["exclusive_ms"].get(m, 0) for m in modules)
        rows.append(
            dict(
                id=identifier,
                label=label,
                modules=list(modules),
                a3_dp0_ms=measured[0],
                a3_dp16_ms=measured[1],
                two_sample_mean_ms=cost,
                a5_ms=a5,
                delta_ms=cost - a5,
                phase="full",
                estimated_gain_ms=None,
                **evidence["decisions"][identifier],
            )
        )
    rows.sort(key=lambda row: -row["delta_ms"])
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
        "outside_graph",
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
    roadmap = json.loads((HERE / "framework_roadmap.json").read_text())
    with (HERE / "framework_work_items.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(roadmap["work_items"][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(roadmap["work_items"])
    with (HERE / "optimization_tasks.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(tasks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)
    with (HERE / "module_comparison.csv").open("w", encoding="utf-8-sig", newline="") as out:
        fields = ["scope", "module", *[f"{k}_ms" for k in SAMPLE_ORDER], "a3_mean_minus_a5_ms"]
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
                    dict(
                        scope=scope,
                        module=module,
                        **{f"{k}_ms": budgets[k].get(module, 0) for k in SAMPLE_ORDER},
                        a3_mean_minus_a5_ms=sum(budgets[k].get(module, 0) for k in SAMPLE_ORDER[:2]) / 2
                        - budgets["a5"].get(module, 0),
                    )
                )
    with (HERE / "outside_graph_tasks.csv").open("w", encoding="utf-8-sig", newline="") as out:
        fields = [
            "sample",
            "stage",
            "module",
            "type",
            "resident_ms_per_step",
            "clipped_occurrences_per_step",
            "shape",
            "csv_line",
        ]
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key in SAMPLE_ORDER:
            for stage, block in data["samples"][key]["outside_graph"].items():
                for row in block["types"]:
                    writer.writerow(
                        dict(
                            sample=key,
                            stage=stage,
                            **{f: row[f] for f in fields if f in row},
                            shape=row["witness"]["shape"],
                            csv_line=row["witness"]["csv_line"],
                        )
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
        roadmap=roadmap,
        optimization_evidence=json.loads((HERE / "optimization_evidence.json").read_text()),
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
            out,
            fieldnames=["label", "ms", "a5_ms", "delta_ms", "accounting_delta_ms", "a5_observed", "kind", "action"],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(summary["rows"])
    group_html = []
    for row in summary["rows"]:
        style = "accounting" if row["kind"] == "accounting" else ""
        delta = f"{row['delta_ms']:+.3f}" if row["delta_ms"] is not None else "功能差异"
        a5 = f"{row['a5_ms']:.3f}" if row["a5_observed"] else "未见（记账0）"
        anchor = (
            f"actions-{row['id']}" if row["id"] not in {"other", "engram", "overlap", "gap", "unlinked"} else "modules"
        )
        group_html.append(
            f'<tr class="{style}" data-module="{row["id"]}"><td>{html.escape(row["label"])}</td><td class="num">{row["ms"]:.3f}</td>'
            f'<td class="num" data-ms="{row["a5_ms"]}">{a5}</td><td class="num">{delta}</td>'
            f'<td><a href="details.html#{anchor}">{html.escape(row["action"])}</a></td></tr>'
        )
    template = (HERE / "brief_template.html").read_text()
    result = template.replace("__ROWS__", "\n".join(group_html))
    fusion_rows = "".join(
        f"<tr><td><strong>{html.escape(r['a5'])}</strong><br>{html.escape(r['module'])}</td>"
        f'<td>{html.escape(r["scope"])}<br><span class="small">{r["observation"]["calls_per_step"]:.0f}次／{r["observation"]["resident_ms_per_step"]:.3f}ms</span></td>'
        f'<td>{html.escape(r["a3"])}</td><td>{html.escape(r["status"])}<br><a href="details.html#fusion-{r["id"]}">接口／开关依据</a></td></tr>'
        for r in roadmap["fusions"]
    )
    work_rows = "".join(
        f"<tr><td><strong>{html.escape(r['category'])}</strong></td><td><strong>{html.escape(r['title'])}</strong><p>{html.escape(r['brief_change'])}</p></td>"
        f'<td>{html.escape(r["brief_switch"])}</td><td><a href="details.html#work-{r["id"]}">证据、调用点与验收</a></td></tr>'
        for r in roadmap["work_items"]
    )
    result = result.replace("__FUSION_ROWS__", fusion_rows).replace("__WORK_ROWS__", work_rows)
    fields = {
        "DEVICE": "device_ms",
        "PREFIX": "before_device_ms",
        "SPAN": "worker_to_device_end_ms",
        "PRIOR_OVERLAP": "prior_graph_overlap_ms",
        "TARGET": "target_ms",
        "DRAFT": "draft_ms",
        "A5_DEVICE": "a5_device_ms",
        "A5_PREFIX": "a5_before_device_ms",
        "A5_SPAN": "a5_worker_to_device_end_ms",
        "OUTSIDE": "outside_ms",
        "A5_OUTSIDE": "a5_outside_ms",
        "A5_TARGET": "a5_target_ms",
        "A5_DRAFT": "a5_draft_ms",
        "DELTA": "device_delta_ms",
    }
    for token, field in fields.items():
        result = result.replace(f"__{token}__", f"{summary[field]:.3f}").replace(
            f"__{token}_SHORT__", f"{summary[field]:.2f}"
        )
    top = [r for r in summary["rows"] if r["kind"] == "module" and r["delta_ms"] is not None][:5]
    max_ms = max(r["ms"] for r in top)
    result = result.replace(
        "__BARS__",
        "".join(
            f'<div class="bar-row"><span>{html.escape(r["label"])}</span><div class="tracks"><i class="a3" style="width:{100 * r["ms"] / max_ms:.2f}%"></i><i class="a5" style="width:{100 * r["a5_ms"] / max_ms:.2f}%"></i></div><b>{r["ms"]:.2f} / {r["a5_ms"]:.2f}<br>差额 +{r["delta_ms"]:.2f} ms</b></div>'
            for r in top
        ),
    )
    (HERE / "report.html").write_text("\n".join(line.rstrip() for line in result.splitlines()) + "\n")
    print("Built", HERE / "report.html", "absolute-gap order", [r["id"] for r in tasks[:5]])


if __name__ == "__main__":
    main()
