#!/usr/bin/env python3
"""Derive source/shape-based graph ownership and additive Device wall budgets."""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import gzip
import io
import json
import statistics
from pathlib import Path

from analyze import MODULES, shapes, union

HERE = Path(__file__).resolve().parent
EXTRA_MODULES = ("Attn-Prepare", "Draft-Context", "Aux/Replay-Copy", "DMA-Copy", "Other-step/unlinked tasks")
NORM_TYPES = {"RmsNorm", "RmsNormCast", "RmsNormDynamicMxQuant", "DynamicQuant", "DynamicMxQuant", "AddRmsNorm"}
HC_TYPES = {"HcPre", "HcPost", "MhcPost"}


def annotate_graph(rows, label, phase):
    ordered = sorted(rows, key=lambda r: r["s"])
    pre = [r for r in ordered if r["type"] == "HcPre"]
    post = [r for r in ordered if r["type"] in {"HcPost", "MhcPost"}]
    expected = 80 if phase == "target" else 6
    assert len(pre) == len(post) == expected, (label, phase, len(pre), len(post))
    starts = [r["s"] for r in pre]
    token_shape = shapes(pre[0]["shape"])[0]
    tokens = token_shape[0]
    kv_projection_seen = collections.Counter()
    draft_head_start = min(
        (
            r["s"]
            for r in ordered
            if phase == "draft"
            and r["s"] >= post[-1]["e"]
            and r["type"] in {"Index", "IndexCheck", "MatMulV2", "MatMulV3"}
        ),
        default=2**63 - 1,
    )
    for row in ordered:
        ix = bisect.bisect_right(starts, row["s"]) - 1
        row["layer"] = ix // 2 if ix >= 0 else None
        typ = row["type"]
        inp = shapes(row["shape"])
        out = shapes(row["output"])
        x = inp[0] if inp else ()
        y = inp[1] if len(inp) > 1 else ()
        after_post = ix >= 0 and row["s"] >= post[ix]["e"]
        region = (
            "prefix"
            if ix < 0
            else "tail"
            if after_post and ix == len(pre) - 1
            else "between_layers"
            if after_post and ix % 2
            else "moe"
            if ix % 2
            else "attention"
        )
        row["region"] = region
        reason = "graph_type_shape_and_HC_anchor; source_reference_not_capture_stack"
        if typ == "DMA-Copy":
            module = "DMA-Copy"
        elif typ in HC_TYPES:
            module = "MHC/HC"
        elif region == "between_layers" and label == "A3":
            # The two graph injections are bounded by a prior block's HC post
            # and the next block's HC pre; 6144->25600 and 32x32 projections
            # identify Engram, supported by model.py's pre-layer injection.
            module = "Engram"
        elif region == "tail":
            if typ in NORM_TYPES:
                module = "Norm/Quant"
            elif phase == "draft" and row["s"] >= draft_head_start:
                module = "Sampling/Head"
            elif typ in {"TensorMove", "ViewCopy"}:
                module = "Aux/Replay-Copy"
            else:
                module = "MHC/HC"
        elif typ in NORM_TYPES:
            module = "Norm/Quant"
        elif typ.startswith("MoeDistributeDispatch"):
            module = "MoE-Dispatch"
        elif typ.startswith("MoeDistributeCombine"):
            module = "MoE-Combine"
        elif typ == "MoeGatingTopKHash":
            module = "MoE-Gate"
        elif "GroupedMatmul" in typ:
            module = "MoE-RoutedExpert"
        elif typ in {"SwigluGroupQuant", "DequantSwigluQuant"}:
            module = "MoE-SharedExpert" if x and x[0] == tokens else "MoE-RoutedExpert"
        elif typ == "SparseFlashMla" or "MqsmlaKernel" in typ:
            module = "Attn-Core"
        elif "LightningIndexer" in typ or "lightning_indexer" in typ or "indexer" in typ.lower():
            module = "Indexer/DSA"
        elif typ in {
            "ScatterNdUpdateSk",
            "KvCompressEpilogV2",
            "InplacePartialRotaryMul",
            "RotaryPositionEmbedding",
        } or any(t in typ.lower() for t in ["compressor", "fusedpostscatter"]):
            module = "KV/RoPE"
        elif region == "moe":
            if typ in {"FusedMatMul", "MatMulV3", "MatMulV2"} and (
                (out and out[0] and out[0][-1] in (384, 128)) or (y and y[0] in (384, 128))
            ):
                module = "MoE-Gate"
            elif "Matmul" in typ or "MatMul" in typ:
                module = "MoE-SharedExpert"
            else:
                module = "MoE-Boundary"
        elif region == "attention":
            if "Transpose" in typ and ("MatMul" in typ or "Matmul" in typ):
                module = "Attn-Proj"
            elif "MatMul" in typ or "Matmul" in typ:
                output_width = out[0][-1] if out and out[0] else None
                if (
                    output_width in (32, 64, 4096, 8192)
                    and x
                    and x[-1] != 8192
                    or output_width == 128
                    and x
                    and x[-1] == 512
                ):
                    module = "Indexer/DSA"
                elif output_width == 512 and x and x[-1] == 5120:
                    kv_projection_seen[row["layer"]] += 1
                    module = "Attn-Proj" if kv_projection_seen[row["layer"]] == 1 else "KV/RoPE"
                elif output_width == 512 and x and x[-1] == 512 or typ == "MatMulV3" and y and y[0] == 512:
                    module = "KV/RoPE"
                else:
                    module = "Attn-Proj"
            else:
                module = "Attn-Prepare"
        elif region == "prefix" and phase == "draft":
            module = "Draft-Context"
        else:
            module = "Layout/Unresolved"
        row.update(module=module, attribution=reason)
    return tokens


def wall_budget(rows, start, end):
    """Partition wall time by active functional module, not kernel sums.

    Intervals with two or more different modules get their own overlap bucket.
    Multiple concurrent tasks in one module are unioned automatically. A gap
    means no selected kernel event, not proof that every NPU engine was idle.
    """
    events = collections.defaultdict(collections.Counter)
    for row in rows:
        a, b = max(start, row["s"]), min(end, row["e"])
        if b > a:
            events[a][row["module"]] += 1
            events[b][row["module"]] -= 1
    points = sorted({start, end, *events})
    active = collections.Counter()
    durations = collections.Counter()
    overlaps = collections.Counter()
    segments = []
    for a, b in zip(points, points[1:]):
        active.update(events[a])
        owners = tuple(sorted(k for k, count in active.items() if count > 0))
        owner = owners[0] if len(owners) == 1 else "Cross-module overlap" if owners else "Task gap"
        durations[owner] += b - a
        if len(owners) > 1:
            overlaps[" + ".join(owners)] += b - a
        if b > a:
            if segments and segments[-1][2:] == [owner, owners] and segments[-1][1] == a:
                segments[-1][1] = b
            else:
                segments.append([a, b, owner, owners])
    assert sum(durations.values()) == end - start
    return dict(
        ms={k: v / 1e6 for k, v in durations.items()},
        overlaps_ms={k: v / 1e6 for k, v in overlaps.items()},
        segments=segments,
    )


def metrics(rows):
    durations = collections.Counter()
    counts = collections.Counter()
    for r in rows:
        durations[r["module"]] += r["e"] - r["s"]
        counts[r["module"]] += 1
    return dict(
        counts=dict(counts),
        resident_ms={k: v / 1e6 for k, v in durations.items()},
        busy_ms=union((r["s"], r["e"]) for r in rows) / 1e6,
    )


def percentile(values, q):
    seq = sorted(values)
    point = (len(seq) - 1) * q
    lo = int(point)
    hi = min(lo + 1, len(seq) - 1)
    return seq[lo] + (seq[hi] - seq[lo]) * (point - lo)


def derive(data):
    label = data["label"]
    valid = []
    for step in data["steps"]:
        if len(step["graphs"]) != 2:
            continue
        assert {g["phase"] for g in step["graphs"]} == {"target", "draft"}
        for graph in step["graphs"]:
            rows = [r for r in step["tasks"] if r["phase"] == graph["phase"]]
            graph["query_tokens"] = annotate_graph(rows, label, graph["phase"])
            pre = [r for r in rows if r["type"] == "HcPre"]
            post = [r for r in rows if r["type"] in {"HcPost", "MhcPost"}]
            graph["backbone_start"] = min(r["s"] for r in pre)
            graph["backbone_end"] = max(r["e"] for r in post)
            graph["batch_slots"] = graph["query_tokens"] // (6 if graph["phase"] == "target" else 5)
            graph["budget"] = wall_budget(rows, graph["s"], graph["e"])
            graph["metrics"] = metrics(rows)
        for r in step["tasks"]:
            r.setdefault("attribution", r["rule"])
        target = next(g for g in step["graphs"] if g["phase"] == "target")
        draft = next(g for g in step["graphs"] if g["phase"] == "draft")
        # Target verification and draft graphs can select different padded
        # sequence capacities. Neither capacity proves the valid request count.
        step["batch_slots"] = target["batch_slots"]
        step["draft_batch_slots"] = draft["batch_slots"]
        step["target_ms"] = (target["e"] - target["s"]) / 1e6
        step["draft_ms"] = (draft["e"] - draft["s"]) / 1e6
        step["device_start"] = min([r["s"] for r in step["tasks"]] + [g["s"] for g in step["graphs"]])
        step["device_end"] = max([r["e"] for r in step["tasks"]] + [g["e"] for g in step["graphs"]])
        step["device_ms"] = (step["device_end"] - step["device_start"]) / 1e6
        assert target["e"] <= draft["s"]
        step["coarse_ms"] = {
            "Before target graph": (target["s"] - step["device_start"]) / 1e6,
            "Target graph": (target["e"] - target["s"]) / 1e6,
            "Between graphs": (draft["s"] - target["e"]) / 1e6,
            "Draft graph": (draft["e"] - draft["s"]) / 1e6,
            "After draft graph": (step["device_end"] - draft["e"]) / 1e6,
        }
        assert abs(sum(step["coarse_ms"].values()) - step["device_ms"]) < 1e-8
        step["metrics"] = metrics(step["tasks"])
        valid.append(step)
    # Include known unlinked nodes or another iteration's kernels inside the
    # measured window. Otherwise they could be mislabeled as device idle time.
    all_rows = sorted([r for s in data["steps"] for r in s["tasks"]] + data.get("unassigned", []), key=lambda r: r["s"])
    all_starts = [r["s"] for r in all_rows]
    max_duration = max(r["e"] - r["s"] for r in all_rows)
    for step in valid:
        start, end = step["device_start"], step["device_end"]
        a = bisect.bisect_left(all_starts, start - max_duration)
        b = bisect.bisect_left(all_starts, end)
        foreign = [
            dict(r, module="Other-step/unlinked tasks")
            for r in all_rows[a:b]
            if r.get("step") != step["index"] and r["e"] > start
        ]
        step["foreign_tasks"] = foreign
        step["budget"] = wall_budget(step["tasks"] + foreign, start, end)
    dominant = collections.Counter(s["batch_slots"] for s in valid if not s["dummy"]).most_common(1)[0][0]
    selected = [s for s in valid if not s["dummy"] and s["batch_slots"] == dominant and s["index"] >= 5]
    assert selected
    durations = [s["device_ms"] for s in selected]
    representative = min(selected, key=lambda s: abs(s["device_ms"] - statistics.median(durations)))
    module_keys = set(k for s in selected for k in s["budget"]["ms"])
    means = {k: statistics.mean(s["budget"]["ms"].get(k, 0) for s in selected) for k in module_keys}
    mean = statistics.mean(durations)
    assert abs(sum(means.values()) - mean) < 1e-8
    residents = {
        k: statistics.mean(s["metrics"]["resident_ms"].get(k, 0) for s in selected)
        for k in set(MODULES + EXTRA_MODULES)
    }
    phase_stats = {}
    for phase in ["target", "draft"]:
        gg = [next(g for g in s["graphs"] if g["phase"] == phase) for s in selected]
        assert len({g["query_tokens"] for g in gg}) == 1, (label, phase, "mixed graph shapes need separate cohorts")
        kk = set(k for g in gg for k in g["budget"]["ms"])
        phase_stats[phase] = dict(
            mean_ms=statistics.mean((g["e"] - g["s"]) / 1e6 for g in gg),
            median_ms=statistics.median((g["e"] - g["s"]) / 1e6 for g in gg),
            p10_ms=percentile([(g["e"] - g["s"]) / 1e6 for g in gg], 0.1),
            p90_ms=percentile([(g["e"] - g["s"]) / 1e6 for g in gg], 0.9),
            prefix_ms=statistics.mean((g["backbone_start"] - g["s"]) / 1e6 for g in gg),
            backbone_ms=statistics.mean((g["backbone_end"] - g["backbone_start"]) / 1e6 for g in gg),
            suffix_ms=statistics.mean((g["e"] - g["backbone_end"]) / 1e6 for g in gg),
            exclusive_ms={k: statistics.mean(g["budget"]["ms"].get(k, 0) for g in gg) for k in kk},
            query_tokens=gg[0]["query_tokens"],
            batch_slots=gg[0]["batch_slots"],
        )
    types = collections.defaultdict(list)
    for s in selected:
        for r in s["tasks"]:
            types[(r["phase"], r["module"], r["type"])].append(r)
    type_stats = []
    for (phase, module, typ), rows in types.items():
        total = sum(r["e"] - r["s"] for r in rows) / 1e6
        witness = rows[0]
        type_stats.append(
            dict(
                phase=phase,
                module=module,
                type=typ,
                calls_per_step=len(rows) / len(selected),
                resident_ms_per_step=total / len(selected),
                mean_call_us=total * 1000 / len(rows),
                witness={
                    k: witness.get(k)
                    for k in [
                        "csv_line",
                        "s",
                        "e",
                        "stream",
                        "task",
                        "mid",
                        "shape",
                        "output",
                        "dtype",
                        "name",
                        "connection",
                        "attribution",
                    ]
                },
            )
        )
    shared = []
    for step in selected:
        aa = [(r["s"], r["e"]) for r in step["tasks"] if r["phase"] == "target" and r["module"] == "MoE-SharedExpert"]
        bb = [
            (r["s"], r["e"])
            for r in step["tasks"]
            if r["phase"] == "target" and r["module"] in {"MoE-Dispatch", "MoE-RoutedExpert", "MoE-Combine"}
        ]
        a, b = union(aa), union(bb)
        shared.append((a / 1e6, (a + b - union(aa + bb)) / 1e6))
    return dict(
        label=label,
        database=data["db"],
        origin_ns=data["origin_ns"],
        total_executions=len(data["steps"]),
        complete_graph_pairs=len(valid),
        batch_counts=[
            dict(dummy=d, batch_slots=b, count=n)
            for (d, b), n in collections.Counter((s["dummy"], s["batch_slots"]) for s in valid).items()
        ],
        graph_pair_counts=[
            dict(dummy=d, target_capacity=t, draft_capacity=p, count=n)
            for (d, t, p), n in collections.Counter(
                (s["dummy"], s["batch_slots"], s["draft_batch_slots"]) for s in valid
            ).items()
        ],
        selected_indices=[s["index"] for s in selected],
        selected_steps=len(selected),
        batch_slots=dominant,
        mean_device_ms=mean,
        median_device_ms=statistics.median(durations),
        p10_device_ms=percentile(durations, 0.1),
        p90_device_ms=percentile(durations, 0.9),
        device_ms_per_batch_slot=mean / dominant,
        exclusive_ms=means,
        resident_ms=residents,
        phases=phase_stats,
        coarse_ms={k: statistics.mean(s["coarse_ms"][k] for s in selected) for k in selected[0]["coarse_ms"]},
        shared_target_union_ms=statistics.mean(r[0] for r in shared),
        shared_target_overlap_ms=statistics.mean(r[1] for r in shared),
        representative=representative,
        type_stats=sorted(type_stats, key=lambda r: -r["resident_ms_per_step"]),
        all_steps=[
            {
                k: s[k]
                for k in [
                    "index",
                    "dummy",
                    "batch_slots",
                    "draft_batch_slots",
                    "s",
                    "e",
                    "host_end",
                    "device_start",
                    "device_end",
                    "device_ms",
                    "target_ms",
                    "draft_ms",
                ]
            }
            for s in valid
        ],
        unmatched=data["unmatched"],
        unlinked_types=dict(collections.Counter(r["type"] for r in data.get("unassigned", []))),
    ), selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "method": (
            "Device replay markers + exact dynamic connection IDs; "
            "graph semantic attribution is source/shape/HC-anchor based."
        ),
        "steady_selection": (
            "Complete target/draft pairs, non-dummy, dominant graph batch, "
            "local execution index >=5; no latency-based trimming."
        ),
        "modules": MODULES + EXTRA_MODULES,
        "samples": {},
    }
    for label in ["A3", "A5"]:
        data = json.loads(gzip.decompress((args.cache / f"{label.lower()}_inventory.json.gz").read_bytes()))
        summary, selected = derive(data)
        result["samples"][label] = summary
        print(
            label,
            "steps",
            summary["selected_steps"],
            "batch",
            summary["batch_slots"],
            "mean/median",
            summary["mean_device_ms"],
            summary["median_device_ms"],
            flush=True,
        )
        print("budget", sorted(summary["exclusive_ms"].items(), key=lambda r: -r[1]), flush=True)
        fields = [
            "step",
            "phase",
            "layer",
            "module",
            "region",
            "type",
            "name",
            "s",
            "e",
            "mid",
            "stream",
            "task",
            "csv_line",
            "task_time_csv_line",
            "connection",
            "shape",
            "output",
            "dtype",
            "attribution",
        ]
        with io.StringIO(newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(summary["representative"]["tasks"])
            writer.writerows(dict(r, phase="foreign") for r in summary["representative"]["foreign_tasks"])
            ledger = f.getvalue().encode()
        (args.out / f"{label.lower()}_representative_tasks.csv.gz").write_bytes(gzip.compress(ledger, mtime=0))
        # The summary retains one exact audited step; avoid publishing every
        # raw trace or multi-million-row Python call stream.
    (args.out / "analysis.json.gz").write_bytes(
        gzip.compress(json.dumps(result, ensure_ascii=False, sort_keys=True).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
