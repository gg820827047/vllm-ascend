#!/usr/bin/env python3
"""Analyze both new A3 workers without treating max-num-seqs as actual batch."""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "dsv41_a3_a5_decode"
sys.path.insert(0, str(BASELINE))
from analyze import inventory, shapes  # noqa: E402
from derive import derive, wall_budget  # noqa: E402


def repair_shared_embedding_ancestry(raw):
    """A logits linear uses the embedding file; its function determines ownership."""
    for step in raw["steps"]:
        for row in step["tasks"]:
            if row.get("module") != "Embedding":
                continue
            parents = " ".join(row.get("parents", [])).lower()
            if any(name in parents for name in ("compute_logits", "logitsprocessor", "_get_logits", "_apply_head")):
                row["module"] = "Sampling/Head"
            elif any(name in parents for name in ("precompute_context", "precompute_and_store_context")):
                row["module"] = "Draft-Context"
            elif "rotary" in parents:
                row["module"] = "KV/RoPE"
            else:
                continue
            row["rule"] = "captured_function_over_shared_embedding_filename"
            row["attribution"] = row["rule"]


def outside_graph_breakdown(summary, selected):
    """Clip task events to graph-external windows; uncovered time has no operator."""
    stages = collections.defaultdict(list)
    durations = collections.defaultdict(collections.Counter)
    occurrences = collections.defaultdict(collections.Counter)
    witnesses = {}
    for step in selected:
        target = next(g for g in step["graphs"] if g["phase"] == "target")
        draft = next(g for g in step["graphs"] if g["phase"] == "draft")
        windows = (
            ("before", step["device_start"], target["s"]),
            ("between", target["e"], draft["s"]),
            ("after", draft["e"], step["device_end"]),
        )
        for stage, start, end in windows:
            tasks = step["tasks"] + step["foreign_tasks"]
            stages[stage].append(wall_budget(tasks, start, end)["ms"])
            for row in step["tasks"]:
                clipped = min(end, row["e"]) - max(start, row["s"])
                if clipped <= 0:
                    continue
                key = (row["module"], row["type"])
                durations[stage][key] += clipped
                occurrences[stage][key] += 1
                witnesses.setdefault(
                    (stage, *key), {k: row.get(k) for k in ("shape", "output", "dtype", "csv_line", "parents")}
                )
    n = len(selected)
    result = {}
    for stage, budgets in stages.items():
        modules = {k for b in budgets for k in b}
        budget = {m: sum(b.get(m, 0) for b in budgets) / n for m in modules}
        result[stage] = dict(
            mean_ms=sum(budget.values()),
            exclusive_ms=budget,
            types=[
                dict(
                    module=m,
                    type=t,
                    resident_ms_per_step=ns / n / 1e6,
                    clipped_occurrences_per_step=occurrences[stage][(m, t)] / n,
                    witness=witnesses[(stage, m, t)],
                )
                for (m, t), ns in durations[stage].most_common()
            ],
        )
    expected = summary["mean_device_ms"] - sum(summary["phases"][p]["mean_ms"] for p in ("target", "draft"))
    assert abs(sum(r["mean_ms"] for r in result.values()) - expected) < 1e-9
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--a5-cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    result = {"samples": {}, "baseline_report": "../dsv41_a3_a5_decode/report.html"}
    for db in sorted(args.raw_root.glob("*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db")):
        rank = int(db.stem.rsplit("_", 1)[1])
        key = f"a3_dp{rank}"
        cached = args.cache / f"{key}_inventory.json.gz"
        if cached.exists():
            raw = json.loads(gzip.decompress(cached.read_bytes()))
        else:
            raw = inventory(db, "A3")
            cached.write_bytes(gzip.compress(json.dumps(raw, ensure_ascii=False).encode(), mtime=0))
        repair_shared_embedding_ancestry(raw)
        summary, selected = derive(raw)
        summary["outside_graph"] = outside_graph_breakdown(summary, selected)
        summary.update(
            display_label=f"A3 DP{rank}", rank=rank, archive="170_d0.tar.gz" if rank == 0 else "35_d16.tar.gz"
        )
        summary["shape_evidence"] = []
        for phase in ("target", "draft"):
            rows = [r for r in summary["representative"]["tasks"] if r["phase"] == phase]
            for typ in ("HcPre", "MatMulV2", "SparseFlashMla", "MoeDistributeDispatchV2"):
                row = next(r for r in rows if r["type"] == typ)
                proof = {
                    k: row.get(k)
                    for k in ("phase", "type", "shape", "output", "dtype", "csv_line", "mid", "stream", "task")
                }
                proof["session_ms"] = (row["s"] - summary["origin_ns"]) / 1e6
                proof["block_tables"] = [list(s) for s in shapes(row["shape"]) if len(s) == 2 and s[1] == 8192]
                summary["shape_evidence"].append(proof)
        result["samples"][key] = summary
        fields = [
            "phase",
            "module",
            "type",
            "s",
            "e",
            "mid",
            "stream",
            "task",
            "csv_line",
            "task_time_csv_line",
            "shape",
            "output",
            "dtype",
            "connection",
            "attribution",
        ]
        with io.StringIO(newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(summary["representative"]["tasks"])
            writer.writerows(dict(r, phase="foreign") for r in summary["representative"]["foreign_tasks"])
            ledger = out.getvalue().encode()
        (HERE / f"{key}_representative_tasks.csv.gz").write_bytes(gzip.compress(ledger, mtime=0))
        print(key, "selected", summary["selected_steps"], "graph shapes", summary["graph_pair_counts"], flush=True)
        print(
            "means",
            {p: v["mean_ms"] for p, v in summary["phases"].items()},
            "full",
            summary["mean_device_ms"],
            flush=True,
        )
    a5_raw = json.loads(gzip.decompress((args.a5_cache / "a5_inventory.json.gz").read_bytes()))
    repair_shared_embedding_ancestry(a5_raw)
    summary, selected = derive(a5_raw)
    summary["outside_graph"] = outside_graph_breakdown(summary, selected)
    result["samples"]["a5"] = summary
    (HERE / "analysis.json.gz").write_bytes(
        gzip.compress(json.dumps(result, ensure_ascii=False, sort_keys=True).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
