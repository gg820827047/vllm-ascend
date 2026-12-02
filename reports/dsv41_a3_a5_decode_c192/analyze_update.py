#!/usr/bin/env python3
"""Analyze both new A3 workers without treating max-num-seqs as actual batch."""

from __future__ import annotations

import argparse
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
from derive import derive  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(gzip.decompress((BASELINE / "analysis.json.gz").read_bytes()))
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
        summary, _ = derive(raw)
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
    result["samples"]["a5"] = baseline["samples"]["A5"]
    result["samples"]["old_a3"] = baseline["samples"]["A3"]
    (HERE / "analysis.json.gz").write_bytes(
        gzip.compress(json.dumps(result, ensure_ascii=False, sort_keys=True).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
