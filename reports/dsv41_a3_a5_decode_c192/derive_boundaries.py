#!/usr/bin/env python3
"""Measure Worker-entry to associated Device completion without relabeling it compute."""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dsv41_a3_a5_decode"))
from analyze import union  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--a5-cache", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))
    result = {
        "method": (
            "Unique captured Worker.execute_model frame enclosing the recorded "
            "ModelRunner.execute_model scope; same selected steps as each module budget."
        ),
        "samples": {},
    }
    for key in ("a3_dp0", "a3_dp16", "a5"):
        sample = data["samples"][key]
        cache = args.a5_cache if key == "a5" else args.cache
        raw = json.loads(gzip.decompress((cache / f"{key}_inventory.json.gz").read_bytes()))
        db = Path(sample["database"])
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            names = [
                (i, n)
                for i, n in conn.execute("SELECT id,value FROM STRING_IDS")
                if "/vllm_ascend/worker/worker.py" in n and n.endswith(": execute_model")
            ]
            frames = []
            for identifier, name in names:
                frames.extend(
                    (int(a), int(b), tid, name)
                    for a, b, tid in conn.execute(
                        "SELECT startNs,endNs,globalTid FROM PYTORCH_API WHERE type=50003 AND name=?", (identifier,)
                    )
                )
        records = []
        selected = set(sample["selected_indices"])
        for step in sample["all_steps"]:
            if step["index"] not in selected:
                continue
            matches = [r for r in frames if r[0] <= step["s"] and step["e"] <= r[1]]
            assert len(matches) == 1, (key, step["index"], len(matches))
            start, host_end, tid, name = matches[0]
            prefix = step["device_start"] - start
            device = step["device_end"] - step["device_start"]
            span = step["device_end"] - start
            assert prefix >= 0 and prefix + device == span
            # Same-worker prior graph roots establish observed overlap. This
            # does not align independent ranks by local execution counters.
            prior_graphs = [
                dict(
                    index=previous["index"],
                    phase=g["phase"],
                    connection_id=g["cid"],
                    start_ns=str(g["s"]),
                    end_ns=str(g["e"]),
                )
                for previous in raw["steps"]
                if previous["index"] < step["index"]
                for g in previous["graphs"]
                if g["e"] > start and g["s"] < step["device_start"]
            ]
            prior = [
                (max(start, int(g["start_ns"])), min(step["device_start"], int(g["end_ns"]))) for g in prior_graphs
            ]
            prior_overlap = union(prior)
            assert 0 <= prior_overlap <= prefix
            records.append(
                dict(
                    index=step["index"],
                    worker_frame=name,
                    global_tid=str(tid),
                    worker_entry_ns=str(start),
                    worker_host_return_ns=str(host_end),
                    runner_entry_ns=str(step["s"]),
                    device_start_ns=str(step["device_start"]),
                    device_end_ns=str(step["device_end"]),
                    before_device_ms=prefix / 1e6,
                    device_window_ms=device / 1e6,
                    worker_to_device_end_ms=span / 1e6,
                    prior_graph_overlap_ms=prior_overlap / 1e6,
                    prior_graphs=prior_graphs,
                )
            )
        assert len(records) == sample["selected_steps"]
        means = {
            field: statistics.mean(r[field] for r in records)
            for field in ("before_device_ms", "device_window_ms", "worker_to_device_end_ms", "prior_graph_overlap_ms")
        }
        assert abs(means["device_window_ms"] - sample["mean_device_ms"]) < 1e-9
        result["samples"][key] = dict(selected_steps=len(records), means=means, records=records)
        print(key, means)
    (HERE / "execution_boundaries.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
