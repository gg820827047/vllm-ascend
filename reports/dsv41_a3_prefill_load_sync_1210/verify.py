#!/usr/bin/env python3
"""Verify capture scope, raw load/save calls and additive Device windows."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sqlite3
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    """Check the exact source calls and avoid treating no-op loads as measured GETs."""
    data = json.loads(gzip.decompress((HERE / "evidence.json.gz").read_bytes()))
    baseline = HERE.parent / "dsv41_a3_a5_prefill_1208"
    assert (
        hashlib.sha256((baseline / "analysis.json.gz").read_bytes()).hexdigest() == data["baseline_reference"]["sha256"]
    )
    assert (
        hashlib.sha256((baseline / "pipeline_analysis.json.gz").read_bytes()).hexdigest()
        == data["baseline_reference"]["pipeline_sha256"]
    )
    old = json.loads(gzip.decompress((baseline / "analysis.json.gz").read_bytes()))
    common = set(data["comparison"]["common_dps"])
    for worker in old["a3"]:
        if worker["dp"] not in common:
            continue
        c = sqlite3.connect(f"file:{worker['database']}?mode=ro", uri=True)
        for identifier, name in c.execute("select id,value from STRING_IDS"):
            if ("mooncake_backend.py" in name and name.endswith(": get")) or "batch_get" in name:
                assert (
                    c.execute("select count(*) from PYTORCH_API where type=50003 and name=?", (identifier,)).fetchone()[
                        0
                    ]
                    == 0
                )
        c.close()
    workers = data["workers"]
    assert len(workers) == 30
    assert {w["dp"] for w in workers} == set(range(32)) - {18, 19}
    loads = {w["dp"]: w["load_calls"] for w in data["load"]["workers"]}
    save_calls = data["host"]["transitions"]
    boundaries = {(w["dp"], t["to_step"]): t for w in data["pipeline"]["workers"] for t in w["transitions"]}
    checked_loads = checked_saves = budgets = physical = 0
    for worker in workers:
        p = Path(worker["database"])
        assert hashlib.sha256(p.read_bytes()).hexdigest() == worker["db_sha256"]
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        assert c.execute("pragma quick_check").fetchone()[0] == "ok"
        strings = dict(c.execute("select id,value from STRING_IDS"))
        ids = [i for i, n in strings.items() if "ascend_store_connector.py" in n and n.endswith(": start_load_kv")]
        assert len(ids) == 1
        original = {
            (int(s), int(e), t)
            for s, e, t in c.execute("select startNs,endNs,globalTid from PYTORCH_API where name=?", ids)
        }
        for r in loads[worker["dp"]]:
            s = r["load_scope"]
            assert (s["s"], s["e"], s["tid"]) in original
            assert s["s"] > r["model_host_end_ns"]
            checked_loads += 1
        for i, name in strings.items():
            if ("mooncake_backend.py" in name and name.endswith(": get")) or "batch_get" in name:
                assert (
                    c.execute("select count(*) from PYTORCH_API where type=50003 and name=?", (i,)).fetchone()[0] == 0
                )
        ids = [i for i, n in strings.items() if n.endswith(": wait_for_previous_save")]
        assert len(ids) == 1
        original = {
            (int(s), int(e), t)
            for s, e, t in c.execute("select startNs,endNs,globalTid from PYTORCH_API where name=?", ids)
        }
        for r in [r for r in save_calls if r["dp"] == worker["dp"]]:
            t = boundaries[r["dp"], r["to_step"]]
            ss = [s for s in r["scope"] if s["s"] < t["end_ns"] and s["e"] > t["start_ns"]]
            assert len(ss) == 1
            s = ss[0]
            assert (s["s"], s["e"], s["tid"]) in original
            overlap = (min(s["e"], t["end_ns"]) - max(s["s"], t["start_ns"])) / 1e6
            assert abs(overlap - r["save_wait_boundary_overlap_ms"]) < 1e-6
            checked_saves += 1
        physical += worker["physical_tasks"]
        c.close()
        assert len(worker["steps"]) == 5
        for s in worker["steps"]:
            assert not s["dummy"] and s["hc_query"]["0"] == [12288, 12288]
            assert s["force_eplb_scope_calls"] == 40 and s["independent_shared_compute"] == 0
            assert sum(s["mega_shared_signatures"].values()) == 40
            assert s["unresolved_tasks"] == 0
            for w in s["windows"].values():
                assert abs(sum(w["ms"].values()) - w["wall_ms"]) < 1e-6
                budgets += 1
            assert (
                abs(
                    sum(
                        s["windows"][key]["wall_ms"]
                        for key in ["before_layers", "layers_0_19", "layers_20_39", "after_layers"]
                    )
                    - s["windows"]["full"]["wall_ms"]
                )
                < 1e-6
            )
    assert checked_loads == 150 and checked_saves == 120
    rows = list(csv.DictReader((HERE / "transitions.csv").open()))
    assert len(rows) == 240
    for key, count in [("previous_034", 119), ("load_sync_034", 83)]:
        matched = [r for r in rows if r["cohort"] == key and r["b1_to_b1"] == "True"]
        assert len(matched) == count
        assert (
            abs(
                statistics.mean(float(r["no_task_ms"]) for r in matched)
                - data["comparison"]["cohorts"][key]["b1"]["boundary_no_task_ms"]["mean"]
            )
            < 1e-6
        )
    result = dict(
        status="PASS",
        date="2026-12-10",
        usable_workers=30,
        excluded_dp=[18, 19],
        real_steps=150,
        shared_fused_mega_calls=6000,
        raw_start_load_calls_verified=checked_loads,
        backend_get_calls=0,
        previous_baseline_backend_get_calls_verified=0,
        all_load_calls_after_host_forward=True,
        raw_save_wait_boundaries_verified=checked_saves,
        task_physical_keys_checked_by_attribution=physical,
        additive_window_checks=budgets,
        matched_b1_boundaries_previous=119,
        matched_b1_boundaries_new=83,
        runtime_modified=False,
    )
    (HERE / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
