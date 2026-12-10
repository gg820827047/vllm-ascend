#!/usr/bin/env python3
"""Validate gap partitions, captured save scopes and preserved A5 task boundaries."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sqlite3
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    """Cross-check partition arithmetic and the exact raw Host/device identities."""
    data = read(HERE / "pipeline_analysis.json.gz")
    a3 = data["a3"]
    a5 = data["a5"]
    host = data["a3_host"]
    assert len(a3["workers"]) == 32 and len(a5["workers"]) == 8
    assert sum(len(w["transitions"]) for w in a3["workers"]) == 128
    assert sum(len(w["transitions"]) for w in a5["workers"]) == 42
    a5_steps = [r for w in a5["workers"] for r in w["steps"]]
    assert sum(r["mode"] == "real" for r in a5_steps) == 24
    assert sum(r["mode"] == "dummy" for r in a5_steps) == 26
    partitions = 0
    for cohort in [a3, a5]:
        for w in cohort["workers"]:
            for r in w["step_gaps"]:
                bg = r.get("filled_background_or_unowned_only_ms", r.get("filled_background_or_unowned_ms"))
                no_task = r.get("no_captured_task_ms", r.get("no_task_ms"))
                assert abs(r["own_gap_ms"] - r["filled_other_step_ms"] - bg - no_task) < 1e-6
                partitions += 1
    for r in host["prep_steps"]:
        total = sum(
            r[k]
            for k in [
                "dp_padding_overlap_prep_gap_ms",
                "attention_metadata_overlap_prep_gap_ms",
                "prepare_inputs_overlap_prep_gap_ms",
                "residual_prep_gap_ms",
            ]
        )
        assert abs(total - r["own_prep_gap_ms"]) < 1e-6
        partitions += 1
    ledger = read(HERE / "analysis.json.gz")
    dbs = {w["dp"]: Path(w["database"]) for w in ledger["a3"]}
    boundary = {(w["dp"], r["to_step"]): r for w in a3["workers"] for r in w["transitions"]}
    scope_count = 0
    for dp, db in dbs.items():
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        ids = [r[0] for r in c.execute("select id from STRING_IDS where value like '%: wait_for_previous_save'")]
        assert len(ids) == 1
        original = {
            (int(s), int(e), tid)
            for s, e, tid in c.execute("select startNs,endNs,globalTid from PYTORCH_API where name=?", ids)
        }
        backend_ids = [
            row[0] for row in c.execute("select id from STRING_IDS where value like '%mooncake_backend.py%: put'")
        ]
        backend_original = set()
        for identifier in backend_ids:
            backend_original.update(
                (int(s), int(e), tid)
                for s, e, tid in c.execute(
                    "select startNs,endNs,globalTid from PYTORCH_API where name=?", (identifier,)
                )
            )
        for record in data["store_tail"]["transitions"]:
            if record["dp"] != dp:
                continue
            put_scopes = [s for s in record["scopes"] if "mooncake_backend.py" in s["name"]]
            assert put_scopes
            assert all((s["s"], s["e"], s["tid"]) in backend_original for s in put_scopes)
        c.close()
        for r in (r for r in host["transitions"] if r["dp"] == dp):
            t = boundary[dp, r["to_step"]]
            scopes = [s for s in r["scope"] if s["s"] < t["end_ns"] and s["e"] > t["start_ns"]]
            assert len(scopes) == 1
            s = scopes[0]
            assert (s["s"], s["e"], s["tid"]) in original
            overlap = (min(s["e"], t["end_ns"]) - max(s["s"], t["start_ns"])) / 1e6
            assert abs(overlap - r["save_wait_boundary_overlap_ms"]) < 1e-6
            scope_count += 1
    assert scope_count == 128
    a5_targets = 0
    db_hashes = {}
    for w in a5["workers"]:
        p = Path(w["database"])
        db_hashes[str(w["dp"])] = hashlib.sha256(p.read_bytes()).hexdigest()
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        model_id = c.execute(
            "select id from STRING_IDS where value='nn.Module: AscendDeepseekV41ForCausalLM_0'"
        ).fetchone()[0]
        count = c.execute("select count(*) from PYTORCH_API where name=?", (model_id,)).fetchone()[0]
        assert count == len(w["steps"])
        a5_targets += count
        assert (
            c.execute("select count(*) from STRING_IDS where value like '%wait_for_previous_save%'").fetchone()[0] == 0
        )
        if w["dp"] == 0:
            step = next(r for r in w["steps"] if r["step"] == 2)
            baseline = ledger["a5"]["windows"]["full"]
            assert step["device_start_ns"] == step["runner_start_ns"] + baseline["start_ns"]
            assert step["device_end_ns"] == step["runner_start_ns"] + baseline["end_ns"]
            gap = data["proofs"]["a5_dp0_first_real_gap"]
            for edge, column in [("last_task", "endNs"), ("next_task", "startNs")]:
                t = gap[edge]
                ns = int(
                    c.execute(
                        f"select {column} from TASK where streamId=? and taskId=? and connectionId=?",
                        (t["stream"], t["task"], t["connection"]),
                    ).fetchone()[0]
                )
                assert ns == gap["start_ns" if edge == "last_task" else "end_ns"]
        c.close()
    assert a5_targets == 50
    rows = list(csv.DictReader((HERE / "pipeline_transitions.csv").open()))
    assert len(rows) == 170
    assert (
        abs(
            statistics.mean(float(r["boundary_ms"]) for r in rows if r["hardware"] == "A3_034")
            - host["summary"]["transitions"]["boundary_ms"]["mean"]
        )
        < 1e-6
    )
    result = dict(
        status="PASS",
        date="2026-12-10",
        a3_workers=32,
        a3_real_steps=160,
        a3_save_wait_boundaries_verified=scope_count,
        a3_store_put_boundaries_verified=len(data["store_tail"]["transitions"]),
        a5_workers=8,
        a5_model_calls_verified=a5_targets,
        a5_real_steps=24,
        a5_dummy_steps=26,
        a5_selected_model_window_matches_preserved_ledger=True,
        a5_gap_task_edges_verified=2,
        gap_partition_checks=partitions,
        transition_rows=170,
        a5_database_sha256=db_hashes,
        runtime_modified=False,
    )
    (HERE / "pipeline_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
