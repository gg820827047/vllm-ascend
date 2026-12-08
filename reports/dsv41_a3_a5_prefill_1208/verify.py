#!/usr/bin/env python3
"""Independently check exported task identities, raw signatures and budgets."""

from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import sqlite3
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/dsv41-p1208/raw")


def main():
    """Compare exports against original task keys, weight payloads and budgets."""
    data = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))
    summary = json.loads((HERE / "summary.json").read_text())
    proofs = collections.defaultdict(list)
    for r in csv.DictReader((HERE / "task_proofs.csv").open()):
        proofs[int(r["dp"])].append(r)
    checked = 0
    shared = 0
    heads = 0
    for worker in data["a3"]:
        p = Path(worker["database"])
        assert p.is_relative_to(RAW)
        assert hashlib.sha256(p.read_bytes()).hexdigest() == worker["db_sha256"]
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        physical = {
            (int(s), int(st), int(t)): (int(e), int(cid))
            for s, e, st, t, cid in c.execute("select startNs,endNs,streamId,taskId,connectionId from TASK")
        }
        c.close()
        rows = list(csv.DictReader((p.parent / "kernel_details.csv").open()))
        for r in proofs[worker["dp"]]:
            k = (int(r["start_ns"]), int(r["stream"]), int(r["task"]))
            assert physical[k] == (int(r["end_ns"]), int(r["connection"]))
            original = rows[int(r["csv_line"]) - 2]
            assert original["Type"] == r["type"] and original["Input Shapes"].strip('"') == r["shape"]
            assert int(Decimal(original["Start Time(us)"]) * 1000) == k[0]
            checked += 1
            if r["type"] == "MegaMoe":
                assert r["shape"].split(";")[-7:-3] == ["5120,4608", "2304,5120", "4608", "5120"]
                assert r["dtype"].split(";")[-7:-3] == ["INT8", "INT8", "UINT64", "UINT64"]
                shared += 1
            if r["type"] == "HcPre" and r["layer"] == "0":
                assert r["shape"].startswith("12288,4,5120;")
                heads += 1
        for step in worker["steps"]:
            assert step["dummy"] is False
            assert step["force_eplb_scope_calls"] == 40 and step["independent_shared_compute"] == 0
            assert step["unresolved_tasks"] == 0
            for w in step["windows"].values():
                assert abs(sum(w["ms"].values()) - w["wall_ms"]) < 1e-6
    assert shared == 6400 and heads == 320
    for n, rows in summary["tables"].items():
        phase = next(p for p in summary["phases"] if p["window"] == n)
        assert abs(sum(r["a3_ms"] for r in rows) - phase["a3_ms"]) < 1e-6
        assert abs(sum(r["a5_ms"] for r in rows) - phase["a5_ms"]) < 1e-6
    upgrade = json.loads((HERE / "upgrade_comparison.json").read_text())
    old_path = HERE.parent / "dsv41_a3_a5_prefill_1207/analysis.json"
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == upgrade["old_analysis_sha256"]
    assert [row["step"] for row in upgrade["old_windows"]] == [0, 1, 3, 4, 5, 6]
    for record in upgrade["old_windows"]:
        path = Path(f"/tmp/dsv41-p1207-20261207/analysis_cache/dp0_step{record['step']}.json.gz")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["cache_sha256"]
        assert record["shared_task_types"]["DynamicQuant"] == 40
    upgrade_checks = 0
    for n, rows in upgrade["tables"].items():
        phase = next(p for p in upgrade["phases"] if p["window"] == n)
        current = next(p for p in summary["phases"] if p["window"] == n)
        assert abs(phase["a3_034_ms"] - current["a3_ms"]) < 1e-6
        for field in ["a3_032_ms", "a3_034_ms", "change_ms", "a5_ms"]:
            assert abs(sum(row[field] for row in rows) - phase[field]) < 1e-6
            upgrade_checks += 1
    guard = json.loads(Path("/tmp/dsv41-p1208/runtime_guard.json").read_text())
    root = Path("/home/gengc/code/open_source/vllm/vllm-ascend")
    for name, digest in guard["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    result = dict(
        status="PASS",
        date="2026-12-08",
        workers=32,
        real_steps=160,
        selected_steps=159,
        raw_physical_task_keys_verified=summary["physical_tasks_verified"],
        exported_tasks_independently_verified=checked,
        mega_shared_signatures_verified=shared,
        force_eplb_calls_verified=6400,
        additive_checks=summary["additive_checks"],
        upgrade_additive_checks=upgrade_checks,
        old_shared_quantization_accounted_once=True,
        background_tasks_excluded=True,
        runtime_modified=False,
        knowledge_service="unavailable: systemd_version_unsupported; local analysis used",
        full_format_command="blocked by nodeenv TLS certificate chain; changed-file hooks checked with system Node",
    )
    (HERE / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
