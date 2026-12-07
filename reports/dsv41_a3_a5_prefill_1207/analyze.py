#!/usr/bin/env python3
"""Account for selected real P executions; keep raw traces outside the report."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREVIOUS = load_module("p_previous", REPORTS / "dsv41_a3_a5_prefill_recapture/analyze.py")
MODULE = PREVIOUS.MODULE
BUDGET = PREVIOUS.BUDGET
AUDIT_PATH = REPORTS / "dsv41_a3_a5_prefill/execution_scope/audit_execution.py"
AUDIT = load_module("p_execution", AUDIT_PATH)
# A timestamp alone can collide across streams. Require the physical task keys.
AUDIT_SOURCE = AUDIT_PATH.read_text()
OLD_CORRELATION = (
    'for t in sorted(tasks[s], key=lambda x: raw_host.get(x["connection"], {}).get("link") != "torch_connection"):'
)
NEW_CORRELATION = """for t in sorted(
            (x for x in tasks[s]
             if (x['stream'] is None or int(x['stream']) == int(row['Stream ID']))
             and (x['task'] is None or int(x['task']) == int(row['Task ID']))),
            key=lambda x: raw_host.get(x['connection'], {}).get('link') != 'torch_connection',
        ):"""
assert AUDIT_SOURCE.count(OLD_CORRELATION) == 1
exec(compile(AUDIT_SOURCE.replace(OLD_CORRELATION, NEW_CORRELATION), str(AUDIT_PATH), "exec"), AUDIT.__dict__)


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def inventory(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        strings = dict(conn.execute("SELECT id,value FROM STRING_IDS"))
        ids = [
            i
            for i, name in strings.items()
            if name.startswith("nn.Module: AscendDeepseekV41ForCausalLM_")
            or name.startswith("nn.Module: DeepseekV41DSparkModel_")
            or name.endswith((": _dummy_run", ": execute_dummy_batch", ": sample_tokens"))
            or ("/worker/v2/" in name and name.endswith(": execute_model"))
        ]
        sql = (
            "SELECT startNs,endNs,globalTid,name FROM PYTORCH_API WHERE type=50003 AND name IN ("
            + ",".join("?" for _ in ids)
            + ") ORDER BY startNs"
        )
        scopes = [dict(s=int(a), e=int(b), tid=t, name=strings[n]) for a, b, t, n in conn.execute(sql, ids)]
    targets = [s for s in scopes if s["name"].startswith("nn.Module: AscendDeepseekV41ForCausalLM_")]
    dummy = [s for s in scopes if s["name"].endswith((": _dummy_run", ": execute_dummy_batch"))]
    out = []
    for index, target in enumerate(targets):
        is_dummy = any(d["tid"] == target["tid"] and d["s"] <= target["s"] < target["e"] <= d["e"] for d in dummy)
        runner = min(
            (
                s
                for s in scopes
                if s["name"].endswith(": execute_model")
                and s["tid"] == target["tid"]
                and s["s"] <= target["s"] < s["e"]
            ),
            key=lambda s: s["s"],
        )
        samples = [
            s
            for s in scopes
            if s["name"].endswith(": sample_tokens")
            and "model_runner" in s["name"]
            and runner["e"] <= s["s"] < runner["e"] + 100_000_000
        ]
        sample = min(samples, key=lambda s: s["s"]) if samples else None
        drafts = [
            s
            for s in scopes
            if s["name"].startswith("nn.Module: DeepseekV41DSparkModel_")
            and sample
            and sample["s"] <= s["s"] < sample["e"]
        ]
        out.append(dict(index=index, dummy=is_dummy, runner=runner, sample=sample, has_draft=bool(drafts)))
    return out


def audit_step(db, selected):
    """Bound Host reads using TEMP views; never modify the captured database."""
    start, stop = selected["runner"]["s"], selected["sample"]["e"]
    connect = sqlite3.connect

    def bounded_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        for name in ("PYTORCH_API", "CANN_API"):
            conn.execute(
                f"CREATE TEMP VIEW {name} AS SELECT * FROM main.{name} "
                f"WHERE CAST(startNs AS INTEGER)>={start} AND CAST(startNs AS INTEGER)<={stop}"
            )
        return conn

    AUDIT.sqlite3 = SimpleNamespace(connect=bounded_connect)
    with connect(f"file:{db}?mode=ro", uri=True) as conn:
        origin = int(conn.execute("SELECT * FROM SESSION_TIME_INFO").fetchone()[0])
    offset_us = (start - origin) / 1000
    raw_cache = db.parent.parent.parent / "analysis_cache" / f"raw_{start}.json.gz"
    if raw_cache.exists():
        payload = read(raw_cache)
        evidence, tasks = payload["evidence"], payload["tasks"]
    else:
        evidence, tasks = AUDIT.audit(
            db, {"prep": {"start_us": offset_us}, "host_start_us": offset_us + 0.001}, raw_root=db.parent.parent
        )
        raw_cache.write_bytes(gzip.compress(json.dumps(dict(evidence=evidence, tasks=tasks)).encode(), mtime=0))
    PREVIOUS.assert_exact_tasks(db, tasks, start)
    tasks = MODULE.prepare_rows(MODULE.trace_context(tasks, db, evidence))
    return evidence, tasks


def budget_module(row):
    if "engram_host_uva_gather_dequant" in row["type"]:
        return "Engram-Lookup"
    if row["phase"].startswith("draft_"):
        return "DSpark-Draft"
    if row["phase"] == "target_sampling":
        return "Sampling/Head"
    return row["module"]


def extra_summary(evidence, tasks, summary):
    rows = [
        dict(r, module=budget_module(r), s=round(float(r["start_ms"]) * 1e6), e=round(float(r["end_ms"]) * 1e6))
        for r in tasks
    ]
    budgets = {}
    for name, window in summary["windows"].items():
        value = BUDGET.wall_budget(rows, window["start_ns"], window["end_ns"])
        budgets[name] = {key: value[key] for key in ("ms", "overlaps_ms")}
    module_operators = collections.defaultdict(list)
    for row in rows:
        module_operators[(row["module"], row["type"])].append(row)
    operators = [
        dict(module=k[0], type=k[1], count=len(v), sum_ms=sum(r["e"] - r["s"] for r in v) / 1e6)
        for k, v in module_operators.items()
    ]
    operators.sort(key=lambda r: -r["sum_ms"])
    phases = evidence["phases"]
    prep = next(r for r in phases if r["id"] == "worker_prepare")
    runner_to_end = summary["windows"]["full"]["end_ns"] / 1e6
    window = summary["windows"]["full"]
    lo, hi = window["start_ns"], window["end_ns"]
    owned = [(max(lo, r["s"]), min(hi, r["e"])) for r in rows if r["e"] > lo and r["s"] < hi]
    external = [
        (max(lo, round(float(r["start_ms"]) * 1e6)), min(hi, round(float(r["end_ms"]) * 1e6)))
        for r in evidence["correlation"]["unmapped_tasks"]
        if round(float(r["end_ms"]) * 1e6) > lo and round(float(r["start_ms"]) * 1e6) < hi
    ]
    gap_with_external = (MODULE.union_ns(owned + external) - MODULE.union_ns(owned)) / 1e6
    gate = [
        r
        for r in tasks
        if r["phase"] == "target_layers" and any(p.endswith(": engram_gate") for p in r.get("parents", []))
    ]
    rotation = [r for r in gate if r["type"] in {"MatMulV2", "MatMulV3"}]
    shared = [r for r in tasks if r["phase"] == "target_layers" and r["module"] == "MoE-SharedExpert"]
    mega = [r for r in tasks if r["phase"] == "target_layers" and r["module"] == "MoE-Fused"]

    def intervals(values):
        return [(round(float(r["start_ms"]) * 1e6), round(float(r["end_ms"]) * 1e6)) for r in values]

    sh, me = intervals(shared), intervals(mega)
    overlap = (MODULE.union_ns(sh) + MODULE.union_ns(me) - MODULE.union_ns(sh + me)) / 1e6
    repeats = [r for r in tasks if r["phase"] == "worker_prepare" and r["type"] == "RepeatInterleave"]
    prefix = [r for r in tasks if "pad_v2_replayed_slots" in r["type"]]
    before = [
        (max(0, round(float(r["start_ms"]) * 1e6)), min(lo, round(float(r["end_ms"]) * 1e6)))
        for r in evidence["correlation"]["unmapped_tasks"]
        if float(r["end_ms"]) > 0 and round(float(r["start_ms"]) * 1e6) < lo
    ]
    costs = dict(
        gate_task_count=len(gate),
        gate_resident_ms=sum(float(r["end_ms"]) - float(r["start_ms"]) for r in gate),
        rotation_resident_ms=sum(float(r["end_ms"]) - float(r["start_ms"]) for r in rotation),
        shared_resident_ms=MODULE.union_ns(sh) / 1e6,
        shared_mega_overlap_ms=overlap,
        shared_streams=sorted({r["stream"] for r in shared}),
        mega_streams=sorted({r["stream"] for r in mega}),
        repeat_calls=len(repeats),
        repeat_resident_ms=sum(float(r["end_ms"]) - float(r["start_ms"]) for r in repeats),
        prefix_pad_count=len(prefix),
        prefill_input_shapes=[r["shape"] for r in tasks if "prepare_prefill_inputs_kernel" in r["type"]],
        before_first_other_activity_ms=MODULE.union_ns(before) / 1e6,
    )
    return dict(
        budgets=budgets,
        all_operators=operators,
        prep=prep,
        runner_to_last_device_ms=runner_to_end,
        first_device_delay_ms=window["start_ns"] / 1e6,
        gap_covered_by_other_captured_tasks_ms=gap_with_external,
        cost_evidence=costs,
    )


def summarize_owned(evidence, tasks):
    # Other executions can overlap under async scheduling. They do not extend
    # this execution's boundary or become its model-module costs.
    own_evidence = {**evidence, "correlation": {**evidence["correlation"], "unmapped_tasks": []}}
    return PREVIOUS.summarize(own_evidence, tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("/tmp/dsv41-p1207-20261207"))
    parser.add_argument("--dp", type=int, action="append")
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    cache = args.raw / "analysis_cache"
    cache.mkdir(exist_ok=True)
    coverage = []
    results = []
    dbs = sorted(
        args.raw.glob("dp*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db"),
        key=lambda p: int(p.parent.parent.name.split("_", 1)[0][2:]),
    )
    for db in dbs:
        dp = int(db.parent.parent.name.split("_", 1)[0][2:])
        if args.dp and dp not in args.dp:
            continue
        index_file = cache / f"dp{dp}_inventory.json"
        index = read(index_file) if index_file.exists() else inventory(db)
        if not index_file.exists():
            index_file.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        coverage.append(
            dict(
                dp=dp,
                total=len(index),
                real=sum(not r["dummy"] for r in index),
                dummy=sum(r["dummy"] for r in index),
                complete=sum(not r["dummy"] and r["has_draft"] for r in index),
                index=index,
            )
        )
        print(
            f"DP{dp}: real={coverage[-1]['real']} dummy={coverage[-1]['dummy']} complete={coverage[-1]['complete']}",
            flush=True,
        )
        if args.inventory_only:
            continue
        complete = [r for r in index if not r["dummy"] and r["has_draft"]]
        chosen = complete if dp == 0 else complete[:1]
        db_hash = hashlib.sha256(db.read_bytes()).hexdigest()
        for selected in chosen:
            step = selected["index"]
            cached = cache / f"dp{dp}_step{step}.json.gz"
            identity = dict(database=str(db), db_bytes=db.stat().st_size, worker_entry_ns=selected["runner"]["s"])
            if cached.exists():
                payload = read(cached)
                assert payload["identity"] == identity
                evidence, tasks = payload["evidence"], payload["tasks"]
            else:
                evidence, tasks = audit_step(db, selected)
                cached.write_bytes(
                    gzip.compress(json.dumps(dict(identity=identity, evidence=evidence, tasks=tasks)).encode(), mtime=0)
                )
            summarized = summarize_owned(evidence, tasks)
            result = dict(
                dp=dp,
                step=step,
                db_sha256=db_hash,
                worker_entry_epoch_ns=selected["runner"]["s"],
                metadata=read(db.parent.parent / "profiler_metadata.json"),
                profiler=read(next(db.parent.parent.glob("profiler_info_*.json"))),
                **summarized,
                **extra_summary(evidence, tasks, summarized),
            )
            results.append(result)
            print(
                f"  step{step} B={result['actual_requests']} Q={result['hc_query']['0']}->{result['hc_query']['21']} full={result['windows']['full']['wall_ms']:.3f} target={result['windows']['target_layers']['wall_ms']:.3f}",
                flush=True,
            )
    (HERE / "inventory.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n")
    if args.inventory_only:
        return
    a5 = read(REPORTS / "dsv41_a3_a5_prefill/device_module_comparison/analysis.json.gz")["samples"]["A5"]
    for row in a5["tasks"]:
        row["layer"] = int(row["layer"]) if row["layer"] is not None else None
    old = summarize_owned(a5["timing"], a5["tasks"])
    a5_result = dict(metadata=a5["metadata"], **old, **extra_summary(a5["timing"], a5["tasks"], old))
    out = dict(
        schema="dsv41-prefill-1207/1",
        archive=dict(
            path="/home/gengc/Downloads/p10_1207.tar.gz",
            sha256=Path("/tmp/p10_1207.sha256").read_text().split()[0],
            bytes=Path("/home/gengc/Downloads/p10_1207.tar.gz").stat().st_size,
        ),
        a3=results,
        a5=a5_result,
        selection="All complete DP0 steps; first complete step of each other captured DP. All captures are inventoried separately.",
    )
    ledger = REPORTS / "dsv41_a3_a5_prefill/device_module_comparison/analysis.json.gz"
    out["a5_provenance"] = dict(
        path=str(ledger.relative_to(REPORTS)), sha256=hashlib.sha256(ledger.read_bytes()).hexdigest()
    )
    (HERE / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
