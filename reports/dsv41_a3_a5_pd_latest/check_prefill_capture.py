#!/usr/bin/env python3
"""Check DSv4.1 eager Prefill capture coverage without importing torch or NPU code.

Usage: python3 check_prefill_capture.py /path/to/vllm_profile --min-steps 5
Use the exported profiler DB and kernel_details.csv after /stop_profile finishes.
The default 4096-query threshold is a TP1 long-chunk coverage check, not a proof of
the original 128k request length or its historical KV contents.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import datetime
import json
import sqlite3
from decimal import Decimal
from pathlib import Path


def timestamp(value):
    return int(Decimal(value.strip()) * 1000)


def utc(value):
    return datetime.datetime.fromtimestamp(int(value) / 1e9, datetime.timezone.utc).isoformat(timespec="milliseconds")


def query_tokens(shape):
    return int(shape.strip('"').split(";", 1)[0].split(",", 1)[0])


def audit(db, min_query, layers):
    """Attribute HC tasks through runtime/PyTorch connections to same-thread models."""
    csv_file = db.parent / "kernel_details.csv"
    if not csv_file.exists():
        raise ValueError("kernel_details.csv not found; wait for analysis/export to finish")
    conn = sqlite3.connect(f"file:{db.resolve()}?mode=ro", uri=True)
    try:
        strings = dict(conn.execute("SELECT id,value FROM STRING_IDS"))
        ids = [
            n
            for n, name in strings.items()
            if name.startswith("nn.Module: AscendDeepseekV41ForCausalLM_")
            or name.endswith(": _dummy_run")
            or name.endswith(": execute_dummy_batch")
        ]
        scopes = []
        if ids:
            sql = "SELECT startNs,endNs,globalTid,name FROM PYTORCH_API WHERE type=50003 AND name IN ("
            sql += ",".join("?" * len(ids)) + ")"
            scopes = [dict(s=int(a), e=int(b), tid=tid, name=strings[n]) for a, b, tid, n in conn.execute(sql, ids)]
        dummies = [s for s in scopes if s["name"].endswith((": _dummy_run", ": execute_dummy_batch"))]
        targets = sorted(
            [s for s in scopes if s["name"].startswith("nn.Module: AscendDeepseekV41ForCausalLM_")],
            key=lambda s: s["s"],
        )
        for scope in targets:
            scope.update(
                dummy=any(d["tid"] == scope["tid"] and d["s"] <= scope["s"] and scope["e"] <= d["e"] for d in dummies),
                pre=0,
                post=0,
                queries=[],
            )
        per_thread = collections.defaultdict(list)
        for scope in targets:
            per_thread[scope["tid"]].append(scope)
        starts = {tid: [s["s"] for s in group] for tid, group in per_thread.items()}

        hc_rows = []
        for line, row in enumerate(csv.DictReader(csv_file.open()), 2):
            if row["Type"] in {"HcPre", "HcPost", "MhcPost"}:
                hc_rows.append(
                    dict(
                        s=timestamp(row["Start Time(us)"]),
                        stream=int(row["Stream ID"]),
                        task=int(row["Task ID"]),
                        type=row["Type"],
                        query=query_tokens(row["Input Shapes"]),
                        csv_line=line,
                    )
                )
        needed_keys = {(r["s"], r["stream"], r["task"]) for r in hc_rows}
        connections = collections.defaultdict(set)
        for s, stream, task, cid in conn.execute("SELECT startNs,streamId,taskId,connectionId FROM TASK"):
            key = (int(s), int(stream), int(task))
            if key in needed_keys:
                connections[key].add(cid)
        needed = {cid for values in connections.values() for cid in values}
        host = {}
        for a, b, tid, cid in conn.execute("SELECT startNs,endNs,globalTid,connectionId FROM CANN_API"):
            if cid in needed:
                host[cid] = (int(a), tid)
        group_links = collections.defaultdict(set)
        for gid, cid in conn.execute("SELECT id,connectionId FROM CONNECTION_IDS"):
            if cid in needed:
                group_links[gid].add(cid)
        for a, b, tid, gid in conn.execute(
            "SELECT startNs,endNs,globalTid,connectionId FROM PYTORCH_API WHERE type=50001"
        ):
            for cid in group_links.get(gid, ()):
                host[cid] = (int(a), tid)
        assigned = 0
        for row in hc_rows:
            owners = {}
            for cid in connections.get((row["s"], row["stream"], row["task"]), ()):
                point = host.get(cid)
                if point is None:
                    continue
                time, tid = point
                group = per_thread.get(tid, [])
                i = bisect.bisect_right(starts.get(tid, []), time) - 1
                if i >= 0 and time < group[i]["e"]:
                    owners[group[i]["s"]] = group[i]
            if len(owners) == 1:
                owner = next(iter(owners.values()))
                owner["pre" if row["type"] == "HcPre" else "post"] += 1
                owner["queries"].append(row["query"])
                assigned += 1
        real = [s for s in targets if not s["dummy"]]
        complete = [
            s for s in real if s["pre"] == s["post"] == 2 * layers and max(s["queries"], default=0) >= min_query
        ]
        bounds = conn.execute("SELECT min(startNs),max(endNs) FROM TASK").fetchone()
        if not targets and hc_rows:
            status = "UNKNOWN_MISSING_MODEL_SCOPES"
        elif not real:
            status = "NO_REAL_MODEL_FORWARD"
        elif not complete:
            status = "NO_COMPLETE_LONG_PREFILL"
        else:
            status = "VALID_LONG_PREFILL"
        return dict(
            worker=db.parent.parent.name,
            status=status,
            target_calls=len(targets),
            dummy_calls=sum(s["dummy"] for s in targets),
            real_calls=len(real),
            complete_long_prefill=len(complete),
            real_query_max=max((q for s in real for q in s["queries"]), default=0),
            matched_target_hc_tasks=assigned,
            device_start_utc=utc(bounds[0]) if bounds[0] is not None else None,
            device_end_utc=utc(bounds[1]) if bounds[1] is not None else None,
            proofs=[
                dict(
                    host_start_ns=s["s"],
                    host_end_ns=s["e"],
                    hc_pre=s["pre"],
                    hc_post=s["post"],
                    query_min=min(s["queries"]),
                    query_max=max(s["queries"]),
                )
                for s in complete
            ],
        )
    finally:
        conn.close()


def main():
    """Exit 0 only when enough causally attributed, complete long steps exist."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="P-side exported profiler directory")
    p.add_argument("--min-query", type=int, default=4096)
    p.add_argument("--min-steps", type=int, default=5)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--json", type=Path, help="Optional audit result path")
    args = p.parse_args()
    if min(args.min_query, args.min_steps, args.layers) < 1:
        p.error("thresholds must be positive")
    if not args.root.is_dir():
        p.error("root must be an existing exported profile directory")
    rows = []
    print("DP       REAL DUMMY LONG_COMPLETE MAX_QUERY STATUS", flush=True)
    for db in sorted(args.root.rglob("ascend_pytorch_profiler_*.db")):
        try:
            row = audit(db, args.min_query, args.layers)
        except (sqlite3.Error, OSError, KeyError, ValueError) as exc:
            row = dict(worker=db.parent.parent.name, status="EXPORT_OR_SCHEMA_ERROR", error=str(exc))
        rows.append(row)
        label = db.parent.parent.name.split("_pp", 1)[0]
        print(
            f"{label:8} {row.get('real_calls', 0):4} {row.get('dummy_calls', 0):5} "
            f"{row.get('complete_long_prefill', 0):13} {row.get('real_query_max', 0):9} {row['status']}",
            flush=True,
        )
        if row.get("error"):
            print("  ", row["error"], flush=True)
    if not rows:
        print("No exported ascend_pytorch_profiler_*.db found. Check the path and export completion.", flush=True)
    total = sum(r.get("complete_long_prefill", 0) for r in rows)
    result = dict(
        status="PASS" if total >= args.min_steps else "FAIL",
        complete_long_prefill=total,
        minimum_steps=args.min_steps,
        workers=rows,
    )
    print(f"{result['status']}: {total} complete real long-prefill steps; required {args.min_steps}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    raise SystemExit(0 if result["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
