#!/usr/bin/env python3
"""Audit archived Decode graphs, their device tasks and exclusive time budgets.

Raw profiler DBs stay read-only. Graph replay membership uses recorded model
IDs and the replay's device start/end markers; dynamic tasks use connection IDs.
Graph node semantics are source/shape/anchor based, not invented Python stacks.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import gzip
import heapq
import json
import sqlite3
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
NO_MODEL = 4294967295
MODULES = (
    "Embedding",
    "Engram",
    "Attn-Proj",
    "Attn-Core",
    "Indexer/DSA",
    "KV/RoPE",
    "Norm/Quant",
    "MHC/HC",
    "MoE-Gate",
    "MoE-SharedExpert",
    "MoE-RoutedExpert",
    "MoE-Dispatch",
    "MoE-Combine",
    "MoE-Boundary",
    "Device-Metadata",
    "Sampling/Head",
    "Layout/Unresolved",
)


def ns(value):
    return int(Decimal(value.strip()) * 1000)


def shapes(value):
    value = value.strip('"')
    result = []
    for part in value.split(";"):
        try:
            result.append(tuple(int(x) for x in part.split(",") if x))
        except ValueError:
            result.append(())
    return result


def union(intervals):
    total = 0
    left = right = None
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if left is None:
            left, right = a, b
        elif a <= right:
            right = max(right, b)
        else:
            total += right - left
            left, right = a, b
    return total + (right - left if left is not None else 0)


def enclosing(items, starts, point):
    ix = bisect.bisect_right(starts, point) - 1
    if ix >= 0 and point < items[ix]["e"]:
        return items[ix]
    return None


def recorded_scopes(conn, strings, predicate):
    names = [key for key, value in strings.items() if predicate(value)]
    if not names:
        return []
    sql = "SELECT startNs,endNs,globalTid,name FROM PYTORCH_API WHERE type=50003 AND name IN ("
    rows = conn.execute(sql + ",".join("?" for _ in names) + ")", names)
    return sorted((dict(s=int(s), e=int(e), tid=tid, name=strings[n]) for s, e, tid, n in rows), key=lambda r: r["s"])


def inventory(db, label):
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    strings = dict(conn.execute("SELECT id,value FROM STRING_IDS"))
    origin = conn.execute("SELECT startTimeNs FROM SESSION_TIME_INFO").fetchone()[0]
    executes = recorded_scopes(
        conn, strings, lambda n: "vllm_ascend/worker/" in n and "model_runner" in n and n.endswith(": execute_model")
    )
    samples = recorded_scopes(
        conn, strings, lambda n: "vllm_ascend/worker/" in n and "model_runner" in n and n.endswith(": sample_tokens")
    )
    dummies = recorded_scopes(conn, strings, lambda n: "vllm_ascend/worker/" in n and n.endswith(": _dummy_run"))
    dummy_starts = [r["s"] for r in dummies]
    for ix, step in enumerate(executes):
        step.update(index=ix, graphs=[], tasks=[], dummy=enclosing(dummies, dummy_starts, step["s"]) is not None)
        stop = executes[ix + 1]["s"] if ix + 1 < len(executes) else 2**63 - 1
        sample = next((r for r in samples if step["e"] <= r["s"] < stop), None)
        step["sample_start"] = sample["s"] if sample else None
        step["sample_end"] = sample["e"] if sample else None
        dummy = enclosing(dummies, dummy_starts, step["s"])
        step["host_end"] = sample["e"] if sample else dummy["e"] if dummy else step["e"]
    starts = [r["s"] for r in executes]
    replay_name = next(key for key, value in strings.items() if value == "aclmdlRIExecuteAsync")
    replays = {
        cid: dict(cid=cid, host_s=s, host_e=e, host_tid=tid, roots=[])
        for cid, s, e, tid in conn.execute(
            "SELECT connectionId,startNs,endNs,globalTid FROM CANN_API WHERE name=?", (replay_name,)
        )
    }
    dynamic_connections = {}
    copy_rows = {}
    for line, raw in enumerate(csv.DictReader((db.parent / "task_time.csv").open()), 2):
        if raw["kernel_type"] not in {"MEMCPY_ASYNC", "UBDMA"}:
            continue
        s = ns(raw["task_start(us)"])
        row = dict(
            s=s,
            e=ns(raw["task_stop(us)"]),
            type="DMA-Copy",
            name=raw["kernel_type"],
            shape="not_recorded",
            output="not_recorded",
            dtype="not_recorded",
            core="DMA",
            stream=int(raw["stream_id"]),
            task=int(raw["task_id"]),
            csv_line=None,
            task_time_csv_line=line,
        )
        copy_rows[(s, row["stream"], row["task"])] = row
    for s, e, cid, gid, mid, stream, task in conn.execute(
        "SELECT startNs,endNs,connectionId,globalTaskId,modelId,streamId,taskId FROM TASK"
    ):
        if cid in replays and mid != NO_MODEL:
            replays[cid]["roots"].append(dict(s=s, e=e, mid=mid, stream=stream, task=task))
        if mid == NO_MODEL:
            dynamic_connections[(s, stream, task)] = cid
        if (s, stream, task) in copy_rows:
            copy_rows[(s, stream, task)].update(mid=mid, connection=cid)
    graphs = []
    for replay in sorted(replays.values(), key=lambda r: r["host_s"]):
        assert replay["roots"], replay
        replay.update(s=min(r["s"] for r in replay["roots"]), e=max(r["e"] for r in replay["roots"]))
        mids = {r["mid"] for r in replay["roots"]}
        assert len(mids) == 1
        replay["mid"] = mids.pop()
        ix = bisect.bisect_right(starts, replay["host_s"]) - 1
        assert ix >= 0
        step = executes[ix]
        assert replay["host_s"] < step["host_end"]
        replay.update(step=ix, phase="target" if replay["host_s"] < step["e"] else "draft", tasks=[])
        step["graphs"].append(replay)
        graphs.append(replay)
    by_model = collections.defaultdict(list)
    for graph in graphs:
        by_model[graph["mid"]].append(graph)
    for group in by_model.values():
        group.sort(key=lambda r: r["s"])
        assert all(a["e"] <= b["s"] for a, b in zip(group, group[1:]))
    graph_starts = {mid: [r["s"] for r in group] for mid, group in by_model.items()}
    dynamic = []
    unassigned = []
    unmatched = collections.Counter()
    for line, raw in enumerate(csv.DictReader((db.parent / "kernel_details.csv").open()), 2):
        if raw["Accelerator Core"] == "COMMUNICATION" and not raw["Name"].startswith("hcom_"):
            continue
        s = ns(raw["Start Time(us)"])
        row = dict(
            s=s,
            e=s + ns(raw["Duration(us)"]),
            type=sys.intern(raw["Type"]),
            name=sys.intern(raw["Name"]),
            shape=sys.intern(raw["Input Shapes"]),
            output=sys.intern(raw["Output Shapes"]),
            dtype=sys.intern(raw["Input Data Types"]),
            core=sys.intern(raw["Accelerator Core"]),
            mid=int(raw["Model ID"]),
            stream=int(raw["Stream ID"]),
            task=int(raw["Task ID"]),
            csv_line=line,
        )
        if row["mid"] in by_model:
            graph = enclosing(by_model[row["mid"]], graph_starts[row["mid"]], s)
            if graph is None or row["e"] > graph["e"] + 1000:
                unmatched["graph_outside_replay_markers"] += 1
                continue
            row.update(
                step=graph["step"],
                phase=graph["phase"],
                connection=graph["cid"],
                rule="recorded_model_and_replay_markers",
            )
            executes[row["step"]]["tasks"].append(row)
        else:
            row["connection"] = dynamic_connections.get((s, row["stream"], row["task"]))
            dynamic.append(row)
    for row in copy_rows.values():
        if "mid" not in row:
            row.update(mid=NO_MODEL, connection=None)
        if row["mid"] in by_model:
            graph = enclosing(by_model[row["mid"]], graph_starts[row["mid"]], row["s"])
            if graph is not None:
                row.update(step=graph["step"], phase=graph["phase"], rule="recorded_model_and_replay_markers")
                executes[row["step"]]["tasks"].append(row)
                continue
        dynamic.append(row)
    needed = {r["connection"] for r in dynamic if r["connection"] is not None}
    cann = {}
    for s, e, tid, cid, name in conn.execute("SELECT startNs,endNs,globalTid,connectionId,name FROM CANN_API"):
        if cid in needed:
            cann[cid] = (int(s), int(e), tid, strings[name])
    group_links = collections.defaultdict(list)
    for gid, cid in conn.execute("SELECT id,connectionId FROM CONNECTION_IDS"):
        if cid in needed:
            group_links[gid].append(cid)
    host = {}
    for s, e, tid, gid, name in conn.execute(
        "SELECT startNs,endNs,globalTid,connectionId,name FROM PYTORCH_API WHERE type=50001"
    ):
        for cid in group_links.get(gid, ()):
            host[cid] = (int(s), int(e), tid, strings[name])
    host.update({cid: event for cid, event in cann.items() if cid not in host})
    # Functional contexts for dynamic tasks only; graph nodes have no captured
    # per-layer Python ancestry and must not be presented as if they did.
    owner_scopes = recorded_scopes(
        conn,
        strings,
        lambda n: any(
            k in n.lower()
            for k in [
                "engram",
                "embedding",
                "prepare_inputs",
                "prepare_attn",
                "metadata",
                "logits",
                "sample",
                "sampling",
                "propose",
                "context",
                "combine_hidden",
            ]
        ),
    )
    owners_by_tid = collections.defaultdict(list)
    for scope in owner_scopes:
        owners_by_tid[scope["tid"]].append(scope)
    selected_by_tid = collections.defaultdict(list)
    for row in dynamic:
        event = host.get(row["connection"])
        if event is None:
            unmatched["dynamic_no_host_connection"] += 1
            row.update(step=None, phase="unlinked", module="Other-step/unlinked tasks", rule="missing_host_connection")
            unassigned.append(row)
            continue
        s, e, tid, name = event
        ix = bisect.bisect_right(starts, s) - 1
        if ix < 0 or s >= executes[ix]["host_end"]:
            unmatched["dynamic_outside_worker_execution"] += 1
            row.update(step=None, phase="unlinked", module="Other-step/unlinked tasks", rule="outside_worker_execution")
            unassigned.append(row)
            continue
        step = executes[ix]
        row.update(
            step=ix,
            phase="prepare" if s < step["e"] else "sample",
            host_s=s,
            host_name=name,
            rule="connection_id_and_recorded_host_scope",
        )
        step["tasks"].append(row)
        selected_by_tid[tid].append(row)
    for tid, selected in selected_by_tid.items():
        scopes = owners_by_tid[tid]
        active = {}
        expiry = []
        cursor = 0
        for row in sorted(selected, key=lambda r: r["host_s"]):
            point = row["host_s"]
            while cursor < len(scopes) and scopes[cursor]["s"] <= point:
                scope = scopes[cursor]
                active[cursor] = scope["name"]
                heapq.heappush(expiry, (scope["e"], cursor))
                cursor += 1
            while expiry and expiry[0][0] <= point:
                _, key = heapq.heappop(expiry)
                active.pop(key, None)
            row["parents"] = list(active.values())
            text = " ".join(row["parents"]).lower()
            if "engram" in text or "ngramhash" in text:
                row["module"] = "Engram"
            elif "embedding" in text:
                row["module"] = "Embedding"
            elif any(x in text for x in ["precompute_context", "combine_hidden_states", "initialize_local_context"]):
                row["module"] = "Draft-Context"
            elif any(x in text for x in ["prepare_inputs", "prepare_attn", "build_attn_metadata", "_metadata"]):
                row["module"] = "Device-Metadata"
            elif any(
                x in text
                for x in [
                    "compute_logits",
                    "logitsprocessor",
                    "rejection_sampler",
                    "sample/gumbel",
                    "sampler.py",
                    "_sample_sequential",
                ]
            ):
                row["module"] = "Sampling/Head"
            else:
                # No captured functional parent: retain uncertainty rather
                # than labeling every unrecognized task as metadata work.
                row["module"] = "Layout/Unresolved"
            if row["type"] == "DMA-Copy":
                row["module"] = "DMA-Copy"
    conn.close()
    return dict(
        label=label,
        db=str(db),
        origin_ns=origin,
        steps=executes,
        graphs=graphs,
        unassigned=unassigned,
        unmatched=dict(unmatched),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for db in args.raw_root.glob("*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db"):
        label = "A3" if "_a3/" in str(db) else "A5"
        result = inventory(db, label)
        # A private cache speeds subsequent semantic attribution. It is not
        # published as a replacement for the original archive.
        cache = args.out / f"{label.lower()}_inventory.json.gz"
        cache.write_bytes(gzip.compress(json.dumps(result, ensure_ascii=False).encode(), mtime=0))
        print(
            label,
            "executions",
            len(result["steps"]),
            "graphs",
            len(result["graphs"]),
            "unmatched",
            result["unmatched"],
            flush=True,
        )


if __name__ == "__main__":
    main()
