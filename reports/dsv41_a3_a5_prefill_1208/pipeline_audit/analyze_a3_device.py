"""Audit all captured streams and neighboring execution ownership, read-only."""

import collections
import csv
import gzip
import json
import sqlite3
import statistics
from decimal import Decimal
from pathlib import Path

REPORT = Path("/home/gengc/code/open_source/vllm/.worktrees/llm-service-optimization/reports/dsv41_a3_a5_prefill_1208")
ROOT = Path("/tmp/dsv41-p1208")
CACHE = ROOT / "analysis_cache"
COMPUTE = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}


def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def size(seq):
    return sum(e - s for s, e in seq)


def clip(seq, a, b):
    return merge((max(a, s), min(b, e)) for s, e in seq if s < b and e > a)


def intersect(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            out.append([s, e])
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def complement(seq, a, b):
    out = []
    point = a
    for s, e in clip(seq, a, b):
        if s > point:
            out.append([point, s])
        point = e
    if point < b:
        out.append([point, b])
    return out


def metrics(a, b, all_union, compute_union):
    wall = b - a
    covered = size(clip(all_union, a, b))
    comp = size(clip(compute_union, a, b))
    return dict(
        wall_ms=wall / 1e6,
        any_task_ms=covered / 1e6,
        no_task_ms=(wall - covered) / 1e6,
        compute_task_ms=comp / 1e6,
        no_compute_task_ms=(wall - comp) / 1e6,
    )


x = json.loads(gzip.decompress((REPORT / "analysis.json.gz").read_bytes()))
result = []
corecounts = collections.Counter()
for worker in x["a3"]:
    db = Path(worker["database"])
    c = sqlite3.connect("file:" + str(db) + "?mode=ro", uri=True)
    physical = {
        (int(s), int(st), int(t)): (int(e), cid)
        for s, e, st, t, cid in c.execute("select startNs,endNs,streamId,taskId,connectionId from TASK")
    }
    c.close()
    tasks = []
    for line, r in enumerate(csv.DictReader((db.parent / "kernel_details.csv").open()), 2):
        if r["Accelerator Core"] == "COMMUNICATION" and not r["Name"].startswith("hcom_"):
            continue
        if r["Stream ID"] == "N/A" or r["Task ID"] == "N/A":
            continue
        s = int(Decimal(r["Start Time(us)"]) * 1000)
        key = (s, int(r["Stream ID"]), int(r["Task ID"]))
        e, cid = physical[key]
        tasks.append(
            dict(
                s=s,
                e=e,
                core=r["Accelerator Core"],
                type=r["Type"],
                stream=key[1],
                task=key[2],
                connection=cid,
                csv_line=line,
            )
        )
        corecounts[r["Accelerator Core"]] += 1
    ownsets = []
    ownership = {}
    for r in worker["steps"]:
        ts = json.loads(gzip.decompress((CACHE / f"dp{r['dp']}_step{r['step']}.json.gz").read_bytes()))["tasks"]
        iv = merge((t["s"], t["e"]) for t in ts)
        ownsets.append(iv)
        for t in ts:
            key = (t["s"], t["stream"], t["task"])
            assert key not in ownership
            ownership[key] = r["step"]
    all_union = merge((t["s"], t["e"]) for t in tasks)
    compute_union = merge((t["s"], t["e"]) for t in tasks if t["core"] in COMPUTE)
    steps = worker["steps"]
    start = steps[0]["windows"]["full"]["start_ns"]
    end = steps[-1]["windows"]["full"]["end_ns"]
    pipe = metrics(start, end, all_union, compute_union)
    pipe["own_known_union_ms"] = size(clip(merge(iv for ss in ownsets for iv in ss), start, end)) / 1e6
    pipeline_gaps = complement(all_union, start, end)
    compute_gaps = complement(compute_union, start, end)
    pipe["no_task_gap_count"] = len(pipeline_gaps)
    pipe["max_no_task_gap_ms"] = max((e - s for s, e in pipeline_gaps), default=0) / 1e6
    pipe["compute_gap_over_1ms_count"] = sum(e - s > 1_000_000 for s, e in compute_gaps)
    pipe["max_no_compute_gap_ms"] = max((e - s for s, e in compute_gaps), default=0) / 1e6
    transitions = []
    for i in range(len(steps) - 1):
        prev = steps[i]
        nxt = steps[i + 1]
        a = prev["windows"]["full"]["end_ns"]
        b = nxt["windows"]["full"]["start_ns"]
        item = dict(
            from_step=prev["step"],
            to_step=nxt["step"],
            signed_gap_ms=(b - a) / 1e6,
            host_next_entry_lead_ms=(a - nxt["runner_start_ns"]) / 1e6,
        )
        if b > a:
            item.update(metrics(a, b, all_union, compute_union))
            item["start_ns"] = a
            item["end_ns"] = b
        transitions.append(item)
    splits = []
    for i, r in enumerate(steps):
        for win in ["full", "before_layers", "layers_0_19", "layers_20_39", "after_layers"]:
            w = r["windows"][win]
            a = w["start_ns"]
            b = w["end_ns"]
            gaps = complement(ownsets[i], a, b)
            amount = size(gaps)
            assert abs(amount / 1e6 - w["ms"].get("Task gap", 0)) < 1e-6, (worker["dp"], i, win)
            other = merge(iv for j, ss in enumerate(ownsets) if i != j for iv in ss)
            by_other = size(intersect(gaps, other))
            by_all = size(intersect(gaps, all_union))
            by_compute = size(intersect(gaps, compute_union))
            assert 0 <= by_other <= by_all <= amount
            splits.append(
                dict(
                    step=r["step"],
                    window=win,
                    own_gap_ms=amount / 1e6,
                    filled_other_step_ms=by_other / 1e6,
                    filled_background_or_unowned_only_ms=(by_all - by_other) / 1e6,
                    no_captured_task_ms=(amount - by_all) / 1e6,
                    no_compute_task_ms=(amount - by_compute) / 1e6,
                )
            )
    # Physical task proof for the largest gap between known executions.
    top = max(transitions, key=lambda r: r["signed_gap_ms"])
    proof = []
    if top["signed_gap_ms"] > 0:
        for t in tasks:
            if t["s"] < top["end_ns"] and t["e"] > top["start_ns"]:
                proof.append({**t, "owner_step": ownership.get((t["s"], t["stream"], t["task"]))})
    out = dict(
        dp=worker["dp"],
        worker=worker["database"],
        pipeline=pipe,
        transitions=transitions,
        step_gaps=splits,
        largest_transition_task_proofs=proof,
    )
    result.append(out)
    print(
        "DP",
        worker["dp"],
        "no-task",
        round(pipe["no_task_ms"], 3),
        "no-compute",
        round(pipe["no_compute_task_ms"], 3),
        "transition gaps",
        [round(r["signed_gap_ms"], 2) for r in transitions],
        flush=True,
    )
alltr = [r for w in result for r in w["transitions"]]
allsp = [r for w in result for r in w["step_gaps"]]
summary = {}
for group, rows, fields in [
    (
        "pipeline",
        [r["pipeline"] for r in result],
        [
            "wall_ms",
            "no_task_ms",
            "no_compute_task_ms",
            "own_known_union_ms",
            "max_no_task_gap_ms",
            "max_no_compute_gap_ms",
        ],
    ),
    ("transitions", alltr, ["signed_gap_ms", "host_next_entry_lead_ms", "no_task_ms", "no_compute_task_ms"]),
    (
        "per_step_full",
        [r for r in allsp if r["window"] == "full"],
        [
            "own_gap_ms",
            "filled_other_step_ms",
            "filled_background_or_unowned_only_ms",
            "no_captured_task_ms",
            "no_compute_task_ms",
        ],
    ),
    (
        "per_step_prep",
        [r for r in allsp if r["window"] == "before_layers"],
        [
            "own_gap_ms",
            "filled_other_step_ms",
            "filled_background_or_unowned_only_ms",
            "no_captured_task_ms",
            "no_compute_task_ms",
        ],
    ),
]:
    summary[group] = {
        k: dict(
            mean=statistics.mean(r[k] for r in rows if k in r),
            min=min(r[k] for r in rows if k in r),
            max=max(r[k] for r in rows if k in r),
        )
        for k in fields
    }
summary["transition_count"] = len(alltr)
summary["positive_transition_count"] = sum(r["signed_gap_ms"] > 0 for r in alltr)
summary["any_task_coverage_pct"] = 100 * (
    1 - sum(r["pipeline"]["no_task_ms"] for r in result) / sum(r["pipeline"]["wall_ms"] for r in result)
)
summary["compute_task_residence_coverage_pct"] = 100 * (
    1 - sum(r["pipeline"]["no_compute_task_ms"] for r in result) / sum(r["pipeline"]["wall_ms"] for r in result)
)
summary["core_counts"] = dict(corecounts)
output = dict(
    clock_domain=(
        "absolute profiler host-aligned nanoseconds, each worker/device independently; "
        "clip all streams to first through last causally owned execution tasks"
    ),
    definition="Task residence coverage is not arithmetic-unit utilization; persistent AICPU tasks may wait/poll.",
    summary=summary,
    workers=result,
)
(ROOT / "pipeline_analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(summary, indent=2), flush=True)
