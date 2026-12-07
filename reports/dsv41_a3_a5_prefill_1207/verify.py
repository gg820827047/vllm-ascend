#!/usr/bin/env python3
"""Verify additive accounting, original task identity and captured layer coverage."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sqlite3
import subprocess
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, attrs["id"]
            self.ids.add(attrs["id"])
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])


def read(path):
    b = Path(path).read_bytes()
    return json.loads(gzip.decompress(b) if str(path).endswith(".gz") else b)


def union(values):
    out = []
    for s, e in sorted(values):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return sum(e - s for s, e in out)


def verify_followup(ranks):
    """Cross-check new per-layer timing against the preserved per-step totals."""
    with (HERE / "indexer_layer_timing.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected_layers = {2, 8, 14, 20, 24, 28, 32, 36}
    keys = {(int(r["dp"]), int(r["step"]), int(r["layer"])) for r in rows}
    assert len(rows) == len(keys) == 896
    assert keys == {(dp, step, layer) for dp in range(16) for step in range(7) for layer in expected_layers}
    totals = defaultdict(float)
    for r in rows:
        assert abs((int(r["end_ns"]) - int(r["start_ns"])) / 1e6 - float(r["duration_ms"])) < 1e-6
        totals[int(r["dp"]), int(r["step"])] += float(r["duration_ms"])
    for r in ranks["steps"]:
        assert abs(totals[r["dp"], r["step"]] - r["qli_ms"]) < 1e-6
    assert len(ranks["layer_spreads"]) == 280
    evidence = read(HERE / "followup_evidence.json")
    assert not evidence["exact_key_lengths_known"] and not evidence["gains_measured"]
    for example in evidence["indexer_examples"]:
        row = next(r for r in rows if all(int(r[k]) == example[k] for k in ["dp", "step", "layer"]))
        assert abs(float(row["duration_ms"]) - example["indexer_ms"]) < 1e-6
    tasks = {t["id"] for t in read(HERE.parent / "llm_service_optimization" / "tasks.json")["tasks"]}
    roadmap = read(HERE / "roadmap.json")
    assert all(p["task"] in tasks for p in roadmap["plans"])
    assert len(roadmap["fusion_coverage"]) == 10
    assert all(p["task"] in tasks for p in roadmap["fusion_coverage"])
    assert {"B13", "B14", "D10"} <= tasks
    upstream = read(HERE / "upstream_opportunities.json")
    assert upstream["merged"] and not upstream["local_mode3_available"] and not upstream["local_npu_validation"]
    return rows


def main():
    """Verify independent interval unions and physical keys, not just file presence."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    args = p.parse_args()
    x = read(HERE / "analysis.json")
    d = read(HERE / "report_data.json")
    inv = read(HERE / "inventory.json")
    assert len(inv) == 16 and {r["dp"] for r in inv} == set(range(16))
    assert all(r["real"] == r["complete"] == 7 and r["dummy"] == 0 for r in inv)
    assert len(x["a3"]) == 22
    ranks = read(HERE / "rank_recheck.json")
    assert len(ranks["steps"]) == 112 and len(ranks["rounds"]) == 7
    assert ranks["force_eplb"]["total_calls"] == 4816
    assert all(
        r["total"] == 301 and all(s["target"] == 40 and s["draft"] == 3 for s in r["per_step"])
        for r in ranks["force_eplb"]["per_rank"]
    )
    indexed = {(r["dp"], r["step"]): r for r in ranks["steps"]}
    indexer_rows = verify_followup(ranks)
    for r in x["a3"]:
        assert abs(indexed[(r["dp"], r["step"])]["target_ms"] - r["windows"]["target_layers"]["wall_ms"]) < 1e-6
    cohort = [r for r in x["a3"] if dict(dp=r["dp"], step=r["step"]) in d["cohort"]]
    assert len(cohort) == 6 and all(
        r["actual_requests"] == 1 and r["hc_query"]["0"] == [12284] and r["hc_query"]["21"] == [128] for r in cohort
    )
    assert x["a5"]["hc_query"]["0"] == [11791] and x["a5"]["hc_query"]["21"] == [768]
    ledger = HERE.parent / x["a5_provenance"]["path"]
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == x["a5_provenance"]["sha256"]
    checks = 0
    for r in [*x["a3"], x["a5"]]:
        for name, w in r["windows"].items():
            assert abs(sum(r["budgets"][name]["ms"].values()) - w["wall_ms"]) < 1e-6
            checks += 1
        assert (
            abs(
                sum(
                    r["windows"][k]["wall_ms"]
                    for k in ["before_layers", "layers_0_19", "layer_20", "layers_21_39", "after_layers"]
                )
                - r["windows"]["full"]["wall_ms"]
            )
            < 1e-6
        )
    for name, t in d["tables"].items():
        assert abs(sum(r["a3_ms"] for r in t["rows"]) - t["a3_ms"]) < 1e-6
        assert abs(sum(r["a5_ms"] for r in t["rows"]) - t["a5_ms"]) < 1e-6
        for row in t["rows"]:
            expected = sum(sum(r["budgets"][name]["ms"].get(k, 0) for k in row["keys"]) for r in cohort) / 6
            assert abs(expected - row["a3_ms"]) < 1e-6
    assert d["cost_evidence"]["lookup_overlap_ms"] == d["cost_evidence"]["shared_mega_overlap_ms"] == 0
    m = read(HERE / "mindie_check.json")
    r = next(r for r in cohort if r["step"] == 5)
    assert abs(m["window_duration_ms"] - r["windows"]["full"]["wall_ms"]) < 1e-6
    assert (
        abs(
            m["owned_task_uncovered_ms"]
            - m["other_captured_tasks_covering_owned_gap_ms"]
            - m["all_captured_uncovered_ms"]
        )
        < 1e-6
    )
    pipeline = read(HERE / "pipeline_evidence.json")
    assert pipeline["owning_captured_steps"] == [3] and pipeline["external_host_ns"] < pipeline["selected_runner_ns"]
    for source in read(HERE / "source_evidence.json"):
        b = subprocess.check_output(["git", "show", f"{source['revision']}:{source['path']}"], cwd=source["repo"])
        assert hashlib.sha256(b).hexdigest() == source["sha256"]
    pages = {}
    for name in ["report.html", "details.html"]:
        page = Links()
        page.feed((HERE / name).read_text())
        pages[name] = page
    for name, page in pages.items():
        for href in page.links:
            if href.startswith("http"):
                continue
            path, _, fragment = href.partition("#")
            target = (HERE / (path or name)).resolve()
            if target == HERE / "validation.json":
                continue
            assert target.exists(), href
            if fragment and target.parent == HERE and target.name in pages:
                assert fragment in pages[target.name].ids, href
    raw_tasks = 0
    layer_executions = 0
    if args.raw:
        by_dp = defaultdict(list)
        for r in x["a3"]:
            by_dp[r["dp"]].append(r)
        for info in inv:
            dp = info["dp"]
            db = next(args.raw.glob(f"dp{dp}_*/ASCEND_PROFILER_OUTPUT/*.db"))
            assert hashlib.sha256(db.read_bytes()).hexdigest() == by_dp[dp][0]["db_sha256"]
            with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
                physical = {
                    (int(s), int(st), int(t), int(c))
                    for s, st, t, c in conn.execute("SELECT startNs,streamId,taskId,connectionId FROM TASK")
                }
                strings = dict(conn.execute("SELECT id,value FROM STRING_IDS"))
                ids = [
                    k
                    for k, v in strings.items()
                    if v.startswith(
                        ("nn.Module: DeepseekV41DecoderLayer_", "nn.Module: DeepseekV41DSparkDecoderLayer_")
                    )
                ]
                scopes = [
                    (int(s), int(e), tid, strings[n])
                    for s, e, tid, n in conn.execute(
                        "SELECT startNs,endNs,globalTid,name FROM PYTORCH_API WHERE type=50003 AND name IN ("
                        + ",".join("?" for _ in ids)
                        + ")",
                        ids,
                    )
                ]
            for row in indexer_rows:
                if int(row["dp"]) == dp:
                    assert tuple(int(row[k]) for k in ["start_ns", "stream", "task", "connection"]) in physical
            for capture in info["index"]:
                runner = capture["runner"]
                sample = capture["sample"]
                target = [
                    s
                    for s in scopes
                    if s[3].startswith("nn.Module: DeepseekV41DecoderLayer_")
                    and s[2] == runner["tid"]
                    and runner["s"] <= s[0] < s[1] <= runner["e"]
                ]
                draft = [
                    s
                    for s in scopes
                    if s[3].startswith("nn.Module: DeepseekV41DSparkDecoderLayer_")
                    and sample["s"] <= s[0] < s[1] <= sample["e"]
                ]
                assert len(target) == 40 and len(draft) == 3, (dp, capture["index"], len(target), len(draft))
                layer_executions += 1
            for r in by_dp[dp]:
                cached = read(args.raw / "analysis_cache" / f"dp{dp}_step{r['step']}.json.gz")
                ts = cached["tasks"]
                base = r["worker_entry_epoch_ns"]
                assert min(round(t["start_ms"] * 1e6) for t in ts) == r["windows"]["full"]["start_ns"]
                assert max(round(t["end_ms"] * 1e6) for t in ts) == r["windows"]["full"]["end_ns"]
                intervals = []
                for t in ts:
                    assert (
                        base + round(t["start_ms"] * 1e6),
                        int(t["stream"]),
                        int(t["task"]),
                        int(t["connection"]),
                    ) in physical
                    intervals.append((round(t["start_ms"] * 1e6), round(t["end_ms"] * 1e6)))
                    raw_tasks += 1
                assert (
                    abs(
                        (r["windows"]["full"]["end_ns"] - r["windows"]["full"]["start_ns"] - union(intervals)) / 1e6
                        - r["budgets"]["full"]["ms"].get("Task gap", 0)
                    )
                    < 1e-6
                )
                assert sum(t["type"] == "HcPre" and t["phase"] == "target_layers" for t in ts) == 80
    result = dict(
        status="PASS",
        date="2026-12-07",
        additive_windows=checks,
        cohort_steps=6,
        coverage_real_executions=112,
        accounted_executions=22,
        raw_layers_verified=layer_executions,
        raw_physical_tasks_verified=raw_tasks,
        source_hashes="PASS",
        mindie_window="PASS",
        html_links="PASS",
        runtime_modified=False,
        optimization_gain_measured=False,
        rank_rounds_verified=7,
        force_eplb_calls_verified=4816,
        force_eplb_confirmed=True,
        plan_followup=dict(indexer_tasks_verified=len(indexer_rows), layer_windows=280, fusion_items=10, tasks=48),
    )
    (HERE / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
