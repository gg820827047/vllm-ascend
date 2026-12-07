#!/usr/bin/env python3
"""Verify published accounting, source identity, task proof, and optional raw cache."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        if tag == "a" and attrs.get("href"):
            self.hrefs.append(attrs["href"])


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    args = p.parse_args()
    x = json.loads((HERE / "analysis.json").read_text())
    assert [r["dp"] for r in x["a3"]] == list(range(16))
    assert sum(r["real_calls"] for r in x["a3"]) == 16
    assert sum(r["dummy_calls"] for r in x["a3"]) == 64
    checks = 0
    for r in [*x["a3"], x["a5"]]:
        assert set(map(int, r["hc_query"])) == set(range(40))
        assert set(r["unlinked_types"]) <= {"RunAicpuChannelInitV3"}
        for w in r["windows"].values():
            assert abs(sum(w["ms"].values()) - w["wall_ms"]) < 1e-6
            assert abs((w["end_ns"] - w["start_ns"]) / 1e6 - w["wall_ms"]) < 1e-6
            checks += 1
        w = r["windows"]
        assert (
            abs(
                w["before_layers"]["wall_ms"]
                + w["target_layers"]["wall_ms"]
                + w["after_layers"]["wall_ms"]
                - w["full"]["wall_ms"]
            )
            < 1e-6
        )
        assert abs(w["layer_20"]["wall_ms"] + w["layers_21_39"]["wall_ms"] - w["layers_20_39"]["wall_ms"]) < 1e-6
    for r in x["a3"]:
        assert all(r["hc_query"][str(i)] == [r["actual_requests"] * 256] for i in range(21))
        assert all(r["hc_query"][str(i)] == [r["actual_requests"] * 128] for i in range(21, 40))
        assert r["lookup"]["count"] == 2 and r["lookup"]["overlap_other_ms"] == 0
        assert r["lookup"]["last_before_layer0_ms"] > 0
        groups = r["metadata"]["parallel_group_info"].values()
        assert any(g["group_name"] == "ep" and g["global_ranks"] == list(range(32)) for g in groups)
    a, b = x["a3"][0], x["a5"]
    assert a["actual_requests"] == 8 and b["actual_requests"] == 6
    assert b["hc_query"]["0"] == [11791] and b["hc_query"]["21"] == [768]
    csv_rows = list(csv.DictReader((HERE / "modules.csv").open()))
    for label, sample in (("a3", a), ("a5", b)):
        assert (
            abs(sum(float(r[f"{label}_ms"]) for r in csv_rows) - sample["windows"]["target_layers"]["wall_ms"]) < 1e-6
        )
    tool = json.loads((HERE / "mindie_check.json").read_text())
    assert abs(tool["window_duration_ms"] - a["windows"]["full"]["wall_ms"]) < 1e-6
    assert abs(tool["uncovered_ms"] - a["windows"]["full"]["ms"]["Task gap"]) < 1e-6
    priorities = json.loads((HERE / "priority_evidence.json").read_text())
    workers = priorities["current_a3"]["workers"]
    assert [r["dp"] for r in workers] == list(range(16))
    assert (
        priorities["provenance"]["current_analysis_sha256"]
        == hashlib.sha256((HERE / "analysis.json").read_bytes()).hexdigest()
    )
    prior_path = HERE.parent / "dsv41_a3_a5_prefill/device_module_comparison/analysis.json.gz"
    assert priorities["provenance"]["prior_ledger_sha256"] == hashlib.sha256(prior_path.read_bytes()).hexdigest()
    for key, stats in priorities["current_a3"]["stats"].items():
        values = [r[key] for r in workers]
        assert abs(min(values) - stats["minimum"]) < 1e-9
        assert abs(max(values) - stats["maximum"]) < 1e-9
        assert abs(sum(values) / len(values) - stats["mean"]) < 1e-9
    assert all(
        r["replay_visible_lens_calls"] == 42 and r["repeat_normal_metadata"] == r["repeat_compact_replay"] == 21
        for r in workers
    )
    assert "QuantType.W4A8MXFP" in priorities["current_sources"][0]["snippet"]
    progress = json.loads((HERE / "progress_20261207.json").read_text())
    assert progress["date"] == "2026-12-07" and progress["new_npu_benchmark"] is False
    assert [v["batch_visibility_cache"] for v in progress["versions"]] == [False, True, False, True]
    assert all(v["helper_still_uses_repeat_interleave"] for v in progress["versions"])
    upstream = {p["number"]: p for p in progress["upstream"]}
    assert upstream[22194]["merged"] and upstream[24094]["merged"]
    assert not upstream[24260]["merged"] and not upstream[24260]["npu_performance_verified"]
    audit = progress["dp_entry_audit"]
    assert (
        abs(
            audit["worker_entry_difference_ms"] + audit["local_pre_sync_difference_ms"] - audit["arrival_difference_ms"]
        )
        < 1e-8
    )
    assert abs(audit["arrival_difference_ms"] - priorities["current_a3"]["same_node_sync_entry_spread_ms"]) < 1e-8
    assert progress["code_flow"].index("DP同步") < progress["code_flow"].index("Attention／replay元数据")
    ledger = json.loads((HERE.parent / "llm_service_optimization/tasks.json").read_text())
    task_ids = {t["id"] for t in ledger["tasks"]}
    assert all(set(p["tasks"]) <= task_ids for p in progress["plans"])
    if args.raw:
        repo = Path("/home/gengc/code/open_source/vllm/vllm-ascend")
        for version in progress["versions"]:
            content = subprocess.check_output(["git", "show", f"{version['sha']}:{version['source_path']}"], cwd=repo)
            assert hashlib.sha256(content).hexdigest() == version["source_sha256"]
        runner = progress["runner_source"]
        content = subprocess.check_output(
            ["git", "show", f"{runner['sha']}:{runner['source_path']}"], cwd=runner["repo"]
        )
        assert hashlib.sha256(content).hexdigest() == runner["source_sha256"]
    pages = {}
    for name in ("report.html", "details.html"):
        parsed = Links()
        parsed.feed((HERE / name).read_text())
        pages[name] = parsed
    for name, parsed in pages.items():
        for href in parsed.hrefs:
            if href.startswith("http"):
                continue
            path, _, fragment = href.partition("#")
            target = (HERE / (path or name)).resolve()
            assert target.exists(), href
            if fragment and target.parent == HERE and target.name in pages:
                assert fragment in pages[target.name].ids, href
    if args.raw:
        for r in x["a3"]:
            payload = json.loads(
                gzip.decompress((args.raw / "analysis_cache" / f"dp{r['dp']}_contexts.json.gz").read_bytes())
            )
            ts = payload["tasks"]
            p = next(p for p in payload["evidence"]["phases"] if p["id"] == "worker_prepare")
            priority_row = workers[r["dp"]]
            assert priority_row["device_tasks"] == p["device"]["count"]
            assert priority_row["host_prepare_ms"] == p["host_wall_ms"]
            assert priority_row["device_kernel_union_ms"] == p["device"]["kernel_union_ms"]
            assert len(ts) == r["linked_tasks"]
            assert sum(t["phase"] == "target_layers" and t["type"] == "HcPre" for t in ts) == 80
            assert sum(t["phase"] == "target_layers" and t["type"] in {"HcPost", "MhcPost"} for t in ts) == 80
            rr = [t for t in ts if t["phase"] == "target_layers" and t["type"] == "SparseFlashMla"]
            assert len(rr) == 40
            assert all(
                t["dtype"].split(";")[:3] in [["DT_BF16", "DT_BF16", "DT_BF16"], ["DT_BF16", "DT_BF16", "DT_UNDEFINED"]]
                for t in rr
            )
            all_tasks = ts + payload["evidence"]["correlation"]["unmapped_tasks"]
            s = min(round(float(t["start_ms"]) * 1e6) for t in all_tasks)
            e = max(round(float(t["end_ms"]) * 1e6) for t in all_tasks)
            busy = union((round(float(t["start_ms"]) * 1e6), round(float(t["end_ms"]) * 1e6)) for t in all_tasks)
            assert abs((e - s - busy) / 1e6 - r["windows"]["full"]["ms"]["Task gap"]) < 1e-6
            db = Path(payload["identity"]["database"])
            assert hashlib.sha256(db.read_bytes()).hexdigest() == r["db_sha256"]
    result = dict(
        status="PASS",
        additive_windows=checks,
        real_forwards=16,
        dummy_excluded=64,
        independent_tool_window_match=True,
        raw_cache_verified=args.raw is not None,
        priority_workers_verified=len(workers),
        cross_capture_source_hashes="PASS",
        progress_date=progress["date"],
        branch_snapshots_verified=len(progress["versions"]),
        dp_arrival_decomposition="PASS",
        runtime_or_npu_changes=False,
        html_links="PASS",
    )
    (HERE / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
