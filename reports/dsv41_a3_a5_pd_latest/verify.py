#!/usr/bin/env python3
"""Verify published evidence and independently reconstruct representative walls."""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import statistics
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent


def load(name):
    data = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


class Links(HTMLParser):
    """Collect anchor targets and links, including local source excerpts."""

    def __init__(self, path):
        super().__init__()
        self.ids = []
        self.hrefs = []
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "a" and "href" in attrs:
            self.hrefs.append(attrs["href"])


def independent_wall(rows, start, end):
    """Sweep individual intervals; explicit active-index sets avoid module counters."""
    points = collections.defaultdict(list)
    for i, row in enumerate(rows):
        a, b = max(start, row["s"]), min(end, row["e"])
        if b > a:
            points[a].append((i, True))
            points[b].append((i, False))
    active = set()
    prev = start
    budget = collections.Counter()
    for point in sorted({start, end, *points}):
        modules = {rows[i]["module"] for i in active}
        owner = next(iter(modules)) if len(modules) == 1 else "Cross-module overlap" if modules else "Task gap"
        budget[owner] += point - prev
        for i, adding in points.get(point, []):
            active.add(i) if adding else active.remove(i)
        prev = point
    assert sum(budget.values()) == end - start
    return dict(budget)


def main():
    """Check selection, accounting closure, source snippets and local navigation."""
    data, report = load("analysis.json.gz"), load("report_data.json")
    assert len(data["p_workers"]) == len(data["d_workers"]) == 16
    assert data["p_real_target_invocations"] == 0
    assert data["p_dummy_target_invocations"] == 23
    assert all(p["enclosing_dummy"] for w in data["p_workers"] for p in w["proof"])
    assert sum(w["lookup_kernel_count"] for w in data["p_workers"]) == 0
    assert sum(w["selected_steps"] for w in data["d_workers"]) == 224
    for sample in data["d_workers"] + [data["a5_d"]]:
        assert sample["batch_slots"] == 12
        assert sample["phases"]["target"]["query_tokens"] == 72
        assert sample["phases"]["draft"]["query_tokens"] == 60
        assert abs(sum(sample["exclusive_ms"].values()) - sample["mean_device_ms"]) < 1e-8
        assert abs(sum(sample["coarse_ms"].values()) - sample["mean_device_ms"]) < 1e-8
        for phase in sample["phases"].values():
            assert abs(sum(phase["exclusive_ms"].values()) - phase["mean_ms"]) < 1e-8
    for sample in (data["a3_d0"], data["a5_d"]):
        assert all(row["actual_requests"] == 12 for row in sample["batch_proof"])
    assert (
        abs(statistics.mean(w["mean_device_ms"] for w in data["d_workers"]) - report["a3_aggregate"]["mean_device_ms"])
        < 1e-8
    )
    for side in ("a3", "a5"):
        total = sum(row[f"{side}_ms"] for row in report["modules"])
        target = report["a3_aggregate"] if side == "a3" else report["a5"]
        assert abs(total - target["mean_device_ms"]) < 1e-8
    representatives = {}
    for name, key in (("a3_d0_representative.json.gz", "a3_d0"), ("a5_d_representative.json.gz", "a5_d")):
        rows = load(name)
        own = [r for r in rows if r["module"] != "Other-step/unlinked tasks"]
        start, end = min(r["s"] for r in own), max(r["e"] for r in own)
        step = next(s for s in data[key]["all_steps"] if s["device_start"] == start and s["device_end"] == end)
        budget = independent_wall(rows, start, end)
        assert abs(sum(budget.values()) / 1e6 - step["device_ms"]) < 1e-8
        representatives[key] = dict(local_step=step["index"], wall_ms=(end - start) / 1e6)
    p = data["a5_p"]
    assert abs(sum(w["mean_ms"] for w in p["windows"].values()) - p["device_ms"]) < 1e-8
    for name, window in p["windows"].items():
        budget = independent_wall(p["rows"], window["start_ns"], window["end_ns"])
        assert all(abs(budget.get(k, 0) / 1e6 - v) < 1e-8 for k, v in window["ms"].items()), name
    root = HERE.parents[1]
    for s in load("sources.json"):
        directory = root.parent / ("vllm-core-v032" if s["repo"] == "core" else "cann-scheduler-admission")
        raw = subprocess.check_output(["git", "-C", str(directory), "show", f"{s['sha']}:{s['path']}"])
        assert hashlib.sha256(raw).hexdigest() == s["file_sha256"]
        lines = raw.decode().splitlines()
        assert s["snippet"] == "\n".join(f"{i}: {lines[i - 1]}" for i in range(s["start"], s["end"] + 1))
    checked = 0
    for path in (
        HERE / "report.html",
        HERE / "details.html",
        HERE / "capture_prefill.html",
        HERE / "optimization_tracking.html",
        HERE / "mindie_review.html",
        HERE.parent / "dsv41_a3_a5_fusions/index.html",
        HERE.parent / "llm_service_optimization/index.html",
    ):
        parsed = Links(path)
        assert len(parsed.ids) == len(set(parsed.ids)), path
        for href in parsed.hrefs:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            assert target.exists(), (path, href)
            if url.fragment:
                assert unquote(url.fragment) in Links(target).ids, (path, href)
            checked += 1
    result = dict(
        passed=True,
        real_batch12_local_steps=224,
        p_dummy_targets=23,
        p_real_targets=0,
        additive_worker_budgets=17,
        source_excerpts=8,
        local_links_checked=checked,
        representatives=representatives,
        independent_p_windows=4,
        scope="Read-only trace analysis and documentation; no new runtime benchmark or optimization gain.",
    )
    (HERE / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
