#!/usr/bin/env python3
"""Audit the December 3 P/D captures and select actual twelve-request D steps."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import sqlite3
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.insert(0, str(REPORTS / "dsv41_a3_a5_decode"))
from analyze import inventory, ns, shapes  # noqa: E402
from derive import derive, wall_budget  # noqa: E402

sys.path.insert(0, str(REPORTS / "dsv41_a3_a5_decode_c192"))
from analyze_update import outside_graph_breakdown, repair_shared_embedding_ancestry  # noqa: E402


def read_json(path):
    payload = Path(path).read_bytes()
    return json.loads(gzip.decompress(payload) if str(path).endswith(".gz") else payload)


def actual_requests(step, label):
    """Use unpadded request tensors, independently of the HC graph capacity."""
    typ = "_combine_sampled_and_draft_tokens_kernel" if label == "A3" else "sample_recovered_tokens_kernel"
    rows = [r for r in step["tasks"] if r["type"] == typ]
    counts = {shapes(r["shape"])[0][0] for r in rows}
    if len(counts) != 1:
        return None
    return counts.pop()


def derive_twelve(raw):
    """Retain excluded tasks as foreign work; never select by measured latency."""
    repair_shared_embedding_ancestry(raw)
    selected = []
    distribution = collections.Counter()
    evidence = []
    for step in raw["steps"]:
        target = next((g for g in step["graphs"] if g["phase"] == "target"), None)
        hc = next((r for r in step["tasks"] if r["phase"] == "target" and r["type"] == "HcPre"), None)
        if target is None or hc is None:
            continue
        query = shapes(hc["shape"])[0][0]
        actual = actual_requests(step, raw["label"])
        distribution[(query, actual, step["dummy"])] += 1
        if query == 72 and actual == 12 and not step["dummy"] and len(step["graphs"]) == 2 and step["index"] >= 5:
            selected.append(step)
            proof = [
                {k: r.get(k) for k in ("type", "shape", "output", "dtype", "csv_line", "s", "e", "stream", "task")}
                for r in step["tasks"]
                if r["type"]
                in {
                    "HcPre",
                    "_combine_sampled_and_draft_tokens_kernel",
                    "sample_recovered_tokens_kernel",
                    "_probabilistic_rejection_kernel",
                }
            ]
            evidence.append(
                {
                    "step": step["index"],
                    "actual_requests": actual,
                    "proof": proof[:1] + [r for r in proof if r["type"] != "HcPre"],
                }
            )
    assert selected, raw["db"]
    keep = {s["index"] for s in selected}
    subset = dict(
        raw,
        steps=selected,
        unassigned=raw["unassigned"] + [r for s in raw["steps"] if s["index"] not in keep for r in s["tasks"]],
    )
    summary, valid = derive(subset)
    summary["outside_graph"] = outside_graph_breakdown(summary, valid)
    summary["all_executions"] = len(raw["steps"])
    summary["all_batch_distribution"] = [
        dict(query=q, actual_requests=a, dummy=d, steps=n) for (q, a, d), n in distribution.items()
    ]
    summary["batch_proof"] = evidence
    assert summary["phases"]["target"]["query_tokens"] == 72
    assert summary["phases"]["draft"]["query_tokens"] == 60
    assert abs(sum(summary["exclusive_ms"].values()) - summary["mean_device_ms"]) < 1e-8
    return summary


def kernel_rows(db):
    """Load Device events without interpreting allocated cache capacity as length."""
    rows = []
    for line, raw in enumerate(csv.DictReader((db.parent / "kernel_details.csv").open()), 2):
        if raw["Accelerator Core"] == "COMMUNICATION" and not raw["Name"].startswith("hcom_"):
            continue
        start = ns(raw["Start Time(us)"])
        rows.append(
            dict(
                s=start,
                e=start + ns(raw["Duration(us)"]),
                type=raw["Type"],
                shape=raw["Input Shapes"],
                dtype=raw["Input Data Types"],
                output=raw["Output Shapes"],
                csv_line=line,
                stream=raw["Stream ID"],
                task=raw["Task ID"],
            )
        )
    return rows


def audit_p(db):
    """Check every captured target invocation against its enclosing dummy scope."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    strings = dict(conn.execute("SELECT id,value FROM STRING_IDS"))
    ids = [
        n
        for n, s in strings.items()
        if s.endswith(": _dummy_run") or s.startswith("nn.Module: AscendDeepseekV41ForCausalLM_")
    ]
    scopes = [
        (int(a), int(b), strings[n])
        for a, b, n in conn.execute(
            "SELECT startNs,endNs,name FROM PYTORCH_API WHERE type=50003 AND name IN ("
            + ",".join("?" * len(ids))
            + ")",
            ids,
        )
    ]
    conn.close()
    dummy = [(a, b) for a, b, name in scopes if name.endswith(": _dummy_run")]
    target = [(a, b) for a, b, name in scopes if name.startswith("nn.Module: AscendDeepseekV41ForCausalLM_")]
    proof = [
        dict(
            target_start_ns=a,
            target_end_ns=b,
            enclosing_dummy=next(([x, y] for x, y in dummy if x <= a and b <= y), None),
        )
        for a, b in sorted(target)
    ]
    rows = kernel_rows(db)
    hc = collections.Counter(r["shape"].split(";")[0] for r in rows if r["type"] == "HcPre")
    lookups = [r for r in rows if "gather_dequant" in r["type"].lower() or "uva_gather" in r["type"].lower()]
    cache = next((r for r in rows if r["type"] == "SparseFlashMla" and shapes(r["shape"])[2]), None)
    dummy_windows = []
    pre_events = sorted(
        [r for r in rows if r["type"] == "HcPre" and shapes(r["shape"])[0][0] == 6], key=lambda r: r["s"]
    )
    posts = sorted(
        [r for r in rows if r["type"] in {"HcPost", "MhcPost"} and shapes(r["shape"])[0][0] == 6], key=lambda r: r["s"]
    )
    if len(pre_events) == len(posts) and len(pre_events) % 80 == 0:
        for i in range(0, len(pre_events), 80):
            start, cut, end = pre_events[i]["s"], pre_events[i + 40]["s"], posts[i + 79]["e"]
            dummy_windows.append(
                dict(
                    query=6,
                    first20_ms=(cut - start) / 1e6,
                    last20_ms=(end - cut) / 1e6,
                    total_ms=(end - start) / 1e6,
                    start_ns=start,
                    cut_ns=cut,
                    end_ns=end,
                )
            )
    return dict(
        worker=db.parent.parent.name,
        rank=int(db.stem.rsplit("_", 1)[1]),
        target_invocations=len(target),
        real_target_invocations=sum(r["enclosing_dummy"] is None for r in proof),
        dummy_scope_count=len(dummy),
        hc_shapes=dict(hc),
        lookup_kernel_count=len(lookups),
        proof=proof,
        cache_witness=cache,
        dummy_anchor_windows=dummy_windows,
    )


def a5_p_halves():
    """Partition the original A5 P Device window at layer anchors, preserving gaps."""
    base = REPORTS / "dsv41_a3_a5_prefill"
    evidence = read_json(base / "execution_scope/evidence.json")["samples"]["A5"]
    ledger = list(csv.DictReader((base / "device_module_comparison/a5_module_tasks.csv").open()))
    rows = [
        dict(
            s=round(float(r["start_ms"]) * 1e6),
            e=round(float(r["end_ms"]) * 1e6),
            module=r["module"],
            type=r["type"],
            shape=r["shape"],
            dtype=r["dtype"],
            output=r["output"],
            layer=r["layer"],
            phase=r["phase"],
            csv_line=r["csv_line"],
            stream=r["stream"],
            task=r["task"],
        )
        for r in ledger
    ]
    target = [r for r in rows if r["phase"] == "target_layers"]
    first = min(r["s"] for r in target if r["type"] == "HcPre" and r["layer"] == "0")
    cut = min(r["s"] for r in target if r["type"] == "HcPre" and r["layer"] == "20")
    end = max(r["e"] for r in target if r["type"] in {"HcPost", "MhcPost"} and r["layer"] == "39")
    full = evidence["model_path_device"]
    boundaries = [
        ("before_layers", round(full["start_ms"] * 1e6), first),
        ("layers_0_19", first, cut),
        ("layers_20_39", cut, end),
        ("after_layers", end, round(full["end_ms"] * 1e6)),
    ]
    windows = {
        name: dict(start_ns=a, end_ns=b, mean_ms=(b - a) / 1e6, **wall_budget(rows, a, b)) for name, a, b in boundaries
    }
    assert abs(sum(w["mean_ms"] for w in windows.values()) - full["span_ms"]) < 1e-7
    hc_shapes = {
        i: sorted({r["shape"].split(";")[0] for r in target if r["type"] == "HcPre" and r["layer"] == str(i)})
        for i in range(40)
    }
    return dict(
        device_ms=full["span_ms"],
        windows=windows,
        hc_shapes=hc_shapes,
        rows=rows,
        baseline_worker=evidence["database_archive_member"],
    )


def save_ledger(name, summary):
    rows = summary["representative"]["tasks"] + summary["representative"]["foreign_tasks"]
    (HERE / name).write_bytes(gzip.compress(json.dumps(rows, ensure_ascii=False).encode(), mtime=0))


def main():
    """Reuse original caches and keep large per-task inventories outside git."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=Path("/tmp/dsv41-pd-20261203"))
    p.add_argument("--a5-cache", type=Path, default=Path("/tmp/dsv41-decode-20261201/cache/a5_inventory.json.gz"))
    args = p.parse_args()
    cache = args.raw_root / "cache"
    cache.mkdir(exist_ok=True)
    result = dict(
        date="2026-12-03",
        selection="Complete non-dummy target/draft pair; HC target query=72; unpadded request tensor count=12; local index>=5. No latency-based trimming.",
        d_workers=[],
        p_workers=[],
    )
    for db in sorted((args.raw_root / "d").glob("*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db")):
        rank = int(db.stem.rsplit("_", 1)[1])
        path = cache / f"a3_d{rank}_inventory.json.gz"
        if path.exists():
            raw = read_json(path)
        else:
            raw = inventory(db, "A3")
            path.write_bytes(gzip.compress(json.dumps(raw).encode(), mtime=0))
        summary = derive_twelve(raw)
        if rank == 0:
            save_ledger("a3_d0_representative.json.gz", summary)
            result["a3_d0"] = summary
        compact = {
            k: v
            for k, v in summary.items()
            if k not in {"representative", "type_stats", "unlinked_types", "batch_proof"}
        }
        compact["rank"] = rank
        result["d_workers"].append(compact)
        print(
            "D",
            rank,
            "actual B12 steps",
            summary["selected_steps"],
            "Device ms",
            round(summary["mean_device_ms"], 4),
            flush=True,
        )
    summary = derive_twelve(read_json(args.a5_cache))
    save_ledger("a5_d_representative.json.gz", summary)
    result["a5_d"] = summary
    for db in sorted((args.raw_root / "p").glob("*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db")):
        result["p_workers"].append(audit_p(db))
    result["a5_p"] = a5_p_halves()
    result["d_worker_ranges"] = {
        k: dict(
            min=min(w[k] for w in result["d_workers"]),
            median=statistics.median(w[k] for w in result["d_workers"]),
            max=max(w[k] for w in result["d_workers"]),
        )
        for k in ("mean_device_ms", "selected_steps")
    }
    result["p_real_target_invocations"] = sum(w["real_target_invocations"] for w in result["p_workers"])
    result["p_dummy_target_invocations"] = sum(
        w["target_invocations"] - w["real_target_invocations"] for w in result["p_workers"]
    )
    for key in ("a3_d0", "a5_d"):
        summary = result[key]
        summary.pop("representative")
        summary.pop("unlinked_types")
    (HERE / "analysis.json.gz").write_bytes(
        gzip.compress(json.dumps(result, ensure_ascii=False, sort_keys=True).encode(), mtime=0)
    )
    manifests = {role: read_json(args.raw_root / role / "archive_manifest.json") for role in ("p", "d")}
    result_manifest = {role: {k: v for k, v in m.items() if k != "files"} for role, m in manifests.items()}
    for role, manifest in manifests.items():
        archive = Path(manifest["archive"])
        h = hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()
        result_manifest[role]["sha256"] = h
        result_manifest[role]["required_file_sha256"] = {
            str(db.relative_to(args.raw_root)): hashlib.file_digest(db.open("rb"), "sha256").hexdigest()
            for db in (args.raw_root / role).glob("*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db")
        }
    (HERE / "inputs.json").write_text(json.dumps(result_manifest, ensure_ascii=False, indent=2) + "\n")
    print(
        "P real targets",
        result["p_real_target_invocations"],
        "dummy targets",
        result["p_dummy_target_invocations"],
        flush=True,
    )


if __name__ == "__main__":
    main()
