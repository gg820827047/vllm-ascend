#!/usr/bin/env python3
"""Audit real eager Prefill executions in 10_p.tar.gz; never time dummy work.

Raw captures and recovered Python ancestry stay in the external cache. Published
results contain exact task identities, additive interval budgets, and provenance.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import importlib.util
import json
import sqlite3
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = import_file("prefill_modules", REPORTS / "dsv41_a3_a5_prefill/device_module_comparison/analyze.py")
sys.path.insert(0, str(REPORTS / "dsv41_a3_a5_decode"))
BUDGET = import_file("decode_budget", REPORTS / "dsv41_a3_a5_decode/derive.py")


def read(path):
    payload = Path(path).read_bytes()
    return json.loads(gzip.decompress(payload) if str(path).endswith(".gz") else payload)


def shape(value):
    return [[int(v) for v in part.split(",") if v.strip().isdecimal()] for part in value.strip('"').split(";")]


def scopes_and_runners(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        strings = dict(conn.execute("SELECT id,value FROM STRING_IDS"))
        scopes = [
            dict(s=int(a), e=int(b), tid=tid, name=strings[n])
            for a, b, tid, n in conn.execute("SELECT startNs,endNs,globalTid,name FROM PYTORCH_API WHERE type=50003")
        ]
    targets = [s for s in scopes if s["name"].startswith("nn.Module: AscendDeepseekV41ForCausalLM_")]
    dummy = [s for s in scopes if s["name"].endswith((": _dummy_run", ": execute_dummy_batch"))]
    runners = []
    for target in sorted(targets, key=lambda s: s["s"]):
        if any(d["tid"] == target["tid"] and d["s"] <= target["s"] and target["e"] <= d["e"] for d in dummy):
            continue
        runner = min(
            (
                s
                for s in scopes
                if "/vllm_ascend/worker/v2/" in s["name"]
                and s["name"].endswith(": execute_model")
                and s["tid"] == target["tid"]
                and s["s"] <= target["s"] < s["e"]
            ),
            key=lambda s: s["s"],
        )
        runners.append(runner)
    return dict(target_calls=len(targets), real_calls=len(runners), dummy_calls=len(targets) - len(runners)), runners


def assert_exact_tasks(db, rows, base):
    """Cross-check the reused auditor with all three physical task keys."""
    keys = {(base + round(r["start_ms"] * 1e6), int(r["stream"]), int(r["task"])): r for r in rows}
    seen = set()
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        for s, stream, task, cid in conn.execute("SELECT startNs,streamId,taskId,connectionId FROM TASK"):
            key = (int(s), int(stream), int(task))
            if key in keys and cid == int(keys[key]["connection"]):
                seen.add(key)
    assert len(keys) == len(rows) == len(seen), (db, len(keys), len(rows), len(seen))


def compact_task(row):
    return {
        k: row.get(k)
        for k in (
            "csv_line",
            "stream",
            "task",
            "type",
            "shape",
            "dtype",
            "output",
            "layer",
            "module",
            "phase",
            "start_ms",
            "end_ms",
            "connection",
            "host_name",
            "basis",
        )
    }


def summarize(evidence, tasks):
    rows = [dict(r, s=round(float(r["start_ms"]) * 1e6), e=round(float(r["end_ms"]) * 1e6)) for r in tasks]
    unlinked = evidence["correlation"]["unmapped_tasks"]
    rows += [
        dict(
            r,
            s=round(float(r["start_ms"]) * 1e6),
            e=round(float(r["end_ms"]) * 1e6),
            module="Other/unlinked tasks",
            phase="unlinked",
            layer=None,
        )
        for r in unlinked
    ]
    target = [r for r in rows if r["phase"] == "target_layers"]
    hc = {i: [r for r in target if r["type"] == "HcPre" and r["layer"] == i] for i in range(40)}
    assert all(len(v) == 2 for v in hc.values())
    assert sum(r["type"] in {"HcPost", "MhcPost"} for r in target) == 80
    first = min(r["s"] for r in hc[0])
    cut = min(r["s"] for r in hc[20])
    late = min(r["s"] for r in hc[21])
    last = max(r["e"] for r in target if r["layer"] == 39 and r["type"] in {"HcPost", "MhcPost"})
    start = min(r["s"] for r in rows)
    end = max(r["e"] for r in rows)
    windows = {}
    for name, a, b in (
        ("full", start, end),
        ("before_layers", start, first),
        ("layers_0_19", first, cut),
        ("layers_20_39", cut, last),
        ("layer_20", cut, late),
        ("layers_21_39", late, last),
        ("after_layers", last, end),
        ("target_layers", first, last),
    ):
        budget = BUDGET.wall_budget(rows, a, b)
        windows[name] = dict(
            start_ns=a, end_ns=b, wall_ms=(b - a) / 1e6, ms=budget["ms"], overlaps_ms=budget["overlaps_ms"]
        )
    assert (
        abs(
            sum(windows[k]["wall_ms"] for k in ("before_layers", "layers_0_19", "layers_20_39", "after_layers"))
            - windows["full"]["wall_ms"]
        )
        < 1e-7
    )
    lookup = [r for r in rows if "engram_host_uva_gather_dequant" in r["type"]]
    other = [r for r in rows if r not in lookup]
    lookup_ns = MODULE.union_ns((r["s"], r["e"]) for r in lookup)
    other_ns = MODULE.union_ns((r["s"], r["e"]) for r in other)
    all_ns = MODULE.union_ns((r["s"], r["e"]) for r in lookup + other)
    overlap_ns = lookup_ns + other_ns - all_ns
    request_rows = [r for r in rows if r["type"] == "_combine_sampled_and_draft_tokens_kernel"]
    if not request_rows:
        request_rows = [r for r in rows if r["type"] == "copy_and_expand_dflash_and_dspark_inputs_kernel"]
    counts = {shape(r["shape"])[0][0] for r in request_rows}
    actual = next(iter(counts)) if len(counts) == 1 else None
    types = collections.defaultdict(list)
    for r in target:
        types[(r["module"], r["type"])].append(r)
    operators = sorted(
        [
            dict(type=k[1], count=len(v), sum_ms=sum(r["e"] - r["s"] for r in v) / 1e6, module=k[0])
            for k, v in types.items()
        ],
        key=lambda r: -r["sum_ms"],
    )
    anchors = request_rows + [hc[i][0] for i in (0, 19, 20, 21, 39)] + lookup
    anchors += [r for r in rows if r["phase"] == "unlinked"]
    anchors += [r for r in target if r["type"] == "SparseFlashMla" and r["layer"] in (0, 1, 20, 21)]
    anchors += [r for r in target if r["type"] == "MegaMoe" and r["layer"] in (0, 20, 21)]
    for (module, typ), values in types.items():
        if module in {"MoE-SharedExpert", "KV/RoPE", "Indexer/DSA"} and (
            typ
            in {
                "QuantBatchMatmulV3",
                "DequantSwigluQuant",
                "_quantize_indexer_query_kernel",
                "_pool_kernel",
                "_cache_update_kernel",
                "ScatterNdUpdateSk",
                "InplacePartialRotaryMul",
                "CompressorV2",
                "KvCompressEpilogV2",
            }
            or "IndexerPrologueQwKernel" in typ
        ):
            anchors.append(values[0])
    return dict(
        windows=windows,
        actual_requests=actual,
        hc_query={str(i): sorted({shape(r["shape"])[0][0] for r in rr}) for i, rr in hc.items()},
        draft_hc_queries=sorted(
            {shape(r["shape"])[0][0] for r in rows if r["phase"] == "draft_layers" and r["type"] == "HcPre"}
        ),
        lookup=dict(
            count=len(lookup),
            union_ms=lookup_ns / 1e6,
            overlap_other_ms=overlap_ns / 1e6,
            exclusive_ms=(lookup_ns - overlap_ns) / 1e6,
            last_before_layer0_ms=(first - max(r["e"] for r in lookup)) / 1e6 if lookup else None,
        ),
        operators=operators,
        anchors=[compact_task(r) for r in anchors],
        linked_tasks=len(tasks),
        unlinked_tasks=evidence["correlation"]["unmapped_in_device_window"],
        unlinked_types=evidence["correlation"]["unmapped_types"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("/tmp/dsv41-p-10-20261203"))
    args = parser.parse_args()
    cache = args.raw / "analysis_cache"
    cache.mkdir(exist_ok=True)
    results = []
    for db in sorted(
        args.raw.glob("dp*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db"),
        key=lambda p: int(p.parent.parent.name.split("_", 1)[0][2:]),
    ):
        coverage, runners = scopes_and_runners(db)
        assert len(runners) == 1, (db, coverage)
        dp = int(db.parent.parent.name.split("_", 1)[0][2:])
        cached = cache / f"dp{dp}_contexts.json.gz"
        identity = dict(database=str(db), bytes=db.stat().st_size, worker_entry_ns=runners[0]["s"])
        if cached.exists():
            payload = read(cached)
            assert payload["identity"] == identity
            evidence, tasks = payload["evidence"], payload["tasks"]
        else:
            evidence, tasks, _ = MODULE.get_inputs(
                dict(label="A3", database=str(db), worker_entry_ns=runners[0]["s"]), HERE
            )
            assert_exact_tasks(db, tasks, evidence["worker_entry_epoch_ns"])
            tasks = MODULE.prepare_rows(MODULE.trace_context(tasks, db, evidence))
            cached.write_bytes(
                gzip.compress(json.dumps(dict(identity=identity, evidence=evidence, tasks=tasks)).encode(), mtime=0)
            )
        result = dict(
            dp=dp,
            worker=db.parent.parent.name,
            db_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),
            worker_entry_epoch_ns=evidence["worker_entry_epoch_ns"],
            **coverage,
            **summarize(evidence, tasks),
        )
        result["metadata"] = read(db.parent.parent / "profiler_metadata.json")
        info = read(next(db.parent.parent.glob("profiler_info_*.json")))
        result["profiler"] = dict(cann=info["cann_version"], torch_npu=info["torch_npu_version"], config=info["config"])
        results.append(result)
        print(
            f"DP{dp}: Q={result['hc_query']['0']}->{result['hc_query']['21']} "
            f"B={result['actual_requests']} full={result['windows']['full']['wall_ms']:.3f}ms "
            f"lookup={result['lookup']['union_ms']:.3f}ms",
            flush=True,
        )
    a5 = read(REPORTS / "dsv41_a3_a5_prefill/device_module_comparison/analysis.json.gz")["samples"]["A5"]
    for r in a5["tasks"]:
        r["layer"] = int(r["layer"]) if r["layer"] is not None else None
    a5_result = summarize(a5["timing"], a5["tasks"])
    data = dict(
        schema="dsv41-prefill-recapture/1",
        archive={
            k: v
            for k, v in read(args.raw / "archive_manifest.json").items()
            if k in {"archive", "archive_bytes", "sha256"}
        },
        a3=results,
        a5=dict(
            metadata=a5["metadata"],
            provenance="../dsv41_a3_a5_prefill/device_module_comparison/analysis.json.gz",
            **a5_result,
        ),
        stats={
            k: dict(
                mean=statistics.mean(r["windows"][k]["wall_ms"] for r in results),
                minimum=min(r["windows"][k]["wall_ms"] for r in results),
                maximum=max(r["windows"][k]["wall_ms"] for r in results),
            )
            for k in results[0]["windows"]
        },
    )
    (HERE / "analysis.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    fields = [
        "dp",
        "requests",
        "query_0",
        "query_20",
        "query_21",
        "query_39",
        "device_ms",
        "before_layers_ms",
        "first20_ms",
        "last20_ms",
        "after_layers_ms",
        "lookup_ms",
        "lookup_overlap_ms",
        "real",
        "dummy",
    ]
    with (HERE / "worker_summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for r in results:
            w = r["windows"]
            writer.writerow(
                dict(
                    dp=r["dp"],
                    requests=r["actual_requests"],
                    **{f"query_{i}": "/".join(map(str, r["hc_query"][str(i)])) for i in (0, 20, 21, 39)},
                    device_ms=w["full"]["wall_ms"],
                    before_layers_ms=w["before_layers"]["wall_ms"],
                    first20_ms=w["layers_0_19"]["wall_ms"],
                    last20_ms=w["layers_20_39"]["wall_ms"],
                    after_layers_ms=w["after_layers"]["wall_ms"],
                    lookup_ms=r["lookup"]["union_ms"],
                    lookup_overlap_ms=r["lookup"]["overlap_other_ms"],
                    real=r["real_calls"],
                    dummy=r["dummy_calls"],
                )
            )
    proof = [dict(dp=r["dp"], **t) for r in results for t in r["anchors"]]
    with (HERE / "task_proofs.csv").open("w") as f:
        writer = csv.DictWriter(f, list(proof[0]))
        writer.writeheader()
        writer.writerows(proof)


if __name__ == "__main__":
    main()
