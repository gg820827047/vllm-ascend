#!/usr/bin/env python3
"""Read-only task attribution for the two 1208 P archives and preserved A5."""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import heapq
import importlib.util
import json
import sqlite3
import statistics
import sys
from decimal import Decimal
from pathlib import Path

ANALYSIS_VERSION = 4
HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MODULE = load("p1208_modules", REPORTS / "dsv41_a3_a5_prefill/device_module_comparison/analyze.py")
sys.path.insert(0, str(REPORTS / "dsv41_a3_a5_decode"))
BUDGET = load("p1208_budget", REPORTS / "dsv41_a3_a5_decode/derive.py")


def read(path):
    b = path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix == ".gz" else b)


def shapes(value):
    return [[int(v) for v in part.split(",") if v.strip().isdecimal()] for part in value.strip('"').split(";")]


def moments(values):
    return dict(mean=statistics.mean(values), min=min(values), max=max(values)) if values else None


def worker(db, cache):
    dp = int(db.parent.parent.name.split("_", 1)[0][2:])
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    strings = dict(c.execute("SELECT id,value FROM STRING_IDS"))
    ops = [
        dict(s=int(s), e=int(e), tid=tid, connection=cid, name=strings[n])
        for s, e, tid, cid, n in c.execute(
            "SELECT startNs,endNs,globalTid,connectionId,name FROM PYTORCH_API WHERE type=50001"
        )
    ]
    by_group = {r["connection"]: r for r in ops if r["connection"] is not None}
    hosts = {
        raw: by_group[group]
        for group, raw in c.execute("SELECT id,connectionId FROM CONNECTION_IDS")
        if group in by_group
    }
    for s, e, tid, cid, n in c.execute("SELECT startNs,endNs,globalTid,connectionId,name FROM CANN_API"):
        hosts.setdefault(cid, dict(s=int(s), e=int(e), tid=tid, connection=cid, name=strings[n]))
    keep = [
        i
        for i, n in strings.items()
        if MODULE.scope_owner(n)
        or "/force_eplb.py" in n
        or n.startswith("nn.Module:")
        or n.endswith(
            (
                ": execute_model",
                ": sample_tokens",
                ": _dummy_run",
                ": execute_dummy_batch",
                ": prepare_attn",
                ": apply_force_eplb",
                ": _apply_force_eplb",
            )
        )
    ]
    sql = (
        "SELECT startNs,endNs,globalTid,name FROM PYTORCH_API WHERE type=50003 AND name IN ("
        + ",".join("?" for _ in keep)
        + ")"
    )
    scopes = [dict(s=int(s), e=int(e), tid=t, name=strings[n]) for s, e, t, n in c.execute(sql, keep)]
    targets = sorted(
        [r for r in scopes if r["name"] == "nn.Module: AscendDeepseekV41ForCausalLM_0"], key=lambda r: r["s"]
    )
    runners = [r for r in scopes if "/vllm_ascend/worker/v2/" in r["name"] and r["name"].endswith(": execute_model")]
    samples = [r for r in scopes if "model_runner" in r["name"] and r["name"].endswith(": sample_tokens")]
    dummies = [r for r in scopes if r["name"].endswith((": _dummy_run", ": execute_dummy_batch"))]
    physical = {
        (int(s), int(stream), int(task)): (int(e), cid)
        for s, e, stream, task, cid in c.execute("SELECT startNs,endNs,streamId,taskId,connectionId FROM TASK")
    }
    tasks, missing = [], []
    for line, r in enumerate(csv.DictReader((db.parent / "kernel_details.csv").open()), 2):
        if r["Accelerator Core"] == "COMMUNICATION" and not r["Name"].startswith("hcom_"):
            continue
        if r["Stream ID"] == "N/A" or r["Task ID"] == "N/A":
            missing.append(dict(csv_line=line, type=r["Type"], reason="no physical key"))
            continue
        s = int(Decimal(r["Start Time(us)"]) * 1000)
        key = (s, int(r["Stream ID"]), int(r["Task ID"]))
        assert key in physical, (db, key)
        e, cid = physical[key]
        h = hosts.get(cid)
        tasks.append(
            dict(
                s=s,
                e=e,
                type=r["Type"],
                name=r["Name"],
                csv_line=line,
                stream=key[1],
                task=key[2],
                connection=cid,
                core=r["Accelerator Core"],
                shape=r["Input Shapes"].strip('"'),
                dtype=r["Input Data Types"],
                output=r["Output Shapes"],
                host=h,
            )
        )
    c.close()
    # Recover only causally associated Python ancestry on the submitting thread.
    scoped_by_tid = collections.defaultdict(list)
    for r in scopes:
        scoped_by_tid[r["tid"]].append((r["s"], -r["e"], r["name"]))
    tasks_by_tid = collections.defaultdict(list)
    for r in tasks:
        if r["host"]:
            tasks_by_tid[r["host"]["tid"]].append(r)
    for tid, selected in tasks_by_tid.items():
        ss = sorted(scoped_by_tid[tid])
        active = {}
        expiry = []
        i = 0
        for r in sorted(selected, key=lambda t: t["host"]["s"]):
            point = r["host"]["s"]
            while i < len(ss) and ss[i][0] <= point:
                s, ne, n = ss[i]
                active[i] = (s, ne, n)
                heapq.heappush(expiry, (-ne, i))
                i += 1
            while expiry and expiry[0][0] <= point:
                _, j = heapq.heappop(expiry)
                active.pop(j, None)
            r["parents"] = [v[2] for v in sorted(active.values())]
    results = []
    for step, target in enumerate(targets):
        run = min(
            (r for r in runners if r["tid"] == target["tid"] and r["s"] <= target["s"] < target["e"] <= r["e"]),
            key=lambda r: r["s"],
        )
        sample = min(
            (r for r in samples if run["e"] <= r["s"] < run["e"] + 100_000_000), key=lambda r: r["s"], default=None
        )
        assert sample is not None, (dp, step, "missing sample return")
        layers = sorted(
            [
                r
                for r in scopes
                if r["name"].startswith("nn.Module: DeepseekV41DecoderLayer_") and target["s"] <= r["s"] < target["e"]
            ],
            key=lambda r: r["s"],
        )
        assert len(layers) == 40, (dp, step, len(layers))
        assert all(int(r["name"].rsplit("_", 1)[-1]) == i for i, r in enumerate(layers))
        bounds = [
            ("worker_prepare", run["s"], target["s"]),
            ("target_input", target["s"], layers[0]["s"]),
            ("target_layers", layers[0]["s"], layers[-1]["e"]),
            ("target_tail", layers[-1]["e"], target["e"]),
            ("runner_after_forward", target["e"], sample["s"]),
            ("target_sampling", sample["s"], sample["e"]),
        ]
        selected = []
        for t in tasks:
            h = t["host"]
            if not h or not t.get("parents") or not run["s"] <= h["s"] < sample["e"]:
                continue
            phase = next((p for p, a, b in bounds if a <= h["s"] < b), None)
            assert phase, (dp, step, t["type"])
            r = {k: v for k, v in t.items() if k != "host"}
            r.update(
                phase=phase,
                host_name=h["name"],
                host_ns=h["s"],
                host_end_ns=h["e"],
                host_tid=h["tid"],
                host_start_ms=(h["s"] - run["s"]) / 1e6,
                start_ms=(t["s"] - run["s"]) / 1e6,
                end_ms=(t["e"] - run["s"]) / 1e6,
            )
            selected.append(r)
        MODULE.prepare_rows(selected)
        for r in selected:
            if "engram_host_uva_gather_dequant" in r["type"]:
                r["module"] = "Engram-Lookup"
            if r["phase"] == "target_sampling":
                r["module"] = (
                    "Draft-Context"
                    if any("precompute" in p or p.endswith(": combine_hidden_states") for p in r["parents"])
                    else "Sampling/Head"
                )
        hc = {
            i: sorted(
                [r for r in selected if r["phase"] == "target_layers" and r["layer"] == i and r["type"] == "HcPre"],
                key=lambda r: r["host_ns"],
            )
            for i in range(40)
        }
        assert all(len(v) == 2 for v in hc.values()), (dp, step, [(k, len(v)) for k, v in hc.items() if len(v) != 2])
        posts = [r for r in selected if r["phase"] == "target_layers" and r["type"] in ("HcPost", "MhcPost")]
        assert len(posts) == 80, (dp, step, len(posts))
        start = min(r["s"] for r in selected)
        first = min(r["s"] for r in hc[0])
        cut = min(r["s"] for r in hc[20])
        late = min(r["s"] for r in hc[21])
        last = max(r["e"] for r in posts if r["layer"] == 39)
        end = max(r["e"] for r in selected)
        windows = {}
        for n, a, b in [
            ("full", start, end),
            ("before_layers", start, first),
            ("layers_0_19", first, cut),
            ("layers_20_39", cut, last),
            ("layer_20", cut, late),
            ("layers_21_39", late, last),
            ("after_layers", last, end),
            ("target_layers", first, last),
        ]:
            budget = BUDGET.wall_budget(selected, a, b)
            windows[n] = dict(
                start_ns=a, end_ns=b, wall_ms=(b - a) / 1e6, ms=budget["ms"], overlaps_ms=budget["overlaps_ms"]
            )
        assert (
            abs(
                sum(windows[n]["wall_ms"] for n in ["before_layers", "layers_0_19", "layers_20_39", "after_layers"])
                - windows["full"]["wall_ms"]
            )
            < 1e-6
        )
        mega = [r for r in selected if r["type"] == "MegaMoe" and r["phase"] == "target_layers"]
        assert len(mega) == 40
        shared = [
            r
            for r in selected
            if r["module"] == "MoE-SharedExpert"
            and r["type"] in ["QuantBatchMatmulV3", "DynamicQuant", "DequantSwigluQuant", "Swiglu", "SwigluV2"]
        ]
        signatures = collections.Counter(
            ";".join(r["shape"].split(";")[-8:]) + " | " + ";".join(r["dtype"].split(";")[-8:]) for r in mega
        )
        requests = [shapes(r["shape"])[0][0] for r in selected if r["type"] == "_prepare_prefill_inputs_kernel"]
        assert len(requests) == 1
        pre = [r for r in selected if r["phase"] == "worker_prepare"]
        meta_scopes = [
            r
            for r in scopes
            if r["name"].endswith(": prepare_attn")
            and "/engram/model_state.py" in r["name"]
            and run["s"] <= r["s"] < target["s"]
        ]
        repeats = [r for r in pre if r["type"] == "RepeatInterleave"]
        lookup = [r for r in selected if r["module"] == "Engram-Lookup"]
        other = [r for r in selected if r["module"] != "Engram-Lookup"]
        lu = MODULE.union_ns((r["s"], r["e"]) for r in lookup)
        overlap = (
            lu + MODULE.union_ns((r["s"], r["e"]) for r in other) - MODULE.union_ns((r["s"], r["e"]) for r in selected)
        )
        grouped = collections.defaultdict(list)
        for r in selected:
            grouped[(r["module"], r["type"])].append(r)
        operators = sorted(
            [
                dict(module=k[0], type=k[1], count=len(v), sum_ms=sum(r["e"] - r["s"] for r in v) / 1e6)
                for k, v in grouped.items()
            ],
            key=lambda r: -r["sum_ms"],
        )
        layer_metrics = []
        for i in range(40):
            local = [r for r in selected if r["phase"] == "target_layers" and r["layer"] == i]
            me = [r for r in mega if r["layer"] == i]
            assert len(me) == 1
            ix = [r for r in local if "LightningIndexer" in r["type"] or "LightningIndex" in r["type"]]
            layer_metrics.append(
                dict(
                    layer=i,
                    mega_start_ns=me[0]["s"],
                    mega_end_ns=me[0]["e"],
                    mega_ms=(me[0]["e"] - me[0]["s"]) / 1e6,
                    indexer_ms=sum(r["e"] - r["s"] for r in ix) / 1e6,
                    indexer_tasks=[
                        dict(
                            type=r["type"],
                            start_ns=r["s"],
                            end_ns=r["e"],
                            stream=r["stream"],
                            task=r["task"],
                            connection=r["connection"],
                            shape=r["shape"],
                        )
                        for r in ix
                    ],
                )
            )
        row = dict(
            dp=dp,
            step=step,
            worker=db.parent.parent.name,
            runner_start_ns=run["s"],
            runner_end_ns=run["e"],
            sample_end_ns=sample["e"],
            dummy=any(r["tid"] == target["tid"] and r["s"] <= target["s"] < target["e"] <= r["e"] for r in dummies),
            requests=requests[0],
            hc_query={str(i): [shapes(r["shape"])[0][0] for r in v] for i, v in hc.items()},
            windows=windows,
            mega_shared_signatures=dict(signatures),
            independent_shared_compute=len(shared),
            linked_tasks=len(selected),
            lookup=dict(count=len(lookup), union_ms=lu / 1e6, overlap_ms=overlap / 1e6),
            operators=operators,
            layers=layer_metrics,
            prep=dict(
                tasks=len(pre),
                repeat_tasks=len(repeats),
                repeat_ms=sum(r["e"] - r["s"] for r in repeats) / 1e6,
                prepare_attn_host_ms=sum(r["e"] - r["s"] for r in meta_scopes) / 1e6,
                gloo_ms=sum(
                    r["e"] - r["s"] for r in ops if r["name"] == "gloo:all_reduce" and run["s"] <= r["s"] < target["s"]
                )
                / 1e6,
            ),
            draft_module_calls=sum("DSparkModel_" in r["name"] and sample["s"] <= r["s"] < sample["e"] for r in scopes),
            engram_gate_tasks=sum(r["type"] == "_engram_gate_a3_kernel" for r in selected),
            force_eplb_scope_calls=sum(
                r["name"].endswith(": get_force_eplb_topk") and run["s"] <= r["s"] < sample["e"] for r in scopes
            ),
            unresolved_tasks=sum(r["module"] == "Unresolved" for r in selected),
        )
        (cache / f"dp{dp}_step{step}.json.gz").write_bytes(
            gzip.compress(json.dumps(dict(summary=row, tasks=selected), ensure_ascii=False).encode(), mtime=0)
        )
        results.append(row)
    info = read(next(db.parent.parent.glob("profiler_info_*.json")))
    return dict(
        analysis_version=ANALYSIS_VERSION,
        dp=dp,
        database=str(db),
        bytes=db.stat().st_size,
        db_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),
        metadata=read(db.parent.parent / "profiler_metadata.json"),
        profiler=info,
        steps=results,
        physical_tasks=len(tasks),
        unlinked_tasks=sum(r["host"] is None for r in tasks),
        skipped_csv_rows=missing,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("/tmp/dsv41-p1208/raw"))
    p.add_argument("--dp", type=int, action="append")
    args = p.parse_args()
    cache = args.raw.parent / "analysis_cache"
    cache.mkdir(exist_ok=True)
    dbs = sorted(
        args.raw.glob("dp*/ASCEND_PROFILER_OUTPUT/*.db"), key=lambda p: int(p.parent.parent.name.split("_", 1)[0][2:])
    )
    out = []
    for db in dbs:
        dp = int(db.parent.parent.name.split("_", 1)[0][2:])
        if args.dp and dp not in args.dp:
            continue
        f = cache / f"dp{dp}.json"
        row = read(f) if f.exists() else None
        if not row or row.get("analysis_version") != ANALYSIS_VERSION:
            row = worker(db, cache)
        f.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        out.append(row)
        print(
            "DP",
            dp,
            [
                (
                    x["step"],
                    x["requests"],
                    x["hc_query"]["0"],
                    x["hc_query"]["20"],
                    x["hc_query"]["21"],
                    round(x["windows"]["full"]["wall_ms"], 2),
                    x["unresolved_tasks"],
                )
                for x in row["steps"]
            ],
            flush=True,
        )
    a5 = read(REPORTS / "dsv41_a3_a5_prefill_1207/analysis.json")["a5"]
    result = dict(
        schema="dsv41-prefill-1208/1",
        a3=out,
        a5=a5,
        a5_reference="../dsv41_a3_a5_prefill_1207/analysis.json",
        selection="Inventory and account all complete model+sample executions of all supplied workers; main comparison cohort chosen explicitly by Q and request count.",
    )
    (HERE / "analysis.json.gz").write_bytes(
        gzip.compress((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
