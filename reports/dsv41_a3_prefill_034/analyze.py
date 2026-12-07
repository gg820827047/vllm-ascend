#!/usr/bin/env python3
"""Read-only physical task and Host submission audit for the supplied P archive."""

# ruff: noqa: E501
from __future__ import annotations

import collections
import csv
import hashlib
import json
import sqlite3
from decimal import Decimal
from pathlib import Path

RAW = Path("/tmp/dsv41-p034-mode3-20261207")


def load_worker(db):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
        strings = dict(c.execute("select id,value from STRING_IDS"))
        ops = [
            dict(s=int(a), e=int(b), tid=tid, n=strings[n], cid=cid)
            for a, b, tid, cid, n in c.execute(
                "select startNs,endNs,globalTid,connectionId,name from PYTORCH_API where type=50001 order by cast(startNs as integer)"
            )
        ]
        index = {r["cid"]: r for r in ops if r["cid"] is not None}
        hosts = {raw: index[g] for g, raw in c.execute("select id,connectionId from CONNECTION_IDS") if g in index}
        physical = {
            (int(s), int(st), int(t)): (int(e), cid)
            for s, e, st, t, cid in c.execute("select startNs,endNs,streamId,taskId,connectionId from TASK")
        }
        type_counts = dict(c.execute("select type,count(*) from PYTORCH_API group by type"))
    tasks = []
    for row in csv.DictReader((db.parent / "kernel_details.csv").open()):
        if row["Stream ID"] == "N/A" or row["Task ID"] == "N/A":
            continue
        start = int(Decimal(row["Start Time(us)"]) * 1000)
        key = (start, int(row["Stream ID"]), int(row["Task ID"]))
        assert key in physical, key
        end, cid = physical[key]
        # The task end is the database timestamp, avoiding CSV rounding drift.
        tasks.append(
            dict(
                s=start,
                e=end,
                ms=(end - start) / 1e6,
                type=row["Type"],
                host=hosts.get(cid),
                shape=row["Input Shapes"].strip('"'),
                dtype=row["Input Data Types"],
                stream=key[1],
                task=key[2],
                connection=cid,
            )
        )
    return ops, tasks, type_counts


def inspect(db):
    ops, tasks, type_counts = load_worker(db)
    starts = [r for r in ops if r["n"] == "_prepare_prefill_inputs_kernel"]
    points = [r["s"] for r in starts]
    out = []
    for step, p in enumerate(starts):
        end = points[step + 1] if step + 1 < len(points) else max(r["e"] for r in ops) + 1
        local = [r for r in ops if p["s"] <= r["s"] < end]
        h = [r for r in local if r["n"] == "_C_ascend::npu_hc_pre_v3"]
        assert h
        first = h[0]["s"]
        before = [r for r in local if r["s"] < first]
        metadata = [r for r in before if r["n"].startswith("_C_ascend::") and r["n"].endswith("_metadata")]
        frames = [r for r in local if r["n"] == "vllm::moe_forward_shared"][:40]
        scoped = [r for r in tasks if r["host"] and p["s"] <= r["host"]["s"] < end]
        prep = [r for r in scoped if r["host"]["s"] < first]
        mega = [r for r in scoped if r["type"] == "MegaMoe"]
        hpre = sorted([r for r in scoped if r["type"] == "HcPre"], key=lambda r: r["host"]["s"])
        hpost = sorted([r for r in scoped if r["type"] in ("HcPost", "MhcPost")], key=lambda r: r["host"]["s"])[:80]
        meta_kernel = [r for r in prep if "Metadata" in r["type"]]
        repeat = [r for r in prep if r["type"] == "RepeatInterleave"]
        shared = []
        for r in scoped:
            host = r["host"]
            if any(f["tid"] == host["tid"] and f["s"] <= host["s"] and host["e"] <= f["e"] for f in frames):
                shared.append(r)
        independent_shared = [
            r
            for r in shared
            if r["type"] in ("QuantBatchMatmulV3", "DequantSwigluQuant", "Swiglu", "SwigluV2", "SwiGlu", "DynamicQuant")
        ]
        main_bounds = (hpre[0]["s"], max(r["e"] for r in hpost))
        main_mega = [r for r in mega if main_bounds[0] <= r["s"] < main_bounds[1]]
        head_query = hpre[0]["shape"].split(";")[0]
        row = dict(
            step=step,
            query_front=head_query,
            query_layer20=hpre[40]["shape"].split(";")[0],
            query_layer21=hpre[42]["shape"].split(";")[0],
            hc_pre_tasks=len(hpre),
            hc_post_tasks=len(hpost),
            moe_calls=len(frames),
            mega_tasks=len(main_mega),
            mega_residence_ms=sum(r["ms"] for r in main_mega),
            independent_shared_compute_tasks=len(independent_shared),
            moe_compute_families=dict(collections.Counter(r["type"] for r in shared)),
            host_prefill_input_to_first_hc_ms=(first - p["s"]) / 1e6,
            host_metadata_submission_span_ms=(max(r["e"] for r in metadata) - min(r["s"] for r in metadata)) / 1e6,
            host_metadata_calls=dict(collections.Counter(r["n"] for r in metadata)),
            gloo_before_first_hc_ms=sum((r["e"] - r["s"]) / 1e6 for r in before if r["n"] == "gloo:all_reduce"),
            device_metadata_tasks=len(meta_kernel),
            device_metadata_residence_ms=sum(r["ms"] for r in meta_kernel),
            prep_repeat_tasks=len(repeat),
            prep_repeat_residence_ms=sum(r["ms"] for r in repeat),
            prep_family_counts=dict(collections.Counter(r["type"] for r in prep)),
            target40_wall_ms=(main_bounds[1] - main_bounds[0]) / 1e6,
            metadata_first_cpu_ns=min(r["s"] for r in metadata),
            metadata_last_cpu_ns=max(r["e"] for r in metadata),
            first_hc_cpu_ns=first,
            main_first_device_ns=main_bounds[0],
            main_last_device_ns=main_bounds[1],
            mega_shared_tail_signatures=dict(
                collections.Counter(
                    ";".join(r["shape"].split(";")[-8:]) + " | " + ";".join(r["dtype"].split(";")[-8:])
                    for r in main_mega
                )
            ),
            engram_gate_tasks=sum(r["type"] == "_engram_gate_a3_kernel" for r in scoped),
            engram_gate_ms=sum(r["ms"] for r in scoped if r["type"] == "_engram_gate_a3_kernel"),
        )
        # These boundaries are observable submission intervals, not a Python prepare_attn scope.
        out.append(row)
    all_mega = [t for t in tasks if t["type"] == "MegaMoe"]
    shared_signature_count = sum(
        t["dtype"].split(";")[-7:-3] == ["INT8", "INT8", "UINT64", "UINT64"]
        and t["shape"].split(";")[-7:-3] == ["5120,4608", "2304,5120", "4608", "5120"]
        for t in all_mega
    )
    return dict(
        all_mega_tasks=len(all_mega),
        shared_weight_signature_tasks=shared_signature_count,
        unlinked_mega_tasks=[
            {k: t[k] for k in ["s", "e", "stream", "task", "connection"]} for t in all_mega if t["host"] is None
        ],
        worker=db.parent.parent.name,
        database=str(db),
        db_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),
        python_scope_rows=type_counts.get(50003, 0),
        unmapped_kernel_tasks=sum(r["host"] is None for r in tasks),
        kernel_tasks=len(tasks),
        steps=out,
    )


def main():
    rows = []
    for db in sorted((RAW / "vllm_profile").glob("*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db")):
        v = inspect(db)
        rows.append(v)
        print(
            v["worker"].split("_rank")[0],
            [
                (
                    x["query_front"].split(",")[0],
                    round(x["host_metadata_submission_span_ms"], 2),
                    x["prep_repeat_tasks"],
                    x["mega_tasks"],
                    round(x["target40_wall_ms"], 1),
                )
                for x in v["steps"]
            ],
            flush=True,
        )
    old = inspect(
        next(Path("/tmp/dsv41-p1207-20261207").glob("dp0_*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db"))
    )
    # Match the first 40 functional MoE calls and first 80 HcPost tasks; exclude old draft layers.
    result = dict(
        archive="/home/gengc/Downloads/vllm-prof-p.tar.gz",
        archive_sha256="21cf95d4f3738214f6c8ab280fa78525ce6c3f619487266616d94febaa85f8b7",
        new=rows,
        old_dp0=old,
        host_interval_definition="first metadata custom operator entry to last metadata custom operator return before first target HcPre submission; not full prepare_attn",
        same_configuration_ab=False,
        supplied_image="quay.io/ascend/vllm-ascend:nightly-releases-v0.34.0-a3-openeule",
        image_tag_mutable=True,
        replay_path_observed=True,
    )
    (RAW / "focus_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("saved focus_analysis.json", flush=True)


if __name__ == "__main__":
    main()
