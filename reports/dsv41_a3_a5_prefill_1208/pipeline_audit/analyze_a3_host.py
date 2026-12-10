"""Intersect captured main-thread preparation with independently derived device gaps."""

import gzip
import json
import sqlite3
from pathlib import Path

from analyze_gaps import REPORT, ROOT, clip, holes, intersect, merge, mm, size

x = json.loads(gzip.decompress((REPORT / "analysis.json.gz").read_bytes()))
pp = json.loads(Path("/tmp/dsv41-p1208/pipeline_analysis.json").read_text())
rows = []
prep = []
proofs = []
for w in x["a3"]:
    dp = w["dp"]
    db = Path(w["database"])
    c = sqlite3.connect("file:" + str(db) + "?mode=ro", uri=True)
    ss = dict(c.execute("select id,value from STRING_IDS"))
    keep = [
        i
        for i, n in ss.items()
        if any(
            k in n
            for k in [
                "wait_for_previous_save",
                ": prepare_attn",
                ": dispatch_cg_and_sync_dp",
                ": _coordinate_replay_across_dp",
                ": _prepare_compact_replay",
                ": build_attn_metadata",
                ": _build_metadata",
                ": prepare_inputs",
                "nn.Module: AscendDeepseekV41ForCausalLM_0",
            ]
        )
    ]
    scopes = [
        dict(s=int(s), e=int(e), tid=t, name=ss[n])
        for s, e, t, n in c.execute(
            "select startNs,endNs,globalTid,name from PYTORCH_API where type=50003 and name in ("
            + ",".join("?" for _ in keep)
            + ")",
            keep,
        )
    ]
    c.close()
    for i, r in enumerate(w["steps"]):
        ts = json.loads(
            gzip.decompress(Path("/tmp/dsv41-p1208/analysis_cache", f"dp{dp}_step{i}.json.gz").read_bytes())
        )["tasks"]
        a = r["windows"]["before_layers"]["start_ns"]
        b = r["windows"]["before_layers"]["end_ns"]
        h = holes(merge((t["s"], t["e"]) for t in ts), a, b)
        run = r["runner_start_ns"]
        end = r["sample_end_ns"]
        selected = [s for s in scopes if run <= s["s"] < end]
        target_start = min(s["s"] for s in selected if s["name"] == "nn.Module: AscendDeepseekV41ForCausalLM_0")
        prep_scopes = [s for s in selected if s["s"] < target_start]
        groups = {
            "dp_padding": [s for s in prep_scopes if s["name"].endswith(": dispatch_cg_and_sync_dp")],
            "attention_metadata": [s for s in prep_scopes if s["name"].endswith(": prepare_attn")],
            "target_metadata": [s for s in prep_scopes if s["name"].endswith(": build_attn_metadata")],
            "compact_metadata": [
                s
                for s in prep_scopes
                if s["name"].endswith(": _build_metadata") and "decoder_replay_state.py" in s["name"]
            ],
            "replay_dp_sync": [s for s in prep_scopes if s["name"].endswith(": _coordinate_replay_across_dp")],
            "prepare_inputs": [s for s in prep_scopes if s["name"].endswith(": prepare_inputs")],
        }
        rec = dict(dp=dp, step=i, own_prep_gap_ms=size(h) / 1e6)
        for name, rr in groups.items():
            iv = merge((s["s"], s["e"]) for s in rr)
            rec[name + "_host_ms"] = size(iv) / 1e6
            rec[name + "_overlap_prep_gap_ms"] = size(intersect(h, iv)) / 1e6
        # Attention includes target, replay coordination, compact; only parent and disjoint padding are additive.
        p = merge(
            (s["s"], s["e"]) for name in ["dp_padding", "attention_metadata", "prepare_inputs"] for s in groups[name]
        )
        rec["residual_prep_gap_ms"] = (size(h) - size(intersect(h, p))) / 1e6
        prep.append(rec)
        if i:
            a = w["steps"][i - 1]["windows"]["full"]["end_ns"]
            b = r["windows"]["full"]["start_ns"]
            save = [s for s in selected if s["name"].endswith(": wait_for_previous_save")]
            iv = merge((s["s"], s["e"]) for s in save)
            covered = size(clip(iv, a, b))
            rec = dict(
                dp=dp,
                from_step=i - 1,
                to_step=i,
                boundary_ms=(b - a) / 1e6,
                save_wait_host_ms=size(iv) / 1e6,
                save_wait_boundary_overlap_ms=covered / 1e6,
                residual_boundary_ms=(b - a - covered) / 1e6,
                wait_end_lag_after_prev_device_ms=(max(s["e"] for s in save if s["s"] < b and s["e"] > a) - a) / 1e6
                if save
                else None,
                scope=save,
            )
            rows.append(rec)
    print("A3host", dp, flush=True)
result = dict(
    summary=dict(
        transitions={
            k: mm([r[k] for r in rows])
            for k in [
                "boundary_ms",
                "save_wait_host_ms",
                "save_wait_boundary_overlap_ms",
                "residual_boundary_ms",
                "wait_end_lag_after_prev_device_ms",
            ]
        },
        prep={k: mm([r[k] for r in prep]) for k in prep[0] if k not in ["dp", "step"]},
        save_wait_boundary_coverage_pct=100
        * sum(r["save_wait_boundary_overlap_ms"] for r in rows)
        / sum(r["boundary_ms"] for r in rows),
    ),
    transitions=rows,
    prep_steps=prep,
)
(ROOT / "a3_host_causes.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result["summary"], indent=2))
