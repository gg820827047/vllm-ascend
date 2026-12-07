#!/usr/bin/env python3
"""Check seven complete rounds on all captured DP ranks and explicit force-EPLB calls."""

# ruff: noqa: E501
from __future__ import annotations

import csv
import json
import sqlite3
import statistics
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/dsv41-p1207-20261207")


def main():
    """Join physical tasks to their submitting calls, then to target-layer scopes."""
    all_steps = []
    all_layers = []
    indexer_rows = []
    forced = []
    for info in json.loads((HERE / "inventory.json").read_text()):
        dp = info["dp"]
        db = next(RAW.glob(f"dp{dp}_*/ASCEND_PROFILER_OUTPUT/*.db"))
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
            strings = dict(c.execute("SELECT id,value FROM STRING_IDS"))
            ops = {
                cid: (int(s), int(e), tid, strings[n])
                for s, e, tid, cid, n in c.execute(
                    "SELECT startNs,endNs,globalTid,connectionId,name FROM PYTORCH_API WHERE type=50001"
                )
                if cid is not None
            }
            hosts = {
                raw: ops[group]
                for group, raw in c.execute("SELECT id,connectionId FROM CONNECTION_IDS")
                if group in ops
            }
            tasks = {
                (int(s), int(st), int(t)): cid
                for s, st, t, cid in c.execute("SELECT startNs,streamId,taskId,connectionId FROM TASK")
            }
            ids = [
                i
                for i, n in strings.items()
                if n.startswith("nn.Module: DeepseekV41DecoderLayer_")
                or ("force_eplb.py" in n and n.endswith(": get_force_eplb_topk"))
            ]
            scopes = [
                (int(s), int(e), tid, strings[n])
                for s, e, tid, n in c.execute(
                    "SELECT startNs,endNs,globalTid,name FROM PYTORCH_API WHERE type=50003 AND name IN ("
                    + ",".join("?" for _ in ids)
                    + ")",
                    ids,
                )
            ]
        force = [s for s in scopes if s[3].endswith(": get_force_eplb_topk")]
        force_counts = []
        layers = []
        for step in info["index"]:
            r, s = step["runner"], step["sample"]
            ls = sorted(
                v
                for v in scopes
                if v[3].startswith("nn.Module: DeepseekV41DecoderLayer_")
                and v[2] == r["tid"]
                and r["s"] <= v[0] < v[1] <= r["e"]
            )
            assert len(ls) == 40
            force_counts.append(
                dict(
                    step=step["index"],
                    target=sum(r["s"] <= v[0] < v[1] <= r["e"] for v in force),
                    draft=sum(s["s"] <= v[0] < v[1] <= s["e"] for v in force),
                )
            )
            for layer, v in enumerate(ls):
                layers.append(
                    dict(dp=dp, step=step["index"], layer=layer, host_start=v[0], host_end=v[1], tid=v[2], rows=[])
                )
        forced.append(dict(dp=dp, total=len(force), per_step=force_counts))
        for row in csv.DictReader((db.parent / "kernel_details.csv").open()):
            if row["Type"] not in {
                "HcPre",
                "HcPost",
                "MhcPost",
                "MegaMoe",
                "VllmAscendQuantLightningIndexerV2",
                "SparseFlashMla",
            }:
                continue
            start = int(Decimal(row["Start Time(us)"]) * 1000)
            end = start + round(Decimal(row["Duration(us)"]) * 1000)
            key = (start, int(row["Stream ID"]), int(row["Task ID"]))
            cid = tasks.get(key)
            host = hosts.get(cid)
            if host is None:
                continue
            owner = next(
                (v for v in layers if v["tid"] == host[2] and v["host_start"] <= host[0] < v["host_end"]), None
            )
            if owner is None:
                continue
            owner["rows"].append(
                dict(
                    type=row["Type"],
                    start_ns=start,
                    end_ns=end,
                    duration_ms=(end - start) / 1e6,
                    shape=row["Input Shapes"],
                    stream=int(row["Stream ID"]),
                    task=int(row["Task ID"]),
                    connection=cid,
                )
            )
        for step in info["index"]:
            ls = [v for v in layers if v["step"] == step["index"]]
            assert len(ls) == 40
            for v in ls:
                assert sum(r["type"] == "HcPre" for r in v["rows"]) == 2, (dp, step["index"], v["layer"])
                assert sum(r["type"] in {"HcPost", "MhcPost"} for r in v["rows"]) == 2
                assert sum(r["type"] == "MegaMoe" for r in v["rows"]) == 1
            first = min(r["start_ns"] for r in ls[0]["rows"] if r["type"] == "HcPre")
            last = max(r["end_ns"] for r in ls[-1]["rows"] if r["type"] in {"HcPost", "MhcPost"})
            middle = min(r["start_ns"] for r in ls[20]["rows"] if r["type"] == "HcPre")
            late = min(r["start_ns"] for r in ls[21]["rows"] if r["type"] == "HcPre")
            h0 = next(r for r in ls[0]["rows"] if r["type"] == "HcPre")
            h21 = next(r for r in ls[21]["rows"] if r["type"] == "HcPre")
            one = dict(
                dp=dp,
                step=step["index"],
                runner_ns=step["runner"]["s"],
                first_layer_ns=first,
                last_layer_ns=last,
                target_ms=(last - first) / 1e6,
                front20_ms=(middle - first) / 1e6,
                rear20_ms=(last - middle) / 1e6,
                tail19_ms=(last - late) / 1e6,
                query_front=int(h0["shape"].strip('"').split(",")[0]),
                query_tail=int(h21["shape"].strip('"').split(",")[0]),
                mega_ms=sum(r["duration_ms"] for v in ls for r in v["rows"] if r["type"] == "MegaMoe"),
                qli_ms=sum(
                    r["duration_ms"] for v in ls for r in v["rows"] if r["type"] == "VllmAscendQuantLightningIndexerV2"
                ),
                attention_ms=sum(r["duration_ms"] for v in ls for r in v["rows"] if r["type"] == "SparseFlashMla"),
            )
            all_steps.append(one)
        for v in layers:
            mega = next(r for r in v["rows"] if r["type"] == "MegaMoe")
            all_layers.append(dict(dp=dp, step=v["step"], layer=v["layer"], mega=mega))
            for op in v["rows"]:
                if op["type"] == "VllmAscendQuantLightningIndexerV2":
                    indexer_rows.append(dict(dp=dp, step=v["step"], layer=v["layer"], **op))
        print(f"DP{dp}: force={len(force)} target_layers={len(layers)}", flush=True)
    assert len(all_steps) == 112 and len(all_layers) == 4480
    assert all(r["total"] == 301 and all(v["target"] == 40 and v["draft"] == 3 for v in r["per_step"]) for r in forced)
    rounds = []
    for step in range(7):
        rows = [r for r in all_steps if r["step"] == step]
        assert len(rows) == 16
        slow = max(rows, key=lambda r: r["target_ms"])
        fast = min(rows, key=lambda r: r["target_ms"])
        mean = statistics.mean(r["target_ms"] for r in rows)
        rounds.append(
            dict(
                step=step,
                target_min_ms=fast["target_ms"],
                target_max_ms=slow["target_ms"],
                target_spread_ms=slow["target_ms"] - fast["target_ms"],
                target_spread_pct=(slow["target_ms"] - fast["target_ms"]) / mean * 100,
                fastest_dp=fast["dp"],
                slowest_dp=slow["dp"],
                layer0_entry_spread_ms=(max(r["first_layer_ns"] for r in rows) - min(r["first_layer_ns"] for r in rows))
                / 1e6,
                layer39_exit_spread_ms=(max(r["last_layer_ns"] for r in rows) - min(r["last_layer_ns"] for r in rows))
                / 1e6,
                mega_min_ms=min(r["mega_ms"] for r in rows),
                mega_max_ms=max(r["mega_ms"] for r in rows),
                qli_min_ms=min(r["qli_ms"] for r in rows),
                qli_max_ms=max(r["qli_ms"] for r in rows),
            )
        )
    examples = []
    for step, layer in [(0, 0), (0, 20), (3, 0), (5, 0)]:
        rows = [r for r in all_layers if r["step"] == step and r["layer"] == layer]
        examples.append(
            dict(
                step=step,
                layer=layer,
                entry_spread_ms=(max(r["mega"]["start_ns"] for r in rows) - min(r["mega"]["start_ns"] for r in rows))
                / 1e6,
                exit_spread_ms=(max(r["mega"]["end_ns"] for r in rows) - min(r["mega"]["end_ns"] for r in rows)) / 1e6,
                min_resident_ms=min(r["mega"]["duration_ms"] for r in rows),
                max_resident_ms=max(r["mega"]["duration_ms"] for r in rows),
                ranks=rows,
            )
        )
    layer_spreads = []
    for step in range(7):
        for layer in range(40):
            rows = [r for r in all_layers if r["step"] == step and r["layer"] == layer]
            first = min(rows, key=lambda r: r["mega"]["start_ns"])
            last = max(rows, key=lambda r: r["mega"]["start_ns"])
            layer_spreads.append(
                dict(
                    step=step,
                    layer=layer,
                    start_spread_ms=(last["mega"]["start_ns"] - first["mega"]["start_ns"]) / 1e6,
                    end_spread_ms=(max(r["mega"]["end_ns"] for r in rows) - min(r["mega"]["end_ns"] for r in rows))
                    / 1e6,
                    first_dp=first["dp"],
                    last_dp=last["dp"],
                )
            )
    out = dict(
        date="2026-12-07",
        scope="Captured DP0-15 of EP32; all seven complete target rounds. Round alignment checked by full layer sequence and last-layer completion spread, not local counters alone.",
        force_eplb=dict(
            status="confirmed_in_all_captured_real_steps",
            total_calls=sum(r["total"] for r in forced),
            per_rank=forced,
            source="get_force_eplb_topk is only selected by enable_force_eplb in routed_experts; profile-run random routing uses a separate branch.",
        ),
        rounds=rounds,
        layer_examples=examples,
        layer_spreads=layer_spreads,
        steps=all_steps,
    )
    (HERE / "rank_recheck.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    with (HERE / "rank_rounds.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_steps[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(all_steps)
    with (HERE / "indexer_layer_timing.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=list(indexer_rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(indexer_rows)
    print(rounds, flush=True)


if __name__ == "__main__":
    main()
