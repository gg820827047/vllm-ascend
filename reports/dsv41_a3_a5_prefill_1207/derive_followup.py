#!/usr/bin/env python3
"""Derive roadmap evidence from preserved task ledgers and the seven-rank-round audit."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path("/tmp/dsv41-p1207-20261207/analysis_cache")


def main():
    """Keep kernel residence, exclusive module costs, and implementation status separate."""
    analysis = json.loads((HERE / "analysis.json").read_text())
    report = json.loads((HERE / "report_data.json").read_text())
    ranks = json.loads((HERE / "rank_recheck.json").read_text())
    selected = {(r["dp"], r["step"]) for r in report["cohort"]}
    cohort = [r for r in analysis["a3"] if (r["dp"], r["step"]) in selected]
    assert len(cohort) == 6
    grouped = defaultdict(list)
    for side, steps in [("A3", cohort), ("A5", [analysis["a5"]])]:
        for step in steps:
            for op in step["all_operators"]:
                grouped[(side, op["module"], op["type"])].append(op)
    operator_costs = [
        dict(
            side=s,
            module=m,
            type=t,
            count_per_step=sum(x["count"] for x in rows) / (6 if s == "A3" else 1),
            residence_ms=sum(x["sum_ms"] for x in rows) / (6 if s == "A3" else 1),
        )
        for (s, m, t), rows in sorted(grouped.items())
    ]
    examples = []
    for dp in [0, 2]:
        raw = json.loads(gzip.decompress((RAW / f"dp{dp}_step0.json.gz").read_bytes()))
        for layer in [2, 20]:
            tasks = [r for r in raw["tasks"] if r["phase"] == "target_layers" and r["layer"] == layer]
            ops = {
                name: next(r for r in tasks if r["type"] == name)
                for name in ["VllmAscendQuantLightningIndexerV2", "MegaMoe"]
            }
            examples.append(
                dict(
                    dp=dp,
                    step=0,
                    layer=layer,
                    indexer_ms=float(ops["VllmAscendQuantLightningIndexerV2"]["end_ms"])
                    - float(ops["VllmAscendQuantLightningIndexerV2"]["start_ms"]),
                    mega_ms=float(ops["MegaMoe"]["end_ms"]) - float(ops["MegaMoe"]["start_ms"]),
                    query_shape=ops["VllmAscendQuantLightningIndexerV2"]["shape"],
                    key_length_values="not captured",
                )
            )
    names = [
        "MoE 融合路由专家及分发／回收",
        "Attention 核心",
        "HC 隐藏状态混合",
        "Attention 投影",
        "Indexer 历史筛选",
        "KV 压缩／RoPE／写回",
        "Norm／量化",
    ]
    rows = {r["module"]: r for r in report["tables"]["full"]["rows"]}
    module_actions = []
    actions = [
        "B11原生共享融合；B05拆EP等待",
        "B04对齐Q／K与格式；核内改写后置",
        "B06双方已融合，同工作量微基准",
        "B10尾处理／输出buffer／布局",
        "B04先查跨DP工作量；D10条件性成本调度；B13前处理融合",
        "B14分别核对Compressor、K后处理和KV写回",
        "B02保留浮点消费者的INT8融合",
    ]
    for name, action in zip(names, actions):
        r = rows[name]
        a3, a5 = r["a3_ms"], r["a5_ms"]
        if name.startswith("MoE 融合"):
            a3 += rows["共享专家"]["a3_ms"]
            a5 += rows["共享专家"]["a5_ms"]
            name = "MoE（含共享专家）"
        module_actions.append(dict(module=name, a3_ms=a3, a5_ms=a5, delta_ms=a3 - a5, action=action))
    ranges = {}
    for layer in [0, 2, 8, 14, 20]:
        values = [r["start_spread_ms"] for r in ranks["layer_spreads"] if r["layer"] == layer]
        ranges[str(layer)] = [min(values), max(values)]
    result = dict(
        date="2026-12-07",
        source="preserved P1207 task ledger; all 16 captured ranks, 7 rounds",
        exact_key_lengths_known=False,
        runtime_modified=False,
        gains_measured=False,
        operator_residence_note=(
            "Kernel residence sums can overlap and include waits; do not add these to exclusive module budgets."
        ),
        module_actions=module_actions,
        indexer_examples=examples,
        mega_start_spread_ranges_ms=ranges,
        index_source_layers=[2, 8, 14, 20, 24, 28, 32, 36],
        explanation=(
            "Same query rows do not fix cached history or candidate work. Query boundaries, K lengths, "
            "replay rows and mode must be observed before attributing stragglers to hardware or scheduling."
        ),
    )
    (HERE / "followup_evidence.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    coverage = json.loads((HERE / "roadmap.json").read_text())["fusion_coverage"]
    with (HERE / "fusion_coverage.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(coverage[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(coverage)
    with (HERE / "operator_residence.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(operator_costs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(operator_costs)
    print(
        dict(operator_families=len(operator_costs), examples=len(examples), layer_windows=len(ranks["layer_spreads"]))
    )


if __name__ == "__main__":
    main()
