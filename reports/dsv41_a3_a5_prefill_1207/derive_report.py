#!/usr/bin/env python3
"""Derive an additive P comparison from the new capture and preserved A5 ledger."""

# ruff: noqa: E501
from __future__ import annotations

import csv
import gzip
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = [
    ("MoE 融合路由专家及分发／回收", ["MoE-Fused"], "A5还包含主干共享专家；A3的共享专家另列。"),
    ("Attention 核心", ["Attn-Core"], "KV历史、BF16／混合量化缓存不同；不直接归因内核实现。"),
    ("Attention 投影", ["Attn-Proj"], "A3 BF16／W8A8与A5 FP8投影路径不同。"),
    ("HC 隐藏状态混合", ["MHC/HC"], "两边已有HcPre、HcPost／MhcPost融合，不能据差额再列为缺少融合。"),
    ("Indexer 历史筛选", ["Indexer/DSA"], "包含索引计算及前处理；历史长度和并行等待待进一步区分。"),
    ("Engram 计算（不含查表）", ["Engram"], "A5该P样本未执行此功能；不是同功能性能差额。"),
    ("共享专家", ["MoE-SharedExpert"], "A5主干已计入MegaMoE；此处0不表示没有共享专家。"),
    ("MoE 路由与边界", ["MoE-Gate", "MoE-Boundary/TP"], "含路由及输入输出处理；A3 TP=1，不等同TP通信。"),
    ("KV 压缩／RoPE／写回", ["KV/RoPE"], "与投影等模块重叠的区间单列，避免重复。"),
    ("Norm／量化", ["Norm/Quant"], "独立归属的规范化和量化任务。"),
    ("Engram 查表", ["Engram-Lookup"], "独立UVA gather/dequant，当前与其他本step任务重叠为0。"),
    ("输入与Attention元数据", ["Device-Metadata"], "独占时间；部分A5元数据与模型任务重叠，落入重叠项。"),
    ("DSpark 草稿及其准备", ["DSpark-Draft"], "单列草稿，包含上下文准备、3层与草稿头。"),
    ("主模型采样与输出头", ["Sampling/Head"], "不把进入采样函数等同于本步产生可对外输出token。"),
    ("Embedding", ["Embedding"], "与Engram查表分开。"),
    (
        "其他布局与边界",
        ["Layout/Boundary", "Draft-Context", "MoE-RoutedExpert", "MoE-Dispatch/Combine", "Unresolved"],
        "当前分项中其他有归属的任务。",
    ),
    ("跨模块重叠", ["Cross-module overlap"], "多个模块同时活动的时间只计一次，不再次分摊。"),
    ("本step任务未覆盖时间", ["Task gap"], "不等同设备空闲；可有其他step或异步传输活动。"),
]


def main():
    x = json.loads((HERE / "analysis.json").read_text())
    a = [
        r
        for r in x["a3"]
        if r["dp"] == 0 and r["hc_query"]["0"] == [12284] and r["hc_query"]["21"] == [128] and r["actual_requests"] == 1
    ]
    assert len(a) == 6
    b = x["a5"]
    windows = list(a[0]["windows"])
    mean = lambda vals: statistics.mean(vals)
    table = {}
    stages = []
    for window in windows:
        rows = []
        for label, members, note in GROUPS:
            av = mean(sum(r["budgets"][window]["ms"].get(k, 0) for k in members) for r in a)
            bv = sum(b["budgets"][window]["ms"].get(k, 0) for k in members)
            rows.append(dict(module=label, keys=members, a3_ms=av, a5_ms=bv, delta_ms=av - bv, note=note))
        aw = mean(r["windows"][window]["wall_ms"] for r in a)
        bw = b["windows"][window]["wall_ms"]
        assert abs(sum(r["a3_ms"] for r in rows) - aw) < 1e-6
        assert abs(sum(r["a5_ms"] for r in rows) - bw) < 1e-6
        for row in rows:
            row["a3_pct"] = row["a3_ms"] / aw * 100
        table[window] = dict(rows=rows, a3_ms=aw, a5_ms=bw, delta_ms=aw - bw)
    for name, window in [
        ("40层之前", "before_layers"),
        ("第0～19层", "layers_0_19"),
        ("第20层", "layer_20"),
        ("第21～39层", "layers_21_39"),
        ("40层之后：输出／采样／草稿", "after_layers"),
        ("完整Device窗口", "full"),
    ]:
        stages.append(dict(label=name, window=window, **{k: table[window][k] for k in ["a3_ms", "a5_ms", "delta_ms"]}))
    gates = []
    host_meta = []
    helpers = []
    proof = []
    for r in a:
        raw = json.loads(
            gzip.decompress(
                (Path("/tmp/dsv41-p1207-20261207/analysis_cache") / f"dp0_step{r['step']}.json.gz").read_bytes()
            )
        )
        ts = raw["tasks"]
        meta = [
            s
            for s in raw["evidence"]["scopes"]
            if "/engram/model_state.py(" in s["name"]
            and s["name"].endswith(": prepare_attn")
            and s["start_ms"] < r["prep"]["host_end_ms"]
        ]
        assert len(meta) == 1
        host_meta.append(meta[0]["end_ms"] - meta[0]["start_ms"])
        helper = [t for t in ts if any(p.endswith(": build_replay_swa_visible_lens") for p in t["parents"])]
        helpers.append(sum(t["end_ms"] - t["start_ms"] for t in helper))
        gates.append(r["cost_evidence"]["gate_resident_ms"] - r["cost_evidence"]["rotation_resident_ms"])
        for t in ts:
            if (
                t["phase"] == "target_layers"
                and t["layer"] in (0, 20, 21)
                and (t["type"] in {"HcPre", "MegaMoe", "SparseFlashMla"} or t["module"] == "MoE-SharedExpert")
            ):
                proof.append(
                    dict(
                        dp=0,
                        step=r["step"],
                        **{
                            k: t.get(k)
                            for k in [
                                "csv_line",
                                "type",
                                "stream",
                                "task",
                                "connection",
                                "phase",
                                "layer",
                                "module",
                                "shape",
                                "dtype",
                                "start_ms",
                                "end_ms",
                                "basis",
                            ]
                        },
                    )
                )
        proof.extend(
            dict(
                dp=0,
                step=r["step"],
                **{
                    k: t.get(k)
                    for k in [
                        "csv_line",
                        "type",
                        "stream",
                        "task",
                        "connection",
                        "phase",
                        "layer",
                        "module",
                        "shape",
                        "dtype",
                        "start_ms",
                        "end_ms",
                        "basis",
                    ]
                },
            )
            for t in ts
            if "engram_host_uva_gather" in t["type"] or "prepare_prefill_inputs_kernel" in t["type"]
        )
    cost = dict(
        lookup_mean_ms=mean(r["lookup"]["union_ms"] for r in a),
        lookup_overlap_ms=mean(r["lookup"]["overlap_other_ms"] for r in a),
        shared_mean_ms=mean(r["cost_evidence"]["shared_resident_ms"] for r in a),
        shared_mega_overlap_ms=mean(r["cost_evidence"]["shared_mega_overlap_ms"] for r in a),
        gate_total_mean_ms=mean(r["cost_evidence"]["gate_resident_ms"] for r in a),
        gate_vector_mean_ms=mean(gates),
        helper_total_mean_ms=mean(helpers),
        repeat_mean_ms=mean(r["cost_evidence"]["repeat_resident_ms"] for r in a),
        repeat_count=21,
        host_prepare_attn_mean_ms=mean(host_meta),
        host_prepare_attn_range_ms=[min(host_meta), max(host_meta)],
    )
    result = dict(
        date="2026-12-07",
        archive=x["archive"],
        actual_capture_date="2026-12-05",
        cohort=[dict(dp=r["dp"], step=r["step"]) for r in a],
        cohort_rule="All six DP0 real executions with B1 and HcPre query 12284 at layers0-20 /128 at layers21-39. No selection by speed.",
        tables=table,
        stages=stages,
        cost_evidence=cost,
        full_range_ms=[
            min(r["windows"]["full"]["wall_ms"] for r in a),
            max(r["windows"]["full"]["wall_ms"] for r in a),
        ],
        median_full_ms=statistics.median(r["windows"]["full"]["wall_ms"] for r in a),
        query_ratio=12284 / 11791,
        coverage=dict(workers=16, real=112, dummy=0, accounted=22),
        runtime_config="Force expert balance confirmed by all 16 DP real call stacks: each has 7x(40+3)=301 calls. Runtime SHA and exact live KV lengths remain unprovided; prior capture force-balance state is unknown.",
        notes=[
            "Same-shape chunks are related observations from one capture, not independent repeated trials.",
            "Query totals are close at layers0-20, but request count, tail rows, KV history, quantization and EP remain different.",
        ],
    )
    (HERE / "report_data.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for filename, rows in [
        ("module_comparison.csv", table["full"]["rows"]),
        ("phase_comparison.csv", stages),
        ("task_proofs.csv", proof),
    ]:
        with (HERE / filename).open("w") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(rows)
    with (HERE / "step_summary.csv").open("w") as f:
        fields = [
            "dp",
            "step",
            "requests",
            "query_front",
            "query_tail",
            "device_ms",
            "target40_ms",
            "first_device_delay_ms",
            "runner_to_last_device_ms",
            "gap_ms",
            "lookup_ms",
        ]
        wr = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        wr.writeheader()
        for r in x["a3"]:
            wr.writerow(
                dict(
                    dp=r["dp"],
                    step=r["step"],
                    requests=r["actual_requests"],
                    query_front=r["hc_query"]["0"][0],
                    query_tail=r["hc_query"]["21"][0],
                    device_ms=r["windows"]["full"]["wall_ms"],
                    target40_ms=r["windows"]["target_layers"]["wall_ms"],
                    first_device_delay_ms=r["first_device_delay_ms"],
                    runner_to_last_device_ms=r["runner_to_last_device_ms"],
                    gap_ms=r["budgets"]["full"]["ms"].get("Task gap", 0),
                    lookup_ms=r["lookup"]["union_ms"],
                )
            )
    print(dict(full=table["full"]["a3_ms"], target=table["target_layers"]["a3_ms"], cost_evidence=cost))


if __name__ == "__main__":
    main()
