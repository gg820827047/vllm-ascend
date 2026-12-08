#!/usr/bin/env python3
"""Add the preserved 0.32 baseline to the current additive P module tables."""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.insert(0, str(REPORTS / "dsv41_a3_a5_decode"))
SPEC = importlib.util.spec_from_file_location("upgrade_budget", REPORTS / "dsv41_a3_a5_decode/derive.py")
BUDGET = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUDGET)

GROUPS = [
    ("MoE专家（含共享、分发／合并）", ["MoE-Experts", "MoE-Fused", "MoE-SharedExpert"]),
    ("Attention 核心", ["Attn-Core"]),
    ("Attention 投影", ["Attn-Proj"]),
    ("HC 隐藏状态混合", ["MHC/HC"]),
    ("Indexer 历史筛选", ["Indexer/DSA"]),
    ("Engram 计算", ["Engram"]),
    ("KV 压缩／RoPE／写回", ["KV/RoPE"]),
    ("Norm／量化", ["Norm/Quant"]),
    ("MoE 路由与边界", ["MoE-Gate", "MoE-Boundary/TP"]),
    ("Engram 查表", ["Engram-Lookup"]),
    ("输入与 Attention 元数据", ["Device-Metadata"]),
    ("DSpark 上下文准备／草稿", ["Draft-Context", "DSpark-Draft"]),
    ("主模型输出与采样", ["Sampling/Head"]),
    ("Embedding", ["Embedding"]),
    ("其他布局与零散计算", ["Layout/Boundary", "MoE-RoutedExpert", "MoE-Dispatch/Combine", "Unresolved"]),
    ("跨模块重叠（只计一次）", ["Cross-module overlap"]),
    ("本 step 任务未覆盖间隔", ["Task gap"]),
]
PHASES = [
    ("40层之前", "before_layers"),
    ("第0～19层", "layers_0_19"),
    ("第20～39层", "layers_20_39"),
    ("40层之后", "after_layers"),
    ("完整 Device 窗口", "full"),
    ("第20层", "layer_20"),
    ("第21～39层", "layers_21_39"),
    ("40层合计", "target_layers"),
]


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def mean(values):
    return statistics.mean(values)


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def is_shared(task):
    return any("/shared_experts.py" in parent for parent in task["parents"])


def recalculate_old(record):
    """Move the entire standalone shared branch, including its quantization.

    The original module row excluded DynamicQuant, which was assigned to Norm.
    Relabel each task before partitioning time; never add overlapping rows.
    """
    path = Path(f"/tmp/dsv41-p1207-20261207/analysis_cache/dp0_step{record['step']}.json.gz")
    rows = read(path)["tasks"]
    shared_types = {}
    for task in rows:
        task["s"] = round(float(task["start_ms"]) * 1e6)
        task["e"] = round(float(task["end_ms"]) * 1e6)
        if "engram_host_uva_gather_dequant" in task["type"]:
            task["module"] = "Engram-Lookup"
        elif task["phase"].startswith("draft_"):
            task["module"] = "DSpark-Draft"
        elif task["phase"] == "target_sampling":
            task["module"] = "Sampling/Head"
        elif task["phase"] == "target_layers" and (task["type"] == "MegaMoe" or is_shared(task)):
            task["module"] = "MoE-Experts"
            if is_shared(task):
                shared_types[task["type"]] = shared_types.get(task["type"], 0) + 1
    windows = {}
    for name, window in record["windows"].items():
        value = BUDGET.wall_budget(rows, window["start_ns"], window["end_ns"])
        assert abs(sum(value["ms"].values()) - window["wall_ms"]) < 1e-6
        windows[name] = dict(wall_ms=window["wall_ms"], ms=value["ms"])
    return dict(
        dp=0,
        step=record["step"],
        windows=windows,
        shared_task_types=shared_types,
        cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def aggregate(cohort, window, keys):
    return mean(sum(record["windows"][window]["ms"].get(key, 0) for key in keys) for record in cohort)


def main():
    """Preserve displayed cohorts and export a separate same-DP sensitivity view."""
    old_source = read(REPORTS / "dsv41_a3_a5_prefill_1207/analysis.json")
    new_source = read(HERE / "analysis.json.gz")
    old_selection = [
        record
        for record in old_source["a3"]
        if record["dp"] == 0
        and record["actual_requests"] == 1
        and record["hc_query"]["0"] == [12284]
        and record["hc_query"]["21"] == [128]
    ]
    old = [recalculate_old(record) for record in old_selection]
    new = [
        record
        for worker in new_source["a3"]
        for record in worker["steps"]
        if record["requests"] == 1 and record["hc_query"]["0"] == [12288, 12288]
    ]
    a5 = new_source["a5"]
    assert len(old) == 6 and len(new) == 159
    tables = {}
    phases = []
    for label, window in PHASES:
        old_wall = mean(record["windows"][window]["wall_ms"] for record in old)
        new_wall = mean(record["windows"][window]["wall_ms"] for record in new)
        a5_wall = a5["windows"][window]["wall_ms"]
        phases.append(
            dict(
                label=label,
                window=window,
                a3_032_ms=old_wall,
                a3_034_ms=new_wall,
                change_ms=new_wall - old_wall,
                a5_ms=a5_wall,
            )
        )
        rows = []
        for title, keys in GROUPS:
            before = aggregate(old, window, keys)
            after = aggregate(new, window, keys)
            reference = sum(a5["budgets"][window]["ms"].get(key, 0) for key in keys)
            rows.append(
                dict(module=title, a3_032_ms=before, a3_034_ms=after, change_ms=after - before, a5_ms=reference)
            )
        for field, total in [("a3_032_ms", old_wall), ("a3_034_ms", new_wall), ("a5_ms", a5_wall)]:
            assert abs(sum(row[field] for row in rows) - total) < 1e-6
        assert abs(sum(row["change_ms"] for row in rows) - (new_wall - old_wall)) < 1e-6
        tables[window] = rows
    new_dp0 = [record for record in new if record["dp"] == 0]
    old_without_long_stop = [record for record in old if record["step"] != 3]
    sensitivity = []
    for label, cohort in [
        ("旧DP0六步", old),
        ("旧DP0五步（不含step3长停留）", old_without_long_stop),
        ("新DP0四步", new_dp0),
    ]:
        sensitivity.append(
            dict(
                label=label,
                count=len(cohort),
                front20_ms=mean(r["windows"]["layers_0_19"]["wall_ms"] for r in cohort),
                moe_experts_ms=aggregate(cohort, "layers_0_19", GROUPS[0][1]),
                moe_with_routing_ms=aggregate(cohort, "layers_0_19", GROUPS[0][1] + GROUPS[8][1]),
            )
        )
    result = dict(
        schema="dsv41-p-upgrade/1",
        old_selection="DP0 steps0,1,3,4,5,6; B1; Q12284->128; all retained",
        new_selection="32DP, 159 B1 steps; Q12288->128; unchanged from existing 0.34 table",
        old_windows=old,
        phases=phases,
        tables=tables,
        same_dp_sensitivity=sensitivity,
        old_analysis_sha256=hashlib.sha256(
            (REPORTS / "dsv41_a3_a5_prefill_1207/analysis.json").read_bytes()
        ).hexdigest(),
        shared_quantization_in_experts=True,
        measured_change_isolated_to_mode3=False,
        notes=[
            "0.32:CANN9.2.1;0.34:CANN9.3.0.P257; both DP32/TP1/EP32.",
            "Layer20 Q changed from12284 to128; tail and draft work differ.",
            "The main table preserves the previous cohorts; "
            "changes are observed cross-capture differences, not isolated fusion gains.",
        ],
    )
    (HERE / "upgrade_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    save_csv(HERE / "upgrade_phase_comparison.csv", phases)
    save_csv(
        HERE / "upgrade_module_comparison.csv",
        [dict(window=window, **row) for window, rows in tables.items() for row in rows],
    )
    print("Derived 0.32 -> 0.34 changes for", len(tables), "windows and", len(GROUPS), "modules")


if __name__ == "__main__":
    main()
