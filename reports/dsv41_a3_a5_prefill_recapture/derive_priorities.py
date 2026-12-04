#!/usr/bin/env python3
"""Derive cross-capture P priorities from captured scopes and device tasks."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_gzip(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(evidence):
    phase = next(p for p in evidence["phases"] if p["id"] == "worker_prepare")
    sync = next((s for s in evidence["scopes"] if "/gpu/dp_utils.py(" in s["name"]), None)
    attn = next((s for s in evidence["scopes"] if "/engram/model_state.py(" in s["name"]), None)
    return dict(
        host_prepare_ms=phase["host_wall_ms"],
        device_tasks=phase["device"]["count"],
        device_kernel_union_ms=phase["device"]["kernel_union_ms"],
        device_comm_only_ms=phase["device"]["comm_only_ms"],
        dp_sync_ms=sync["end_ms"] - sync["start_ms"] if sync else None,
        prepare_attn_ms=attn["end_ms"] - attn["start_ms"] if attn else None,
        repeat_interleave=next(o for o in phase["operators"] if o["type"] == "RepeatInterleave"),
    )


def source_snapshot(root, repo, relative, start, end):
    path = root / repo / relative
    lines = path.read_text().splitlines()
    return dict(
        repo=repo,
        path=relative,
        revision=subprocess.check_output(["git", "-C", str(root / repo), "rev-parse", "HEAD"], text=True).strip(),
        file_sha256=digest(path),
        start=start,
        end=end,
        snippet="\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1)),
        identity="当前指定目录源码；不是采集镜像的精确SHA",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, default=Path("/home/gengc/code/open_source/vllm"))
    args = parser.parse_args()
    prior = HERE.parent / "dsv41_a3_a5_prefill/device_module_comparison/analysis.json.gz"
    old = load_gzip(prior)["samples"]
    current = json.loads((HERE / "analysis.json").read_text())
    rows, starts, ends = [], [], []
    for sample in current["a3"]:
        path = args.raw / "analysis_cache" / f"dp{sample['dp']}_contexts.json.gz"
        payload = load_gzip(path)
        evidence = payload["evidence"]
        row = dict(dp=sample["dp"], cache_sha256=digest(path), **summarize(evidence))
        row["mega_resident_ms"] = sum(o["sum_ms"] for o in sample["operators"] if o["module"] == "MoE-Fused")
        row["shared_resident_ms"] = sum(o["sum_ms"] for o in sample["operators"] if o["module"] == "MoE-SharedExpert")
        repeats = [t for t in payload["tasks"] if t["phase"] == "worker_prepare" and t["type"] == "RepeatInterleave"]
        row["replay_visible_lens_calls"] = sum(
            any("build_replay_swa_visible_lens" in p for p in t["parents"]) for t in repeats
        )
        row["repeat_normal_metadata"] = sum(
            not any("decoder_replay_state.py" in p for p in t["parents"]) for t in repeats
        )
        row["repeat_compact_replay"] = len(repeats) - row["repeat_normal_metadata"]
        assert row["replay_visible_lens_calls"] == 42
        assert row["repeat_normal_metadata"] == row["repeat_compact_replay"] == 21
        sync = next(s for s in evidence["scopes"] if "/gpu/dp_utils.py(" in s["name"])
        starts.append(evidence["worker_entry_epoch_ns"] + round(sync["start_ms"] * 1e6))
        ends.append(evidence["worker_entry_epoch_ns"] + round(sync["end_ms"] * 1e6))
        rows.append(row)
    stats = {}
    for key in (
        "host_prepare_ms",
        "device_tasks",
        "device_kernel_union_ms",
        "dp_sync_ms",
        "prepare_attn_ms",
        "mega_resident_ms",
        "shared_resident_ms",
    ):
        values = [r[key] for r in rows]
        stats[key] = dict(minimum=min(values), mean=sum(values) / len(values), maximum=max(values))
    baselines = {}
    for label, sample in old.items():
        baseline = dict(metadata=sample["metadata"], **summarize(sample["timing"]))
        repeats = [t for t in sample["tasks"] if t["phase"] == "worker_prepare" and t["type"] == "RepeatInterleave"]
        baseline["repeat_normal_metadata"] = sum(
            any("build_replay_swa_visible_lens" in p for p in t["parents"])
            and not any("decoder_replay_state.py" in p for p in t["parents"])
            for t in repeats
        )
        baseline["repeat_compact_replay"] = sum(
            any("decoder_replay_state.py" in p for p in t["parents"]) for t in repeats
        )
        for name, module in (("mega_resident_ms", "MoE-Fused"), ("shared_resident_ms", "MoE-SharedExpert")):
            baseline[name] = sample["summary"]["primary"]["modules"][module]["resident_us"] / 1000
        baselines[label] = baseline
    root = args.code_root
    result = dict(
        date="2026-12-04",
        scope="P.rar旧真实执行、本轮10_p.tar.gz的16个相关真实step、既有A5 DP0；中间纯dummy包排除",
        timing=(
            "Host阶段含等待；device_kernel_union_ms为kernel并集，不含独立HCCL；二者重叠不能相加。"
            "Mega/shared为任务驻留和，不是完整MoE墙钟。"
        ),
        comparability="shape、KV历史、EP/TP、精度与采集开销不同，仅定位共性和结构差异，不计算速度比或可回收收益",
        provenance=dict(prior_ledger_sha256=digest(prior), current_analysis_sha256=digest(HERE / "analysis.json")),
        old_a3=baselines["A3"],
        a5=baselines["A5"],
        current_a3=dict(
            workers=rows,
            stats=stats,
            same_node_sync_entry_spread_ms=(max(starts) - min(starts)) / 1e6,
            same_node_sync_exit_spread_ms=(max(ends) - min(ends)) / 1e6,
        ),
        current_sources=[
            source_snapshot(root, "vllm-ascend", "vllm_ascend/ops/fused_moe/fused_moe.py", 494, 519),
            source_snapshot(root, "vllm-ascend", "vllm_ascend/ops/fused_moe/moe_comm_method.py", 338, 345),
        ],
        captured_replay_helper_in_current_source="build_replay_swa_visible_lens"
        in (root / "vllm-ascend/vllm_ascend/attention/dsa_v41.py").read_text(),
    )
    (HERE / "priority_evidence.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                workers=len(rows),
                stats=stats,
                current_code_replay_helper=result["captured_replay_helper_in_current_source"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
