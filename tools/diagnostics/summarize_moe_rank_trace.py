#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize old/full and compact MoERankTrace logs without importing vLLM."""

import argparse
import json
from datetime import datetime
from pathlib import Path

MARKER = "[MoERankTrace]"


def summarize(paths, expected_ep=None, since_ns=None, layer=None):
    workers = {}
    malformed = 0
    identities = {}
    decoder = json.JSONDecoder()
    for path in paths:
        with Path(path).open(errors="replace") as source:
            for line in source:
                if MARKER not in line:
                    continue
                try:
                    record, _ = decoder.raw_decode(line.split(MARKER, 1)[1].lstrip())
                    if not isinstance(record, dict):
                        raise ValueError("expected JSON object")
                except (ValueError, json.JSONDecodeError):
                    malformed += 1
                    continue
                key = (record.get("host"), record.get("pid"))
                identity = identities.setdefault(key, {})
                if "ep" in record:
                    identity.update(record)
                if record.get("event") == "worker_identity" or record.get("is_profile"):
                    continue
                if since_ns is not None and record.get("wall_time_ns", 0) < since_ns:
                    continue
                if layer is not None and record.get("layer") != layer:
                    continue
                row = workers.setdefault(
                    key,
                    {
                        "host": key[0],
                        "pid": key[1],
                        "counts": {},
                        "modes": set(),
                        "models": set(),
                        "last_layer": None,
                        "last_event": None,
                        "log_capped": False,
                    },
                )
                event, stage = record.get("event"), record.get("stage")
                if stage == "execute_model" and event == "enter":
                    count = "runner_entries"
                elif stage == "draft_propose" and event == "enter":
                    count = "draft_propose_entries"
                elif stage == "moe_layer" and event == "enter":
                    count = "moe_layer_entries"
                elif stage == "mega_apply" and event == "enter":
                    count = "mega_apply_entries"
                elif event in ("mega_kernel_enter", "mega_kernel_host_return"):
                    count = event
                else:
                    count = None
                if count is not None:
                    row["counts"][count] = row["counts"].get(count, 0) + 1
                row["log_capped"] |= event == "limit_reached"
                if "dummy_run" in record:
                    row["modes"].add("dummy" if record["dummy_run"] else "real")
                if "is_draft" in record:
                    row["models"].add("draft" if record["is_draft"] else "target")
                if record.get("layer") is not None:
                    row["last_layer"] = record["layer"]
                    row["last_layer_exec"] = record.get("local_exec")
                    row["last_layer_forward"] = record.get("local_forward")
                row["last_event"] = {
                    k: record.get(k)
                    for k in (
                        "event",
                        "stage",
                        "wall_time_ns",
                        "local_exec",
                        "local_forward",
                        "local_call",
                        "local_dummy",
                        "error_type",
                    )
                }
                # Compact records identify the worker; the header owns config.
                row["dp_rank"] = record.get("dp_rank", identity.get("dp_rank"))
                row["ep_rank"] = record.get("ep_rank", identity.get("ep", {}).get("rank"))
                row["tp_rank"] = record.get("tp_rank", identity.get("tp", {}).get("rank"))
    topology = set()
    for key, row in workers.items():
        identity = identities.get(key, {})
        row["modes"] = sorted(row["modes"])
        row["models"] = sorted(row["models"]) or ["unknown"]
        row["dummy_tail_covered"] = identity.get("schema", 0) >= 3
        row["topology"] = {
            "dp": identity.get("configured_dp_size"),
            "tp": identity.get("configured_tp_size"),
            "ep": identity.get("ep", {}).get("size"),
        }
        topology.add(tuple(row["topology"].values()))
    sizes = {t[2] for t in topology if isinstance(t[2], int)}
    if expected_ep is None and len(sizes) == 1:
        expected_ep = sizes.pop()
    observed = {r["ep_rank"] for r in workers.values() if isinstance(r.get("ep_rank"), int)}
    missing = sorted(set(range(expected_ep)) - observed) if expected_ep is not None else None
    return {
        "workers": sorted(
            workers.values(),
            key=lambda r: (r.get("ep_rank") is None, r.get("ep_rank") or 0, str(r["host"]), str(r["pid"])),
        ),
        "topologies": [dict(zip(("dp", "tp", "ep"), t)) for t in sorted(topology, key=str)],
        "expected_ep": expected_ep,
        "observed_ep_ranks": sorted(observed),
        "missing_ep_ranks": missing,
        "malformed_lines": malformed,
        "limit": (
            "Counts and last host events do not establish matching collective rounds or device completion. "
            "Supply all P logs; do not align ranks by local counters alone."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--expected-ep", type=int)
    parser.add_argument("--since", help="ISO timestamp with timezone, e.g. 2026-11-30T11:24:50+00:00")
    parser.add_argument("--layer", help="Exact layer name; restrict table to that layer")
    parser.add_argument("--json", action="store_true", help="Output detailed JSON instead of the short table")
    args = parser.parse_args()
    since_ns = None
    if args.since:
        value = datetime.fromisoformat(args.since)
        if value.tzinfo is None:
            parser.error("--since must include a timezone offset")
        since_ns = int(value.timestamp() * 1_000_000_000)
    result = summarize(args.logs, args.expected_ep, since_ns, args.layer)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    print("Topology:", json.dumps(result["topologies"]))
    print("Missing EP ranks in supplied logs/selected window:", result["missing_ep_ranks"])
    print("Malformed trace lines:", result["malformed_lines"])
    print("EP  DP TP modes       model          MoE Apply Kernel HostRet Draft last-layer@exec / last-event@exec")
    for row in result["workers"]:
        c = row["counts"]
        layer = (row["last_layer"] or "-").replace("language_model.model.", "")
        last = row["last_event"]
        counts = [
            c.get(k, 0)
            for k in ("moe_layer_entries", "mega_apply_entries", "mega_kernel_enter", "mega_kernel_host_return")
        ]
        draft_count = c.get("draft_propose_entries", 0) if row["dummy_tail_covered"] else "?"
        print(
            f"{row.get('ep_rank')!s:>2} {row.get('dp_rank')!s:>3} {row.get('tp_rank')!s:>2} "
            f"{','.join(row['modes']):11} {','.join(row['models']):13} "
            f"{' '.join(f'{n:>4}' for n in counts)} {str(draft_count):>5} "
            f"{layer}@{row.get('last_layer_exec')} / {last['stage']}:{last['event']}@{last['local_exec']} "
            f"{last.get('error_type') or ''} "
            f"{row['host']} pid={row['pid']}{' [CAPPED]' if row['log_capped'] else ''}"
        )
    if any(not row["dummy_tail_covered"] and "dummy" in row["modes"] for row in result["workers"]):
        print("WARNING: older probes did not cover the dummy-run draft tail. Draft '?' is unknown, not zero.")
    print(result["limit"])


if __name__ == "__main__":
    main()
