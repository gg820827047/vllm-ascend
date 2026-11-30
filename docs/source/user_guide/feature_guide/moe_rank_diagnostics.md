# MRV2 MoE rank diagnostics

These opt-in host breadcrumbs help investigate a first-request hang after a
DP/TP/EP topology change. They cover active and idle dummy executions, selected
MoE backends, target/draft layers, symmetric-buffer allocation, and MegaMoE
submission. They do not change routing, padding, collectives, or buffer sizes.

## Enable on every P rank

This diagnostic branch is based on CANN snapshot `36b73a9c4`, including the
previous scheduler-admission diagnostics. Use the same source on both P nodes.
The hooks are in vllm-ascend Python source; no paired core patch or custom-kernel
recompilation is required for these MoE logs. Restart every affected service
process after updating its installed source. An editable install uses that
source directly; an installed wheel must be rebuilt/reinstalled or replaced.

Set these before the first vllm-ascend import in every P launcher/template:

```bash
export VLLM_ASCEND_MOE_RANK_DEBUG=1
export VLLM_ASCEND_MOE_RANK_DEBUG_MAX_EVENTS=4096
export PYTHONUNBUFFERED=1
```

Use `--enforce-eager`, as in the reported incident. Per-layer host breadcrumbs
cannot represent device graph replays. This flag wraps MRV2 execution, sampling,
dummy runs and DSpark proposal; when disabled at import time the decorated methods remain their
original callables. Disable it and restart for performance measurements.

Run one controlled request and retain both complete P logs, from startup through
the first error. Do not only retain rank 0 or the last runtime kernel dump.

```bash
grep -F '[MoERankTrace]' prefill.log > prefill.moe-ranks.log
```

The current schema (3) emits `worker_identity` once per runner, containing the full
configuration and group membership. Following records carry only short worker
identity and event fields. The collector below also accepts the older verbose
schema, so existing logs can be analyzed without restarting a service.

```bash
# Put both P logs on the same analysis host. No vLLM/NPU imports are needed.
python tools/diagnostics/summarize_moe_rank_trace.py p0.log p1.log --expected-ep 32

# Restrict to the reproduction window, preserving earlier identity headers.
python tools/diagnostics/summarize_moe_rank_trace.py p0.log p1.log \
    --expected-ep 32 --since '2026-11-30T11:24:50+00:00'

# A corresponding layer, or JSON with the detailed per-worker counters.
python tools/diagnostics/summarize_moe_rank_trace.py p0.log p1.log \
    --layer language_model.model.layers.22.mlp.experts --expected-ep 32
python tools/diagnostics/summarize_moe_rank_trace.py p0.log p1.log --json > ranks.json
```

The short table lists one row per host/PID, with EP/DP/TP ranks, dummy/real and
target/draft labels, MoE-layer and Mega-apply entries, kernel submissions and
host returns, draft proposal entries, last layer and last host event. Layer and
latest-event execution IDs are shown separately: `layers.39@2 /
execute_model:enter@3` means the layer belongs to execution 2, while the latest
event belongs to execution 3. It does not locate a hang at layer 39.
Counts span the selected logs/time
window, not a verified common collective round. Missing members from one P log
are expected when the other P log is not supplied. A limit marker, malformed
JSON, process restart, or partial log limits coverage. Do not concatenate copied
terminal snippets as a substitute for the original JSON log lines.

The example timestamp uses UTC: the supplied `wall_time_ns=1796037895846172185`
corresponds to `2026-11-30T11:24:55.846172+00:00` (19:24:55 in Shanghai).
Use the timestamp in the JSON record to verify the timezone before filtering.

An earlier probe version recorded forward selection only at the legacy runner
context entry. MRV2 actually invokes `NPUPlatform.set_additional_forward_context`;
the new hook records that production path and preserves its returned extras.
Old records without `is_draft` stay labeled `unknown`; the collector does not
infer target/draft from a layer name.

Probes before schema 3 also missed the idle-rank draft tail: core `_dummy_run()`
calls `execute_model(..., dummy_run=True)` and then calls the speculator's
`propose()` **after that inner execute call has returned**. Schema 3 wraps the
outer `_dummy_run()` too, so both the target and subsequent dummy draft are
observed. It adds an explicit `draft_propose` boundary on real and dummy paths.
For older recordings the `Draft` count displays `?`, meaning unknown, not zero.
Updating the collector can improve an old recording's presentation but cannot
recover missing events; updating both P services and restarting is needed for
the new coverage.

Logs contain rank topology, shapes, dtypes, strides, scalar configuration and
an allowlisted network/feature environment snapshot. Prompt text, request IDs,
token IDs, routing tensor contents and device tensor values are not read.
There is no added device synchronization, barrier, collective, or device event.
Logging and CPU metadata formatting can perturb host timing.

## Read a trace

| Fields / event | Interpretation |
| --- | --- |
| `host`, `pid`, `dp_rank`, `ep_rank`, `tp_rank`, `device` | Short worker identity. Full `dp_rank_local`, group membership and configuration appear in the one-time identity record. Preserve host/PID to distinguish nodes/restarts. |
| `dp`, `ep`, `tp`, `pp` | Runtime group rank, size and global member list. `world_group_rank` is within the model world and is not necessarily an across-DP global rank. |
| `configured_dp_size`, `configured_tp_size`, `token_budget`, `kv_role` | Parsed configuration, independent of runtime group membership. |
| `transport_env` | Read-only IP/NIC/port/resource snapshot. Exported experimental flags are not proof that this source version consumes them. |
| `local_exec`, `local_dummy`, `local_forward`, `local_call` | Local ordering aids, not common step IDs across ranks or machines. `local_dummy` connects the outer dummy run, nested target execute and later draft. |
| `stage=execute_model`, `event=enter` | Runner entry, with scheduled token/request counts and `dummy_run` / `is_profile`. Dummy work has no real request even when padded device inputs have rows. |
| `stage=sample_tokens` | Sampling boundary; also covers draft work launched after the main execute call returns. |
| `stage=dummy_run` | Outer idle/capture execution, including the draft proposal after the nested target execute returns. `dummy_requested_tokens` describes its requested synthetic shape. |
| `stage=draft_propose` | DSpark proposal entry/return/exception, with `propose_dummy`, request/target-token counts and whether a DP synchronization state was supplied. Entry is not proof that a draft device kernel ran. |
| `event=forward_selection` | Selected `comm_method`, `use_mega_moe`, main/draft flag, local/actual/padded tokens and existing DP token vector. A non-CPU vector is described, never copied to CPU. |
| `stage=moe_layer`, `event=enter` | Layer entry before shared/routed work; includes input tensor metadata. |
| `stage=routed_experts`, `event=enter` | Actual routed pipeline implementation, including non-Mega fallbacks, after input preparation. |
| `stage=mega_apply`, `event=enter` | CANN MegaMoE path, routed input/top-k shapes, quantization and active-mask metadata. |
| `stage=mega_buffer_init` / `mega_buffer_parameters` | Before allocation and exact expert/capacity/hidden/top-k/quant arguments. Compare the complete EP group for a corresponding model/layer, not only `ep_world`. |
| `event=mega_kernel_enter` | Immediately before calling MegaMoE; includes weight/scale list lengths and first tensor metadata. Tensor contents and native NPU storage formats are not inspected. |
| `host_return` / `mega_kernel_host_return` | Python call returned; queued NPU work may still be running or fail later. This is not device completion. |
| `exception` | Python exception type before propagation; the original exception is preserved. |
| `limit_reached` | Log coverage is truncated. Increase the budget or reproduce with fewer requests. Startup marked `is_profile` has a separate budget of at most 32 events. |

Compare corresponding target/draft and layer occurrences using local order,
the DP token vector, topology, and wall-clock timestamps after checking clock
alignment. Do not match two ranks by `local_exec=1` alone. A request belongs to
one DP, while all ranks in its EP collective may need matching dummy work.
Missing or unreturned host entries narrow the investigation; they do not alone
prove a particular device kernel is hung or that every rank reached a common
collective round.

## Incident: 1P1D to 2P2D, P DP32 x TP1

The supplied startup logs establish one DP32 configuration and EP0 through EP31
participating in startup symmetric-buffer creation. Each DP's executor
`world_size=1` is expected for TP1. `global_bs=0` selects the dynamic/mask path;
it is not the number of request tokens. Startup participation does not prove
that the first request's idle ranks execute matching target/draft MoE calls.
The device error names MegaMoE on PID323046, identified by the startup log as
DP31/EP31. This is a failing participant, not proof that rank31 caused the fault.

The following checks/experiments remain separate:

| Check / single-variable experiment | Reason / expected observation |
| --- | --- |
| Compare all P runtime DP/EP members and token vectors | Confirm the reported DP32/EP32 configuration remains consistent in the failing round. Verify both hosts' NIC/IP selection; the second host's local MQ chose `7.150.6.80`, which alone is not a network error. |
| Compare buffer parameters on all EP ranks | Capacity, top-k, expert count, hidden/intermediate dimensions and quant settings must agree where the operator requires it. Startup logs previously printed only a subset. |
| Turn off DSpark only, preserving the other failing settings | Distinguish target-only execution from target/draft or idle-rank draft divergence. |
| In a separate run, change `enable_fused_mc2` from 2 to 0 | Isolate the fused/MegaMoE path from a fallback backend. This is a diagnostic experiment, not a proposed performance fix. |
| In another run, restore `weight_nz_mode=1` | The old omitted value resolved to 1; the new value 2 changes layout conversion policy. Do not assume all MegaMoE weights changed; inspect the actual path. |
| Check effective shared-expert settings | TP1 automatically makes `enable_shared_expert_dp` false in this CANN baseline, even if the input config says true. |
| Compare resolved Engram configs and memory | The new template omits explicit Engram settings. Core may auto-resolve them; omission is not evidence of disabling Engram. |
| If a local experimental flag has a real consumer, toggle it individually | Private-circle/tail-window/indexer flags were added together; no readers for these exact three names were found in this diagnostic branch's base. |
| If profiling was started, repeat with it inactive | `with_stack`/memory options have overhead during collection; configuration alone does not prove the profiler was active. |
| Repeat with Store removed, separately | Keep topology, request and model settings fixed; a failing P-side MoE kernel is not itself proof that Mooncake KV transfer failed. |

The old budget 32768 with TP2 and new budget 12288 with TP1 produce different
per-rank capacities. In this baseline the A3 MegaMoE MC2 capacity caps at 16384
per TP rank; new 12288 is below that cap. This alone does not establish buffer
receive capacity or kernel support for every shape. Do not blindly raise
`mega_moe_max_tokens` or timeouts before collecting the actual parameters.

Both supplied runtime argument logs show the same parsed additional-config
keys, without the pasted nested compilation object. Missing shell continuation
characters, a Chinese comma and incorrectly nested keys in the pasted script
must be fixed in a saved script, but do not describe this successfully parsed
runtime. `ASCEND_LOCAL_COMM_RES=1.3` is also used in official deployment examples;
it is not, by itself, an invalid setting.

## Later sample: DP16 x TP2, EP32

The supplied 11:24:55 excerpt is a different configuration: DP16 x TP2 (EP32),
`weight_nz_mode=1`, `HCCL_BUFFSIZE=4096`, and effective shared-expert DP enabled.
DP2/DP5/DP7 show dummy work; DP5/EP11 reaches `mega_apply` for layer22. This
rules out "none of these idle ranks enters MoE" for those observations only.
It does not establish all 32 ranks' participation in one common kernel round.
`scheduled_reqs=1` and six tokens in a dummy plan are synthetic inputs, not a
new real request. Different layers printed near the same wall time can reflect
asynchronous host submission and are not proof of mismatched collective order.
The observed six input rows becoming 17 routed rows must be checked against that
forward's DP maximum, padding, and TP splitting; it is not alone an overflow.

The subsequent two-log summary contains every EP rank. All 32 workers recorded
40 Mega-apply entries, 40 kernel-call entries and 40 host returns in the supplied
window. DP0's two workers additionally recorded three MTP MoE-layer entries;
the idle workers recorded 40 MoE-layer entries. This rules out a complete absence
of main MoE host submissions on those idle workers in this window. It does not
prove matching collective rounds or completion of the 40 NPU tasks.

Those recordings predate schema 3 (and have `model=unknown`). The 43-versus-40
MoE-layer difference therefore cannot prove that idle workers skipped the draft:
their post-execute draft tail was outside the original probe. Likewise, an
`execute_model:exception` next to `layers.39` is not necessarily an exception in
that layer; it can be a later call reporting an earlier asynchronous NPU fault.
Inspect the first Python traceback and CANN/HCCL error from this specific run,
alongside the execution/forward IDs, before locating the failing operation.

Changing DP32 x TP1 to DP16 x TP2 while retaining cross-host EP32 did not remove
the reported failure. TP1 alone is therefore insufficient to explain it. EP32
across hosts, the fused backend and DSpark remain shared conditions, not proven
causes. The next controlled experiment is to remove `--speculative-config` on
**every P rank**, leaving DP16 x TP2 / EP32 and the remaining P settings fixed.
Use a compatible target-only D/test setup if required; do not mix incompatible
PD speculation settings. If the failure persists without DSpark, investigate
the target path and separately test the fused backend. If it disappears,
compare real/dummy draft selection and synchronization using schema 3 before
claiming a draft implementation defect.
