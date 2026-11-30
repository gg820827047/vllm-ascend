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
cannot represent device graph replays. This flag wraps MRV2 execution and
sampling only; when disabled at import time the decorated methods remain their
original callables. Disable it and restart for performance measurements.

Run one controlled request and retain both complete P logs, from startup through
the first error. Do not only retain rank 0 or the last runtime kernel dump.

```bash
grep -F '[MoERankTrace]' prefill.log > prefill.moe-ranks.log
```

Logs contain rank topology, shapes, dtypes, strides, scalar configuration and
an allowlisted network/feature environment snapshot. Prompt text, request IDs,
token IDs, routing tensor contents and device tensor values are not read.
There is no added device synchronization, barrier, collective, or device event.
Logging and CPU metadata formatting can perturb host timing.

## Read a trace

| Fields / event | Interpretation |
| --- | --- |
| `host`, `pid`, `dp_rank`, `dp_rank_local`, `device` | Worker identity; preserve host and PID to distinguish nodes/restarts. |
| `dp`, `ep`, `tp`, `pp` | Runtime group rank, size and global member list. `world_group_rank` is within the model world and is not necessarily an across-DP global rank. |
| `configured_dp_size`, `configured_tp_size`, `token_budget`, `kv_role` | Parsed configuration, independent of runtime group membership. |
| `transport_env` | Read-only IP/NIC/port/resource snapshot. Exported experimental flags are not proof that this source version consumes them. |
| `local_exec`, `local_forward`, `local_call` | Local ordering aids, not common step IDs across ranks or machines. |
| `stage=execute_model`, `event=enter` | Runner entry, with scheduled token/request counts and `dummy_run` / `is_profile`. Dummy work has no real request even when padded device inputs have rows. |
| `stage=sample_tokens` | Sampling boundary; also covers draft work launched after the main execute call returns. |
| `stage=forward_context`, `event=enter` | Selected `comm_method`, `use_mega_moe`, main/draft flag, local/actual/padded tokens and existing DP token vector. A non-CPU vector is described, never copied to CPU. |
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
