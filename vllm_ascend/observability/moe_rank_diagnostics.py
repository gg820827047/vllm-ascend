# SPDX-License-Identifier: Apache-2.0
"""Opt-in host breadcrumbs for MRV2/MoE rank divergence; no device reads."""

import inspect
import json
import os
import socket
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from numbers import Integral, Real

from vllm_ascend import envs

# Context-local state connects nested layer/draft calls to a runner invocation.
# Counters and quotas belong to each runner, not a cross-rank global clock.
_CURRENT = ContextVar("ascend_moe_rank_trace", default=None)
_PROFILE_EVENT_LIMIT = 32


def tensor_spec(value):
    """Read tensor metadata only; never copy values or synchronize a device."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return {"count": len(value), "first": tensor_spec(value[0]) if value else None}
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "stride": list(value.stride()),
    }


def cpu_values(value):
    """Only inspect an already-host-side tensor; device values stay unread."""
    if value is None:
        return None
    if getattr(getattr(value, "device", None), "type", None) != "cpu":
        return {"values": "not_read_on_device", "tensor": tensor_spec(value)}
    return value.tolist()


def _json_scalar(value):
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    # Never fall back to str(tensor), which can fetch device values.
    return {"type": type(value).__name__, "values": "not_read"}


class RankTrace:
    def __init__(self, identity, log, max_events):
        self.identity = identity
        self.log = log
        self.max_events = max_events
        self.counts = {"runtime": 0, "profile": 0}
        self.exec_seq = 0
        self.dummy_seq = 0
        self.forward_seq = 0
        self.call_seq = 0
        self.last_execution = None
        self.identity_emitted = False

    def emit(self, scope, event, **fields):
        budget = "profile" if scope.get("is_profile") else "runtime"
        limit = min(self.max_events, _PROFILE_EVENT_LIMIT) if budget == "profile" else self.max_events
        count = self.counts[budget]
        if count > limit:
            return
        self.counts[budget] += 1
        if count == limit:
            event, fields = "limit_reached", {"budget": budget, "limit": limit}
        if not self.identity_emitted:
            self.identity_emitted = True
            self._write({**self.identity, "schema": 3, "event": "worker_identity"})
        identity = {key: self.identity.get(key) for key in ("host", "pid", "dp_rank", "device")}
        identity.update(
            ep_rank=self.identity.get("ep", {}).get("rank"),
            tp_rank=self.identity.get("tp", {}).get("rank"),
        )
        payload = {
            **identity,
            **scope,
            "event": event,
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            **fields,
        }
        self._write(payload)

    def _write(self, payload):
        payload.setdefault("wall_time_ns", time.time_ns())
        payload.setdefault("monotonic_ns", time.monotonic_ns())
        self.log("[MoERankTrace] %s", json.dumps(payload, separators=(",", ":"), sort_keys=True, default=_json_scalar))


@contextmanager
def _scope(trace, scope, stage, **fields):
    token = _CURRENT.set((trace, scope))
    trace.call_seq += 1
    call = trace.call_seq
    trace.emit(scope, "enter", stage=stage, local_call=call, **fields)
    try:
        yield
    except BaseException as error:
        trace.emit(scope, "exception", stage=stage, local_call=call, error_type=type(error).__name__)
        raise
    else:
        # NPU launches are asynchronous. This is NOT a device completion event.
        trace.emit(scope, "host_return", stage=stage, local_call=call)
    finally:
        _CURRENT.reset(token)


def _group_identity(group):
    return {"rank": group.rank_in_group, "size": group.world_size, "members": list(group.ranks)}


def _runner_trace(runner):
    if not envs.VLLM_ASCEND_MOE_RANK_DEBUG:
        return None
    trace = getattr(runner, "_moe_rank_trace", None)
    if trace is not None:
        return trace
    # Lazy imports keep disabled tracing independent of distributed setup.
    from vllm.distributed import get_dp_group, get_ep_group, get_pp_group, get_tp_group, get_world_group
    from vllm.logger import logger

    vc = runner.vllm_config
    pc = vc.parallel_config
    ac = runner.ascend_config
    engram = getattr(vc, "engram_config", None)
    cache = getattr(vc, "cache_config", None)
    identity = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "device": str(runner.device),
        "world_group_rank": get_world_group().rank,
        "dp_rank": pc.data_parallel_rank,
        "dp_rank_local": pc.data_parallel_rank_local,
        "configured_dp_size": pc.data_parallel_size,
        "configured_tp_size": pc.tensor_parallel_size,
        "configured_pcp_size": getattr(pc, "prefill_context_parallel_size", None),
        "sequence_parallel_moe": getattr(pc, "use_sequence_parallel_moe", None),
        "eplb_enabled": getattr(pc, "enable_eplb", None),
        "swa_bounded_replay": getattr(cache, "swa_bounded_replay", None),
        "prefix_caching": getattr(cache, "enable_prefix_caching", None),
        "engram": {
            key: getattr(engram, key, None) for key in ("cpu_offload", "dp_shared_memory", "embedding_across_dp")
        },
        "dp": _group_identity(get_dp_group()),
        "ep": _group_identity(get_ep_group()),
        "tp": _group_identity(get_tp_group()),
        "pp": _group_identity(get_pp_group()),
        "kv_role": getattr(vc.kv_transfer_config, "kv_role", None),
        "token_budget": vc.scheduler_config.max_num_batched_tokens,
        "async_scheduling": vc.scheduler_config.async_scheduling,
        "enable_fused_mc2_internal": ac.enable_fused_mc2,
        "mega_moe_max_tokens": ac.mega_moe_max_tokens,
        "weight_nz_mode": ac.weight_nz_mode,
        "shared_expert_dp_effective": ac.enable_shared_expert_dp,
        "enforce_eager": vc.model_config.enforce_eager,
        "transport_env": envs._moe_rank_transport_environment(),
    }
    trace = RankTrace(identity, logger.info, envs.VLLM_ASCEND_MOE_RANK_DEBUG_MAX_EVENTS)
    runner._moe_rank_trace = trace
    return trace


def trace_runner(stage):
    """Wrap only enabled MRV2 execution/sampling; retain returns and errors."""

    def decorate(function):
        # The flag is a startup option. Disabled methods stay unwrapped, so
        # graph tracing and normal dispatch see their original callables.
        if not envs.VLLM_ASCEND_MOE_RANK_DEBUG:
            return function
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(self, *args, **kwargs):
            trace = _runner_trace(self)
            if trace is None:
                return function(self, *args, **kwargs)
            if stage in {"execute_model", "dummy_run"}:
                bound = signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                arguments = bound.arguments
            current = _CURRENT.get()
            parent = current[1] if current is not None and current[0] is trace else {}
            if stage == "execute_model":
                plan = arguments["scheduler_output"]
                trace.exec_seq += 1
                scope = {
                    "local_exec": trace.exec_seq,
                    **({"local_dummy": parent["local_dummy"]} if "local_dummy" in parent else {}),
                    "dummy_run": bool(arguments.get("dummy_run", False)),
                    "is_profile": bool(arguments.get("is_profile", False)),
                    "scheduled_tokens": plan.total_num_scheduled_tokens,
                    "scheduled_reqs": len(plan.num_scheduled_tokens),
                    "scheduled_token_counts": list(plan.num_scheduled_tokens.values()),
                }
                # Sampling may launch draft forwards after execute_model returns.
                # Nested dummy executions must not replace their outer identity.
                if current is None:
                    trace.last_execution = scope
                elif parent.get("local_dummy") is not None:
                    # The dummy tail runs after this inner execute returns.
                    # Update diagnostic metadata only, not runner/model state.
                    parent.update(scope)
            elif stage == "dummy_run":
                trace.dummy_seq += 1
                scope = {
                    "local_exec": None,
                    "local_dummy": trace.dummy_seq,
                    "dummy_run": True,
                    "is_profile": bool(arguments.get("is_profile", False)),
                    "dummy_requested_tokens": arguments["num_tokens"],
                    "uniform_decode": bool(arguments.get("uniform_decode", False)),
                }
            else:
                scope = dict(trace.last_execution or {"local_exec": None})
            with _scope(trace, scope, stage):
                return function(self, *args, **kwargs)

        return wrapped

    return decorate


def trace_forward_selection(**fields):
    """Record the MRV2 platform hook; the outer runner scope restores state.

    The platform hook returns an extras dictionary before core installs its
    forward context. Keep only diagnostic state here; never modify that dict.
    """
    current = _CURRENT.get()
    if current is None:
        return
    trace, parent = current
    trace.forward_seq += 1
    scope = {**parent, "local_forward": trace.forward_seq, "is_draft": fields.pop("is_draft")}
    fields["num_tokens_across_dp"] = cpu_values(fields.get("num_tokens_across_dp"))
    _CURRENT.set((trace, scope))
    trace.emit(scope, "forward_selection", **fields)


def trace_event(event, **fields):
    current = _CURRENT.get()
    if current is not None:
        trace, scope = current
        trace.emit(scope, event, **fields)


def trace_moe_stage(stage):
    def decorate(function):
        # The flag is a startup option. Disabled methods stay unwrapped, so
        # graph tracing and normal dispatch see their original callables.
        if not envs.VLLM_ASCEND_MOE_RANK_DEBUG:
            return function
        signature = inspect.signature(function)

        @wraps(function)
        def wrapped(self, *args, **kwargs):
            current = _CURRENT.get()
            if current is None:
                return function(self, *args, **kwargs)
            trace, parent = current
            bound = signature.bind(self, *args, **kwargs)
            arguments = bound.arguments
            payload = arguments.get("fused_experts_input")
            layer = getattr(payload, "layer", None) if payload is not None else self
            scope = {**parent, "layer": getattr(layer, "layer_name", getattr(layer, "prefix", None))}
            fields = {"implementation": type(self).__name__}
            if stage == "draft_propose":
                scope["is_draft"] = True
                batch = arguments["input_batch"]
                fields.update(
                    propose_dummy=bool(arguments.get("dummy_run", False)),
                    num_reqs=batch.num_reqs,
                    num_target_tokens=batch.num_tokens,
                    num_query_per_req=getattr(self, "num_query_per_req", None),
                    has_dp_sync_state=arguments.get("dp_sync_state") is not None,
                )
            if payload is not None:
                fields.update(
                    hidden=tensor_spec(payload.hidden_states),
                    topk_ids=tensor_spec(payload.topk_ids),
                    topk_weights=tensor_spec(payload.topk_weights),
                    quant_type=str(payload.quant.quant_type),
                    mc2_mask=tensor_spec(payload.routing.mc2_mask),
                    has_fused_shared=payload.shared_weights is not None,
                )
            elif "hidden_states" in arguments:
                fields["hidden"] = tensor_spec(arguments["hidden_states"])
            with _scope(trace, scope, stage, **fields):
                return function(self, *args, **kwargs)

        return wrapped

    return decorate
