# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for passive MoE breadcrumbs, including idle/draft scopes."""

import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


envs = load_source("moe_rank_envs_cpu", "vllm_ascend/envs.py")
with patch.dict(sys.modules, {"vllm_ascend": SimpleNamespace(envs=envs)}):
    diagnostics = load_source("moe_rank_diagnostics_cpu", "vllm_ascend/observability/moe_rank_diagnostics.py")


class MetadataOnlyTensor:
    shape = (2, 5120)
    dtype = "bf16"

    def __init__(self, device="npu"):
        self.device = SimpleNamespace(type=device)

    def stride(self):
        return (5120, 1)

    def tolist(self):
        if self.device.type != "cpu":
            raise AssertionError("device read")
        return [12288, 0]

    def __str__(self):
        raise AssertionError("tensor formatting can synchronize")

    item = cpu = numpy = __str__


class TestMoERankDiagnostics(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"VLLM_ASCEND_MOE_RANK_DEBUG": "1"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.rows = []
        self.trace = diagnostics.RankTrace({"dp_rank": 0}, self.capture, 100)
        self.runner = SimpleNamespace(_moe_rank_trace=self.trace)

    def capture(self, template, payload):
        self.assertEqual(template, "[MoERankTrace] %s")
        self.rows.append(json.loads(payload))

    def plan(self, tokens=0):
        return SimpleNamespace(total_num_scheduled_tokens=tokens, num_scheduled_tokens={"r": tokens} if tokens else {})

    def test_disabled_decorators_preserve_original_callable(self):
        def original(self, scheduler_output):
            return scheduler_output

        with patch.dict(os.environ, {"VLLM_ASCEND_MOE_RANK_DEBUG": "0"}):
            self.assertIs(diagnostics.trace_runner("execute_model")(original), original)
            self.assertIs(diagnostics.trace_moe_stage("moe_layer")(original), original)
        self.assertEqual(self.rows, [])

    def test_active_and_idle_ranks_can_enter_same_selected_backend(self):
        @diagnostics.trace_runner("execute_model")
        def execute(self, scheduler_output, dummy_run=False, is_profile=False):
            with diagnostics.trace_forward(
                is_draft=False, comm_method="FUSED_MC2", num_tokens_across_dp=MetadataOnlyTensor("cpu")
            ):
                diagnostics.trace_event("mega_kernel_enter")
            return scheduler_output

        active = self.plan(12288)
        self.assertIs(execute(self.runner, active), active)
        empty = self.plan()
        self.assertIs(execute(self.runner, empty, True), empty)
        forwards = [r for r in self.rows if r.get("stage") == "forward_context" and r["event"] == "enter"]
        self.assertEqual([r["dummy_run"] for r in forwards], [False, True])
        self.assertEqual([r["scheduled_tokens"] for r in forwards], [12288, 0])
        self.assertEqual(forwards[1]["num_tokens_across_dp"], [12288, 0])
        self.assertTrue(all(r["comm_method"] == "FUSED_MC2" for r in forwards))
        self.assertIsNone(diagnostics._CURRENT.get())

    def test_sampling_draft_keeps_outer_execution_and_layer(self):
        @diagnostics.trace_runner("execute_model")
        def execute(self, scheduler_output, dummy_run=False, is_profile=False):
            return None

        @diagnostics.trace_moe_stage("moe_layer")
        def layer_forward(self, hidden_states):
            diagnostics.trace_event("mega_kernel_enter")
            return hidden_states

        @diagnostics.trace_runner("sample_tokens")
        def sample(self, grammar_output):
            with diagnostics.trace_forward(is_draft=True):
                return layer_forward(SimpleNamespace(layer_name="draft.layers.0.moe"), MetadataOnlyTensor())

        execute(self.runner, self.plan(8))
        output = sample(self.runner, None)
        self.assertIsInstance(output, MetadataOnlyTensor)
        kernel = next(r for r in self.rows if r["event"] == "mega_kernel_enter")
        self.assertEqual(kernel["local_exec"], 1)
        self.assertTrue(kernel["is_draft"])
        self.assertEqual(kernel["layer"], "draft.layers.0.moe")

    def test_error_preserved_and_scope_restored(self):
        expected = RuntimeError("kernel launch failed")

        @diagnostics.trace_runner("execute_model")
        def execute(self, scheduler_output):
            raise expected

        with self.assertRaises(RuntimeError) as caught:
            execute(self.runner, self.plan())
        self.assertIs(caught.exception, expected)
        self.assertEqual(self.rows[-1]["event"], "exception")
        self.assertIsNone(diagnostics._CURRENT.get())

    def test_profile_quota_does_not_exhaust_runtime_and_terminal_marker(self):
        trace = diagnostics.RankTrace({}, self.capture, 2)
        for _ in range(5):
            trace.emit({"is_profile": True}, "startup")
        trace.emit({"is_profile": False}, "runtime")
        self.assertEqual(len(self.rows), 4)
        self.assertEqual(self.rows[-2]["event"], "limit_reached")
        self.assertEqual(self.rows[-1]["event"], "runtime")

    def test_tensor_values_never_read_or_formatted(self):
        tensor = MetadataOnlyTensor()
        self.assertEqual(diagnostics.tensor_spec(tensor)["shape"], [2, 5120])
        self.assertEqual(diagnostics.cpu_values(tensor)["values"], "not_read_on_device")
        self.assertEqual(diagnostics._json_scalar(tensor)["values"], "not_read")
        self.assertEqual(diagnostics.tensor_spec([tensor])["count"], 1)

    def test_actual_group_and_config_snapshot(self):
        group = SimpleNamespace(rank=0, rank_in_group=0, world_size=32, ranks=list(range(32)))
        distributed = types.ModuleType("vllm.distributed")
        for name in ["get_dp_group", "get_ep_group", "get_tp_group", "get_pp_group", "get_world_group"]:
            setattr(distributed, name, lambda: group)
        runner = SimpleNamespace(
            device="npu:0",
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    data_parallel_rank=16,
                    data_parallel_rank_local=0,
                    data_parallel_size=32,
                    tensor_parallel_size=1,
                ),
                kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=12288, async_scheduling=True),
                model_config=SimpleNamespace(enforce_eager=True),
            ),
            ascend_config=SimpleNamespace(
                enable_fused_mc2=1,
                mega_moe_max_tokens=65536,
                weight_nz_mode=2,
                enable_shared_expert_dp=False,
            ),
        )
        with patch.dict(
            sys.modules,
            {
                "vllm.distributed": distributed,
                "vllm.logger": SimpleNamespace(logger=SimpleNamespace(info=self.capture)),
            },
        ):
            trace = diagnostics._runner_trace(runner)
        self.assertEqual(trace.identity["dp_rank"], 16)
        self.assertEqual(trace.identity["ep"]["members"], list(range(32)))
        self.assertFalse(trace.identity["shared_expert_dp_effective"])
        self.assertEqual(trace.identity["token_budget"], 12288)
        self.assertIn("HCCL_IF_IP", trace.identity["transport_env"])

    def test_environment_validation(self):
        with patch.dict(os.environ, {"VLLM_ASCEND_MOE_RANK_DEBUG": "yes"}), self.assertRaises(ValueError):
            _ = envs.VLLM_ASCEND_MOE_RANK_DEBUG
        with patch.dict(os.environ, {"VLLM_ASCEND_MOE_RANK_DEBUG_MAX_EVENTS": "0"}), self.assertRaises(ValueError):
            _ = envs.VLLM_ASCEND_MOE_RANK_DEBUG_MAX_EVENTS


if __name__ == "__main__":
    unittest.main()
