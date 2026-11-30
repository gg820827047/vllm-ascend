# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for passive MoE breadcrumbs, including idle/draft scopes."""

import ast
import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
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
            diagnostics.trace_forward_selection(
                is_draft=False, comm_method="FUSED_MC2", num_tokens_across_dp=MetadataOnlyTensor("cpu")
            )
            diagnostics.trace_event("mega_kernel_enter")
            return scheduler_output

        active = self.plan(12288)
        self.assertIs(execute(self.runner, active), active)
        empty = self.plan()
        self.assertIs(execute(self.runner, empty, True), empty)
        forwards = [r for r in self.rows if r["event"] == "forward_selection"]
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
            diagnostics.trace_forward_selection(is_draft=True)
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

    def test_dummy_tail_draft_survives_inner_execute_return(self):
        @diagnostics.trace_runner("execute_model")
        def execute(self, scheduler_output, dummy_run=False, is_profile=False):
            diagnostics.trace_forward_selection(is_draft=False)
            return scheduler_output

        @diagnostics.trace_moe_stage("draft_propose")
        def propose(self, input_batch, dp_sync_state=None, dummy_run=False):
            diagnostics.trace_forward_selection(is_draft=True)
            diagnostics.trace_event("draft_forward_body")
            return input_batch

        batch = SimpleNamespace(num_reqs=1, num_tokens=6)
        speculator = SimpleNamespace(num_query_per_req=5)

        @diagnostics.trace_runner("dummy_run")
        def dummy(self, num_tokens, uniform_decode=False, is_profile=False):
            execute(self, self.plan, dummy_run=True, is_profile=is_profile)
            # Production _dummy_run calls propose AFTER execute_model returns.
            return propose(speculator, batch, dp_sync_state=object(), dummy_run=True)

        # An earlier real execution must stay associated with later sampling.
        execute(self.runner, self.plan(8))
        real_scope = dict(self.trace.last_execution)
        self.runner.plan = self.plan(6)
        self.assertIs(dummy(self.runner, 6, uniform_decode=True), batch)
        tail = next(r for r in self.rows if r["event"] == "draft_forward_body")
        self.assertTrue(tail["dummy_run"])
        self.assertTrue(tail["is_draft"])
        self.assertEqual((tail["local_exec"], tail["local_dummy"]), (2, 1))
        self.assertEqual(tail["scheduled_tokens"], 6)
        proposal = next(r for r in self.rows if r.get("stage") == "draft_propose" and r["event"] == "enter")
        self.assertTrue(proposal["propose_dummy"])
        self.assertTrue(proposal["has_dp_sync_state"])
        self.assertEqual(proposal["num_target_tokens"], 6)
        self.assertEqual(self.trace.last_execution, real_scope)
        self.assertIsNone(diagnostics._CURRENT.get())

    def test_dummy_tail_exception_keeps_original_error(self):
        expected = RuntimeError("dummy draft failure")

        @diagnostics.trace_runner("execute_model")
        def execute(self, scheduler_output, dummy_run=False):
            return None

        @diagnostics.trace_moe_stage("draft_propose")
        def propose(self, input_batch, dummy_run=False):
            raise expected

        @diagnostics.trace_runner("dummy_run")
        def dummy(self, num_tokens, is_profile=False):
            execute(self, self.plan, dummy_run=True)
            return propose(SimpleNamespace(), SimpleNamespace(num_reqs=1, num_tokens=6), dummy_run=True)

        self.runner.plan = self.plan(6)
        with self.assertRaises(RuntimeError) as caught:
            dummy(self.runner, 6)
        self.assertIs(caught.exception, expected)
        errors = [r for r in self.rows if r["event"] == "exception"]
        self.assertEqual([r["stage"] for r in errors], ["draft_propose", "dummy_run"])
        self.assertEqual(self.rows[-1]["stage"], "dummy_run")
        self.assertEqual(self.rows[-1]["error_type"], "RuntimeError")
        self.assertEqual(self.rows[-1]["local_exec"], 1)
        self.assertTrue(self.rows[-1]["dummy_run"])
        self.assertIsNone(diagnostics._CURRENT.get())

    def test_production_dummy_and_propose_entries_have_hooks(self):
        for path, function_name, decorator, stage in [
            ("vllm_ascend/worker/v2/model_runner.py", "_dummy_run", "trace_runner", "dummy_run"),
            ("vllm_ascend/worker/v2/spec_decode/dspark/speculator.py", "propose", "trace_moe_stage", "draft_propose"),
        ]:
            tree = ast.parse((ROOT / path).read_text())
            function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function_name)
            self.assertTrue(
                any(
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Name)
                    and d.func.id == decorator
                    and d.args
                    and isinstance(d.args[0], ast.Constant)
                    and d.args[0].value == stage
                    for d in function.decorator_list
                ),
                path,
            )

    def test_profile_quota_does_not_exhaust_runtime_and_terminal_marker(self):
        trace = diagnostics.RankTrace({}, self.capture, 2)
        for _ in range(5):
            trace.emit({"is_profile": True}, "startup")
        trace.emit({"is_profile": False}, "runtime")
        self.assertEqual(len(self.rows), 5)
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

    def test_identity_emitted_once_and_events_are_compact(self):
        self.trace.identity.update(host="node0", pid=1, token_budget=12288, ep={"rank": 4, "size": 32})
        self.trace.emit({}, "first")
        self.trace.emit({}, "second")
        self.assertEqual([r["event"] for r in self.rows], ["worker_identity", "first", "second"])
        self.assertEqual(self.rows[0]["ep"]["size"], 32)
        self.assertNotIn("token_budget", self.rows[1])
        self.assertEqual(self.rows[1]["ep_rank"], 4)

    def test_real_platform_hook_propagates_main_and_draft_context(self):
        # Execute the actual production hook with CPU stubs. A synthetic
        # trace_forward test alone missed that MRV2 uses this other entry.
        tree = ast.parse((ROOT / "vllm_ascend/platform.py").read_text())
        hook = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "set_additional_forward_context"
        )
        hook.decorator_list = []
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), hook],
            type_ignores=[],
        )
        namespace = {
            "math": math,
            "envs_ascend": envs,
            "is_moe_model": lambda vc: True,
            "QuantType": SimpleNamespace(NONE="none"),
        }
        forward = SimpleNamespace(
            _is_decode_only_node=lambda vc: False,
            get_mc2_mask=lambda: None,
            get_mrv2_in_profile_run=lambda: False,
            sync_v2_extra_kwargs=lambda vc: None,
            select_moe_comm_method=lambda *a, **kw: SimpleNamespace(name="FUSED_MC2"),
            use_cann_megamoe=lambda vc: True,
        )
        modules = {
            "vllm_ascend.ascend_forward_context": forward,
            "vllm_ascend.observability.moe_rank_diagnostics": diagnostics,
            "vllm_ascend.ops.fused_moe.moe_comm_method": SimpleNamespace(get_moe_comm_method=lambda kind: "backend"),
            "vllm_ascend.quantization.utils": SimpleNamespace(get_dynamic_mx_quant_scale_alg=lambda vc: 0),
            "vllm.distributed": SimpleNamespace(
                get_dp_group=lambda: SimpleNamespace(world_size=1), get_tensor_model_parallel_world_size=lambda: 2
            ),
            "vllm.config": SimpleNamespace(CUDAGraphMode=SimpleNamespace(NONE="none")),
        }
        config = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(runner_type="generate"),
            speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(draft_moe_quant_type="none")),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        )
        exec(compile(ast.fix_missing_locations(module), "actual_platform_hook", "exec"), namespace)
        with patch.dict(sys.modules, modules), diagnostics._scope(self.trace, {"local_exec": 1}, "execute_model"):
            for draft in [False, True]:
                config.model_config.runner_type = "draft" if draft else "generate"
                result = namespace[hook.name](None, {}, config, None, 6, MetadataOnlyTensor("cpu"))
                self.assertEqual(result["is_draft_model"], draft)
                diagnostics.trace_event("mega_kernel_enter")
            with patch.dict(os.environ, {"VLLM_ASCEND_MOE_RANK_DEBUG": "0"}):
                without_trace = namespace[hook.name](None, {}, config, None, 6, MetadataOnlyTensor("cpu"))
            self.assertEqual(without_trace, result)
        kernels = [r for r in self.rows if r["event"] == "mega_kernel_enter"]
        self.assertEqual([r["is_draft"] for r in kernels], [False, True])
        self.assertEqual([r["local_forward"] for r in kernels], [1, 2])
        selections = [r for r in self.rows if r["event"] == "forward_selection"]
        self.assertTrue(all(r["comm_method"] == "FUSED_MC2" for r in selections))
        self.assertIsNone(diagnostics._CURRENT.get())

    def test_environment_validation(self):
        with patch.dict(os.environ, {"VLLM_ASCEND_MOE_RANK_DEBUG": "yes"}), self.assertRaises(ValueError):
            _ = envs.VLLM_ASCEND_MOE_RANK_DEBUG
        with patch.dict(os.environ, {"VLLM_ASCEND_MOE_RANK_DEBUG_MAX_EVENTS": "0"}), self.assertRaises(ValueError):
            _ = envs.VLLM_ASCEND_MOE_RANK_DEBUG_MAX_EVENTS


class TestMoERankSummary(unittest.TestCase):
    def test_last_layer_and_latest_execution_are_separate_and_old_draft_is_unknown(self):
        summary = load_source("moe_rank_summary_cpu", "tools/diagnostics/summarize_moe_rank_trace.py")
        header = {
            "host": "p0",
            "pid": 10,
            "schema": 2,
            "event": "worker_identity",
            "ep": {"rank": 0, "size": 2},
            "configured_dp_size": 2,
            "configured_tp_size": 1,
        }
        layer = {
            "host": "p0",
            "pid": 10,
            "ep_rank": 0,
            "dummy_run": True,
            "event": "host_return",
            "stage": "moe_layer",
            "layer": "layers.39",
            "local_exec": 1,
            "local_forward": 4,
        }
        error = {
            **layer,
            "layer": None,
            "event": "exception",
            "stage": "execute_model",
            "local_exec": 2,
            "error_type": "RuntimeError",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.log"
            path.write_text("".join("[MoERankTrace] " + json.dumps(r) + "\n" for r in [header, layer, error]))
            row = summary.summarize([path])["workers"][0]
            self.assertEqual(row["last_layer_exec"], 1)
            self.assertEqual(row["last_layer_forward"], 4)
            self.assertEqual(row["last_event"]["local_exec"], 2)
            self.assertEqual(row["last_event"]["error_type"], "RuntimeError")
            self.assertFalse(row["dummy_tail_covered"])
            output = io.StringIO()
            with patch.object(sys, "argv", ["summary", str(path)]), redirect_stdout(output):
                summary.main()
            self.assertIn("layers.39@1 / execute_model:exception@2 RuntimeError", output.getvalue())
            self.assertIn("Draft '?' is unknown, not zero", output.getvalue())
            header["schema"] = 3
            draft = {**layer, "layer": None, "event": "enter", "stage": "draft_propose"}
            path.write_text("".join("[MoERankTrace] " + json.dumps(r) + "\n" for r in [header, layer, draft]))
            row = summary.summarize([path])["workers"][0]
            self.assertTrue(row["dummy_tail_covered"])
            self.assertEqual(row["counts"]["draft_propose_entries"], 1)

    def test_compact_and_old_records_profile_and_malformed(self):
        summary = load_source("moe_rank_summary_cpu", "tools/diagnostics/summarize_moe_rank_trace.py")
        header = {
            "host": "p0",
            "pid": 10,
            "event": "worker_identity",
            "configured_dp_size": 2,
            "configured_tp_size": 2,
            "ep": {"rank": 0, "size": 4},
        }
        event = {
            "host": "p0",
            "pid": 10,
            "ep_rank": 0,
            "dp_rank": 0,
            "tp_rank": 0,
            "event": "mega_kernel_enter",
            "dummy_run": True,
            "is_draft": False,
            "wall_time_ns": 20,
            "layer": "layers.2",
        }
        old = {
            "host": "p1",
            "pid": 20,
            "event": "enter",
            "stage": "mega_apply",
            "ep": {"rank": 2, "size": 4},
            "tp": {"rank": 0},
            "dp_rank": 1,
            "configured_dp_size": 2,
            "configured_tp_size": 2,
            "wall_time_ns": 20,
        }
        profile = {**old, "pid": 30, "is_profile": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "p.log"
            path.write_text(
                "".join("INFO [MoERankTrace] " + json.dumps(r) + "\n" for r in [header, event, old, profile])
                + "[MoERankTrace] broken\n"
            )
            result = summary.summarize([path], since_ns=10)
            self.assertEqual(result["missing_ep_ranks"], [1, 3])
            self.assertEqual(result["malformed_lines"], 1)
            self.assertEqual(result["workers"][0]["models"], ["target"])
            self.assertEqual(result["workers"][1]["models"], ["unknown"])
            self.assertEqual(len(result["workers"]), 2)
            filtered = summary.summarize([path], expected_ep=4, layer="layers.2")
            self.assertEqual(filtered["missing_ep_ranks"], [1, 2, 3])
            self.assertEqual(filtered["workers"][0]["counts"]["mega_kernel_enter"], 1)


if __name__ == "__main__":
    unittest.main()
