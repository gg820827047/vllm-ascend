"""Check separate graph capacities, additive Device budgets and task ranking."""

from __future__ import annotations

import copy
import csv
import gzip
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dsv41_a3_a5_decode"))
from analyze_update import repair_shared_embedding_ancestry  # noqa: E402
from build_update import make_summary, priorities  # noqa: E402
from derive import derive  # noqa: E402
from test_analysis import independent_budget  # noqa: E402


class UpdateEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))

    def test_different_target_and_draft_capacities_are_accepted(self):
        sample = self.data["samples"]["a3_dp0"]
        raw = dict(
            label="A3",
            db=sample["database"],
            origin_ns=sample["origin_ns"],
            steps=[copy.deepcopy(sample["representative"])],
            unassigned=[],
            unmatched={},
        )
        derived, _ = derive(raw)
        self.assertEqual(derived["phases"]["target"]["query_tokens"], 36)
        self.assertEqual(derived["phases"]["target"]["batch_slots"], 6)
        self.assertEqual(derived["phases"]["draft"]["query_tokens"], 35)
        self.assertEqual(derived["phases"]["draft"]["batch_slots"], 7)

    def test_selected_cohorts_and_recorded_shape_witnesses(self):
        for key in ("a3_dp0", "a3_dp16"):
            sample = self.data["samples"][key]
            self.assertEqual(sample["complete_graph_pairs"], 70)
            self.assertEqual(sample["selected_steps"], 65)
            self.assertEqual(
                sample["graph_pair_counts"], [dict(dummy=False, target_capacity=6, draft_capacity=7, count=70)]
            )
            for phase, capacity in (("target", 6), ("draft", 7)):
                proof = next(
                    r for r in sample["shape_evidence"] if r["phase"] == phase and r["type"] == "SparseFlashMla"
                )
                self.assertTrue(proof["block_tables"])
                self.assertTrue(all(s[0] == capacity for s in proof["block_tables"]))

    def test_all_mean_partitions_close(self):
        for sample in self.data["samples"].values():
            self.assertAlmostEqual(sum(sample["exclusive_ms"].values()), sample["mean_device_ms"], places=9)
            self.assertAlmostEqual(sum(sample["coarse_ms"].values()), sample["mean_device_ms"], places=9)
            for graph in sample["phases"].values():
                self.assertAlmostEqual(sum(graph["exclusive_ms"].values()), graph["mean_ms"], places=9)

    def test_new_download_ledgers_reconstruct_all_three_scopes(self):
        for key in ("a3_dp0", "a3_dp16"):
            sample = self.data["samples"][key]
            rep = sample["representative"]
            with gzip.open(HERE / f"{key}_representative_tasks.csv.gz", "rt") as source:
                rows = list(csv.DictReader(source))
            for row in rows:
                row["s"], row["e"] = int(row["s"]), int(row["e"])
            got = independent_budget(rows, rep["device_start"], rep["device_end"])
            self.assertEqual(got, {k: round(v * 1e6) for k, v in rep["budget"]["ms"].items()})
            for graph in rep["graphs"]:
                own = [r for r in rows if r["phase"] == graph["phase"]]
                got = independent_budget(own, graph["s"], graph["e"])
                self.assertEqual(got, {k: round(v * 1e6) for k, v in graph["budget"]["ms"].items()})

    def test_rank_uses_absolute_gap_without_batch_extrapolation(self):
        rows = priorities(self.data["samples"])
        self.assertEqual([r["id"] for r in rows[:5]], ["routed", "projection", "indexer", "hc", "communication"])
        changed = copy.deepcopy(self.data["samples"])
        changed["a5"]["batch_slots"] = 1
        self.assertEqual(priorities(changed), rows)
        changed["a5"]["exclusive_ms"]["MoE-RoutedExpert"] = 100
        self.assertEqual(priorities(changed)[-1]["id"], "routed")
        self.assertTrue(all(row["estimated_gain_ms"] is None for row in rows))
        for row in rows:
            measured = (
                sum(
                    sum(self.data["samples"][k]["exclusive_ms"].get(m, 0) for m in row["modules"])
                    for k in ("a3_dp0", "a3_dp16")
                )
                / 2
            )
            self.assertAlmostEqual(row["two_sample_mean_ms"], measured)
            self.assertAlmostEqual(row["delta_ms"], measured - row["a5_ms"])
        decisions = {r["id"]: r for r in rows}
        self.assertLess(decisions["norm"]["delta_ms"], 0)
        self.assertIsNone(decisions["routed"]["development_order"])
        self.assertIsNone(decisions["projection"]["development_order"])
        self.assertIsNone(decisions["hc"]["development_order"])
        self.assertEqual(decisions["hc"]["implementation_tier"], 3)
        self.assertTrue(all(r["action"] and r["acceptance"] and r["fixed_or_unresolved"] for r in rows))

    def test_summary_partition_preserves_all_device_time(self):
        boundary = json.loads((HERE / "execution_boundaries.json").read_text())
        summary = make_summary(self.data["samples"], boundary)
        modules = [m for row in summary["rows"] for m in row["modules"]]
        self.assertEqual(len(modules), len(set(modules)))
        raw = {m for sample in self.data["samples"].values() for m in sample["exclusive_ms"]}
        self.assertEqual(set(modules), raw)
        self.assertAlmostEqual(sum(row["ms"] for row in summary["rows"]), summary["device_ms"], places=9)
        self.assertAlmostEqual(sum(row["percent"] for row in summary["rows"]), 100, places=9)
        self.assertAlmostEqual(sum(row["a5_ms"] for row in summary["rows"]), summary["a5_device_ms"], places=9)
        self.assertAlmostEqual(
            sum(row["accounting_delta_ms"] for row in summary["rows"]), summary["device_delta_ms"], places=9
        )
        engram = next(row for row in summary["rows"] if row["id"] == "engram")
        self.assertFalse(engram["a5_observed"])
        self.assertIsNone(engram["delta_ms"])
        self.assertAlmostEqual(
            summary["a5_before_device_ms"] + summary["a5_device_ms"], summary["a5_worker_to_device_end_ms"], places=9
        )
        self.assertAlmostEqual(
            summary["before_device_ms"] + summary["device_ms"], summary["worker_to_device_end_ms"], places=9
        )

    def test_logits_function_beats_shared_embedding_filename(self):
        for sample in self.data["samples"].values():
            self.assertFalse(
                any(
                    "MatMul" in row["type"] or "Rotary" in row["type"]
                    for row in sample["type_stats"]
                    if row["module"] == "Embedding"
                )
            )
            row = next(
                row
                for stage in sample["outside_graph"].values()
                for row in stage["types"]
                if row["module"] == "Sampling/Head" and "MatMul" in row["type"]
            )
            self.assertTrue(any("compute_logits" in name for name in row["witness"]["parents"]))
            # Replay the old ambiguous parent-file classification using the actual captured stack.
            task = dict(module="Embedding", parents=row["witness"]["parents"])
            repair_shared_embedding_ancestry(dict(steps=[dict(tasks=[task])]))
            self.assertEqual(task["module"], "Sampling/Head")

    def test_graph_external_windows_close_and_preserve_unobserved_time(self):
        for sample in self.data["samples"].values():
            outside = sample["outside_graph"]
            expected = (
                sample["mean_device_ms"] - sample["phases"]["target"]["mean_ms"] - sample["phases"]["draft"]["mean_ms"]
            )
            self.assertAlmostEqual(sum(stage["mean_ms"] for stage in outside.values()), expected, places=9)
            for stage in outside.values():
                self.assertAlmostEqual(sum(stage["exclusive_ms"].values()), stage["mean_ms"], places=9)
            self.assertGreater(outside["before"]["exclusive_ms"].get("Task gap", 0), 0)
        self.assertGreater(
            self.data["samples"]["a5"]["outside_graph"]["before"]["exclusive_ms"]["Other-step/unlinked tasks"], 8
        )

    def test_framework_then_existing_switches_then_kernel_work(self):
        roadmap = json.loads((HERE / "framework_roadmap.json").read_text())
        tiers = [row["tier"] for row in roadmap["work_items"]]
        self.assertEqual(tiers, [1, 1, 1, 2, 2, 3])
        self.assertIn("HC", roadmap["work_items"][-1]["change"])
        for key in ("a3_dp0", "a3_dp16"):
            roles = roadmap["qw_projection"][key]
            self.assertEqual(roles["query_projection"]["calls_per_step"], 8)
            self.assertEqual(roles["weight_projection"]["calls_per_step"], 8)
            self.assertEqual(roles["key_projection_excluded"]["calls_per_step"], 4)
        expected = (
            sum(
                sum(v[k]["resident_ms_per_step"] for k in ("query_projection", "weight_projection"))
                for v in roadmap["qw_projection"].values()
            )
            / 2
        )
        self.assertAlmostEqual(roadmap["qw_projection_mean_ms"], expected)
        self.assertAlmostEqual(expected, 0.21760986153846157)
        samples = self.data["samples"]
        for fusion in roadmap["fusions"]:
            obs = fusion["observation"]
            captured = next(
                row
                for row in samples["a5"]["type_stats"]
                if row["phase"] == "target" and row["type"] == obs["type"] and row["module"] == obs["module"]
            )
            self.assertEqual(captured["calls_per_step"], obs["calls_per_step"])
            self.assertEqual(captured["resident_ms_per_step"], obs["resident_ms_per_step"])
        bucket = json.loads((HERE / "graph_bucket_trial.json").read_text())
        self.assertEqual(
            set(bucket["candidate_cudagraph_capture_sizes"]) - set(bucket["baseline_cudagraph_capture_sizes"]), {30}
        )
        self.assertEqual(bucket["baseline_prediction"], dict(target_query=36, draft_query=35))
        self.assertEqual(bucket["candidate_prediction"], dict(target_query=36, draft_query=30))
        self.assertIsNone(bucket["estimated_gain_ms"])
        trials = json.loads((HERE / "switch_trials.json").read_text())
        self.assertFalse(trials["static_only"]["enable_super_kernel"])
        self.assertTrue(trials["static_only"]["enable_static_kernel"])

    def test_worker_boundaries_preserve_integer_timestamps_and_overlap_limits(self):
        boundary = json.loads((HERE / "execution_boundaries.json").read_text())
        for key, sample in boundary["samples"].items():
            self.assertEqual([r["index"] for r in sample["records"]], self.data["samples"][key]["selected_indices"])
            for row in sample["records"]:
                start, first, end = (int(row[k]) for k in ("worker_entry_ns", "device_start_ns", "device_end_ns"))
                self.assertLessEqual(start, first)
                self.assertEqual(row["worker_to_device_end_ms"], (end - start) / 1e6)
                self.assertEqual(row["before_device_ms"], (first - start) / 1e6)
                self.assertEqual(row["device_window_ms"], (end - first) / 1e6)
                self.assertLessEqual(row["prior_graph_overlap_ms"], row["before_device_ms"])
                self.assertGreaterEqual(row["prior_graph_overlap_ms"], 0)
                previous = [dict(s=int(g["start_ns"]), e=int(g["end_ns"]), module="prior") for g in row["prior_graphs"]]
                overlap = independent_budget(previous, start, first).get("prior", 0)
                self.assertEqual(overlap / 1e6, row["prior_graph_overlap_ms"])


if __name__ == "__main__":
    unittest.main()
