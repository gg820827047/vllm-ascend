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

    def test_rank_uses_new_a3_cost_and_not_a5_batch_extrapolation(self):
        rows = priorities(self.data["samples"])
        self.assertEqual(
            [r["module"] for r in rows[:5]], ["MoE-RoutedExpert", "Attn-Proj", "MoE-Dispatch", "MHC/HC", "Indexer/DSA"]
        )
        changed = copy.deepcopy(self.data["samples"])
        changed["a5"]["batch_slots"] = 1
        changed["a5"]["phases"]["target"]["exclusive_ms"] = {}
        self.assertEqual(priorities(changed), rows)
        self.assertTrue(all(row["estimated_gain_ms"] is None for row in rows))
        device_mean = sum(self.data["samples"][k]["mean_device_ms"] for k in ("a3_dp0", "a3_dp16")) / 2
        for row in rows:
            measured = (
                sum(self.data["samples"][k]["exclusive_ms"].get(row["module"], 0) for k in ("a3_dp0", "a3_dp16")) / 2
            )
            self.assertAlmostEqual(row["two_sample_mean_ms"], measured)
            self.assertAlmostEqual(row["device_share_percent"], measured / device_mean * 100)
            self.assertEqual(row["phase"], "full")

    def test_summary_partition_preserves_all_device_time(self):
        boundary = json.loads((HERE / "execution_boundaries.json").read_text())
        summary = make_summary(self.data["samples"], boundary)
        modules = [m for row in summary["rows"] for m in row["modules"]]
        self.assertEqual(len(modules), len(set(modules)))
        raw = set(m for k in ("a3_dp0", "a3_dp16") for m in self.data["samples"][k]["exclusive_ms"])
        self.assertEqual(set(modules), raw)
        self.assertAlmostEqual(sum(row["ms"] for row in summary["rows"]), summary["device_ms"], places=9)
        self.assertAlmostEqual(sum(row["percent"] for row in summary["rows"]), 100, places=9)
        self.assertAlmostEqual(
            summary["before_device_ms"] + summary["device_ms"], summary["worker_to_device_end_ms"], places=9
        )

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
