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
from build_update import priorities  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
