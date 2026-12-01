"""CPU checks for overlap accounting, trace evidence, and normalization."""

from __future__ import annotations

import copy
import csv
import gzip
import json
import unittest
from collections import Counter
from pathlib import Path

from analyze import ns, union
from build_report import browser_data, task_plan
from derive import wall_budget

HERE = Path(__file__).resolve().parent


def independent_budget(rows, start, end):
    """Slow midpoint oracle, independent of the production event sweep."""
    points = {start, end}
    for row in rows:
        if row["e"] > start and row["s"] < end:
            points.update((max(start, row["s"]), min(end, row["e"])))
    points = sorted(points)
    result = Counter()
    for left, right in zip(points, points[1:]):
        # Compare doubled integer timestamps, preserving epoch-ns precision.
        midpoint = left + right
        owners = {r["module"] for r in rows if 2 * r["s"] <= midpoint < 2 * r["e"]}
        owner = next(iter(owners)) if len(owners) == 1 else "Cross-module overlap" if owners else "Task gap"
        result[owner] += right - left
    return dict(result)


class IntervalAccountingTest(unittest.TestCase):
    def test_clipping_same_module_union_cross_module_and_gaps(self):
        rows = [
            dict(s=-20, e=20, module="A"),
            dict(s=10, e=30, module="A"),
            dict(s=15, e=25, module="B"),
            dict(s=40, e=80, module="B"),
            dict(s=70, e=120, module="C"),
            dict(s=22, e=22, module="Zero"),
        ]
        expected = {"A": 20, "B": 30, "C": 20, "Cross-module overlap": 20, "Task gap": 10}
        self.assertEqual(independent_budget(rows, 0, 100), expected)
        actual = wall_budget(rows, 0, 100)
        self.assertEqual({k: round(v * 1e6) for k, v in actual["ms"].items()}, expected)
        self.assertEqual(sum(right - left for left, right, *_ in actual["segments"]), 100)
        self.assertEqual(union([(r["s"], r["e"]) for r in rows]), 130)

    def test_profiler_microseconds_preserve_epoch_nanoseconds(self):
        self.assertEqual(ns("1796096743220254.960"), 1796096743220254960)


class ArchivedEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(gzip.decompress((HERE / "analysis.json.gz").read_bytes()))
        cls.metadata = json.loads((HERE / "metadata.json").read_text())

    def test_every_mean_budget_and_coarse_partition_close(self):
        for sample in self.data["samples"].values():
            self.assertAlmostEqual(sum(sample["exclusive_ms"].values()), sample["mean_device_ms"], places=9)
            self.assertAlmostEqual(sum(sample["coarse_ms"].values()), sample["mean_device_ms"], places=9)
            for graph in sample["phases"].values():
                self.assertAlmostEqual(sum(graph["exclusive_ms"].values()), graph["mean_ms"], places=9)
                self.assertAlmostEqual(
                    sum(graph[k] for k in ("prefix_ms", "backbone_ms", "suffix_ms")), graph["mean_ms"], places=9
                )

    def test_downloaded_ledgers_reconstruct_graphs_and_full_window(self):
        for label, sample in self.data["samples"].items():
            rep = sample["representative"]
            with gzip.open(HERE / f"{label.lower()}_representative_tasks.csv.gz", "rt") as source:
                rows = list(csv.DictReader(source))
            for row in rows:
                row["s"], row["e"] = int(row["s"]), int(row["e"])
            self.assertTrue(any(r["phase"] == "foreign" for r in rows))
            full = independent_budget(rows, rep["device_start"], rep["device_end"])
            self.assertEqual(full, {k: round(v * 1e6) for k, v in rep["budget"]["ms"].items()})
            for graph in rep["graphs"]:
                own = [r for r in rows if r["phase"] == graph["phase"]]
                actual = independent_budget(own, graph["s"], graph["e"])
                expected = {k: round(v * 1e6) for k, v in graph["budget"]["ms"].items()}
                self.assertEqual(actual, expected)
                self.assertTrue(all(int(r["mid"]) == graph["mid"] for r in own))
                self.assertTrue(all(r["s"] >= graph["s"] and r["e"] <= graph["e"] + 1000 for r in own))
                counts = Counter(r["type"] for r in own)
                expected_hc = 80 if graph["phase"] == "target" else 6
                self.assertEqual(counts["HcPre"], expected_hc)
                self.assertEqual(counts["HcPost"] + counts["MhcPost"], expected_hc)
                divisor = 6 if graph["phase"] == "target" else 5
                self.assertEqual(graph["query_tokens"], sample["batch_slots"] * divisor)

    def test_selection_retains_cold_steps_without_latency_trimming(self):
        for label, count, batch in (("A3", 275, 2), ("A5", 59, 12)):
            sample = self.data["samples"][label]
            recomputed = [
                r["index"]
                for r in sample["all_steps"]
                if r["index"] >= 5 and not r["dummy"] and r["batch_slots"] == batch
            ]
            self.assertEqual(recomputed, sample["selected_indices"])
            self.assertEqual(len(recomputed), count)
        self.assertGreater(self.data["samples"]["A5"]["all_steps"][0]["target_ms"], 290)

    def test_gap_rank_and_measured_share_have_different_denominators(self):
        tasks = task_plan(self.data)
        gaps = [r["reference_gap_ms"] for r in tasks]
        self.assertEqual(gaps, sorted(gaps, reverse=True))
        self.assertEqual(
            [r["module"] for r in tasks[:5]], ["MoE-RoutedExpert", "MoE-Dispatch", "Attn-Proj", "Indexer/DSA", "MHC/HC"]
        )
        for row in tasks:
            self.assertAlmostEqual(row["reference_gap_ms"], row["a3_ms"] - row["a5_ms"] * 2 / 12)
            graph_ms = self.data["samples"]["A3"]["phases"][row["phase"]]["mean_ms"]
            self.assertAlmostEqual(row["a3_share_percent"], row["a3_ms"] / graph_ms * 100)
            self.assertTrue(row["next_step"] and row["deliverable"] and row["implement_after"])
            self.assertNotIn(row["module"], {"Engram", "Cross-module overlap", "Task gap"})

    def test_browser_payload_keeps_large_times_exact_and_does_not_mutate(self):
        original = copy.deepcopy(self.data)
        payload = browser_data(self.data, self.metadata, task_plan(self.data))
        self.assertEqual(self.data, original)
        for sample in payload["samples"].values():
            self.assertIsInstance(sample["origin_ns"], str)
            self.assertIsInstance(sample["all_steps"][0]["s"], str)
            self.assertIsInstance(sample["representative"]["tasks"][0]["epoch_start_ns"], str)
            for graph in sample["representative"]["graphs"]:
                self.assertTrue(all(isinstance(r["s"], str) for r in graph["roots"]))


if __name__ == "__main__":
    unittest.main()
