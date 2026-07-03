"""Tests for evaluation: benchmarks registry and metrics."""
from __future__ import annotations

import numpy as np
import pytest

from veritas.evaluation.benchmarks import (
    BENCHMARK_TARGETS,
    FLAG_AUROC_TABLE,
    KGHALUBENCH_RESULTS,
    check_benchmark,
    generate_scorecard,
)
from veritas.evaluation.metrics import (
    auroc,
    halubok,
    haludok,
    halluscore,
    precision_recall_f1,
    recall_at_k,
)


# ---------------------------------------------------------------------------
# Benchmark registry (Section 8.2)
# ---------------------------------------------------------------------------

class TestBenchmarkTargets:
    def test_all_five_targets_present(self):
        required = {
            "M3CoT_Qwen2.5VL_7B",
            "TruthfulQA_SurprisinglyLikely",
            "FLaG_LLaMA3_8B_avg_AUROC",
            "HART_Recall_at_1",
            "PEG_factual_accuracy_ARC_MMLU",
        }
        assert required.issubset(set(BENCHMARK_TARGETS.keys()))

    def test_each_entry_has_paper_field(self):
        for name, spec in BENCHMARK_TARGETS.items():
            assert "paper" in spec, f"{name} missing 'paper' field"

    def test_m3cot_baseline_and_target(self):
        spec = BENCHMARK_TARGETS["M3CoT_Qwen2.5VL_7B"]
        assert abs(spec["baseline"] - 0.4411) < 1e-6
        assert abs(spec["target"] - 0.6694) < 1e-6

    def test_flag_auroc_target(self):
        spec = BENCHMARK_TARGETS["FLaG_LLaMA3_8B_avg_AUROC"]
        assert abs(spec["target"] - 0.7625) < 1e-4

    def test_hart_recall_target(self):
        spec = BENCHMARK_TARGETS["HART_Recall_at_1"]
        assert abs(spec["target"] - 0.8024) < 1e-4

    def test_peg_target_min(self):
        spec = BENCHMARK_TARGETS["PEG_factual_accuracy_ARC_MMLU"]
        assert spec["target_min"] >= 10

    def test_sinktrack_squad2_not_in_targets(self):
        """Refuted claim: SinkTrack +21.6% on SQuAD2.0 must NOT be a target."""
        for name in BENCHMARK_TARGETS:
            assert "SQuAD" not in name and "squad" not in name.lower(), \
                f"Refuted SQuAD2.0 claim found in benchmark targets: {name}"

    def test_check_benchmark_passes_within_tolerance(self):
        # M3CoT target = 0.6694 ± 0.005
        assert check_benchmark("M3CoT_Qwen2.5VL_7B", 0.6694) is True
        assert check_benchmark("M3CoT_Qwen2.5VL_7B", 0.6694 + 0.004) is True
        assert check_benchmark("M3CoT_Qwen2.5VL_7B", 0.6694 - 0.004) is True

    def test_check_benchmark_fails_outside_tolerance(self):
        assert check_benchmark("M3CoT_Qwen2.5VL_7B", 0.5000) is False
        assert check_benchmark("M3CoT_Qwen2.5VL_7B", 0.9000) is False

    def test_check_benchmark_min_threshold(self):
        # PEG requires improvement ≥ 10 pp
        assert check_benchmark("PEG_factual_accuracy_ARC_MMLU", 10.0) is True
        assert check_benchmark("PEG_factual_accuracy_ARC_MMLU", 15.5) is True
        assert check_benchmark("PEG_factual_accuracy_ARC_MMLU", 9.9) is False

    def test_check_benchmark_unknown_raises(self):
        with pytest.raises(KeyError):
            check_benchmark("NonExistentBenchmark", 0.5)

    def test_generate_scorecard_string_output(self):
        results = {
            "M3CoT_Qwen2.5VL_7B": 0.6694,
            "FLaG_LLaMA3_8B_avg_AUROC": 0.7625,
        }
        card = generate_scorecard(results)
        assert isinstance(card, str)
        assert "PASS" in card

    def test_kghalubench_frontier_rate(self):
        """~39.74% of frontier model responses embed a single hallucinated fact."""
        rate = KGHALUBENCH_RESULTS["single_hallucinated_fact_rate_frontier"]
        assert abs(rate - 0.3974) < 0.001

    def test_flag_auroc_table_average(self):
        avg = FLAG_AUROC_TABLE["Average"]["FLaG"]
        assert abs(avg - 0.7625) < 0.001


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestAUROC:
    def test_perfect_auroc(self):
        scores = np.array([0.9, 0.8, 0.1, 0.2])
        labels = np.array([1, 1, 0, 0])
        assert abs(auroc(scores, labels) - 1.0) < 1e-9

    def test_inverted_auroc(self):
        scores = np.array([0.1, 0.2, 0.9, 0.8])
        labels = np.array([1, 1, 0, 0])
        # Inverted ordering → AUROC = 0
        assert abs(auroc(scores, labels) - 0.0) < 1e-9

    def test_requires_both_classes(self):
        with pytest.raises(ValueError):
            auroc(np.array([0.5, 0.6]), np.array([1, 1]))


class TestHalluScore:
    def test_equal_weights(self):
        score = halluscore(0.8, 0.8, 0.8)
        assert abs(score - 0.8) < 1e-6

    def test_harmonic_mean_lower_than_arithmetic(self):
        p, r, f = 0.9, 0.5, 0.7
        h = halluscore(p, r, f)
        arithmetic = (p + r + f) / 3
        assert h <= arithmetic

    def test_zero_for_zero_component(self):
        assert halluscore(0.0, 0.8, 0.7) == 0.0

    def test_weights_must_sum_to_one(self):
        with pytest.raises(ValueError):
            halluscore(0.8, 0.8, 0.8, weights=(0.5, 0.4, 0.05))


class TestHaluBOK:
    def test_zero_errors(self):
        assert halubok(0, 100) == 0.0

    def test_all_errors(self):
        assert halubok(100, 100) == 1.0

    def test_partial(self):
        assert abs(halubok(25, 100) - 0.25) < 1e-9

    def test_zero_total(self):
        assert halubok(0, 0) == 0.0


class TestHaluDOK:
    def test_matches_rate(self):
        assert abs(haludok(10, 40) - 0.25) < 1e-9


class TestRecallAtK:
    def test_recall_at_1_correct(self):
        assert recall_at_k(["A", "B", "C"], ["A"], k=1) == 1.0

    def test_recall_at_1_incorrect(self):
        assert recall_at_k(["X", "Y", "Z"], ["A"], k=1) == 0.0

    def test_recall_at_3(self):
        assert recall_at_k(["X", "A", "Z"], ["A"], k=3) == 1.0

    def test_empty_ground_truth(self):
        assert recall_at_k(["A"], [], k=1) == 0.0


class TestPrecisionRecallF1:
    def test_perfect(self):
        p, r, f = precision_recall_f1(10, 0, 0)
        assert p == 1.0 and r == 1.0 and f == 1.0

    def test_all_false_positives(self):
        p, r, f = precision_recall_f1(0, 10, 5)
        assert p == 0.0

    def test_f1_harmonic_mean(self):
        p, r, f = precision_recall_f1(8, 2, 2)  # P=0.8, R=0.8
        assert abs(f - 2 * 0.8 * 0.8 / (0.8 + 0.8)) < 1e-6
