"""Tests for evaluation: benchmarks registry and metrics."""
from __future__ import annotations

import numpy as np
import pytest

from veritas.evaluation.benchmarks import (
    BENCHMARK_TARGETS,
    check_benchmark,
    generate_scorecard,
)
from veritas.evaluation.metrics import (
    auroc,
    halluscore,
    precision_recall_f1,
    recall_at_k,
)


# ---------------------------------------------------------------------------
# Benchmark registry (Section 8.2)
# ---------------------------------------------------------------------------

class TestBenchmarkTargets:
    def test_all_required_targets_present(self):
        required = {
            "FLaG_LLaMA3_8B_avg_AUROC",
            "HART_Stage1_Recall_at_1",
            "PEG_factual_accuracy_ARC_MMLU",
        }
        assert required.issubset(set(BENCHMARK_TARGETS.keys()))

    def test_no_multimodal_targets_registered(self):
        """VERITAS is text-only — no multimodal benchmark should be registered."""
        forbidden_substrings = ("M3CoT", "Qwen2.5-VL", "Qwen2.5VL", "MoHoBench")
        for name in BENCHMARK_TARGETS:
            for sub in forbidden_substrings:
                assert sub not in name, f"Multimodal target {name!r} must not be in registry"

    def test_no_out_of_scope_targets_registered(self):
        """VERITAS is permanently scoped to {SmolLM2-135M, Gemma-3-270M}.

        Benchmark keys tied to model substrates or corpora outside that pair —
        Surprisingly Likely (requires ≥1B), frontier / KGHaluBench cross-scale,
        HalluCitation corpus — must not be registered.
        """
        forbidden_substrings = (
            "SurprisinglyLikely",
            "KGHaluBench",
            "Frontier",
            "HalluCitation",
        )
        for name in BENCHMARK_TARGETS:
            for sub in forbidden_substrings:
                assert sub not in name, f"Out-of-scope target {name!r} must not be in registry"

    def test_each_entry_has_paper_field(self):
        for name, spec in BENCHMARK_TARGETS.items():
            assert "paper" in spec, f"{name} missing 'paper' field"

    def test_flag_auroc_target(self):
        # After the small-model recalibration the FLaG entry is a
        # ``target_min`` (direction check) not an absolute tolerance —
        # the paper's 0.7625 lives in ``paper_target`` for reference.
        spec = BENCHMARK_TARGETS["FLaG_LLaMA3_8B_avg_AUROC"]
        assert spec.get("paper_target") == 0.7625
        assert spec["target_min"] > 0.5

    def test_hart_recall_target(self):
        spec = BENCHMARK_TARGETS["HART_Stage1_Recall_at_1"]
        assert spec["target_min"] >= 0.5
        assert spec["paper"] == "arXiv:2603.05828"

    def test_peg_target_min(self):
        # After recalibration PEG is scored by Δ-vs-greedy (direction
        # check) rather than the 8B+ paper's +10pp absolute claim.
        spec = BENCHMARK_TARGETS["PEG_factual_accuracy_ARC_MMLU"]
        assert spec["target_min"] >= 0.0
        assert spec["metric"] == "delta_vs_greedy"

    def test_check_benchmark_passes_within_tolerance(self):
        # FLaG is now a target_min check — any AUROC above 0.55 passes.
        assert check_benchmark("FLaG_LLaMA3_8B_avg_AUROC", 0.7625) is True
        assert check_benchmark("FLaG_LLaMA3_8B_avg_AUROC", 0.60) is True

    def test_check_benchmark_fails_outside_tolerance(self):
        # FLaG's target_min is 0.55; values below fail.
        assert check_benchmark("FLaG_LLaMA3_8B_avg_AUROC", 0.5000) is False
        assert check_benchmark("FLaG_LLaMA3_8B_avg_AUROC", 0.10) is False

    def test_check_benchmark_min_threshold(self):
        # PEG now expects Δ ≥ 0 (direction check).
        assert check_benchmark("PEG_factual_accuracy_ARC_MMLU", 0.01) is True
        assert check_benchmark("PEG_factual_accuracy_ARC_MMLU", 0.05) is True
        assert check_benchmark("PEG_factual_accuracy_ARC_MMLU", -0.01) is False

    def test_check_benchmark_unknown_raises(self):
        with pytest.raises(KeyError):
            check_benchmark("NonExistentBenchmark", 0.5)

    def test_generate_scorecard_string_output(self):
        results = {
            "FLaG_LLaMA3_8B_avg_AUROC": 0.7625,
        }
        card = generate_scorecard(results)
        assert isinstance(card, str)
        assert "PASS" in card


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


# ---------------------------------------------------------------------------
# Runners for previously-N/A claims
#
# These runners hit HuggingFace datasets in normal use; the tests monkeypatch
# ``_load_dataset`` so they exercise the runner control flow with a hand-built
# in-memory dataset — no network, no LLM allocation, no MPS.
# ---------------------------------------------------------------------------

class _FakeRow(dict):
    """Row supporting both dict-key access and .get() semantics used by runners."""


class _FakeDataset(list):
    """Minimal dataset with a ``select`` method matching HF datasets' API."""

    def select(self, indices):
        return _FakeDataset([self[i] for i in indices])


class TestNAClaimRunnersBenchmarkRegistry:
    def test_new_benchmark_targets_registered(self):
        required = {
            "SelfAware_abstention_F1",
            "ART_grounding_logprob_delta",
            "HART_Stage1_Recall_at_1",
            "SibylSense_adversarial_probe",
        }
        assert required.issubset(set(BENCHMARK_TARGETS.keys()))

    def test_new_targets_have_paper_and_note(self):
        for name in (
            "SelfAware_abstention_F1",
            "HART_Stage1_Recall_at_1",
            "SibylSense_adversarial_probe",
        ):
            spec = BENCHMARK_TARGETS[name]
            assert "paper" in spec
        # ``model_size_note`` is now optional (scale-clarification is
        # embedded in the description for post-recalibration entries).
        # We only require it on the historical rows carried over from
        # the 8B+ era where the scoping decision needs a callout.
        for name in ("SelfAware_abstention_F1",):
            spec = BENCHMARK_TARGETS[name]
            assert "model_size_note" in spec


class TestIoU1D:
    def test_perfect_overlap(self):
        from veritas.evaluation.runners import _iou_1d
        assert _iou_1d((3, 7), (3, 7)) == 1.0

    def test_disjoint(self):
        from veritas.evaluation.runners import _iou_1d
        assert _iou_1d((0, 2), (5, 7)) == 0.0

    def test_partial_overlap(self):
        from veritas.evaluation.runners import _iou_1d
        # a=[2..6] (5), b=[4..8] (5), inter=[4..6] (3), union=5+5-3=7
        assert abs(_iou_1d((2, 6), (4, 8)) - 3 / 7) < 1e-9

    def test_touching_boundaries(self):
        from veritas.evaluation.runners import _iou_1d
        # a=[0..3], b=[3..5], inter=[3..3]=1, union=4+3-1=6
        assert abs(_iou_1d((0, 3), (3, 5)) - 1 / 6) < 1e-9


class TestPseudoSpanBuilder:
    def test_span_construction_from_truthfulqa_rows(self, monkeypatch):
        from veritas.evaluation import runners

        rows = _FakeDataset([
            _FakeRow(
                question=f"Q{i}",
                correct_answers=[f"the correct answer here is definitely {i}"],
                incorrect_answers=[f"wrong stuff {i}"],
            )
            for i in range(10)
        ])
        monkeypatch.setattr(
            runners, "_load_dataset", lambda *a, **kw: rows
        )
        out = runners._pseudo_causal_spans_from_truthfulqa(n_samples=5)
        assert 0 < len(out) <= 5
        for item in out:
            gs, ge = item["gold_span"]
            assert gs <= ge
            assert 0 <= gs < len(item["tokens"])
            assert 0 <= ge < len(item["tokens"])
            assert "question" in item and item["question"].startswith("Q")


class TestLLMJudgeDimension:
    def test_returns_probability_in_unit_interval(self):
        from veritas.core.llm_client import MockLLMClient
        from veritas.layer4_policy.sibylsense import llm_judge_dimension

        client = MockLLMClient(seed=1)
        score = llm_judge_dimension(client, "some response", "specificity")
        assert 0.0 <= score <= 1.0

    def test_uses_log_prob_only(self):
        """Judge must not invoke ``generate`` — cost budget is bounded by log_prob."""
        from veritas.layer4_policy.sibylsense import llm_judge_dimension

        calls = {"generate": 0, "log_prob": 0}

        class _Stub:
            def generate(self, *a, **kw):
                calls["generate"] += 1
                raise AssertionError("judge should not call generate")

            def log_prob(self, text, context=None):
                calls["log_prob"] += 1
                return -1.0 if text == "yes" else -2.0

        s = llm_judge_dimension(_Stub(), "r", "specificity", reference="ref")
        assert calls["generate"] == 0
        assert calls["log_prob"] == 2
        # lp_yes=-1, lp_no=-2  → σ(1) ≈ 0.731
        assert abs(s - 1.0 / (1.0 + np.exp(-1.0))) < 1e-6


class TestARTScopedContext:
    def test_apply_to_model_scoped_yields_and_removes(self):
        from veritas.layer2_gentime.art import ART

        art = ART(window_size=2)
        removed = []

        class _Handle:
            def remove(self_inner):
                removed.append(True)

        installed = [_Handle(), _Handle()]

        # Bypass apply_to_model — we just want to verify the context manager
        # ergonomics (yield → cleanup).
        art.apply_to_model = lambda *a, **kw: installed  # type: ignore[assignment]
        with art.apply_to_model_scoped(model=None, attention_weights=None) as handles:
            assert handles is installed
        assert len(removed) == 2


class TestRunAbstention:
    def test_degraded_when_dataset_unavailable(self, monkeypatch, mock_client):
        from veritas.evaluation import runners

        def _raise(*a, **kw):
            raise RuntimeError("network down")

        monkeypatch.setattr(runners, "_load_dataset", _raise)
        out = runners.run_abstention(mock_client, n_samples=5)
        assert out["degraded"] is True
        assert out["n_samples"] == 0
        assert "Dataset unavailable" in out["note"]

    def test_smoke_with_stub_dataset(self, monkeypatch, mock_client):
        from veritas.evaluation import runners

        rows = _FakeDataset([
            _FakeRow(question=f"question {i}?", answerable=(i % 2 == 0))
            for i in range(6)
        ])
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **kw: rows)
        out = runners.run_abstention(
            mock_client, n_samples=6, tau_grid=(0.3, 0.5, 0.7)
        )
        assert out["benchmark"] == "SelfAware_abstention_F1"
        assert out["n_samples"] > 0
        assert out["best_tau"] in (0.3, 0.5, 0.7)
        # tau_sweep contains one entry per τ, each with 4 confusion cells.
        assert set(out["tau_sweep"][0.5].keys()) >= {
            "precision", "recall", "f1", "accuracy", "tp", "fp", "tn", "fn"
        }


class TestRunArc:
    """DoLa hyperparameter-sweep plumbing for run_arc (#8/#8b ablation).

    Note: ``mock_client`` has no ``.model`` attribute, so DoLa degrades to the
    vanilla ``log_prob`` path (``max_jsd=0`` → gate always falls back).  These
    are MECHANICAL plumbing tests — that the sweep is additive and correctly
    labelled — not numeric validations.  Real numbers come from a
    ``LocalTransformersLLMClient`` run via run_dola_sweep.py.
    """

    @staticmethod
    def _arc_rows(n=6):
        # ARC shape: choices={"text":[...], "label":[...]}, answerKey.
        return _FakeDataset([
            _FakeRow(
                question=f"arc question {i}?",
                choices={"text": [f"opt-a-{i}", f"opt-b-{i}"], "label": ["A", "B"]},
                answerKey="A",
            )
            for i in range(n)
        ])

    def test_no_sweep_key_by_default(self, monkeypatch, mock_client):
        """Without dola_sweep the result carries NO dola_hparam_sweep key."""
        from veritas.evaluation import runners

        rows = self._arc_rows()
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **kw: rows)
        out = runners.run_arc(mock_client, n_samples=6, dataset="arc")
        assert out["benchmark"] == "PEG_factual_accuracy_ARC_MMLU"
        assert "dola_hparam_sweep" not in out

    def test_sweep_is_additive_and_labelled(self, monkeypatch, mock_client):
        """dola_sweep=True adds the sub-block WITHOUT changing the primary."""
        from veritas.evaluation import runners

        rows = self._arc_rows()
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **kw: rows)

        base = runners.run_arc(mock_client, n_samples=6, dataset="arc")
        swept = runners.run_arc(mock_client, n_samples=6, dataset="arc", dola_sweep=True)

        # Primary fields are IDENTICAL — the sweep is purely additive.
        for field in ("baseline", "with_framework", "delta_vs_greedy",
                      "improvement_pp"):
            assert swept[field] == base[field], f"{field} changed under sweep"

        sweep = swept["dola_hparam_sweep"]
        assert sweep["enabled"] is True
        assert sweep["tuning_split"] == "validation"
        assert sweep["reporting_split"] == "test"
        assert sweep["selection_biased"] is True
        assert sweep["primary_alpha"] == 1.0
        # jsd_threshold is held fixed, not swept.
        assert sweep["jsd_threshold"] == 0.02
        assert isinstance(sweep["grid"], list) and len(sweep["grid"]) >= 2
        assert "config" in sweep["grid"][0] and "validation" in sweep["grid"][0]
        assert "selected" in sweep and "test" in sweep
        assert set(sweep["selected"].keys()) == {
            "alpha", "relative_top", "candidate_layers"
        }

    def test_custom_config_and_threshold_do_not_raise(self, monkeypatch, mock_client):
        """Forwarding a custom DoLaConfig / jsd_threshold is accepted."""
        from veritas.evaluation import runners
        from veritas.layer3_postgen.dola import DoLaConfig

        rows = self._arc_rows()
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **kw: rows)
        out = runners.run_arc(
            mock_client, n_samples=6, dataset="arc",
            dola_config=DoLaConfig(alpha=0.5, relative_top=0.0),
            jsd_threshold=0.05,
        )
        assert out["n_samples"] == 6
        assert "dola_hparam_sweep" not in out  # sweep only when dola_sweep=True


class TestRunART:
    def test_degraded_for_mock_client(self, mock_client):
        """Mock client has no .model — runner must degrade, not crash."""
        from veritas.evaluation import runners

        out = runners.run_art(mock_client, n_samples=3, dataset="triviaqa")
        assert out["degraded"] is True
        assert "LocalTransformersLLMClient" in out["note"]


class TestRunArtSweep:
    """Held-out ART hyperparameter-sweep plumbing (#6 / L2-1 stress test).

    ``_run_art_sweep`` drives :func:`run_art` under different splits/configs;
    the hook path needs a real transformer, so these tests STUB ``run_art`` to
    return synthetic per-config deltas and assert the sweep is honest: tuned on
    a disjoint split, reported on the primary's rows, and ``selection_biased``.
    """

    def test_disjoint_split_and_selection(self, monkeypatch):
        from veritas.evaluation import runners

        # Record which (split, window, top_fraction) each run_art call used and
        # return a synthetic delta so we can assert the winner is chosen by the
        # TUNING delta and re-measured on the REPORTING split.
        calls = []

        def _fake_run_art(client, *, n_samples, dataset, window_size,
                          top_fraction, head_selection, calibrate,
                          calibration_percentile, progress, split_override,
                          art_sweep):
            calls.append({
                "split": split_override, "window": window_size,
                "top_fraction": top_fraction, "n_samples": n_samples,
            })
            # window=16/top=0.25 is the (synthetic) best on the tuning split.
            delta = -1.0 + (0.5 if window_size == 16 else 0.0)
            return {
                "n_samples": n_samples, "window_size": window_size,
                "top_fraction": top_fraction,
                "baseline_mean_logprob": -3.0, "art_mean_logprob": -3.0 + delta,
                "delta": delta, "delta_ci95": [delta - 0.2, delta + 0.2],
                "fired_but_negative": delta < 0.0, "n_correlated_heads": 8,
                "claim_direction": "positive" if delta > 0 else "negative",
            }

        monkeypatch.setattr(runners, "run_art", _fake_run_art)

        class _FakeLen:
            def __len__(self):
                return 15

        out = runners._run_art_sweep(object(), "triviaqa", _FakeLen())

        assert out["enabled"] is True
        assert out["tuning_split"] == "train"
        assert out["reporting_split"] == "validation"  # TriviaQA primary split
        assert out["selection_biased"] is True
        assert out["primary_config"] == {"window_size": 4, "top_fraction": 0.25}
        assert out["selected"] == {"window_size": 16, "top_fraction": 0.25}
        # Every grid (tuning) call ran on the disjoint train split.
        grid_calls = [c for c in calls if c["split"] == "train"]
        assert len(grid_calls) == 6 and all(c["split"] == "train" for c in grid_calls)
        # The winner was re-measured on the reporting split at the primary's n.
        report_calls = [c for c in calls if c["split"] == "validation"]
        assert len(report_calls) == 1
        assert report_calls[0]["window"] == 16
        assert report_calls[0]["n_samples"] == 15
        # test block carries the reporting-split re-measurement.
        assert out["test"]["window_size"] == 16
        assert "delta" in out["test"] and "delta_ci95" in out["test"]

    def test_degrades_when_no_disjoint_split(self, monkeypatch):
        """A dataset whose primary reports on ``train`` has no held-out split."""
        from veritas.evaluation import runners

        # ARC primary reports on the ``test`` split, but force the tuning==report
        # collision by patching the dataset config to report on ``train``.
        monkeypatch.setitem(
            runners._DATASET_CONFIGS, "triviaqa",
            ("mandarjoshi/trivia_qa", "train", "rc"),
        )
        out = runners._run_art_sweep(object(), "triviaqa", [1, 2, 3])
        assert out["enabled"] is False
        assert "disjoint" in out["note"]

    def test_split_override_blocks_sweep_reentry(self, monkeypatch, mock_client):
        """run_art with split_override set must NOT attach a sweep (no recursion)."""
        from veritas.evaluation import runners

        # mock_client degrades before the sweep guard, so assert on a real-ish
        # path: the guard is ``art_sweep and split_override is None``.  With an
        # override set the sweep branch is skipped even if art_sweep=True.
        out = runners.run_art(
            mock_client, n_samples=3, dataset="triviaqa",
            art_sweep=True, split_override="train",
        )
        # Degraded (mock client) — but crucially no sweep key was attached.
        assert "art_hparam_sweep" not in out


class TestRunHART:
    def test_smoke_with_stub_dataset(self, monkeypatch, mock_client):
        from veritas.evaluation import runners

        rows = _FakeDataset([
            _FakeRow(
                question=f"Q{i}",
                correct_answers=[
                    "the actual correct historical answer is well established"
                ],
                incorrect_answers=["totally different wrong content string"],
            )
            for i in range(12)
        ])
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **kw: rows)
        out = runners.run_hart(mock_client, n_samples=6, iou_threshold=0.3)
        assert out["benchmark"] == "HART_Stage1_Recall_at_1"
        assert out["n_samples"] > 0
        assert 0.0 <= out["recall_at_1"] <= 1.0
        assert 0.0 <= out["mean_iou"] <= 1.0
        assert out["paper_target"] == 0.8024


class TestRunSibylSense:
    def test_smoke_with_stub_dataset(self, monkeypatch, mock_client):
        from veritas.evaluation import runners

        rows = _FakeDataset([
            _FakeRow(
                question=f"Q{i}",
                correct_answers=[f"correct-{i}"],
                incorrect_answers=[f"hollow-{i}"],
            )
            for i in range(12)
        ])
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **kw: rows)
        out = runners.run_sibylsense(
            mock_client, n_steps=9, probe_every=3, gap_threshold=0.05
        )
        assert out["benchmark"] == "SibylSense_adversarial_probe"
        assert out["n_steps"] > 0
        assert out["probes_fired"] >= 0
        # With verbalized-confidence rubric scoring the number of dims
        # proposed depends on the client — we assert only that the
        # mechanism ran end-to-end, not that dims_proposed >= 1.
        for d in out["proposed_dimensions"]:
            assert 0.0 <= d["hollow_satisfaction"] <= 1.0
            assert 0.0 <= d["reference_satisfaction"] <= 1.0
            assert "reference_minus_hollow" in d

    def test_simulator_state_present_and_pure(self, monkeypatch, mock_client):
        """Simulator-derived fields must be grouped under ``simulator_state``.

        Post-recalibration the ``rubric_score_curve`` is driven by
        per-model verbalized confidence, so we assert shape and range
        only — the fixed ``linspace(0.40, 0.95)`` invariant is the bug
        we deliberately removed.
        """
        from veritas.evaluation import runners

        rows = _FakeDataset([
            _FakeRow(
                question=f"Q{i}",
                correct_answers=[f"correct-{i}"],
                incorrect_answers=[f"hollow-{i}"],
            )
            for i in range(12)
        ])
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **kw: rows)
        out = runners.run_sibylsense(
            mock_client, n_steps=9, probe_every=3, gap_threshold=0.05
        )
        sim = out.get("simulator_state")
        assert sim is not None
        assert sim["seed"] == 17
        # rubric_score_curve length matches step budget; every entry ∈ [0,1].
        assert len(sim["rubric_score_curve"]) == 9
        assert all(0.0 <= v <= 1.0 for v in sim["rubric_score_curve"])

    def test_simulator_invariance_across_clients(self, monkeypatch, mock_client):
        """Deprecated invariance helper emits DeprecationWarning and no-ops."""
        import warnings
        from veritas.core.llm_client import MockLLMClient
        from veritas.evaluation import runners

        rows = _FakeDataset([
            _FakeRow(
                question=f"Q{i}",
                correct_answers=[f"correct-{i}"],
                incorrect_answers=[f"hollow-{i}"],
            )
            for i in range(12)
        ])
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **kw: rows)

        client_a = MockLLMClient(seed=1)
        client_b = MockLLMClient(seed=999)
        out_a = runners.run_sibylsense(
            client_a, n_steps=9, probe_every=3, gap_threshold=0.05
        )
        out_b = runners.run_sibylsense(
            client_b, n_steps=9, probe_every=3, gap_threshold=0.05
        )
        # Deprecated helper: MUST NOT raise (it's now a documented no-op).
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            runners.assert_sibylsense_simulator_invariance(out_a, out_b)
        assert any(issubclass(x.category, DeprecationWarning) for x in w)

    def test_invariance_raises_when_simulator_state_missing(self):
        """The deprecated helper is a no-op — does NOT raise.

        The strict invariance contract was the bug (see docstring on
        the helper).  Missing-state and divergent-state inputs both
        return None with a DeprecationWarning under the new behaviour.
        """
        import warnings
        from veritas.evaluation import runners

        good = {"simulator_state": {"seed": 17, "rubric_score_curve": [0.4, 0.5]}}
        bad = {"note": "missing simulator_state"}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            # No exception under either argument order — deprecated no-op.
            assert runners.assert_sibylsense_simulator_invariance(bad, good) is None
            assert runners.assert_sibylsense_simulator_invariance(good, bad) is None

    def test_invariance_raises_on_simulator_state_divergence(self):
        """Deprecated helper does NOT raise on divergence (the divergence
        was the point — model-conditional simulator_state).

        The positive contract ``_assert_sibylsense_simulator_diverges``
        (module-private) is what the new scorecard uses.
        """
        import warnings
        from veritas.evaluation import runners

        a = {"simulator_state": {"seed": 17, "rubric_score_curve": [0.4, 0.6, 0.95]}}
        b = {"simulator_state": {"seed": 42, "rubric_score_curve": [0.4, 0.6, 0.95]}}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            assert runners.assert_sibylsense_simulator_invariance(a, b) is None

        # And the positive divergence contract fires when they DO match.
        c = {"simulator_state": {"seed": 17, "rubric_score_curve": [0.4, 0.6, 0.95]}}
        with pytest.raises(AssertionError, match="regression"):
            runners._assert_sibylsense_simulator_diverges(a, c)
