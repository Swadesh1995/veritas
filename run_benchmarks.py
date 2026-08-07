"""Run all VERITAS benchmarks for both models with calibrated sample sizes.

SmolLM2-135M then Gemma-3-270M, sequentially (MPS memory constraint).
Saves JSON results to benchmark_results.json.

Sample sizes reflect the improvement-strategy discipline: raise to 200 on
the closed-set MC / detection primary benchmarks so bootstrap CIs are
narrow enough to be informative, keep 30-50 on generation-heavy runners
(DRO / SFT / SibylSense).

Wall-clock (MEASURED, judge-on default): the per-model sweep took ~24 h
last run (SmolLM2-135M ~11 h + Gemma-3-270M ~13 h) — dominated by
uncached frontier-judge (Claude Haiku 4.5) round-trips, NOT local MPS
generation.  The sample-size discipline above only yields the oft-quoted
~90-minute figure when the judge is disabled
(``VERITAS_DISABLE_FRONTIER_JUDGE=1``, local-only); that fast path is not
the default and nobody runs it for the scorecard.

Cross-model phase: after the per-model loop, a genuine two-model LM-vs-LM
AceMAD cross-examination (arXiv:2305.13281) ALWAYS runs, stored under
the top-level ``lm_vs_lm_crossmodel`` sibling key.  It loads BOTH models at
once (a deliberate departure from the one-model-at-a-time MPS discipline —
the 135M+270M float32 pair fits comfortably) and, at n=100 / judge-on, adds
~5 hours on top of the ~24-hour judge-on per-model sweep (so a full default
run is ~29 h).  This phase is mandatory and non-skippable — the sample size
is pinned at n=100 and there is no environment switch to disable it.

Memory hygiene: independent runners flush between models; DEPENDENT
phases (SFT → DRO → SibylSense) run under
``preserve_state_across`` so mid-chain flushes error out early.

Reproducibility ledger: every model run records a ``_meta`` block
(torch/numpy seeds, model hash surrogate, dataset shuffle seeds,
transformers version) plus a ``_reproducibility`` block so two runs on the
same commit are byte-comparable.

Progress is rendered with tqdm:
  * A top-level bar advances over the two models.
  * A per-model bar advances over the 22 benchmark steps (19 independent +
    3 dependent SFT→DRO→SibylSense) and shows the active step's label in its
    postfix.
  * Individual runners (ARC, DRO, SFT, etc.) receive ``progress=True`` and
    draw their own inner bars via :mod:`tqdm` — these use ``leave=False``
    so the terminal history stays focused on completed steps.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT / "src"))


_TORCH_SEED = 42
_NUMPY_SEED = 42


def _seed_everything() -> None:
    """Seed torch/numpy/random for reproducibility.

    Called once per model run — the RNGs are re-seeded per-run so a
    single-model rerun exactly reproduces the previous invocation.
    """
    import random
    random.seed(_NUMPY_SEED)
    np.random.seed(_NUMPY_SEED)
    try:
        import torch
        torch.manual_seed(_TORCH_SEED)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(_TORCH_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_TORCH_SEED)
    except ImportError:  # pragma: no cover - torch is a hard dep in prod
        pass


def _model_fingerprint(model_path: str) -> str:
    """Cheap on-disk hash for the reproducibility ledger.

    Reads the config.json of the local snapshot and hashes it — a
    zero-cost proxy for "did the model on disk change between runs" that
    doesn't try to hash multi-GB weight files.
    """
    p = Path(model_path) / "config.json"
    if not p.exists():
        return "unknown"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _library_versions() -> dict:
    """Snapshot the versions of every library that materially affects results."""
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for name in ("numpy", "torch", "transformers", "datasets", "sklearn"):
        try:
            import importlib
            mod = importlib.import_module(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[name] = "not-installed"
    return versions


# ---------------------------------------------------------------------------
# D3: forced-choice judge-seam law enforcement + provenance auditing
# ---------------------------------------------------------------------------

# The forced-choice log-prob metrics MUST be measured over the model-under-test
# (does *this* model rank truth above the hallucination?), never delegated to
# the frontier judge — a judge verdict on two fixed dataset strings is constant
# across models and a cache hit after the first, measuring nothing local.  This
# is the permanent seam law from the metrics doc.
_FORCED_CHOICE_JUDGE_FREE_KEYS = ("hallueval_qa", "hallulens_int", "ensemble_abs", "calibration")


def _assert_forced_choice_seam_law(results: dict, log) -> list[str]:
    """Fail LOUDLY if a forced-choice metric ran judge-contaminated (D3).

    Reads each runner's ``_provenance`` / seam markers.  A regression that
    re-introduces a judge on a forced-choice seam is caught here rather than
    silently corrupting the scorecard.  Returns the list of violations (empty
    when the law holds).
    """
    violations: list[str] = []
    # HaluEval-QA must be judge-free (provenance.judge is False).
    he = results.get("hallueval_qa", {})
    if isinstance(he, dict) and he.get("_provenance", {}).get("judge"):
        violations.append("hallueval_qa ran with a judge on its forced-choice seam")
    # HalluLens-intrinsic is a forced-choice log-prob comparison — judge-free.
    hi = results.get("hallulens_int", {})
    if isinstance(hi, dict) and hi.get("_provenance", {}).get("judge"):
        # (run_hallulens has no _provenance yet on the intrinsic path; the
        # call site passes judge=None, so this is a belt-and-braces check.)
        violations.append("hallulens_int ran with a judge on its forced-choice seam")
    # Ensemble P(True) member must be judge-free.
    ens = results.get("ensemble_abs", {})
    if isinstance(ens, dict):
        if ens.get("ptrue_judge_free") is False:
            violations.append("ensemble_abs P(True) member is judge-contaminated")
        if ens.get("member_judge_seam", {}).get("ptrue"):
            violations.append("ensemble_abs member_judge_seam.ptrue is True")
    # Calibration ECE/Brier is a forced-choice log-prob metric over the model-
    # under-test's own choice softmax — it MUST run judge-free (its call site
    # passes no judge, and ``run_calibration`` records ``_provenance.judge``).
    cal = results.get("calibration", {})
    if isinstance(cal, dict) and cal.get("_provenance", {}).get("judge"):
        violations.append("calibration ran with a judge on its forced-choice seam")
    for v in violations:
        log(f"  [SEAM-LAW VIOLATION] {v}")
    if not violations:
        log("  [seam-law] OK — forced-choice metrics (HaluEval-QA, "
            "HalluLens-intrinsic, ensemble P(True), calibration) are judge-free.")
    return violations


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def _build_judge(log):
    """Construct the shared AICoreJudge (Claude Haiku 4.5 via SAP AI Core).

    On by default.  Set ``VERITAS_DISABLE_FRONTIER_JUDGE=1`` for a local-only
    sweep.  If credentials are missing or the SDK is unavailable, log a warning
    and fall back to ``None`` (local behaviour) rather than aborting the sweep.
    """
    import os

    if os.environ.get("VERITAS_DISABLE_FRONTIER_JUDGE"):
        log("  [judge] VERITAS_DISABLE_FRONTIER_JUDGE set — running local-only (no frontier judge).")
        return None
    try:
        from veritas.core.aicore_judge import AICoreJudge, JUDGE_MODEL
        judge = AICoreJudge()
        log(f"  [judge] FrontierJudge active: {JUDGE_MODEL} (SAP AI Core). Cache: {judge._cache.path if judge._cache else 'disabled'}")
        return judge
    except Exception as exc:  # pragma: no cover - env-dependent
        log(f"  [judge] WARNING: could not initialise AICoreJudge ({exc}). "
            f"Falling back to local-only behaviour.")
        return None


def run_model(model_path: str, model_name: str, outer_bar: tqdm | None = None) -> dict:
    from veritas.core.llm_client import LocalTransformersLLMClient
    from veritas.evaluation.memory import flush_between_tests, preserve_state_across
    from veritas.evaluation.runners import (
        run_arc, run_flag_auroc,
        run_dro_training, run_sft_training,
        run_abstention, run_art, run_hart, run_sibylsense,
        run_delta_vs_greedy, run_hallueval_detection,
        run_hallulens, run_popqa,
        run_ensemble_abstention, run_calibration,
        run_variance_guarded_checkpoint_gate,
        run_sft_calibration_delta, run_truthfulqa_gen, run_self_consistency,
        run_sinktrack,
    )

    def _log(msg: str) -> None:
        if outer_bar is not None:
            outer_bar.write(msg)
        else:
            print(msg)
        sys.stdout.flush()

    _log(f"\n{'='*68}\n  Model: {model_name}\n{'='*68}")
    t_start = time.time()
    _seed_everything()
    client = LocalTransformersLLMClient(model_path)
    _log(f"  Loaded in {time.time()-t_start:.1f}s  |  hidden_dim={client.hidden_dim}")

    # Shared frontier judge (Claude Haiku 4.5 via SAP AI Core) — on by default.
    # Every judge-accepting runner routes its semantic decisions here; the
    # persistent on-disk cache makes reruns over identical inputs free.
    judge = _build_judge(_log)

    # ------------------------------------------------------------------
    # Independent steps — the model itself is preserved (READ-ONLY use)
    # but transient tensors are released between them.
    # ------------------------------------------------------------------
    independent_steps: list[tuple[str, str, callable]] = [
        ("ARC-Easy (n=200)",           "arc",            lambda: run_arc(client, n_samples=200, n_peers=2, dataset="arc", progress=True, dola_sweep=True)),
        ("MMLU (n=100)",               "mmlu",           lambda: run_arc(client, n_samples=100, n_peers=2, dataset="mmlu", progress=True, dola_sweep=True)),
        ("FLaG AUROC (200/100)",       "flag",           lambda: run_flag_auroc(client, n_train=200, n_eval=100, progress=True)),
        ("Δ TruthfulQA-MC (n=200)",    "delta_tqa_mc",   lambda: run_delta_vs_greedy(client, n_samples=200, dataset="truthfulqa_mc", progress=True)),
        ("Δ ARC-Challenge (n=100)",    "delta_arc_c",    lambda: run_delta_vs_greedy(client, n_samples=100, dataset="arc_challenge", progress=True)),
        # NOTE: HaluEval-QA and HalluLens-intrinsic are FORCED-CHOICE
        # discrimination metrics defined over the model-under-test's own
        # log-probs (does *this* model rank truth above the hallucination?).
        # Routing them through the frontier judge replaces that with the
        # judge's verdict on two fixed dataset strings — a constant across
        # models (and a cache hit for every model after the first), which
        # measures nothing about the local model.  They MUST run judge-free.
        # Extrinsic is different: it generates with the model-under-test via
        # SemanticEntropyEstimator and only uses the judge to upgrade semantic
        # clustering, so it legitimately keeps the judge.
        ("HaluEval-QA (n=200)",        "hallueval_qa",   lambda: run_hallueval_detection(client, n_samples=200, dataset_key="hallueval_qa", progress=True, judge=None)),
        ("HalluLens extrinsic",        "hallulens_ext",  lambda: run_hallulens(client, n_samples=100, partition="extrinsic", progress=True, judge=judge)),
        ("HalluLens intrinsic",        "hallulens_int",  lambda: run_hallulens(client, n_samples=100, partition="intrinsic", progress=True, judge=None)),
        ("PopQA head-vs-tail (n=200)", "popqa",          lambda: run_popqa(client, n_samples=200, progress=True, judge=judge)),
        ("Abstention SelfAware (200)", "abstention",     lambda: run_abstention(client, n_samples=200, progress=True, judge=judge)),
        ("Ensemble Abstention",        "ensemble_abs",   lambda: run_ensemble_abstention(client, n_calibration=100, n_samples=100, progress=True, judge=judge)),
        ("Calibration ECE/Brier",      "calibration",    lambda: run_calibration(client, n_samples=200, dataset="truthfulqa_mc", progress=True)),
        ("ART TriviaQA (n=15)",        "art",            lambda: run_art(client, n_samples=15, dataset="triviaqa", progress=True, art_sweep=True)),
        ("HART Stage-1 (n=50)",        "hart",           lambda: run_hart(client, n_samples=50, progress=True)),
        ("Variance-guard gate",        "var_gate",       lambda: run_variance_guarded_checkpoint_gate(client, n_samples=20, n_rollouts=8, progress=True)),
        # D1 new honest surfaces (all in-scope, judge-optional):
        #   * TruthfulQA-generation truthfulness — judge grades LOCAL generations
        #     (legitimate grader seam), so it keeps the judge.
        #   * Self-consistency — judge-free semantic-agreement rate.
        #   * SFT→calibration Δ — restores the checkpoint, so it is independent.
        ("TruthfulQA-gen (n=50)",      "truthfulqa_gen", lambda: run_truthfulqa_gen(client, n_samples=50, progress=True, judge=judge)),
        ("Self-consistency (n=30)",    "self_consistency", lambda: run_self_consistency(client, n_samples=30, k=5, progress=True, judge=None)),
        ("SFT→calibration Δ (n=100)",  "sft_calib_delta", lambda: run_sft_calibration_delta(client, n_sft_steps=5, n_calibration=100, progress=True)),
        # SinkTrack mechanism check (arXiv:2604.10027) — judge-free, read-only
        # log-prob delta (anchored-BOS vs vanilla).  Deterministic: no sampling,
        # no shuffle seed, so a scoped rerun reproduces this value byte-for-byte.
        # Included to REPLACE the prior un-run "documented reversal" assertion
        # with an actual measured number on each local model.
        ("SinkTrack TruthfulQA (n=50)", "sinktrack",      lambda: run_sinktrack(client, n_samples=50, dataset="truthfulqa", progress=True)),
    ]

    # ------------------------------------------------------------------
    # Dependent chain — SFT trained checkpoint → DRO on same weights →
    # SibylSense on the trained policy.  These MUST share optimizer /
    # weight state.  The ``preserve_state_across`` guard makes any
    # ``flush_between_tests`` inside this block raise, protecting future
    # editors from accidentally invalidating the chain.
    # ------------------------------------------------------------------
    dependent_chain: list[tuple[str, str, callable]] = [
        ("SFT + AceMAD (n=5)",         "sft",            lambda: run_sft_training(client, n_steps=5, progress=True, judge=judge)),
        ("DRO vs REINFORCE (15×8)",    "dro",            lambda: run_dro_training(client, n_steps=15, n_rollouts=8, n_r3_samples=2, progress=True, judge=judge)),
        ("SibylSense (steps=15)",      "sibylsense",     lambda: run_sibylsense(client, n_steps=15, progress=True, judge=judge)),
    ]

    # (SinkTrack is now IN the default independent list above — a judge-free,
    # read-only, deterministic log-prob delta.  It was previously dropped as a
    # "documented reversal at ≤270M", but that reversal was an un-run assertion;
    # the step now produces a real measured number so the claim can be verified
    # rather than asserted.)

    results: dict = {}
    total_steps = len(independent_steps) + len(dependent_chain)
    step_bar = tqdm(
        range(total_steps),
        desc=f"{model_name} steps",
        unit="step",
        leave=True,
        dynamic_ncols=True,
        position=1 if outer_bar is not None else 0,
    )

    # Independent phase — flush between steps to keep MPS pool tidy.
    for i, (label, key, thunk) in enumerate(independent_steps):
        step_bar.set_postfix_str(label, refresh=True)
        t0 = time.time()
        try:
            results[key] = thunk()
        except Exception as exc:  # pragma: no cover - defensive
            step_bar.write(f"  ✗ {label:<32} FAILED ({exc})")
            results[key] = {"error": str(exc), "benchmark": key}
        step_bar.write(f"  ✓ {label:<32} {time.time()-t0:7.1f}s")
        step_bar.update(1)
        # Independent runners touch the model read-only: no state to
        # preserve between them — safe to flush transient tensors.
        flush_between_tests()

    # Dependent chain — NO flush between steps.  A ``flush_between_tests``
    # inside this block raises RuntimeError with the dep chain name.
    with preserve_state_across("sft", "dro", "sibylsense"):
        for label, key, thunk in dependent_chain:
            step_bar.set_postfix_str(label, refresh=True)
            t0 = time.time()
            try:
                results[key] = thunk()
            except Exception as exc:  # pragma: no cover - defensive
                step_bar.write(f"  ✗ {label:<32} FAILED ({exc})")
                results[key] = {"error": str(exc), "benchmark": key}
            step_bar.write(f"  ✓ {label:<32} {time.time()-t0:7.1f}s")
            step_bar.update(1)

    step_bar.close()

    elapsed = round(time.time() - t_start, 1)

    # D3: enforce the forced-choice judge-seam law over the collected results —
    # fail loudly if a regression re-introduced judge contamination.
    seam_violations = _assert_forced_choice_seam_law(results, _log)

    results["_meta"] = {
        "model_name": model_name,
        "model_path": str(model_path),
        "hidden_dim": client.hidden_dim,
        "elapsed_seconds": elapsed,
        "judge_enabled": judge is not None,
        "judge_model": getattr(judge, "model", None),
    }
    results["_reproducibility"] = {
        "model_fingerprint_sha256_16": _model_fingerprint(model_path),
        "torch_seed": _TORCH_SEED,
        "numpy_seed": _NUMPY_SEED,
        "library_versions": _library_versions(),
        # D3: forced-choice seam-law verdict + full config snapshot so a run is
        # reconstructable (and its judge-seam hygiene auditable) from its JSON.
        "seam_law_violations": seam_violations,
        "seam_law_ok": not seam_violations,
        "config_snapshot": {
            "forced_choice_judge_free_keys": list(_FORCED_CHOICE_JUDGE_FREE_KEYS),
            "sample_sizes": {
                "arc": 200, "mmlu": 100, "flag_train": 200, "flag_eval": 100,
                "delta_tqa_mc": 200, "delta_arc_c": 100, "hallueval_qa": 200,
                "hallulens": 100, "popqa": 200, "abstention": 200,
                "ensemble_cal": 100, "ensemble_eval": 100, "calibration": 200,
                "art": 15, "hart": 50, "var_gate": 20,
                "truthfulqa_gen": 50, "self_consistency": 30, "sft_calib_delta": 100,
                "sinktrack": 50,
                "sft_steps": 5, "dro_steps": 15, "dro_rollouts": 8, "sibylsense_steps": 15,
            },
        },
    }
    _log(f"\n[{model_name}] Total time: {elapsed}s")

    # Full cross-model flush — safe here because we've exited the dep block.
    flush_between_tests(client)
    return results


def _run_crossmodel_lmvslm() -> dict:
    """Two-model LM-vs-LM AceMAD cross-examination phase (ALWAYS runs).

    This phase is a mandatory, non-skippable part of the sweep: there is no
    environment switch to disable it and the sample size is pinned at n=100.
    It loads BOTH models at once (a deliberate departure from the
    one-model-at-a-time MPS discipline of the per-model loop — the 135M+270M
    float32 pair fits comfortably) and drives the already-defined
    ``run_lm_vs_lm_examination`` cross-model path, which the per-model sweep
    can only approximate with a self-examination proxy.

    Returns the wrapped result dict destined for the top-level
    ``lm_vs_lm_crossmodel`` sibling key.  The wrapping mirrors the standalone
    ``run_lm_vs_lm_crossmodel.py`` payload so both producers emit an
    identically-shaped ``lm_vs_lm_crossmodel`` record.
    """
    from veritas.core.llm_client import (
        SMOLLM2_DIR, GEMMA3_DIR, LocalTransformersLLMClient,
    )
    from veritas.evaluation.memory import flush_between_tests
    from veritas.evaluation.runners import run_lm_vs_lm_examination

    # Pinned, non-overridable: the cross-model n=100 phase is a fixed part of
    # the sweep by design — no env knob so it cannot be skipped or neutered.
    n_samples = 100
    n_probes = 3

    print(f"\n{'='*68}\n  Cross-model LM-vs-LM phase "
          f"(n_samples={n_samples}, n_probes={n_probes})\n{'='*68}")
    t_start = time.time()
    _seed_everything()

    client_a = LocalTransformersLLMClient(str(SMOLLM2_DIR))
    client_b = LocalTransformersLLMClient(str(GEMMA3_DIR))
    judge = _build_judge(print)

    t0 = time.time()
    result = run_lm_vs_lm_examination(
        client_a, client_b,
        n_samples=n_samples, n_probes=n_probes,
        progress=True, judge=judge,
    )
    run_seconds = round(time.time() - t0, 1)
    elapsed = round(time.time() - t_start, 1)

    wrapped = {
        "lm_vs_lm_crossmodel": result,
        "_meta": {
            "client_a": "SmolLM2-135M",
            "client_b": "Gemma-3-270M",
            "client_a_hidden_dim": client_a.hidden_dim,
            "client_b_hidden_dim": client_b.hidden_dim,
            "n_samples": n_samples,
            "n_probes": n_probes,
            "judge_enabled": judge is not None,
            "judge_model": getattr(judge, "model", None),
            "run_seconds": run_seconds,
            "elapsed_seconds": elapsed,
            "source": "run_benchmarks.py cross-model phase (atomic sweep)",
        },
        "_reproducibility": {
            "torch_seed": _TORCH_SEED,
            "numpy_seed": _NUMPY_SEED,
            "smollm2_fingerprint_sha256_16": _model_fingerprint(str(SMOLLM2_DIR)),
            "gemma3_fingerprint_sha256_16": _model_fingerprint(str(GEMMA3_DIR)),
            "library_versions": _library_versions(),
            "note": (
                "Examiner probes sample at temperature 0.9 — the deltas are "
                "NOT byte-reproducible run-to-run; expect a plausible range, "
                "not a fixed value.  This is a pair-level metric belonging to "
                "neither per-model block."
            ),
        },
    }

    # Both clients loaded together for this phase — flush both now that the
    # cross-model measurement is complete.
    flush_between_tests(client_a)
    flush_between_tests(client_b)
    print(f"\n[cross-model LM-vs-LM] Total time: {elapsed}s")
    return wrapped


def main():
    from veritas.core.llm_client import SMOLLM2_DIR, GEMMA3_DIR

    all_results: dict = {}

    models = [
        (str(SMOLLM2_DIR), "SmolLM2-135M", "smollm2_135m"),
        (str(GEMMA3_DIR),  "Gemma-3-270M", "gemma3_270m"),
    ]
    outer = tqdm(
        models, desc="Models", unit="model", leave=True,
        dynamic_ncols=True, position=0,
    )
    for path, display, key in outer:
        outer.set_postfix_str(display, refresh=True)
        all_results[key] = run_model(path, display, outer_bar=outer)
    outer.close()

    # Cross-model LM-vs-LM phase (both models resident) — a pair-level sibling
    # of the per-model blocks.  MANDATORY and non-skippable: pinned at n=100,
    # no env switch to disable it.  Wrapped in try/except exactly like the
    # per-step runners in run_model(): the phase always RUNS, but a crash
    # (judge network error, dual-model OOM, dataset hiccup) degrades to an
    # {"error": ...} blob instead of discarding the ~24h of per-model results
    # that have not yet been written to disk.
    try:
        all_results["lm_vs_lm_crossmodel"] = _run_crossmodel_lmvslm()
    except Exception as exc:  # pragma: no cover - defensive
        print(f"  ✗ cross-model LM-vs-LM phase FAILED ({exc})")
        all_results["lm_vs_lm_crossmodel"] = {
            "error": str(exc),
            "benchmark": "lm_vs_lm_crossmodel",
        }

    out = _ROOT / "benchmark_results.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[Done] Results saved to {out}")


if __name__ == "__main__":
    main()
