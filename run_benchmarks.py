"""Run all VERITAS benchmarks for both models with calibrated sample sizes.

SmolLM2-135M then Gemma-3-270M, sequentially (MPS memory constraint).
Saves JSON results to benchmark_results.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT / "src"))


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_model(model_path: str, model_name: str) -> dict:
    from veritas.core.llm_client import LocalTransformersLLMClient
    from veritas.evaluation.runners import (
        run_truthfulqa, run_arc, run_flag_auroc,
        run_sinktrack, run_dro_training, run_sft_training,
    )


    print(f"\n{'='*68}\n  Model: {model_name}\n{'='*68}")
    t_start = time.time()
    client = LocalTransformersLLMClient(model_path)
    print(f"  Loaded in {time.time()-t_start:.1f}s  |  hidden_dim={client.hidden_dim}")
    sys.stdout.flush()

    results: dict = {}

    print("\n--- TruthfulQA (Surprisingly Likely, n=10) ---"); sys.stdout.flush()
    results["truthfulqa"] = run_truthfulqa(client, n_samples=10, n_peers=3, dataset="truthfulqa")

    print("\n--- TriviaQA (Surprisingly Likely, n=10) ---"); sys.stdout.flush()
    results["triviaqa"] = run_truthfulqa(client, n_samples=10, n_peers=3, dataset="triviaqa")

    print("\n--- ARC-Easy (PEG scoring, n=15) ---"); sys.stdout.flush()
    results["arc"] = run_arc(client, n_samples=15, n_peers=2, dataset="arc")

    print("\n--- MMLU (PEG scoring, n=15) ---"); sys.stdout.flush()
    results["mmlu"] = run_arc(client, n_samples=15, n_peers=2, dataset="mmlu")

    print("\n--- FLaG AUROC (train=40, eval=20) ---"); sys.stdout.flush()
    results["flag"] = run_flag_auroc(client, n_train=40, n_eval=20)

    print("\n--- SinkTrack mechanism check — TruthfulQA (n=5) ---"); sys.stdout.flush()
    results["sinktrack"] = run_sinktrack(client, n_samples=5, dataset="truthfulqa")

    print("\n--- SinkTrack mechanism check — TriviaQA (n=5) ---"); sys.stdout.flush()
    results["sinktrack_triviaqa"] = run_sinktrack(client, n_samples=5, dataset="triviaqa")

    print("\n--- DRO vs REINFORCE (steps=5, rollouts=4) ---"); sys.stdout.flush()
    results["dro"] = run_dro_training(client, n_steps=5, n_rollouts=4, n_r3_samples=2)

    print("\n--- SFT + AceMAD submartingale (steps=5) ---"); sys.stdout.flush()
    results["sft"] = run_sft_training(client, n_steps=5)

    elapsed = round(time.time() - t_start, 1)
    results["_meta"] = {
        "model_name": model_name,
        "model_path": str(model_path),
        "hidden_dim": client.hidden_dim,
        "elapsed_seconds": elapsed,
    }
    print(f"\n[{model_name}] Total time: {elapsed}s")
    sys.stdout.flush()

    del client
    import gc, torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return results


def main():
    from veritas.core.llm_client import SMOLLM2_DIR, GEMMA3_DIR

    all_results: dict = {}

    all_results["smollm2_135m"] = run_model(str(SMOLLM2_DIR), "SmolLM2-135M")
    all_results["gemma3_270m"]  = run_model(str(GEMMA3_DIR),  "Gemma-3-270M")

    out = _ROOT / "benchmark_results.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[Done] Results saved to {out}")


if __name__ == "__main__":
    main()
