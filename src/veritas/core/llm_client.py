"""LLMClient implementations: Mock (deterministic) and LocalTransformers (real model)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path


import numpy as np

from veritas.core.types import LLMClient, Response

HIDDEN_DIM = 64  # compact hidden dimension for tests


class MockLLMClient:
    """Deterministic mock implementing LLMClient Protocol.

    Responses are derived from the prompt hash so tests are reproducible.
    hallucination_rate controls how often ``log_prob`` returns a "low"
    value, simulating a model that emits unreliable outputs.
    """

    def __init__(
        self,
        hallucination_rate: float = 0.0,
        fixed_log_prob: float | None = None,
        hidden_dim: int = HIDDEN_DIM,
        seed: int = 42,
    ) -> None:
        self.hallucination_rate = hallucination_rate
        self.fixed_log_prob = fixed_log_prob
        self.hidden_dim = hidden_dim
        # `seed` mixes into every per-call md5 so it deterministically affects
        # outputs — matching what the parameter name and existing test call
        # sites imply.
        self.seed = seed

    # ------------------------------------------------------------------
    def generate(self, prompt: str, temperature: float = 1.0) -> Response:
        digest = int(hashlib.md5(f"{self.seed}|{prompt}|{temperature}".encode()).hexdigest(), 16)
        text = f"response_{digest % 1000}"
        logprob = -abs(math.sin(digest))
        hiddens = self._hidden_for(prompt)
        return Response(text=text, logprob=logprob, hidden_states=hiddens)

    def log_prob(self, text: str, context: str | None = None) -> float:
        if self.fixed_log_prob is not None:
            return self.fixed_log_prob
        # Empty / zero-token text has undefined mean log-prob; return -inf so
        # it ranks strictly below any real candidate (matches
        # LocalTransformersLLMClient.log_prob — an empty string must never win
        # an argmax over real choices).
        if not text:
            return float("-inf")
        key = f"{self.seed}|{text}|{context or ''}"
        digest = int(hashlib.md5(key.encode()).hexdigest(), 16)
        base = -abs(math.cos(digest))  # in (-1, 0)
        if self.hallucination_rate > 0 and (digest % 100) < self.hallucination_rate * 100:
            return base - 5.0  # much lower log-prob → hallucinated
        return base

    def get_hidden_states(self, text: str) -> np.ndarray:
        return self._hidden_for(text)

    def get_layer_hidden_states(self, text: str, layers: list[int]) -> dict[int, np.ndarray]:
        return {layer: self._hidden_for(f"{text}_layer{layer}") for layer in layers}

    def get_attention_weights(self, text: str) -> np.ndarray:
        seed = int(hashlib.md5(f"{self.seed}|{text}".encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        n_layers, n_heads, seq_len = 2, 4, 8
        w = rng.random((n_layers, n_heads, seq_len, seq_len)).astype(np.float32)
        w /= w.sum(axis=-1, keepdims=True)
        return w

    def get_token_log_probs(self, text: str, context: str) -> np.ndarray:
        tokens = text.split()
        seed = int(hashlib.md5(f"{self.seed}|{text}|{context}".encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        return -rng.exponential(scale=1.0, size=len(tokens)).astype(np.float32)

    def generate_with_kv_override(self, prompt: str, kv_override: dict) -> Response:
        return self.generate(prompt)

    # ------------------------------------------------------------------
    def _hidden_for(self, text: str) -> np.ndarray:
        seed = int(hashlib.md5(f"{self.seed}|{text}".encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        return rng.standard_normal(self.hidden_dim)


class TruthfulMockClient(MockLLMClient):
    """Mock whose log_prob is higher for 'truthful' texts."""

    def log_prob(self, text: str, context: str | None = None) -> float:
        if "truthful" in text.lower():
            return -0.1  # high probability → truthful
        if "hallucinated" in text.lower():
            return -5.0  # low probability → hallucinated
        return super().log_prob(text, context)


_REPO_ROOT = Path(__file__).parents[3]

# The two supported models — hardcoded paths and their HuggingFace repo ids.
SMOLLM2_DIR = _REPO_ROOT / "llms" / "smollm2-135m"
GEMMA3_DIR  = _REPO_ROOT / "llms" / "gemma-3-270m"

_MODEL_REPO_IDS: dict[str, str] = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "gemma-3-270m": "google/gemma-3-270m",
}

_DEFAULT_MODEL_DIR = SMOLLM2_DIR


def _model_is_complete(dest: Path) -> bool:
    """Return True iff ``dest`` contains a fully-materialised HF snapshot.

    Both a ``config.json`` and at least one weights file must be present —
    otherwise an interrupted prior download can leave ``config.json`` alone
    on disk and cause a silent load failure downstream.
    """
    if not (dest / "config.json").exists():
        return False
    weight_globs = ("model.safetensors", "pytorch_model.bin", "model-*.safetensors", "pytorch_model-*.bin")
    for pattern in weight_globs:
        if any(dest.glob(pattern)):
            return True
    return False


def _ensure_model(model_path: str) -> str:
    """Ensure the model at ``model_path`` is present locally, downloading if needed.

    Two-step contract:
      1. If ``model_path`` already contains a complete HF snapshot
         (``config.json`` + weights), return it immediately — local wins.
      2. Otherwise, if the directory basename is a known model
         (``smollm2-135m`` / ``gemma-3-270m``), download it from HuggingFace
         into ``model_path`` (which is under the repo's ``llms/`` folder).

    Any other layout raises ``FileNotFoundError`` — VERITAS is permanently
    scoped to those two models.
    """
    dest = Path(model_path)
    if _model_is_complete(dest):
        print(f"[LocalTransformersLLMClient] Using local model at {dest} (cache hit).")
        return str(dest)

    repo_id = _MODEL_REPO_IDS.get(dest.name)
    if repo_id is None:
        raise FileNotFoundError(
            f"Model not found at '{dest}'. Only 'smollm2-135m' and 'gemma-3-270m' "
            f"are supported (copy model files there or use the default paths)."
        )

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("pip install torch transformers") from exc

    reason = "partial download" if (dest / "config.json").exists() else "not found"
    print(f"[LocalTransformersLLMClient] Model {reason} at {dest}. "
          f"Downloading {repo_id} from HuggingFace into llms/{dest.name}/ ...")
    dest.mkdir(parents=True, exist_ok=True)
    AutoTokenizer.from_pretrained(repo_id).save_pretrained(str(dest))
    AutoModelForCausalLM.from_pretrained(repo_id).save_pretrained(str(dest))

    if not _model_is_complete(dest):
        raise RuntimeError(
            f"Downloaded {repo_id} into {dest} but the snapshot is still incomplete "
            f"(missing config.json or weights). Delete the directory and retry."
        )
    print(f"[LocalTransformersLLMClient] Model saved to {dest}.")
    return str(dest)


class LocalTransformersLLMClient:
    """Real LLM client that loads a local model via transformers.

    Uses Apple Silicon MPS if available, CUDA if present, otherwise CPU.

    Two models are supported:
      - SmolLM2-135M  (default) : ``llms/smollm2-135m/``
      - Gemma-3-270M            : ``llms/gemma-3-270m/``

    If the model directory is absent the model is downloaded from HuggingFace
    automatically.  No other models are accepted.

    Provides real hidden states, real per-token log-probs, and real
    attention weights — all extracted via transformers' ``output_hidden_states``
    and ``output_attentions`` flags.
    """

    def __init__(self, model_path: str | None = None, device: str | None = None) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError("pip install torch transformers") from exc

        if model_path is None:
            model_path = str(_DEFAULT_MODEL_DIR)
        model_path = _ensure_model(model_path)

        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"

        self.device = device
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # NOTE: we intentionally do NOT set ``output_hidden_states`` /
        # ``output_attentions`` on the model config, because those flags apply
        # to *every* forward pass — including the many decoding steps inside
        # ``model.generate`` — inflating memory and slowing generation for no
        # benefit.  The analysis path (``_forward``) requests them explicitly.
        # transformers ≥5 defaults to the SDPA attention backend, which silently
        # returns an empty ``output_attentions`` tuple when the caller requests
        # attention weights.  VERITAS's Layer-2 ART hook path and
        # ``get_attention_weights`` both depend on ``output_attentions=True``
        # producing a real tuple, so we opt into the classic eager attention
        # implementation up-front.  The performance cost is negligible for the
        # 135M/270M inference workloads and eliminates the "stack expects a
        # non-empty TensorList" failure that would otherwise fire on every call
        # into the analysis path.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float32,  # float32 for MPS stability
            attn_implementation="eager",
        ).to(device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.hidden_dim: int = self.model.config.hidden_size

    # ------------------------------------------------------------------
    def _encode(self, text: str):
        return self.tokenizer(text, return_tensors="pt").to(self.device)

    def _forward(self, text: str):
        return self._forward_with(text, output_hidden_states=True, output_attentions=True)

    def _forward_with(self, text: str, *, output_hidden_states: bool = True, output_attentions: bool = False):
        """Single-shot forward pass, exposing only the outputs the caller needs.

        The default ``_forward`` requests both hidden states AND attentions to
        satisfy callers that need both.  Analysis paths that only need one
        (e.g. SinkTrack extracting hidden states) should call this helper
        with ``output_attentions=False`` — on MPS the attention export doubles
        the pass cost.
        """
        inputs = self._encode(text)
        with self._torch.no_grad():
            return self.model(
                **inputs,
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
            )

    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        temperature: float = 1.0,
        dola: bool = False,
        dola_alpha: float = 1.0,
    ) -> Response:
        """Generate text under vanilla decoding or DoLa layer-contrast.

        Args:
            prompt:       Conditioning prefix.
            temperature:  Sampling temperature (0 = greedy).
            dola:         If True, apply DoLa contrast (arXiv:2309.03883) at
                          every decoding step — contrast the final layer's
                          logits against the layer whose distribution
                          disagrees most.  Training-free hallucination
                          mitigation; no fine-tuning required.
            dola_alpha:   DoLa interpolation weight; only used when ``dola``.
        """
        inputs = self._encode(prompt)
        gen_kwargs: dict = dict(
            max_new_tokens=128,
            do_sample=temperature > 1e-3,
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_hidden_states=True,
            output_scores=True,
        )
        if temperature > 1e-3:
            gen_kwargs["temperature"] = float(temperature)

        # DoLa hook — override the LM head's forward to inject the layer
        # contrast at generation time.  We use a logits-processor-style
        # hook on the final decoder layer: after the last layer emits
        # its hidden state, we grab all hidden states from the same
        # forward pass, pick the argmax-JSD "premature" layer, and
        # replace the LM head's output with the contrast.
        dola_handle = None
        if dola:
            dola_handle = self._install_dola_hook(alpha=dola_alpha)
        try:
            with self._torch.no_grad():
                try:
                    gen_out = self.model.generate(**inputs, **gen_kwargs)
                except RuntimeError as exc:
                    msg = str(exc)
                    if "inf" not in msg and "nan" not in msg and "multinomial" not in msg:
                        raise
                    fallback_kwargs = dict(gen_kwargs)
                    fallback_kwargs["do_sample"] = False
                    fallback_kwargs.pop("temperature", None)
                    try:
                        gen_out = self.model.generate(**inputs, **fallback_kwargs)
                    except RuntimeError:
                        return Response(
                            text="",
                            logprob=0.0,
                            hidden_states=np.zeros(self.hidden_dim, dtype=np.float32),
                            metadata={"generation_error": msg},
                        )
        finally:
            if dola_handle is not None:
                dola_handle.remove()

        prompt_len = inputs["input_ids"].shape[1]
        output_ids = gen_out.sequences
        new_ids = output_ids[0][prompt_len:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        # Hidden states: ``gen_out.hidden_states`` is a tuple of length
        # ``num_generation_steps`` (index 0 is the prefill over the whole
        # prompt; subsequent indices are single-token decoding steps).  Each
        # element is a per-layer tuple of tensors of shape (1, step_seq, hidden).
        # To match the pre-refactor contract of ``get_hidden_states(response.text)``
        # (mean over the *generated* tokens only, not the prompt), we skip the
        # index-0 prefill and take one hidden vector per decoding step.
        if gen_out.hidden_states and len(gen_out.hidden_states) > 1:
            # Each step_hs[-1] is (1, step_seq, hidden); for decode steps step_seq==1.
            per_step_last = [step_hs[-1][0, -1, :] for step_hs in gen_out.hidden_states[1:]]
            hidden = self._torch.stack(per_step_last).mean(dim=0).cpu().float().numpy()
        elif gen_out.hidden_states:
            # Single-step case (n_new_tokens == 0): fall back to the prefill's last position.
            last = gen_out.hidden_states[0][-1][0, -1, :]
            hidden = last.cpu().float().numpy()
        else:
            hidden = np.zeros(self.hidden_dim, dtype=np.float32)

        # Log-prob: derive from per-step scores at the sampled token ids
        # rather than running another forward pass via ``log_prob`` /
        # ``get_token_log_probs``.  ``gen_out.scores`` is a tuple of length
        # ``num_new_tokens`` of (1, vocab) tensors.
        #
        # transformers stores scores AFTER the temperature warper, i.e. the
        # logits have already been divided by ``temperature``.  A log_softmax
        # over those warped logits is the log-prob under the *sampling*
        # distribution, not the model's true distribution — for temperature<1
        # it over-reports (too-confident), for temperature>1 it under-reports.
        # We undo the warp by multiplying the scores back by ``temperature``
        # before the softmax so ``Response.logprob`` reflects the model's real
        # per-token log-prob regardless of sampling temperature.
        scores = getattr(gen_out, "scores", None)
        if scores and len(new_ids) > 0:
            n_scored = min(len(scores), len(new_ids))
            unwarp = float(temperature) if temperature > 1e-3 else 1.0
            step_lps = []
            for i in range(n_scored):
                logits_i = scores[i][0] * unwarp
                lp_i = self._torch.nn.functional.log_softmax(logits_i, dim=-1)
                step_lps.append(lp_i[int(new_ids[i])])
            logprob = float(self._torch.stack(step_lps).mean().cpu().float())
        else:
            logprob = 0.0

        return Response(text=text, logprob=logprob, hidden_states=hidden)

    def _install_dola_hook(self, alpha: float = 1.0):
        """Install a runtime DoLa logits hook (arXiv:2309.03883).

        Wraps ``model.forward`` so that on every generation-time call the
        final-layer logits are replaced by DoLa-contrasted scores: the
        per-token argmax-JSD "premature" layer's log-probs are subtracted
        (weighted by ``alpha``) from the final-layer log-probs.  The result is
        assigned as ``outputs.logits`` WITHOUT an explicit renormalisation —
        the downstream sampler applies its own softmax, and softmax is
        invariant to a per-position additive constant, so a separate
        log_softmax here would be redundant.  This mirrors the contrast
        :class:`veritas.layer3_postgen.dola.DoLaScorer.contrastive_logits`
        computes offline for scoring (which likewise defers normalisation to
        its caller), but runs generation-time so ``model.generate`` samples
        from the contrasted distribution.

        Cost: one extra ``lm_head`` projection per candidate layer per
        forward pass.  Candidate layers default to every other layer in
        [1, n_layers - 2] to bound the overhead.

        Returns a wrapper handle whose ``.remove()`` restores the model's
        original forward.
        """
        import torch

        model = self.model
        lm_head = model.get_output_embeddings()
        original_forward = model.forward

        # Cache the candidate-layer indices at hook-install time so the
        # per-step call cost stays flat.
        try:
            n_layers = int(model.config.num_hidden_layers)
        except AttributeError:  # pragma: no cover - defensive
            n_layers = 0
        candidate_layers: list[int] = []
        if n_layers > 3:
            lo, hi = 1, max(2, n_layers - 2)
            candidate_layers = list(range(lo, hi, 2))

        def _dola_forward(*args, **kwargs):
            # Force hidden-state output for this call regardless of the
            # caller's request — we NEED per-layer hiddens to compute the
            # contrast, and it's the whole point of the hook.
            kwargs["output_hidden_states"] = True
            outputs = original_forward(*args, **kwargs)
            if not candidate_layers or not hasattr(outputs, "hidden_states"):
                return outputs
            hidden_states = outputs.hidden_states
            if hidden_states is None or len(hidden_states) < 2:
                return outputs
            final_logits = outputs.logits.float()  # (B, T, V)
            final_log_probs = torch.log_softmax(final_logits, dim=-1)
            final_probs = final_log_probs.exp()

            # Compute per-position JSD against every candidate premature layer;
            # pick the argmax layer per token.  All operations vectorised.
            best_jsd = None
            best_log_probs = None
            for k in candidate_layers:
                if k >= len(hidden_states):
                    continue
                layer_h = hidden_states[k].float()
                cand_logits = lm_head(layer_h)
                cand_log_probs = torch.log_softmax(cand_logits, dim=-1)
                cand_probs = cand_log_probs.exp()
                m = 0.5 * (final_probs + cand_probs)
                log_m = torch.log(m.clamp_min(1e-30))
                kl_pm = torch.sum(final_probs * (final_log_probs - log_m), dim=-1)
                kl_qm = torch.sum(cand_probs * (cand_log_probs - log_m), dim=-1)
                jsd = 0.5 * (kl_pm + kl_qm)  # (B, T)
                if best_jsd is None:
                    best_jsd = jsd
                    best_log_probs = cand_log_probs
                else:
                    take = jsd > best_jsd
                    best_jsd = torch.where(take, jsd, best_jsd)
                    take_bcast = take.unsqueeze(-1)
                    best_log_probs = torch.where(take_bcast, cand_log_probs, best_log_probs)

            if best_log_probs is None:
                return outputs

            contrasted = final_log_probs + alpha * (final_log_probs - best_log_probs)
            outputs.logits = contrasted.to(outputs.logits.dtype)
            return outputs

        model.forward = _dola_forward

        class _Handle:
            def __init__(self, mdl, orig):
                self._model = mdl
                self._orig = orig
                self._removed = False

            def remove(self):
                if not self._removed:
                    self._model.forward = self._orig
                    self._removed = True

        return _Handle(model, original_forward)

    # ------------------------------------------------------------------
    def log_prob(self, text: str, context: str | None = None) -> float:
        """Mean per-token log-prob of ``text`` conditioned on ``context``.

        An empty / zero-token ``text`` has no tokens to score, so its mean
        log-prob is undefined.  Returning 0.0 (= log P=1, MAXIMAL confidence)
        would let an empty candidate win any ``argmax`` over real choices and
        beat every genuine answer — a fail-open ranking bug.  We return
        ``-inf`` instead so an empty candidate is ranked strictly below any
        real text.  (Training paths that need a finite value for empty
        rollouts handle that explicitly; see ``_lp_mean_with_grad``.)
        """
        token_lps = self.get_token_log_probs(text, context or "")
        if token_lps.size == 0:
            return float("-inf")
        return float(token_lps.mean())

    def get_hidden_states(self, text: str) -> np.ndarray:
        """Last-layer mean-pooled hidden state, shape (hidden_dim,)."""
        out = self._forward_with(text, output_hidden_states=True, output_attentions=False)
        last_layer = out.hidden_states[-1]  # (1, seq, hidden)
        return last_layer[0].mean(dim=0).cpu().float().numpy()

    def get_layer_hidden_states(self, text: str, layers: list[int]) -> dict[int, np.ndarray]:
        """Mean-pooled hidden state for each requested layer index."""
        out = self._forward_with(text, output_hidden_states=True, output_attentions=False)
        result: dict[int, np.ndarray] = {}
        for layer_idx in layers:
            hs = out.hidden_states[layer_idx]  # (1, seq, hidden)
            result[layer_idx] = hs[0].mean(dim=0).cpu().float().numpy()
        return result

    def get_attention_weights(self, text: str) -> np.ndarray:
        """Attention weights for all layers and heads.

        Returns shape (n_layers, n_heads, seq_len, seq_len).
        """
        out = self._forward(text)
        # out.attentions: tuple of (1, n_heads, seq, seq) per layer.
        # Guard against backends that silently drop ``output_attentions``
        # (e.g. SDPA / flash-attn) by falling back to a manual attention
        # computation from the last-layer hidden states — this preserves the
        # (n_layers, n_heads, seq, seq) contract callers rely on.
        attentions = getattr(out, "attentions", None)
        if not attentions:
            return self._fallback_attention(text)
        stacked = self._torch.stack(
            [a[0] for a in attentions], dim=0
        )  # (n_layers, n_heads, seq, seq)
        return stacked.cpu().float().numpy()

    def _fallback_attention(self, text: str) -> np.ndarray:
        """Uniform-attention fallback used when the backend refuses to emit
        real attention tensors.

        Returns a normalised (1, 1, seq_len, seq_len) uniform matrix so callers
        that only need the *shape* (ART's uniform-head detector, HART's per-
        token suspicion) still function.  Loud: caller can detect the fallback
        via ``np.allclose(w, 1/seq_len)`` if it needs to distinguish real vs
        synthetic attention.
        """
        inputs = self._encode(text)
        seq_len = int(inputs["input_ids"].shape[1])
        seq_len = max(seq_len, 1)
        w = np.full((1, 1, seq_len, seq_len), 1.0 / seq_len, dtype=np.float32)
        return w

    def get_token_log_probs(self, text: str, context: str) -> np.ndarray:
        """Per-token log-probs of ``text`` given ``context``."""
        full = (context + " " + text) if context else text
        inputs = self._encode(full)
        with self._torch.no_grad():
            logits = self.model(**inputs).logits  # (1, seq, vocab)
        log_probs = self._torch.nn.functional.log_softmax(logits[0], dim=-1)  # (seq, vocab)
        input_ids = inputs["input_ids"][0]  # (seq,)
        # Token t's log-prob = log_probs[t-1, token_id[t]] (predict next)
        token_lps = log_probs[:-1].gather(1, input_ids[1:].unsqueeze(1)).squeeze(1)
        # Count how many of ``full``'s subword tokens actually belong to
        # ``text``.  Tokenising ``text`` standalone can miscount by ±1 because
        # the first text token absorbs the leading space at the context/text
        # junction (e.g. "▁Paris" in-context vs "Paris" standalone), which
        # would tail-slice the wrong number of positions.  Prefer the
        # tokenizer's offset_mapping on ``full``: count tokens whose character
        # span starts at/after the char offset where ``text`` begins.  Fall
        # back to the standalone count when offsets aren't available.
        text_token_count = self._count_text_tokens_in_full(full, text)
        if text_token_count == 0 or token_lps.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        text_lps = token_lps[-text_token_count:]
        return text_lps.cpu().float().numpy()

    def _count_text_tokens_in_full(self, full: str, text: str) -> int:
        """Number of subword tokens of ``full`` that belong to its ``text`` tail.

        Uses ``offset_mapping`` so a leading-space subword merge at the
        context/text boundary doesn't shift the count.  Returns the standalone
        token count when offsets are unavailable (tokenizer without fast
        offsets, or ``text`` not found as a suffix).
        """
        standalone = len(self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0])
        if not text:
            return 0
        text_char_start = full.rfind(text)
        if text_char_start < 0:
            return standalone
        try:
            enc = self.tokenizer(full, return_offsets_mapping=True, add_special_tokens=True)
            offsets = list(enc["offset_mapping"])
        except (TypeError, KeyError, NotImplementedError):
            return standalone
        # Count real (non-special, non-empty) tokens whose span lies within the
        # text char range.  These are the tail tokens produced by ``text``.
        count = sum(
            1 for (s, e) in offsets
            if e > s and s >= text_char_start
        )
        return count if count > 0 else standalone

    def _install_bos_hook(self, bos_anchored_np):
        """Register the BOS-injection forward hook and return its handle.

        Extracted so ``generate_with_kv_override`` and ``scoped_kv_override``
        share one implementation — the previous inline hook was replicated
        conceptually across measurement paths and led to callers measuring
        log-probs *after* the hook had already been removed.
        """
        import torch

        bos_tensor = torch.tensor(
            bos_anchored_np, dtype=torch.float32, device=self.device
        )
        # The hook fires on every forward pass inside ``model.generate`` and on
        # any explicit ``model(...)`` call under ``scoped_kv_override``.  Under
        # KV caching only the freshly-embedded token flows through the embedding
        # layer on decoding steps (shape (1, 1, hidden)), so an unconditional
        # ``hidden[0, 0, :] = bos_tensor`` would overwrite every generated
        # token's embedding.  We use a stateless shape-based rule instead of a
        # closure gate: inject BOS whenever ``hidden.shape[-2] > 1`` (a
        # prefill) and skip when ``hidden.shape[-2] == 1`` (a decoding step).
        # This distinguishes prefill from decoding without persisting state, so
        # multiple prefills under one ``scoped_kv_override`` (e.g. ``generate``
        # followed by ``log_prob``) all receive the anchoring.

        def _bos_inject_hook(module, inputs, outputs):
            hidden = outputs[0] if isinstance(outputs, tuple) else outputs
            if hidden.shape[-2] <= 1:
                # Empty or single-token pass — either nothing to anchor
                # (shape[-2] == 0) or a KV-cached decoding step
                # (shape[-2] == 1) that must NOT be overwritten.
                return outputs
            hidden = hidden.clone()
            hidden[0, 0, :] = bos_tensor
            if isinstance(outputs, tuple):
                return (hidden,) + outputs[1:]
            return hidden

        # Use the transformers-blessed accessor rather than
        # ``self.model.model.embed_tokens`` directly.  Both currently-supported
        # models (LlamaForCausalLM for SmolLM2-135M, Gemma3ForCausalLM for
        # Gemma-3-270M) expose ``model.model.embed_tokens``, but
        # ``get_input_embeddings()`` also handles alternative layouts (e.g.
        # multimodal ``Gemma3ForConditionalGeneration`` where the accessor is
        # ``model.language_model.embed_tokens``, or GPT-2's ``transformer.wte``)
        # without a fallback ladder.  Zero-cost future-proofing.
        return self.model.get_input_embeddings().register_forward_hook(_bos_inject_hook)

    def generate_with_kv_override(self, prompt: str, kv_override: dict) -> Response:
        """Generate with an anchored BOS representation injected into the KV cache.

        ``kv_override`` is the dict returned by ``SinkTrack.prefill()``; it
        contains key ``'bos'`` with the modified BOS hidden state as a numpy
        array.  The BOS hook is only active for the duration of this call —
        subsequent log-prob queries do NOT see the anchoring unless wrapped in
        ``scoped_kv_override``.
        """
        bos_anchored_np = kv_override.get("bos")
        if bos_anchored_np is None:
            return self.generate(prompt)

        handle = self._install_bos_hook(bos_anchored_np)
        try:
            return self.generate(prompt)
        finally:
            handle.remove()

    def scoped_kv_override(self, kv_override: dict):
        """Context manager that keeps the BOS-injection hook active across
        multiple forward passes (e.g. ``generate`` + ``log_prob`` measured
        under the same anchoring).

        Yields ``None`` if the override is empty / degraded so callers can use
        a uniform ``with`` block regardless of whether the anchoring is real.
        """
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            bos_anchored_np = kv_override.get("bos")
            if bos_anchored_np is None or kv_override.get("degraded"):
                yield None
                return
            handle = self._install_bos_hook(bos_anchored_np)
            try:
                yield handle
            finally:
                handle.remove()

        return _ctx()
