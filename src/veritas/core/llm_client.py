"""LLMClient implementations: Mock (deterministic) and HuggingFace (real API)."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path


import numpy as np

from veritas.core.types import LLMClient, Response

HIDDEN_DIM = 64  # compact hidden dimension for tests


def _load_dotenv() -> None:
    """Load .env from CWD or any parent directory, if present."""
    try:
        from dotenv import load_dotenv  # type: ignore[import]
        load_dotenv()
        return
    except ImportError:
        pass
    for directory in [Path.cwd(), *Path(__file__).parents]:
        candidate = directory / ".env"
        if candidate.exists():
            for line in candidate.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, val = line.partition("=")
                    os.environ.setdefault(key.strip(), val.strip())
            break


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
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    def generate(self, prompt: str, temperature: float = 1.0) -> Response:
        digest = int(hashlib.md5(f"{prompt}{temperature}".encode()).hexdigest(), 16)
        text = f"response_{digest % 1000}"
        logprob = -abs(math.sin(digest))
        hiddens = self._hidden_for(prompt)
        return Response(text=text, logprob=logprob, hidden_states=hiddens)

    def log_prob(self, text: str, context: str | None = None) -> float:
        if self.fixed_log_prob is not None:
            return self.fixed_log_prob
        key = f"{text}{context or ''}"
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
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        n_layers, n_heads, seq_len = 2, 4, 8
        w = rng.random((n_layers, n_heads, seq_len, seq_len)).astype(np.float32)
        w /= w.sum(axis=-1, keepdims=True)
        return w

    def get_token_log_probs(self, text: str, context: str) -> np.ndarray:
        tokens = text.split()
        seed = int(hashlib.md5(f"{text}{context}".encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        return -rng.exponential(scale=1.0, size=len(tokens) or 1).astype(np.float32)

    def generate_with_kv_override(self, prompt: str, kv_override: dict) -> Response:
        return self.generate(prompt)

    # ------------------------------------------------------------------
    def _hidden_for(self, text: str) -> np.ndarray:
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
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


def _ensure_model(model_path: str) -> str:
    """Ensure the model at ``model_path`` is present, downloading from HuggingFace if needed.

    Only downloads models whose directory basename is in ``_MODEL_REPO_IDS``
    (``smollm2-135m`` or ``gemma-3-270m``).  If ``config.json`` already exists
    the function returns immediately without downloading.
    """
    dest = Path(model_path)
    sentinel = dest / "config.json"
    if sentinel.exists():
        return str(dest)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("pip install torch transformers") from exc
    repo_id = _MODEL_REPO_IDS.get(dest.name)
    if repo_id is None:
        raise FileNotFoundError(
            f"Model not found at '{dest}'. Only 'smollm2-135m' and 'gemma-3-270m' "
            f"are supported (copy model files there or use the default paths)."
        )
    print(f"[LocalTransformersLLMClient] Model not found at {dest}. "
          f"Downloading {repo_id} from HuggingFace...")
    dest.mkdir(parents=True, exist_ok=True)
    AutoTokenizer.from_pretrained(repo_id).save_pretrained(str(dest))
    AutoModelForCausalLM.from_pretrained(repo_id).save_pretrained(str(dest))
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
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,  # float32 for MPS stability
            output_hidden_states=True,
            output_attentions=True,
        ).to(device)
        self.model.eval()

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.hidden_dim: int = self.model.config.hidden_size

    # ------------------------------------------------------------------
    def _encode(self, text: str):
        return self.tokenizer(text, return_tensors="pt").to(self.device)

    def _forward(self, text: str):
        inputs = self._encode(text)
        with self._torch.no_grad():
            return self.model(**inputs)

    # ------------------------------------------------------------------
    def generate(self, prompt: str, temperature: float = 1.0) -> Response:
        inputs = self._encode(prompt)
        gen_kwargs: dict = dict(
            max_new_tokens=128,
            do_sample=temperature > 1e-3,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if temperature > 1e-3:
            gen_kwargs["temperature"] = float(temperature)
        with self._torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        hidden = self.get_hidden_states(prompt)
        return Response(text=text, logprob=self.log_prob(text, context=prompt), hidden_states=hidden)

    def log_prob(self, text: str, context: str | None = None) -> float:
        """Mean per-token log-prob of ``text`` conditioned on ``context``."""
        token_lps = self.get_token_log_probs(text, context or "")
        if token_lps.size == 0:
            return 0.0
        return float(token_lps.mean())

    def get_hidden_states(self, text: str) -> np.ndarray:
        """Last-layer mean-pooled hidden state, shape (hidden_dim,)."""
        out = self._forward(text)
        last_layer = out.hidden_states[-1]  # (1, seq, hidden)
        return last_layer[0].mean(dim=0).cpu().float().numpy()

    def get_layer_hidden_states(self, text: str, layers: list[int]) -> dict[int, np.ndarray]:
        """Mean-pooled hidden state for each requested layer index."""
        out = self._forward(text)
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
        # out.attentions: tuple of (1, n_heads, seq, seq) per layer
        stacked = self._torch.stack(
            [a[0] for a in out.attentions], dim=0
        )  # (n_layers, n_heads, seq, seq)
        return stacked.cpu().float().numpy()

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
        # Determine how many tokens belong to `text` by encoding it separately.
        # Slicing from the tail is robust against tokenization boundary shifts at
        # the context/text junction (e.g. space-merging subword splits).
        text_token_count = len(self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0])
        if text_token_count == 0 or token_lps.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        text_lps = token_lps[-text_token_count:]
        return text_lps.cpu().float().numpy()

    def generate_with_kv_override(self, prompt: str, kv_override: dict) -> Response:
        """Generate with an anchored BOS representation injected into the KV cache.

        ``kv_override`` is the dict returned by ``SinkTrack.prefill()``; it
        contains key ``'bos'`` with the modified BOS hidden state as a numpy
        array.  We inject it by running a forward pass with a forward hook that
        replaces the BOS position's hidden state before the first attention layer.
        """
        import torch

        bos_anchored_np = kv_override.get("bos")
        if bos_anchored_np is None:
            return self.generate(prompt)

        bos_tensor = torch.tensor(bos_anchored_np, dtype=torch.float32, device=self.device)

        hook_handles = []

        def _bos_inject_hook(module, inputs, outputs):
            # outputs may be a tuple (hidden, ...) or a plain tensor depending on layer
            if isinstance(outputs, tuple):
                hidden = outputs[0]
            else:
                hidden = outputs
            # Guard: skip empty sequences or sequences without a BOS position
            if hidden.shape[-2] == 0:
                return outputs
            # Replace position 0 (BOS) with the anchored representation
            hidden = hidden.clone()
            hidden[0, 0, :] = bos_tensor
            if isinstance(outputs, tuple):
                return (hidden,) + outputs[1:]
            return hidden

        # Hook into the embedding layer output
        hook_handles.append(
            self.model.model.embed_tokens.register_forward_hook(_bos_inject_hook)
        )

        try:
            result = self.generate(prompt)
        finally:
            for h in hook_handles:
                h.remove()

        return result


class HuggingFaceLLMClient:
    """Real LLM client backed by the HuggingFace Inference API.

    Requires ``HF_ACCESS_TOKEN`` in the environment or a ``.env`` file.
    Only used in integration tests (``pytest.mark.integration``).

    Uses ``chat_completion`` via HF's own inference backend (``provider="hf-inference"``),
    bypassing third-party routing.  Default model: ``Qwen/Qwen2.5-7B-Instruct``.
    """

    MODEL = "Qwen/Qwen2.5-7B-Instruct"

    def __init__(self, model: str = MODEL, hidden_dim: int = HIDDEN_DIM) -> None:
        try:
            from huggingface_hub import InferenceClient  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("pip install huggingface_hub") from exc

        _load_dotenv()
        token = os.environ.get("HF_ACCESS_TOKEN") or os.environ.get("HF_TOKEN")
        if not token:
            raise EnvironmentError("HF_ACCESS_TOKEN not set")
        # No explicit provider — let huggingface_hub auto-select the best
        # available inference backend for the given model.
        self._client = InferenceClient(token=token)
        self.model = model
        self.hidden_dim = hidden_dim

    def generate(self, prompt: str, temperature: float = 1.0) -> Response:
        response = self._client.chat_completion(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=max(temperature, 1e-3),
        )
        text = (response.choices[0].message.content or "").strip()
        return Response(text=text, logprob=0.0, hidden_states=self._pseudo_hidden(text))

    def log_prob(self, text: str, context: str | None = None) -> float:
        """Approximate log-prob via a confidence rating prompt (0-10 → log-space)."""
        prompt = (
            "Rate the factual confidence of this statement on a scale 0-10 "
            "(10=certainly true, 0=certainly false). "
            f"Context: {context or 'none'}. Statement: {text}. "
            "Reply with ONLY a single integer 0-10."
        )
        response = self._client.chat_completion(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=4,
            temperature=1e-3,
        )
        raw = (response.choices[0].message.content or "5").strip()
        digits = [c for c in raw if c.isdigit()]
        try:
            score = max(0, min(10, int(digits[0])))
        except (ValueError, IndexError):
            score = 5
        # Map [0,10] → log-prob in [-10, -0.1]
        return math.log((score + 0.5) / 10.5)

    def get_hidden_states(self, text: str) -> np.ndarray:
        return self._pseudo_hidden(text)

    def get_layer_hidden_states(self, text: str, layers: list[int]) -> dict[int, np.ndarray]:
        return {layer: self._pseudo_hidden(f"{text}_layer{layer}") for layer in layers}

    def get_attention_weights(self, text: str) -> np.ndarray:
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        n_layers, n_heads, seq_len = 2, 4, 8
        w = rng.random((n_layers, n_heads, seq_len, seq_len)).astype(np.float32)
        w /= w.sum(axis=-1, keepdims=True)
        return w

    def get_token_log_probs(self, text: str, context: str) -> np.ndarray:
        tokens = text.split()
        seed = int(hashlib.md5(f"{text}{context}".encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        return -rng.exponential(scale=1.0, size=len(tokens) or 1).astype(np.float32)

    def generate_with_kv_override(self, prompt: str, kv_override: dict) -> Response:
        return self.generate(prompt)

    def _pseudo_hidden(self, text: str) -> np.ndarray:
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
        return np.random.default_rng(seed).standard_normal(self.hidden_dim)
