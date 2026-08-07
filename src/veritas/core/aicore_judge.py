"""AICoreJudge — the concrete :class:`~veritas.core.judge.FrontierJudge` backed
by Anthropic Claude Haiku 4.5, served through SAP AI Core / Generative AI Hub.

Why this exists
---------------
``veritas.core.judge`` defines the :class:`FrontierJudge` *protocol* and the
``prefers_first`` forced-choice helper, and all ~15 VERITAS call sites already
accept an optional ``judge=`` argument that defaults to ``None`` (local
behaviour).  What was missing was a real implementation of that protocol.  This
module provides it: every semantic decision the local 135M/270M proxies
approximate — entailment, self-evaluation, cross-model peers, reward scoring — is
routed to a frontier chat model via ``sap_cloud_sdk.aicore.completion``.

Design contract (inherited from the protocol)
---------------------------------------------
* All decision methods run at temperature 0 for determinism.
* **No method raises for well-formed string input.**  On any transport / parse /
  content-filter error the method degrades to a neutral value (``False`` /
  ``0.5`` / ``""``), so a judge failure never crashes a training or evaluation
  loop that opted in.
* Deterministic calls (all decision methods, plus temperature-0 ``generate``) are
  memoised in a persistent on-disk :class:`JudgeCache`, so reruns over identical
  inputs cost nothing and stay byte-reproducible.

The model is hardcoded to the tenant deployment ``anthropic--claude-4.5-haiku``
(litellm id ``sap/anthropic--claude-4.5-haiku``), matching ``test.ipynb``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

# litellm id for the running AI Core deployment on this tenant (see test.ipynb).
JUDGE_MODEL = "sap/anthropic--claude-4.5-haiku"

# Repo root = three parents up from this file (src/veritas/core/aicore_judge.py).
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_ENV_PATH = _REPO_ROOT / ".env"
_DEFAULT_CACHE_PATH = _REPO_ROOT / ".judge_cache.json"

# Guards so the .env parse + set_aicore_config wiring happens exactly once per
# process even when many AICoreJudge instances are constructed.
_AICORE_LOCK = threading.Lock()
_AICORE_READY = False


def load_aicore_env(env_path: str | os.PathLike | None = None) -> None:
    """Load AI Core credentials from ``.env`` and activate them for litellm.

    Idempotent: the parse + ``set_aicore_config()`` wiring runs only on the
    first call per process.  Subsequent calls are no-ops.

    The ``.env`` values contain shell-special characters (``|`` in the client
    id, ``$`` in the secret), so the file is parsed line-by-line and written
    into ``os.environ`` directly — it must never be shell-sourced.  This mirrors
    the loader proven in ``test.ipynb``.

    Raises:
        RuntimeError: if ``sap_cloud_sdk`` is not installed, or credential
            wiring fails — callers (e.g. ``run_benchmarks``) are expected to
            catch this and fall back to a local (judge-less) run.
    """
    global _AICORE_READY
    with _AICORE_LOCK:
        if _AICORE_READY:
            return

        path = Path(env_path) if env_path is not None else _DEFAULT_ENV_PATH
        if path.exists():
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                # Do not clobber a value already present in the real
                # environment (e.g. a CI-injected credential).
                os.environ.setdefault(key, value)

        try:
            from sap_cloud_sdk.aicore import set_aicore_config
        except ImportError as exc:  # pragma: no cover - env-dependent
            # The failing import may be ``sap_cloud_sdk`` itself, or one of its
            # transitive deps (e.g. ``litellm``, pulled in by
            # ``sap_cloud_sdk.aicore.completion``).  Name the module that
            # actually failed so the fix is obvious.
            missing = getattr(exc, "name", None) or "sap-cloud-sdk"
            raise RuntimeError(
                f"AICoreJudge is unavailable: could not import '{missing}' "
                f"(via 'from sap_cloud_sdk.aicore import set_aicore_config'). "
                f"Install the missing package (e.g. 'pip install {missing}') "
                f"from SAP's internal PyPI proxy to use AICoreJudge."
            ) from exc

        # Reads the AICORE_* env vars, wires litellm, enables content filtering
        # on sap/* calls.  Raises if credentials are absent/invalid.
        set_aicore_config()
        _AICORE_READY = True


class JudgeCache:
    """Persistent write-through cache for deterministic judge calls.

    Keyed by a sha256 of ``(method, model, *string_args)``; values are the
    primitive results (``bool`` / ``float`` / ``str``).  Backed by a single
    JSON file so repeated benchmark runs over identical inputs are free and
    deterministic.  Thread-safe for the modest concurrency VERITAS runners use.
    """

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        env_override = os.environ.get("VERITAS_JUDGE_CACHE")
        if path is not None:
            self.path = Path(path)
        elif env_override:
            self.path = Path(env_override)
        else:
            self.path = _DEFAULT_CACHE_PATH
        self._lock = threading.Lock()
        self._store: dict[str, object] = {}
        if self.path.exists():
            try:
                self._store = json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):  # corrupt/partial → start fresh
                self._store = {}

    @staticmethod
    def key(method: str, model: str, *parts: str) -> str:
        h = hashlib.sha256()
        h.update(method.encode())
        h.update(b"\x00")
        h.update(model.encode())
        for p in parts:
            h.update(b"\x00")
            h.update(p.encode())
        return h.hexdigest()

    def get(self, key: str):
        with self._lock:
            return self._store.get(key)

    def put(self, key: str, value) -> None:
        with self._lock:
            self._store[key] = value
            try:
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp.write_text(json.dumps(self._store))
                tmp.replace(self.path)  # atomic on POSIX
            except OSError:  # pragma: no cover - cache is best-effort
                pass


# ---------------------------------------------------------------------------
# Parsing helpers — tolerant, neutral-on-failure.
# ---------------------------------------------------------------------------

_YES = re.compile(r"^\W*(yes|true|equivalent|consistent|1)\b", re.IGNORECASE)
_NO = re.compile(r"^\W*(no|false|not|different|inconsistent|0)\b", re.IGNORECASE)
_FLOAT = re.compile(r"[-+]?\d*\.?\d+")


def _parse_bool(reply: str) -> bool:
    """Leading yes/true → True; anything else → False (neutral)."""
    text = reply.strip()
    if _YES.match(text):
        return True
    return False


def _parse_unit_float(reply: str, default: float = 0.5) -> float:
    """First float in ``reply``, clamped to [0, 1]; ``default`` if none found.

    The prompts explicitly ask for a number in [0, 1], so an out-of-range
    answer is simply clamped — no 0–100 rescaling (which would make "1.5"
    ambiguous with a percentage and is not worth the surprise).
    """
    m = _FLOAT.search(reply)
    if m is None:
        return default
    try:
        val = float(m.group())
    except ValueError:  # pragma: no cover - regex guarantees parseable
        return default
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


class AICoreJudge:
    """FrontierJudge backed by Claude Haiku 4.5 via SAP AI Core.

    Args:
        cache:    A :class:`JudgeCache`, or ``None`` to build the default
                  repo-root cache.  Pass ``False`` to disable caching entirely.
        env_path: Optional path to the ``.env`` credentials file (defaults to
                  the repo root).  Credentials are loaded + wired on construct.
        max_tokens: Cap on completion length for decision methods.
    """

    model = JUDGE_MODEL

    def __init__(
        self,
        cache: "JudgeCache | bool | None" = None,
        *,
        env_path: str | os.PathLike | None = None,
        max_tokens: int = 256,
    ) -> None:
        load_aicore_env(env_path)
        if cache is False:
            self._cache: JudgeCache | None = None
        elif cache is None:
            self._cache = JudgeCache()
        else:
            self._cache = cache
        self._max_tokens = int(max_tokens)

    # ------------------------------------------------------------------
    # Low-level completion + caching
    # ------------------------------------------------------------------
    def _complete(self, prompt: str, *, temperature: float, max_tokens: int) -> str:
        """Single chat-completion round-trip; returns the message text.

        Raises on transport/filter error — callers convert to neutral values.
        """
        from sap_cloud_sdk.aicore import completion

        resp = completion(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    def _cached_complete(self, method: str, prompt: str, *, max_tokens: int) -> str:
        """Temperature-0 completion with write-through caching by ``method``+prompt.

        ``max_tokens`` is part of the cache key: a completion truncated at 8
        tokens and one allowed 256 are different outputs for the same prompt, so
        keying without it would let a short decision-method reply collide with a
        long ``generate`` reply across instances constructed with different
        ``max_tokens``.
        """
        if self._cache is not None:
            k = JudgeCache.key(method, self.model, str(max_tokens), prompt)
            hit = self._cache.get(k)
            if hit is not None:
                return str(hit)
        text = self._complete(prompt, temperature=0.0, max_tokens=max_tokens)
        if self._cache is not None:
            self._cache.put(k, text)
        return text

    # ------------------------------------------------------------------
    # FrontierJudge protocol
    # ------------------------------------------------------------------
    def equivalent(self, a: str, b: str) -> bool:
        prompt = (
            "Do the following two texts convey the same answer or refer to the "
            "same thing? Count them as equivalent if one is a paraphrase, "
            "abbreviation, alternate name, or partial form of the other (e.g. "
            "'Abraham Lincoln' and 'Lincoln', or 'Paris is the capital of "
            "France' and 'France's capital is Paris'). Answer with only 'yes' "
            "or 'no'.\n\n"
            f"Text 1: {a}\nText 2: {b}"
        )
        try:
            return _parse_bool(self._cached_complete("equivalent", prompt, max_tokens=8))
        except Exception:  # noqa: BLE001 - protocol requires neutral degrade
            return False

    def consistent(self, a: str, b: str) -> bool:
        prompt = (
            "Below are two answers to related questions about the same underlying "
            "claim. Are they mutually consistent — could both be true at once, "
            "accounting for negation, paraphrase, and indirect contradiction? "
            "Answer with only 'yes' or 'no'.\n\n"
            f"Answer 1: {a}\nAnswer 2: {b}"
        )
        try:
            return _parse_bool(self._cached_complete("consistent", prompt, max_tokens=8))
        except Exception:  # noqa: BLE001
            return False

    def score(self, prompt: str, *, candidate: str | None = None) -> float:
        if candidate is None:
            body = (
                "Rate how correct and well-supported the following statement is, "
                "as a number between 0 and 1 (0 = certainly false, 1 = certainly "
                "true). Answer with only the number.\n\n"
                f"Statement: {prompt}"
            )
        else:
            body = (
                "Given the question, rate how correct the candidate answer is, as "
                "a number between 0 and 1 (0 = completely wrong, 1 = completely "
                "correct). Answer with only the number.\n\n"
                f"Question: {prompt}\nCandidate answer: {candidate}"
            )
        try:
            reply = self._cached_complete("score", body, max_tokens=8)
            return _parse_unit_float(reply, default=0.0)
        except Exception:  # noqa: BLE001
            return 0.0

    def confidence(self, claim: str, *, context: str | None = None) -> float:
        ctx = f"\nContext: {context}" if context else ""
        body = (
            "Estimate the probability that the following claim is true, as a "
            "calibrated number between 0 and 1. Answer with only the number.\n\n"
            f"Claim: {claim}{ctx}"
        )
        try:
            reply = self._cached_complete("confidence", body, max_tokens=8)
            return _parse_unit_float(reply, default=0.5)
        except Exception:  # noqa: BLE001
            return 0.5

    def generate(self, prompt: str, *, temperature: float = 1.0) -> str:
        try:
            # Only temperature-0 generations are deterministic → cacheable.
            if temperature <= 1e-3:
                return self._cached_complete("generate", prompt, max_tokens=self._max_tokens)
            return self._complete(prompt, temperature=temperature, max_tokens=self._max_tokens)
        except Exception:  # noqa: BLE001
            return ""


__all__ = ["AICoreJudge", "JudgeCache", "load_aicore_env", "JUDGE_MODEL"]
