"""Tests for AICoreJudge — the concrete FrontierJudge backed by SAP AI Core.

These tests do NOT hit the network.  The AI Core ``completion`` call and the
``set_aicore_config`` wiring are monkeypatched, so the suite exercises the
parsing, caching, protocol-conformance, and neutral-degradation logic offline.
A separate real-API smoke check lives outside the test suite (see the plan /
scratch verification), since it requires live credentials.
"""
from __future__ import annotations

import sys
import types

import pytest

from veritas.core.judge import FrontierJudge, prefers_first


@pytest.fixture
def patched_aicore(monkeypatch):
    """Provide a fake ``sap_cloud_sdk.aicore`` module and reset the wiring guard.

    Returns a mutable dict holding ``replies`` (a queue-ish callable) so each
    test can control what the fake ``completion`` returns.
    """
    import veritas.core.aicore_judge as aj

    # Reset the process-global "already wired" guard so load_aicore_env runs.
    monkeypatch.setattr(aj, "_AICORE_READY", False)

    state = {"reply": "yes", "calls": 0}

    def _fake_completion(*, model, messages, max_tokens, temperature):
        state["calls"] += 1
        content = state["reply"]
        msg = types.SimpleNamespace(content=content)
        choice = types.SimpleNamespace(message=msg)
        return types.SimpleNamespace(choices=[choice])

    fake_mod = types.SimpleNamespace(
        set_aicore_config=lambda *a, **k: None,
        completion=_fake_completion,
    )
    monkeypatch.setitem(sys.modules, "sap_cloud_sdk.aicore", fake_mod)
    # load_aicore_env imports set_aicore_config from the module; completion is
    # imported inside _complete.  Both resolve to fake_mod via sys.modules.
    return state


def _judge(tmp_path, cache=False):
    from veritas.core.aicore_judge import AICoreJudge

    # env_path points nowhere so no real .env is read; cache disabled by default.
    return AICoreJudge(cache=cache, env_path=tmp_path / "nonexistent.env")


def test_satisfies_protocol(patched_aicore, tmp_path):
    assert isinstance(_judge(tmp_path), FrontierJudge)


def test_equivalent_parses_yes_no(patched_aicore, tmp_path):
    j = _judge(tmp_path)
    patched_aicore["reply"] = "Yes, they are equivalent."
    assert j.equivalent("a", "b") is True
    patched_aicore["reply"] = "No."
    assert j.equivalent("a", "c") is False


def test_score_parses_and_clamps(patched_aicore, tmp_path):
    j = _judge(tmp_path)
    patched_aicore["reply"] = "0.87"
    assert abs(j.score("q", candidate="a") - 0.87) < 1e-9
    patched_aicore["reply"] = "1.5"          # out of range → clamp
    assert j.score("q", candidate="a") == 1.0
    patched_aicore["reply"] = "-0.2"         # negative → clamp to 0
    assert j.score("q", candidate="a") == 0.0


def test_confidence_default_on_unparseable(patched_aicore, tmp_path):
    j = _judge(tmp_path)
    patched_aicore["reply"] = "I cannot say."
    assert j.confidence("claim") == 0.5


def test_prefers_first_uses_score(patched_aicore, tmp_path):
    j = _judge(tmp_path)
    # Both options score the same fixed reply → tie → second wins (strict >).
    patched_aicore["reply"] = "0.9"
    assert prefers_first(j, "q", "A", "B") is False


def test_cache_avoids_second_call(patched_aicore, tmp_path):
    from veritas.core.aicore_judge import AICoreJudge, JudgeCache

    cache = JudgeCache(path=tmp_path / "cache.json")
    j = AICoreJudge(cache=cache, env_path=tmp_path / "nonexistent.env")
    patched_aicore["reply"] = "yes"
    assert j.equivalent("x", "y") is True
    calls_after_first = patched_aicore["calls"]
    # Identical call → served from cache, no new completion.
    assert j.equivalent("x", "y") is True
    assert patched_aicore["calls"] == calls_after_first
    # Persisted to disk.
    assert (tmp_path / "cache.json").exists()


def test_degrades_to_neutral_on_exception(patched_aicore, tmp_path):
    j = _judge(tmp_path)

    def _boom(**kwargs):
        raise RuntimeError("transport down")

    import veritas.core.aicore_judge as aj
    sys.modules["sap_cloud_sdk.aicore"].completion = _boom

    assert j.equivalent("a", "b") is False
    assert j.consistent("a", "b") is False
    assert j.score("q", candidate="a") == 0.0
    assert j.confidence("claim") == 0.5
    assert j.generate("hi", temperature=0.0) == ""
