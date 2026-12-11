"""Tests for non-Max flush backends (Ollama + DeepSeek fallback) and compile backend routing."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_modules(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WIKI_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("WIKI_STATE_DIR", str(tmp_path / "state"))
    for name in ("config", "flush", "compile"):
        sys.modules.pop(name, None)
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    config = importlib.import_module("config")
    flush = importlib.import_module("flush")
    return config, flush


def test_flush_defaults_to_ollama_and_strips_think_blocks(tmp_path, monkeypatch):
    monkeypatch.delenv("WIKI_FLUSH_BACKEND", raising=False)
    _, flush = load_modules(tmp_path, monkeypatch)
    assert flush.FLUSH_BACKEND == "ollama"

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "qwen3:14b",
                "choices": [
                    {
                        "message": {
                            "content": "<think>internal</think>\n**Context:** Switched reader model."
                        }
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 12},
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await flush.run_flush_ollama("test prompt", client=client)

    out = asyncio.run(run())
    assert out == "**Context:** Switched reader model."
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["json"]["model"] == "qwen3:14b"
    assert captured["json"]["reasoning_effort"] == "none"


def test_flush_ollama_falls_back_to_deepseek_when_unreachable(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_FLUSH_BACKEND", "ollama")
    monkeypatch.setenv("WIKI_FLUSH_FALLBACK", "deepseek")
    _, flush = load_modules(tmp_path, monkeypatch)
    calls = []

    async def fake_ollama(prompt):
        calls.append("ollama")
        return "FLUSH_ERROR: Ollama ConnectError: connection refused"

    async def fake_deepseek(prompt):
        calls.append("deepseek")
        return "FLUSH_OK"

    monkeypatch.setattr(flush, "run_flush_ollama", fake_ollama)
    monkeypatch.setattr(flush, "run_flush_deepseek", fake_deepseek)
    assert asyncio.run(flush.run_flush("some context")) == "FLUSH_OK"
    assert calls == ["ollama", "deepseek"]


def test_flush_rollback_env_routes_directly_to_claude(tmp_path, monkeypatch):
    monkeypatch.setenv("WIKI_FLUSH_BACKEND", "claude")
    _, flush = load_modules(tmp_path, monkeypatch)
    calls = []

    async def fake_claude(prompt):
        calls.append("claude")
        return "FLUSH_OK"

    async def forbidden(prompt):
        raise AssertionError("Non-claude backend must not be called when WIKI_FLUSH_BACKEND=claude")

    monkeypatch.setattr(flush, "run_flush_claude", fake_claude)
    monkeypatch.setattr(flush, "run_flush_ollama", forbidden)
    monkeypatch.setattr(flush, "run_flush_deepseek", forbidden)
    assert asyncio.run(flush.run_flush("some context")) == "FLUSH_OK"
    assert calls == ["claude"]


def test_deepseek_flush_posts_to_openrouter_and_maps_429_to_paused(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    _, flush = load_modules(tmp_path, monkeypatch)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-or-key"
        body = json.loads(request.content)
        assert body["model"] == "deepseek/deepseek-v4.1-flash-1017"
        return httpx.Response(
            200,
            json={
                "model": "deepseek/deepseek-v4.1-flash-1017",
                "choices": [{"message": {"content": "FLUSH_OK"}}],
                "usage": {"cost": 0.00009, "prompt_tokens": 100, "completion_tokens": 4},
            },
        )

    def limit_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as c1:
            r1 = await flush.run_flush_deepseek("p", client=c1)
        async with httpx.AsyncClient(transport=httpx.MockTransport(limit_handler)) as c2:
            r2 = await flush.run_flush_deepseek("p", client=c2)
        return r1, r2

    r1, r2 = asyncio.run(run())
    assert r1 == "FLUSH_OK"
    assert r2.startswith("FLUSH_PAUSED")


def test_compile_backend_resolution_prevents_openrouter_sonnet_billing_trap(tmp_path, monkeypatch):
    monkeypatch.delenv("WIKI_COMPILE_BACKEND", raising=False)
    monkeypatch.delenv("WIKI_COMPILE_MODEL", raising=False)
    fake_bin = tmp_path / "claude-deepseek"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("WIKI_CLAUDE_DEEPSEEK_BIN", str(fake_bin))
    config, _ = load_modules(tmp_path, monkeypatch)
    assert config.resolve_compile_backend() == (
        "deepseek",
        "deepseek/deepseek-v4.1-flash-1017",
        str(fake_bin),
    )

    # Even if WIKI_COMPILE_MODEL=claude-sonnet-5-5 is present, deepseek backend must not pass it.
    monkeypatch.setenv("WIKI_COMPILE_MODEL", "claude-sonnet-5-5")
    assert config.resolve_compile_backend() == (
        "deepseek",
        "deepseek/deepseek-v4.1-flash-1017",
        str(fake_bin),
    )

    # Explicit rollback to Claude Max login still works.
    monkeypatch.setenv("WIKI_COMPILE_BACKEND", "claude")
    assert config.resolve_compile_backend() == ("claude", "claude-sonnet-5-5", None)

    monkeypatch.setenv("WIKI_COMPILE_BACKEND", "bogus")
    with pytest.raises(ValueError, match="Unsupported WIKI_COMPILE_BACKEND"):
        config.resolve_compile_backend()


def test_openrouter_key_ref_points_to_wiki_cost_center(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config, flush = load_modules(tmp_path, monkeypatch)
    assert config.OPENROUTER_KEY_OP_REF == "op://Dev/OpenRouter WattsLab - Wiki/credential"

    seen_cmd = []

    class FakeResult:
        returncode = 0
        stdout = "fake-wiki-or-key\n"
        stderr = ""

    def fake_run(cmd, **kwargs):
        seen_cmd.append(cmd)
        return FakeResult()

    monkeypatch.setattr(flush.subprocess, "run", fake_run)
    assert flush._load_openrouter_key() == "fake-wiki-or-key"
    assert seen_cmd == [["op-cache", "read", "op://Dev/OpenRouter WattsLab - Wiki/credential"]]

    opts = config.lean_sdk_options(env={"CLAUDE_DEEPSEEK_KEY_REF": config.OPENROUTER_KEY_OP_REF})
    assert opts.env == {
        "CLAUDE_INVOKED_BY": "memory_flush",
        "CLAUDE_DEEPSEEK_KEY_REF": "op://Dev/OpenRouter WattsLab - Wiki/credential",
    }
