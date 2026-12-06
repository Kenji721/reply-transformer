#!/usr/bin/env python3
"""Unit and contract tests for Step 6 final comparison harness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_step6_final_comparison import (  # noqa: E402
    is_persona_relevant_category,
    parse_mlx_stream,
    sanitize_public_check,
    verify_step6_contracts,
)


@dataclass
class _MockResp:
    text: str
    generation_tokens: int
    finish_reason: str | None = None


def test_contracts_and_sealed_persona_split() -> None:
    hashes, test_rows = verify_step6_contracts()
    assert len(test_rows) == 35
    assert "synth_test_sha256" in hashes
    prel_true = sum(1 for r in test_rows if is_persona_relevant_category(r["category"]))
    prel_false = len(test_rows) - prel_true
    assert prel_true == 19, f"Expected 19 persona_relevant sealed items, got {prel_true}"
    assert prel_false == 16, f"Expected 16 non-persona sealed items, got {prel_false}"


def test_parse_mlx_stream_eos_length_and_empty() -> None:
    # Stopped cleanly on EOS after 3 text tokens (4th generated token was EOS)
    eos_res = parse_mlx_stream(
        [
            _MockResp("hola", 1, None),
            _MockResp(" we\ncomo", 3, None),
            _MockResp(" andas", 4, "stop"),
        ]
    )
    assert eos_res["reply"] == "hola we\ncomo andas"
    assert eos_res["tokens"] == 3
    assert eos_res["stopped_on_eos"] is True
    assert eos_res["bubbles"] == 2

    # First token was EOS -> 0 content tokens
    empty_eos = parse_mlx_stream([_MockResp("", 1, "stop")])
    assert empty_eos["reply"] == ""
    assert empty_eos["tokens"] == 0
    assert empty_eos["stopped_on_eos"] is True
    assert empty_eos["bubbles"] == 0

    # Hit max_tokens length cap -> all generated tokens are content tokens
    len_res = parse_mlx_stream([_MockResp("a", 1, None), _MockResp("b", 128, "length")])
    assert len_res["reply"] == "ab"
    assert len_res["tokens"] == 128
    assert len_res["stopped_on_eos"] is False
    assert len_res["bubbles"] == 1


def test_sanitize_public_check() -> None:
    forbidden = {"este secreto privado no debe salir", "short"}
    sanitize_public_check({"ok": 1, "mean_bpb": 1.63}, forbidden, label="clean")
    try:
        sanitize_public_check({"leak": "texto con este secreto privado no debe salir aqui"}, forbidden)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on forbidden string leak")


def main() -> None:
    test_contracts_and_sealed_persona_split()
    test_parse_mlx_stream_eos_length_and_empty()
    test_sanitize_public_check()
    print("All Step 6 final comparison verification tests passed.", flush=True)


if __name__ == "__main__":
    main()
