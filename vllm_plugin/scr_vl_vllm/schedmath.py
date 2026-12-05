"""The two pieces of scheduler arithmetic SCR needs, kept free of vLLM.

Both are easy to get subtly wrong and both are cheap to test exhaustively:

  cap()   clip a prefill chunk so it stops where the next relocated span begins
  jump()  advance num_computed_tokens past a span, so vLLM allocates its slots and
          continues prefill after it

Invariant they must preserve: for every token position, exactly one of
{prefilled, relocated} applies, and the relocated count never makes
num_computed_tokens exceed the prompt.
"""
from __future__ import annotations

from typing import Optional, Sequence

__all__ = ["cap", "jump", "coverage_ok"]


def cap(num_computed: int, num_new_tokens: int, spans: Sequence[tuple[int, int]],
        prompt_len: int) -> int:
    """Clip `num_new_tokens` to stop at the first span start inside the chunk.

    A chunk that would run into a span is truncated at the span's start, so the
    scheduler's next pass can jump instead of prefilling tokens we are about to copy.
    """
    if num_new_tokens <= 0 or num_computed >= prompt_len:
        return num_new_tokens          # decoding (or resumed output tokens): not ours to cap
    # never prefill past the prompt
    end = min(num_computed + num_new_tokens, prompt_len)
    for lo, _hi in spans:
        if num_computed < lo < end:
            return lo - num_computed
    return max(0, end - num_computed)


def jump(num_computed: int, spans: Sequence[tuple[int, int]], bi: int,
         prompt_len: int) -> Optional[tuple[int, int, int]]:
    """If a span starts exactly at `num_computed`, return (n_tokens, lo, hi).

    Refuses to jump when it would consume the whole remaining prompt: a request must
    always have at least one token left to prefill, otherwise vLLM has nothing to sample.
    """
    if bi >= len(spans):
        return None
    lo, hi = spans[bi]
    if num_computed != lo:
        return None
    n = hi - lo
    if n <= 0 or num_computed + n >= prompt_len:
        return None
    return n, lo, hi


def coverage_ok(prefix: int, spans: Sequence[tuple[int, int]], prompt_len: int) -> bool:
    """prefix, spans and the gaps between them must tile [0, prompt_len) exactly."""
    if prefix < 0 or prompt_len < 0:
        return False
    cur = prefix
    for lo, hi in sorted(spans):
        if lo != cur or hi <= lo:
            return False
        cur = hi
    return cur <= prompt_len and (cur == prompt_len or cur < prompt_len)
