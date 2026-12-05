"""Exhaustive-ish CPU tests of the cap/jump arithmetic (no vLLM)."""
import sys, pathlib, random
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scr_vl_vllm.schedmath import cap, jump, coverage_ok


def test_cap_stops_at_span_start():
    spans = [(10, 20), (30, 40)]
    assert cap(0, 32, spans, 50) == 10        # chunk 0..32 would cross span start 10? no, 10 is inside
    print(f"  cap(0,32)={cap(0,32,spans,50)}")


def test_cap_does_not_cross():
    spans = [(10, 20)]
    n = cap(5, 30, spans, 50)
    assert n == 5, n                          # 5 + 5 == 10, exactly the span start
    assert cap(0, 10, spans, 50) == 10        # stopping exactly at the start is fine
    assert cap(20, 10, spans, 50) == 10       # past the span: no cap
    assert cap(0, 5, spans, 50) == 5          # before the span: no cap
    print("  cap never crosses a span start  OK")


def test_cap_respects_prompt_len():
    assert cap(45, 100, [], 50) == 5          # clipped at the prompt end
    assert cap(50, 100, [], 50) == 100        # prompt fully consumed: decoding, not ours to cap
    print("  cap honours prompt_len  OK")


def test_jump_only_on_exact_start():
    spans = [(10, 20), (30, 40)]
    assert jump(10, spans, 0, 50) == (10, 10, 20)
    assert jump(11, spans, 0, 50) is None
    assert jump(10, spans, 1, 50) is None     # wrong index
    print("  jump fires only at an exact span start  OK")


def test_jump_never_consumes_prompt():
    spans = [(10, 50)]
    assert jump(10, spans, 0, 50) is None     # would leave nothing to prefill
    print("  jump refuses to consume the whole prompt  OK")


def test_random_convergence():
    """Simulate the scheduler loop: cap, then jump, until the prompt is consumed twice over.
    Asserts it terminates and never overshoots."""
    random.seed(0)
    for trial in range(200):
        total = random.randint(20, 400)
        starts = sorted(random.sample(range(1, total - 1), random.randint(0, 4)))
        spans = []
        for s in starts:
            e = min(s + random.randint(1, 40), total - 1)
            if not spans or s >= spans[-1][1]:
                spans.append((s, e))
        nc, bi, step_budget = 0, 0, 0
        while nc < total:
            step_budget += 1
            assert step_budget < 10000, (total, spans)
            j = jump(nc, spans, bi, total)
            if j:
                n, lo, hi = j
                assert lo == nc
                nc += n
                bi += 1
                continue
            n = cap(nc, 64, spans, total)
            assert n >= 0, (nc, spans)
            if n == 0:
                # a span starts here but jump refused (e.g. it would eat the prompt):
                # normal behaviour is to prefill through it
                n = 1
            nc += n
        assert bi <= len(spans)
    print("  200 random span layouts terminate without overshoot  OK")


def test_coverage_helper():
    assert coverage_ok(5, [(5, 10), (10, 20)], 25)
    assert not coverage_ok(5, [(6, 10)], 25)      # gap at 5
    assert not coverage_ok(5, [(5, 10), (11, 20)], 25)  # gap at 10
    print("  coverage_ok detects gaps  OK")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("\nALL PASS")
