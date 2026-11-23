"""INFRA TRACK. KV-cache rebuild algorithms after a context edit.

A rebuilder is a function  f(engine, old_state, new_blocks, **params) -> (state, logits, stats)
where `stats` follows vctx.engine.new_stats(). Register new algorithms with @register("name") in a module under
vctx/infra/ and import it below. The edit track always uses the frozen exact rebuilder EDIT_TRACK_REBUILDER.
"""
REBUILDERS = {}
EDIT_TRACK_REBUILDER = "prefix"   # exact (up to fp order) and cheaper than full; frozen for the edit track
REFERENCE = "full"                # exact reference every infra-track run is compared against


def register(name):
    def deco(fn):
        REBUILDERS[name] = fn
        return fn
    return deco


def parse_spec(spec):
    """'scr:K=6,r=0' -> ('scr', {'K': 6, 'r': 0}); values are int/float when they parse."""
    name, _, args = spec.partition(":")
    params = {}
    for kv in filter(None, args.split(",")):
        k, _, v = kv.partition("=")
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        params[k] = v
    if name not in REBUILDERS:
        raise KeyError(f"unknown rebuilder {name!r}; known: {sorted(REBUILDERS)}")
    return name, params


def spec_label(name, params):
    return name + ("" if not params else ":" + ",".join(f"{k}={v}" for k, v in sorted(params.items())))


@register("full")
def full(engine, old, blocks):
    return engine.run_full(blocks)


@register("prefix")
def prefix(engine, old, blocks):
    return engine.run_prefix(old, blocks)


@register("scr")
def scr(engine, old, blocks, K=6, r=0):
    return engine.run_scr(old, blocks, K=K, r=r)


from . import contrib  # noqa: E402,F401  (new infra algorithms live there)
