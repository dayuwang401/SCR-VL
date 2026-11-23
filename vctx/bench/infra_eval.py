"""Infra-only evaluation harness: replay frozen edit traces, compare each rebuilder against the exact recompute.

No answers, no accuracy: a rebuilder is judged on (a) how close its cache is to the exact one and (b) what it cost.
Optionally `--with-answer` also records the option prediction, purely as a cross-check.
"""
import time
import zlib

import torch

from ..infra import REBUILDERS, REFERENCE, spec_label
from ..infra import metrics as M
from ..infra import traces as T
from . import results as R

REF_LABEL = spec_label(REFERENCE, {})


def _slices_of(engine, blocks):
    return engine.layout(blocks)[1]


def _region_ranges(blocks, slices, j, reloc_ids):
    """Token ranges of the new sequence, split into prefix / relocated / recomputed."""
    pre = [(0, slices[j][0])] if j > 0 else []
    rel, rec = [], []
    for i in range(j, len(blocks)):
        b, sl = blocks[i], slices[i]
        (rel if (b.kind == "seg" and b.seg.seg_id in reloc_ids) else rec).append(sl)
    return {"prefix": pre, "relocated": rel, "recomputed": rec, "suffix": [(slices[j][0], slices[-1][1])]}


def evaluate_case(engine, item, rec, specs, cfg, repeats=1, probe=True, with_answer=False, layers=None,
                  probe_tokens=32):
    """Build the old context once, then rebuild the edited context with every spec and measure against `full`."""
    out = {"id": rec["id"], "pattern": rec["pattern"], "selection": rec["selection"]}
    engine.vitcache.clear()
    old_blocks = engine_blocks(engine, rec["old"], item)
    new_blocks = engine_blocks(engine, rec["new"], item)
    st_old, _, s_init = engine.run_full(old_blocks, store_vit=True)
    slices = _slices_of(engine, new_blocks)
    j = engine.common_prefix(old_blocks, new_blocks)
    out.update({"tokens_old": _slices_of(engine, old_blocks)[-1][1], "tokens_new": slices[-1][1],
                "first_changed_block": j, "prefix_tokens": slices[j][0] if j < len(slices) else 0,
                "n_segments_old": sum(b.kind == "seg" for b in old_blocks),
                "n_segments_new": sum(b.kind == "seg" for b in new_blocks),
                "n_survivors": len({b.key for b in new_blocks} & {b.key for b in old_blocks[j:]}),
                "init_stats": M.cost_of(s_init, cfg)})

    ref_state, ref_logits, probe_ref, results = None, None, None, {}
    for name, params in [(REFERENCE, {})] + [s for s in specs if spec_label(*s) != REF_LABEL]:
        label = spec_label(name, params)
        best = None
        for _ in range(repeats):                       # keep the fastest run: least disturbed by other load
            cand = REBUILDERS[name](engine, st_old, new_blocks, **params)
            if best is None or cand[2]["latency"] < best[2]["latency"]:
                if best is not None:
                    del best
                    torch.cuda.empty_cache()
                best = cand
            else:
                del cand
                torch.cuda.empty_cache()
        state, logits, stats = best
        row = {"cost": M.cost_of(stats, cfg), "repeats": repeats}
        reloc = set(stats.get("reloc_ids", []))
        row["regions"] = {k: sum(b - a for a, b in v) for k, v in _region_ranges(new_blocks, slices, j, reloc).items()}
        row["n_reloc"] = stats.get("n_reloc", 0)
        if label == REF_LABEL:
            ref_state, ref_logits = state, logits
            if probe:
                probe_ref = M.probe_reference(engine, ref_state, probe_tokens)
                out["probe_target_tokens"] = len(probe_ref[1])
        else:
            rg = _region_ranges(new_blocks, slices, j, reloc)
            row["kv_suffix"] = M.kv_error(ref_state.cache, state.cache, rg["suffix"], layers)
            if rg["relocated"]:
                row["kv_relocated"] = M.kv_error(ref_state.cache, state.cache, rg["relocated"], layers)
            row["dist"] = M.dist_error(ref_logits, logits)
            if probe and probe_ref is not None:
                row["probe"] = M.probe_error(engine, state, probe_ref)
        if with_answer:
            from ..runtime import ANSWER_PROMPT, option_ids
            lg = engine.answer_logits(state, ANSWER_PROMPT)
            oid = option_ids(engine.tok, len(item["options"]))
            row["pred"] = "ABCDE"[int(lg[oid].argmax())]
            row["correct"] = row["pred"] == item["answer"]
        results[label] = row
        if state is not ref_state:
            del state
    out["rebuilders"] = results
    del ref_state, st_old
    torch.cuda.empty_cache()
    return out


def engine_blocks(engine, segs, item):
    from ..runtime import build_blocks
    return build_blocks(engine, segs, item)


def run(cfg_run, engine, recs, items_by_id, out_dir, shard=0, num_shards=1, log=print):
    R.open_run(out_dir, cfg_run)
    done = R.done_ids(out_dir)
    todo = [r for i, r in enumerate(recs) if i % num_shards == shard and r["id"] not in done]
    log(f"[infra_eval/{cfg_run['mode']}/{cfg_run['task']}/{cfg_run['pattern']}] shard {shard}/{num_shards}: "
        f"{len(todo)} todo, {len(done)} done")
    if not todo:
        return out_dir
    specs = [tuple(x) for x in cfg_run["rebuilders"]]
    mcfg = M.model_cfg(engine, recs[0]["old"][0])
    cfg_run.setdefault("model_cfg", {k: v for k, v in mcfg.items()})
    warm = True
    for rec in todo:
        t0 = time.time()
        item = items_by_id[rec["id"]]
        torch.manual_seed(zlib.crc32(rec["id"].encode()) % (2 ** 31))
        if warm:
            engine.run_full(engine_blocks(engine, rec["old"], item))
            warm = False
        row = evaluate_case(engine, item, rec, specs, mcfg, cfg_run["repeats"], cfg_run["probe"],
                            cfg_run["with_answer"], cfg_run["layers"], cfg_run["probe_tokens"])
        row["wall"] = round(time.time() - t0, 2)
        R.write_record(out_dir, shard, row)
        msg = []
        for lb, v in row["rebuilders"].items():
            if lb == REF_LABEL:
                msg.append(f"{lb}: {v['cost']['computed_tokens']}tok {v['cost']['latency_s']:.2f}s")
            else:
                msg.append(f"{lb}: {v['cost']['computed_tokens']}tok {v['cost']['latency_s']:.2f}s "
                           f"kl={v['dist']['kl']:.4f} k0={v['kv_suffix']['k_rel_l2'][0]:.1e}")
        log(f"  {row['id']} | " + " | ".join(msg))
    return out_dir
