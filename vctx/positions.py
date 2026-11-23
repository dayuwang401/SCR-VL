"""3D (M-RoPE) position ids for a block layout, per-block slicing and the uniform-shift check."""
import torch


def layout_positions(model, input_ids: torch.Tensor, grids: list, spgs: list) -> torch.Tensor:
    """Position ids (3, L) from the model's own get_rope_index on the whole sequence."""
    vgt = torch.stack(grids).to(input_ids.device) if grids else None
    spg = torch.tensor(spgs, dtype=torch.float32) if spgs else None
    pos, _ = model.get_rope_index(input_ids[None], None, vgt, spg, None)
    return pos[:, 0]


def block_slices(blocks):
    out, a = [], 0
    for b in blocks:
        out.append((a, a + len(b.ids)))
        a += len(b.ids)
    return out


def uniform_delta(old_pos: torch.Tensor, old_sl, new_pos: torch.Tensor, new_sl):
    """Return the single integer Δ with new = old + Δ on all 3 components and all tokens, else None."""
    o = old_pos[:, old_sl[0]:old_sl[1]]
    n = new_pos[:, new_sl[0]:new_sl[1]]
    if o.shape != n.shape:
        return None
    d = n - o
    d0 = int(d[0, 0])
    if bool((d == d0).all()):
        return d0
    return None
