"""Training-only auxiliary. No hooks, trainable weights or inference calls.
teacher[b,t] stores a feature BEFORE predicting OFF input_ids[b,t], aligned
offline by answer offset. pred_mask must already enforce document boundaries.
"""

import torch
import torch.nn.functional as F


def plan_terms(pred_hidden, label_indices, pred_mask, teacher, valid):
    """Return per-microbatch sum and count of unique within-block slot pairs.
    First three tensors exclude the clean anchor. [B,N,K,H], [B,N,K], [B,N,K].
    Teacher is dense [B,S,D] for illustration. Invalid slots can contain NaNs.
    """
    b, n, k, _h = pred_hidden.shape
    assert label_indices.shape == pred_mask.shape == (b, n, k)
    assert valid.shape == teacher.shape[:2] and teacher.shape[0] == b
    length = teacher.shape[1]
    assert length > 0
    ix = label_indices.clamp(0, length - 1)
    bi = torch.arange(b, device=ix.device)[:, None, None]
    keep = (
        (pred_mask > 0)
        & (label_indices >= 0)
        & (label_indices < length)
        & valid[bi, ix].bool()
    )
    target = teacher.detach()[bi, ix]

    def gram(x):
        x = x.float().masked_fill(~keep[..., None], 0)
        v = F.normalize(x, dim=-1, eps=1e-6)
        return v @ v.transpose(-2, -1)

    with torch.autocast(device_type=pred_hidden.device.type, enabled=False):
        pair = (keep.unsqueeze(-1) & keep.unsqueeze(-2)).triu(1)
        err = (gram(pred_hidden) - gram(target)).square()
        return err.masked_fill(~pair, 0).sum(), pair.sum()


def plan_loss(*args):
    total, count = plan_terms(*args)
    return total / count.clamp_min(1)
