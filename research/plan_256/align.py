"""Build a single example of training-only auxiliary targets, without packing.
on_prefix and off_prefix must end exactly before the same answer token offset 0.
The caller is responsible for checking rendered template boundaries.
"""

import torch


@torch.no_grad()
def align(
    off_ids, off_start, on_ids, on_start, on_hidden, on_argmax, supervised, projector
):
    """Inputs are unpadded tensors. on_hidden[t], on_argmax[t] predict on_ids[t+1].
    off_ids and on_ids MUST end with exactly the same forced OFF answer incl EOS.
    Returns dense OFF-indexed sidecar, eligible mask and agreement mask.
    """
    n = off_ids.numel() - off_start
    if not (
        off_ids.ndim == on_ids.ndim == 1
        and min(off_start, on_start) > 0
        and n > 0
        and on_ids.numel() == on_start + n
        and supervised.shape == off_ids.shape
        and torch.equal(off_ids[off_start:], on_ids[on_start:])
    ):
        raise ValueError("answer boundary or token mismatch")
    if (
        on_hidden.ndim != 2
        or len(on_hidden) != len(on_ids)
        or on_argmax.shape != on_ids.shape
    ):
        raise ValueError("teacher layout mismatch")
    pre = slice(on_start - 1, on_start + n - 1)
    with torch.autocast(device_type=on_hidden.device.type, enabled=False):
        feat = on_hidden[pre].float() @ projector.float()
    if not torch.isfinite(feat).all():
        raise ValueError("nonfinite feature")
    aux = feat.new_zeros((off_ids.numel(), feat.size(-1)))
    aux[off_start:] = feat
    valid = supervised.bool().clone()
    valid[:off_start] = False
    same = valid.clone()
    same[off_start:] &= on_argmax[pre] == off_ids[off_start:]
    return aux, valid, same
