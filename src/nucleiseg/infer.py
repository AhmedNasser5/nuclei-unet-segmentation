from __future__ import annotations

import numpy as np
import torch

from .data import normalize, pad_to_multiple


@torch.no_grad()
def predict_prob(model, image_u8: np.ndarray, tta: bool = False) -> np.ndarray:
    """Full-resolution probability map for one grey uint8 image (fully convolutional -> any size)."""
    model.eval()
    x, (h, w) = pad_to_multiple(normalize(image_u8), 16)
    t = torch.from_numpy(x)[None, None]
    if not tta:
        p = torch.sigmoid(model(t))
    else:  # 4-fold flip test-time augmentation
        ps = []
        for fl in [(), (3,), (2,), (2, 3)]:
            tt = t.flip(fl) if fl else t
            o = torch.sigmoid(model(tt))
            ps.append(o.flip(fl) if fl else o)
        p = torch.stack(ps).mean(0)
    return p[0, 0, :h, :w].numpy()
