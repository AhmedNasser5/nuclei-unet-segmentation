"""U-Net (Ronneberger et al., 2015) in PyTorch - configurable.

Two flavours, both built from the same code:
  * padding='valid'  -> the ORIGINAL paper / the lab:  572x572 input -> 388x388 output, skip tensors are
                        centre-cropped before every concatenation, no batch-norm, 64 base filters, 2-class softmax.
  * padding='same'   -> the model we TRAIN: output has the same H x W as the input (no cropping needed),
                        batch-norm, 16 base filters (CPU friendly), 1-channel output (+ sigmoid in the loss/inference).

Every layer is a tiny nn.Module so that `layer_table()` can list *every* tensor shape and check it with
        Output = floor((N - K + 2P) / S) + 1          (conv / pooling)
        Output = (N - 1) * S - 2P + K                 (transposed conv)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Crop(nn.Module):
    """Centre-crop the skip tensor so that it matches the up-sampled tensor (only needed for 'valid' padding)."""

    def __init__(self):
        super().__init__()

    def forward(self, skip: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        dh, dw = skip.shape[2] - ref.shape[2], skip.shape[3] - ref.shape[3]
        return skip[:, :, dh // 2: skip.shape[2] - (dh - dh // 2), dw // 2: skip.shape[3] - (dw - dw // 2)]


class Concat(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([a, b], dim=1)


class ConvBlock(nn.Module):
    """(Conv3x3 -> [BN] -> ReLU) x 2"""

    def __init__(self, cin: int, cout: int, pad: int, norm: bool):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate([(cin, cout), (cout, cout)]):
            layers.append(nn.Conv2d(a, b, 3, padding=pad, bias=not norm))
            if norm:
                layers.append(nn.BatchNorm2d(b))
            layers.append(nn.ReLU(inplace=True))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 16, depth: int = 4,
                 padding: str = "same", up: str = "transpose", norm: bool | None = None):
        super().__init__()
        assert padding in ("same", "valid") and up in ("transpose", "bilinear", "nearest")
        self.padding, self.depth, self.up_mode = padding, depth, up
        pad = 1 if padding == "same" else 0
        norm = (padding == "same") if norm is None else norm
        ch = [base * 2 ** i for i in range(depth + 1)]               # e.g. [16, 32, 64, 128, 256]

        self.enc = nn.ModuleList([ConvBlock(in_ch if i == 0 else ch[i - 1], ch[i], pad, norm) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(ch[depth - 1], ch[depth], pad, norm)

        self.up = nn.ModuleList()
        self.crop = nn.ModuleList([Crop() for _ in range(depth)])
        self.cat = nn.ModuleList([Concat() for _ in range(depth)])
        self.dec = nn.ModuleList()
        for i in reversed(range(depth)):
            if up == "transpose":                                    # learnable 2x2 up-convolution (paper)
                self.up.append(nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2))
            else:                                                    # fixed interpolation + 1x1 conv to halve channels
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode=up,
                               **({"align_corners": False} if up == "bilinear" else {})),
                               nn.Conv2d(ch[i + 1], ch[i], 1)))
            self.dec.append(ConvBlock(ch[i] * 2, ch[i], pad, norm))
        self.head = nn.Conv2d(ch[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for blk in self.enc:
            x = blk(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for k, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = up(x)
            skip = skips[-(k + 1)]
            if self.padding == "valid":
                skip = self.crop[k](skip, x)
            x = self.cat[k](skip, x)
            x = dec(x)
        return self.head(x)          # logits - apply sigmoid (1 ch) or softmax (N ch) outside


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- layer table
def _expected(mod: nn.Module, n_in: int) -> int | None:
    """Output size predicted by the textbook formula for conv / pool / transposed conv (square maps)."""
    if isinstance(mod, nn.Conv2d):
        k, p, s = mod.kernel_size[0], mod.padding[0], mod.stride[0]
        return (n_in - k + 2 * p) // s + 1
    if isinstance(mod, nn.MaxPool2d):
        k, p, s = mod.kernel_size, mod.padding, mod.stride
        return (n_in - k + 2 * p) // s + 1
    if isinstance(mod, nn.ConvTranspose2d):
        k, p, s = mod.kernel_size[0], mod.padding[0], mod.stride[0]
        return (n_in - 1) * s - 2 * p + k
    if isinstance(mod, nn.Upsample):
        return int(n_in * mod.scale_factor)
    return None


@torch.no_grad()
def layer_table(model: UNet, size: int = 256, in_ch: int = 1) -> list[dict]:
    """Run one dummy forward pass and record every leaf layer: name, output shape, #params, formula check."""
    rows, hooks, last_in = [], [], {}

    def make_hook(name):
        def hook(mod, inp, out):
            if isinstance(out, torch.Tensor):
                n_in = inp[0].shape[2]
                exp = _expected(mod, n_in)
                rows.append(dict(layer=name, type=type(mod).__name__,
                                 input=tuple(inp[0].shape[1:]), output=tuple(out.shape[1:]),
                                 params=sum(p.numel() for p in mod.parameters(recurse=False)),
                                 formula=exp, ok=(exp is None or exp == out.shape[2])))
        return hook

    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0 and not isinstance(mod, (nn.ReLU,)):
            hooks.append(mod.register_forward_hook(make_hook(name)))
        elif isinstance(mod, (Crop, Concat)):
            hooks.append(mod.register_forward_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    model(torch.zeros(1, in_ch, size, size))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return rows


def format_table(rows: list[dict], fmt: str = "md") -> str:
    head = ["#", "Layer", "Type", "Output (C,H,W)", "Params", "Formula H/W", "OK"]
    out = []
    for i, r in enumerate(rows, 1):
        out.append([str(i), r["layer"], r["type"], str(r["output"]), f"{r['params']:,}",
                    "-" if r["formula"] is None else str(r["formula"]), "OK" if r["ok"] else "MISMATCH"])
    if fmt == "md":
        s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
        return s + "\n".join("| " + " | ".join(o) + " |" for o in out)
    w = [max(len(h), *(len(o[j]) for o in out)) for j, h in enumerate(head)]
    line = lambda o: "  ".join(c.ljust(w[j]) for j, c in enumerate(o))
    return "\n".join([line(head), "-" * (sum(w) + 2 * len(w))] + [line(o) for o in out])
