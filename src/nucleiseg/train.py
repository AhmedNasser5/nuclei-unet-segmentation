"""Train one U-Net with one loss.   python -m nucleiseg.train --loss dice --epochs 40"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import ROOT, CropDataset, load_split, make_splits
from .infer import predict_prob
from .losses import LOSSES
from .metrics import add_confusions, confusion, scores
from .model import UNet, count_params


def evaluate_val(model, items, idx, loss_fn):
    """Full-image validation: mean loss, mean per-image Dice/IoU, pooled Dice/IoU (threshold 0.5)."""
    model.eval()
    losses, dices, ious, confs = [], [], [], []
    with torch.no_grad():
        for i in idx:
            prob = predict_prob(model, items[i]["image"])
            gt = items[i]["mask"]
            p = torch.from_numpy(prob).clamp(1e-6, 1 - 1e-6)
            logit = torch.log(p / (1 - p))[None, None]
            losses.append(float(loss_fn(logit, torch.from_numpy(gt).float()[None, None])))
            c = confusion(prob > 0.5, gt)
            confs.append(c)
            s = scores(c)
            dices.append(s["dice"]); ious.append(s["iou"])
    pooled = scores(add_confusions(confs))
    return dict(loss=float(np.mean(losses)), dice=float(np.mean(dices)), iou=float(np.mean(ious)),
                pooled_dice=pooled["dice"], pooled_iou=pooled["iou"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", default="bce_dice", choices=list(LOSSES))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--spi", type=int, default=2, help="random crops per image per epoch")
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--up", default="transpose", choices=["transpose", "bilinear", "nearest"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tag = a.tag or a.loss
    out = ROOT / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)

    items = load_split("train")
    tr_idx, va_idx = make_splits(items, 0.15, 42)
    ds = CropDataset(items, tr_idx, crop=a.crop, samples_per_image=a.spi, augment=True, seed=a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=0, drop_last=True)

    model = UNet(1, 1, base=a.base, depth=4, padding="same", up=a.up)
    loss_fn = LOSSES[a.loss]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    print(f"[{tag}] params={count_params(model):,} train_imgs={len(tr_idx)} val_imgs={len(va_idx)} steps/epoch={len(dl)}", flush=True)

    hist, best, t0 = [], -1.0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tl = []
        for x, y in dl:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step(); sched.step()
            tl.append(loss.item())
        v = evaluate_val(model, items, va_idx, loss_fn)
        rec = dict(epoch=ep, train_loss=float(np.mean(tl)), val_loss=v["loss"], val_dice=v["dice"], val_iou=v["iou"],
                   val_pooled_dice=v["pooled_dice"], val_pooled_iou=v["pooled_iou"],
                   lr=opt.param_groups[0]["lr"], time=time.time() - t0)
        hist.append(rec)
        if v["iou"] > best:                                    # model selection: validation IoU
            best = v["iou"]
            torch.save({"state": model.state_dict(), "args": vars(a), "epoch": ep, "val": v}, out / "best.pt")
        print(f"[{tag}] ep {ep:02d}/{a.epochs} train_loss={rec['train_loss']:.4f} val_loss={rec['val_loss']:.4f} "
              f"val_dice={rec['val_dice']:.4f} val_iou={rec['val_iou']:.4f} best_iou={best:.4f} t={rec['time']/60:.1f}m", flush=True)
        json.dump(hist, open(out / "history.json", "w"), indent=1)
    torch.save({"state": model.state_dict(), "args": vars(a), "epoch": a.epochs}, out / "last.pt")


if __name__ == "__main__":
    main()
