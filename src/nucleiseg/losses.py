"""Segmentation losses (all take raw logits and a {0,1} float target of the same shape).

    Dice    = 2|P∩G| / (|P|+|G|)            Dice loss    = 1 - Dice
    Jaccard =  |P∩G| / (|P|+|G|-|P∩G|)     Jaccard loss = 1 - Jaccard   (a.k.a. IoU loss)

With soft predictions p∈[0,1]:  |P∩G| = Σ p·g,  |P| = Σ p,  |G| = Σ g.
Because J = D/(2-D), the two losses are linked:   L_J = 2·L_D / (1 + L_D)  >=  L_D
so the Jaccard loss is always the larger one and punishes a given mistake more strongly.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SMOOTH = 1.0


def _sums(logits, target):
    p = torch.sigmoid(logits).flatten(1)
    g = target.flatten(1)
    inter = (p * g).sum(1)
    return inter, p.sum(1), g.sum(1)


def dice_loss(logits, target, smooth: float = SMOOTH):
    inter, sp, sg = _sums(logits, target)
    return (1 - (2 * inter + smooth) / (sp + sg + smooth)).mean()


def jaccard_loss(logits, target, smooth: float = SMOOTH):
    inter, sp, sg = _sums(logits, target)
    return (1 - (inter + smooth) / (sp + sg - inter + smooth)).mean()


def bce_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target)


def bce_dice_loss(logits, target):
    return 0.5 * bce_loss(logits, target) + 0.5 * dice_loss(logits, target)


LOSSES = {"bce": bce_loss, "dice": dice_loss, "jaccard": jaccard_loss, "bce_dice": bce_dice_loss}
