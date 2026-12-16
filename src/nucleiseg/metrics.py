"""Pixel-level metrics from the confusion matrix, exactly as in the section.

                      predicted 1   predicted 0
        truth 1          TP            FN
        truth 0          FP            TN

accuracy = (TP+TN)/all   specificity = TN/(TN+FP)   recall = TP/(TP+FN)   precision = TP/(TP+FP)
IoU (= Jaccard) = TP/(TP+FP+FN)      Dice (= F1) = 2TP/(2TP+FP+FN)      Dice = 2·IoU/(1+IoU)  >=  IoU
"""
from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, truth: np.ndarray) -> dict:
    p, t = pred.astype(bool), truth.astype(bool)
    return dict(TP=int(np.sum(p & t)), FP=int(np.sum(p & ~t)), FN=int(np.sum(~p & t)), TN=int(np.sum(~p & ~t)))


def scores(c: dict) -> dict:
    TP, FP, FN, TN = c["TP"], c["FP"], c["FN"], c["TN"]
    d = lambda a, b: a / b if b else (1.0 if a == 0 else 0.0)
    return dict(accuracy=d(TP + TN, TP + TN + FP + FN), specificity=d(TN, TN + FP), recall=d(TP, TP + FN),
                precision=d(TP, TP + FP), iou=d(TP, TP + FP + FN), dice=d(2 * TP, 2 * TP + FP + FN))


def add_confusions(cs: list[dict]) -> dict:
    return {k: int(sum(c[k] for c in cs)) for k in ("TP", "FP", "FN", "TN")}


def dice_from_iou(iou):
    return 2 * iou / (1 + iou)
