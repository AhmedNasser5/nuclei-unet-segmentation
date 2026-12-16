import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

PAL = dict(tp=(0.20, 0.78, 0.45), fp=(0.93, 0.30, 0.30), fn=(0.25, 0.50, 0.95), blue="#2f6fdd", orange="#f2851f",
           green="#27a860", red="#e04b4b", grey="#6b7280", purple="#8a5cf6")


def style():
    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "figure.facecolor": "white", "savefig.bbox": "tight"})


def stretch(img_u8):
    """Display-only contrast stretch (raw images are very dark)."""
    lo, hi = np.percentile(img_u8, [1, 99.8])
    return np.clip((img_u8.astype(np.float32) - lo) / max(hi - lo, 1e-3), 0, 1)


def error_map(pred, truth):
    """TP green, FP red (false alarm), FN blue (missed), TN black  - as in the section."""
    p, t = pred.astype(bool), truth.astype(bool)
    e = np.zeros(p.shape + (3,), np.float32)
    e[p & t] = PAL["tp"]; e[p & ~t] = PAL["fp"]; e[~p & t] = PAL["fn"]
    return e
