"""Classical (pre deep-learning) segmentation baselines from the section: Otsu, K-means, Canny.
All three see the same percentile-normalised image as the U-Net. They judge every pixel only by its
own brightness (or by local edges): no learned features, no context."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from .data import normalize


def _u8(img):
    return (normalize(img) * 255).astype(np.uint8)


def otsu(img: np.ndarray, blur: float = 1.0) -> np.ndarray:
    g = cv2.GaussianBlur(_u8(img), (0, 0), blur) if blur > 0 else _u8(img)
    return (g > threshold_otsu(g)).astype(np.uint8)


def kmeans(img: np.ndarray, k: int = 2, blur: float = 1.0, seed: int = 0) -> np.ndarray:
    g = cv2.GaussianBlur(_u8(img), (0, 0), blur) if blur > 0 else _u8(img)
    cv2.setRNGSeed(seed)
    data = g.reshape(-1, 1).astype(np.float32)
    _, lab, centers = cv2.kmeans(data, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                                 3, cv2.KMEANS_PP_CENTERS)
    return (lab.reshape(g.shape) == int(np.argmax(centers))).astype(np.uint8)   # brightest cluster = nuclei


def canny(img: np.ndarray, blur: float = 1.5, lo: int = 20, hi: int = 60) -> np.ndarray:
    g = cv2.GaussianBlur(_u8(img), (0, 0), blur)
    e = cv2.Canny(g, lo, hi)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return ndi.binary_fill_holes(e > 0).astype(np.uint8)                       # edges -> closed contours -> filled


def otsu_morph(img: np.ndarray) -> np.ndarray:
    """'Best effort' classical pipeline: Otsu + opening + hole filling + remove tiny blobs."""
    m = otsu(img)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 12
    return keep[lab].astype(np.uint8)


METHODS = {"Otsu threshold": otsu, "K-means (k=2)": kmeans, "Canny edges": canny, "Otsu + morphology": otsu_morph}
