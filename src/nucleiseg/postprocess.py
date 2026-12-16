"""From a probability map to a clean mask and to useful numbers (section objective 6).

Steps: threshold -> morphological opening (remove salt noise) -> fill holes -> remove tiny blobs
       -> connected components (count, area) -> optional watershed to split touching nuclei.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

DEFAULTS = dict(threshold=0.5, open_radius=1, min_area=12, min_distance=5, h_smooth=1.0)


def clean_mask(prob: np.ndarray, threshold: float = 0.5, open_radius: int = 1, min_area: int = 12) -> np.ndarray:
    m = (prob > threshold).astype(np.uint8)
    if open_radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_radius + 1,) * 2)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    if min_area > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        m = keep[lab].astype(np.uint8)
    return m


def label_instances(mask: np.ndarray, split_touching: bool = True, min_distance: int = 5,
                    h_smooth: float = 1.0) -> np.ndarray:
    """Connected components, or distance-transform watershed (splits nuclei that touch)."""
    if mask.sum() == 0:
        return np.zeros(mask.shape, np.int32)
    if not split_touching:
        return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1].astype(np.int32)
    dist = ndi.distance_transform_edt(mask)
    dist_s = ndi.gaussian_filter(dist, h_smooth) if h_smooth > 0 else dist
    cc = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1]
    peaks = peak_local_max(dist_s, min_distance=min_distance, labels=cc, exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    # components that got no peak (very small) keep their own label
    missing = np.setdiff1d(np.unique(cc[cc > 0]), np.unique(cc[markers > 0]))
    nxt = len(peaks) + 1
    for m in missing:
        ys, xs = np.nonzero(cc == m)
        markers[ys[0], xs[0]] = nxt
        nxt += 1
    return watershed(-dist_s, markers, mask=mask.astype(bool)).astype(np.int32)


def measurements(mask: np.ndarray, labels: np.ndarray) -> dict:
    """Numbers shown in the web app (areas are in pixels of the original image)."""
    ids = np.unique(labels[labels > 0])
    areas = np.bincount(labels.ravel())[ids] if len(ids) else np.array([], int)
    h, w = mask.shape
    return dict(
        count=int(len(ids)),
        coverage_pct=float(100.0 * mask.sum() / (h * w)),
        total_area_px=int(mask.sum()),
        mean_area_px=float(areas.mean()) if len(areas) else 0.0,
        median_area_px=float(np.median(areas)) if len(areas) else 0.0,
        min_area_px=int(areas.min()) if len(areas) else 0,
        max_area_px=int(areas.max()) if len(areas) else 0,
        mean_diameter_px=float(np.mean(np.sqrt(4 * areas / np.pi))) if len(areas) else 0.0,
        image_width=int(w), image_height=int(h),
    )
