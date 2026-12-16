"""Pure image-processing helpers for the Nuclei Segmentation GUI (no Streamlit imports)."""
from __future__ import annotations
import io, time, zipfile
from pathlib import Path
import cv2, numpy as np, pandas as pd
import onnxruntime as ort
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops_table
from skimage.segmentation import watershed, find_boundaries

ROOT = Path(__file__).resolve().parent
MODEL_CANDIDATES = [ROOT / "app" / "models" / "nuclei_unet.onnx", ROOT / "models" / "nuclei_unet.onnx",
                    ROOT.parent / "app" / "models" / "nuclei_unet.onnx"]
SAMPLE_DIRS = [ROOT / "data" / "raw" / "dsb2018" / "test", ROOT / "dsb2018" / "test", ROOT.parent / "dsb2018" / "test"]

def find_model() -> Path | None:
    return next((p for p in MODEL_CANDIDATES if p.is_file()), None)

def find_samples() -> dict[str, tuple[Path, Path | None]]:
    for d in SAMPLE_DIRS:
        if (d / "images").is_dir():
            out = {}
            for f in sorted((d / "images").glob("*.*"))[:50]:
                m = d / "masks" / f.name
                out[f.name] = (f, m if m.is_file() else None)
            return out
    return {}

# ---------- I/O ----------
def read_image(data: bytes) -> np.ndarray:
    """Decode PNG/JPG/TIF (8/16-bit, gray/RGB) into a float32 grayscale array."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Unsupported or corrupted image file.")
    img = img.astype(np.float32)
    return img[..., :3].mean(-1) if img.ndim == 3 else img

def read_mask(data: bytes) -> np.ndarray:
    m = read_image(data)
    return m > 0

def stretch(img: np.ndarray, lo=1.0, hi=99.8) -> np.ndarray:
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-8), 0, 1).astype(np.float32)

def to_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)

def png_bytes(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr)
    return buf.tobytes()

# ---------- model ----------
def load_session(path_or_bytes) -> ort.InferenceSession:
    opts = ort.SessionOptions(); opts.log_severity_level = 3
    src = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else str(path_or_bytes)
    return ort.InferenceSession(src, opts, providers=["CPUExecutionProvider"])

def predict_prob(sess: ort.InferenceSession, img: np.ndarray) -> tuple[np.ndarray, float]:
    """Same preprocessing as training: percentile stretch, pad to a multiple of 16, sigmoid."""
    t0 = time.perf_counter()
    x = stretch(img); h, w = x.shape
    ph, pw = (-h) % 16, (-w) % 16
    x = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    name = sess.get_inputs()[0].name
    logits = sess.run(None, {name: x[None, None].astype(np.float32)})[0][0, 0, :h, :w]
    return 1 / (1 + np.exp(-logits)), (time.perf_counter() - t0) * 1000

# ---------- post-processing ----------
def instances(prob: np.ndarray, thr=0.5, min_area=20, split=True, min_distance=8) -> np.ndarray:
    lab, n = ndi.label(prob >= thr)
    keep = np.bincount(lab.ravel(), minlength=n + 1) >= max(min_area, 1); keep[0] = False
    mask = ndi.binary_fill_holes(keep[lab])
    if not split:
        return ndi.label(mask)[0]
    dist = ndi.distance_transform_edt(mask)
    pk = peak_local_max(dist, min_distance=min_distance, labels=ndi.label(mask)[0], exclude_border=False)
    markers = np.zeros(mask.shape, np.int32); markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    return watershed(-dist, markers, mask=mask)

def nuclei_table(labels: np.ndarray) -> pd.DataFrame:
    t = pd.DataFrame(regionprops_table(labels, properties=("label", "area", "centroid", "equivalent_diameter")))
    return t.rename(columns={"centroid-0": "y", "centroid-1": "x", "equivalent_diameter": "diameter"}).round(1)

def overlay(img: np.ndarray, labels: np.ndarray, color=(255, 80, 80), alpha=0.35, contours=True) -> np.ndarray:
    g = to_u8(stretch(img)); out = np.dstack([g] * 3).astype(np.float32)
    fg = labels > 0
    out[fg] = (1 - alpha) * out[fg] + alpha * np.array(color)
    if contours:
        out[find_boundaries(labels, mode="inner")] = (255, 255, 255)
    return out.astype(np.uint8)

def heatmap(prob: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.applyColorMap(to_u8(prob), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)

# ---------- metrics ----------
def seg_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp, fp, fn = (pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()
    d = lambda a, b: float(a / b) if b else 0.0
    return dict(IoU=d(tp, tp + fp + fn), Dice=d(2 * tp, 2 * tp + fp + fn), Precision=d(tp, tp + fp), Recall=d(tp, tp + fn))

def error_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    pred, gt = pred.astype(bool), gt.astype(bool)
    out = np.zeros((*pred.shape, 3), np.uint8)
    out[pred & gt] = (46, 204, 113); out[pred & ~gt] = (231, 76, 60); out[~pred & gt] = (52, 152, 219)
    return out

# ---------- classical baselines (comparable to the notebook, default parameters) ----------
def _g8(img): return cv2.GaussianBlur(to_u8(stretch(img)), (0, 0), 1.0)

def otsu(img):
    return _g8(img) > cv2.threshold(_g8(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]

def kmeans(img):
    g = _g8(img); z = g.reshape(-1, 1).astype(np.float32)
    _, lab, c = cv2.kmeans(z, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    return (lab.reshape(g.shape) == int(np.argmax(c)))

def canny(img):
    e = cv2.Canny(_g8(img), 30, 90)
    return ndi.binary_fill_holes(cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0)

BASELINES = {"Otsu threshold": otsu, "K-means (k=2)": kmeans, "Canny edges": canny}

def zip_masks(items: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, m in items.items():
            z.writestr(f"{Path(name).stem}_mask.png", png_bytes(to_u8(m > 0)))
    return buf.getvalue()
