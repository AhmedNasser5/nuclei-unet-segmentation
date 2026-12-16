"""NucleiSeg Studio: a professional Streamlit GUI for the U-Net nuclei segmentation project."""
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
import core

st.set_page_config(page_title="NucleiSeg Studio", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1500px; }
.hero { background: linear-gradient(135deg,#1d3a8a 0%,#4F8BF9 55%,#22d3ee 120%); border-radius: 20px;
        padding: 28px 34px; margin-bottom: 22px; box-shadow: 0 10px 40px rgba(79,139,249,.25); }
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 800; color: #fff; letter-spacing: -.5px; }
.hero p { margin: 6px 0 0; color: rgba(255,255,255,.85); font-size: 1rem; }
.pill { display:inline-block; padding: 3px 12px; margin: 12px 8px 0 0; border-radius: 99px; font-size:.75rem;
        font-weight:600; background: rgba(255,255,255,.18); color:#fff; border:1px solid rgba(255,255,255,.25); }
.kpi { background: #131A2E; border: 1px solid #222c4a; border-radius: 16px; padding: 16px 18px; height: 100%; }
.kpi .v { font-size: 1.75rem; font-weight: 800; color: #fff; line-height: 1.1; }
.kpi .l { font-size: .74rem; color: #8b97b8; text-transform: uppercase; letter-spacing: .08em; margin-top: 4px; }
.kpi.accent { border-color: #4F8BF9; background: linear-gradient(160deg,#16244a,#131A2E); }
.sec { font-size: 1.05rem; font-weight: 700; margin: 18px 0 8px; color:#cfd8f0; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background:#131A2E; border-radius: 10px 10px 0 0; padding: 10px 20px; font-weight:600; }
.stTabs [aria-selected="true"] { background:#1d2a50; color:#4F8BF9; }
div[data-testid="stImage"] img { border-radius: 12px; border: 1px solid #222c4a; }
.stDownloadButton button, .stButton button { border-radius: 10px; font-weight: 600; }
</style>""", unsafe_allow_html=True)

def kpi(col, value, label, accent=False):
    col.markdown(f'<div class="kpi {"accent" if accent else ""}"><div class="v">{value}</div><div class="l">{label}</div></div>', unsafe_allow_html=True)

def sec(t): st.markdown(f'<div class="sec">{t}</div>', unsafe_allow_html=True)

def style_fig(fig, h=330):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter", color="#cfd8f0"), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor="#1e2845"); fig.update_yaxes(gridcolor="#1e2845")
    return fig

# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner="Loading ONNX model…")
def get_session(key):
    return core.load_session(key if isinstance(key, bytes) else core.Path(key))

@st.cache_data(show_spinner=False, max_entries=64)
def cached_predict(model_key, data: bytes):
    img = core.read_image(data)
    prob, ms = core.predict_prob(get_session(model_key), img)
    return img, prob, ms

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🔬 NucleiSeg Studio")
    st.caption("U-Net · INT8 ONNX · 1.94 M params")
    path = core.find_model()
    up_model = None
    if path is None:
        st.warning("Model not found in `app/models/`. Upload the `.onnx` file:")
        up_model = st.file_uploader("ONNX model", type=["onnx"], label_visibility="collapsed")
    model_key = str(path) if path else (up_model.getvalue() if up_model else None)
    if model_key:
        st.success("Model ready ✓")
    else:
        st.error("No model loaded")
    st.divider()
    st.markdown("**Segmentation**")
    thr = st.slider("Probability threshold", 0.05, 0.95, 0.50, 0.05)
    min_area = st.slider("Min. nucleus area (px)", 0, 200, 20, 5)
    split = st.toggle("Split touching nuclei (watershed)", True)
    md = st.slider("Watershed min. distance", 2, 20, 8, disabled=not split)
    st.markdown("**Display**")
    alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.35, 0.05)
    contours = st.toggle("Show instance contours", True)
    hexc = st.color_picker("Overlay colour", "#FF5050").lstrip("#")
    color = tuple(int(hexc[i:i + 2], 16) for i in (0, 2, 4))
    st.divider()
    st.caption("Built for the DSB2018 nuclei project · PyTorch → ONNX INT8")

st.markdown("""<div class="hero"><h1>🔬 NucleiSeg Studio</h1>
<p>Automatic nuclei segmentation and counting for fluorescence microscopy images.</p>
<span class="pill">U-Net</span><span class="pill">IoU 0.893</span><span class="pill">Dice 0.943</span>
<span class="pill">1.9 MB INT8 model</span><span class="pill">CPU inference</span></div>""", unsafe_allow_html=True)

tab_seg, tab_batch, tab_cmp, tab_rep = st.tabs(["🧪 Segmentation", "📦 Batch", "⚖️ Compare methods", "📊 Project report"])

def process(data, gt=None):
    img, prob, ms = cached_predict(model_key, data)
    labels = core.instances(prob, thr, min_area, split, md)
    return img, prob, ms, labels

def pick_input(key, multiple=False):
    """Upload or choose a sample. Returns list of (name, bytes, gt_mask_or_None)."""
    samples = core.find_samples()
    src = st.radio("Input", ["Upload"] + (["Test-set sample"] if samples else []), horizontal=True, key=f"src{key}", label_visibility="collapsed")
    if src == "Upload":
        files = st.file_uploader("Drop microscopy image(s)", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                                 accept_multiple_files=multiple, key=f"up{key}")
        files = files if multiple else ([files] if files else [])
        return [(f.name, f.getvalue(), None) for f in files]
    names = st.multiselect("Samples", list(samples), default=list(samples)[:3], key=f"sm{key}") if multiple else [st.selectbox("Sample", list(samples), key=f"sm{key}")]
    out = []
    for n in names:
        p, m = samples[n]; out.append((n, p.read_bytes(), core.read_mask(m.read_bytes()) if m else None))
    return out

# ------------------------------------------------------------------ tab 1
with tab_seg:
    if not model_key:
        st.info("Load the ONNX model from the sidebar to start.")
    else:
        items = pick_input("seg")
        if items:
            name, data, gt = items[0]
            if gt is None:
                g = st.file_uploader("Optional: ground-truth mask for scoring", type=["png", "tif", "tiff"], key="gt")
                gt = core.read_mask(g.getvalue()) if g else None
                if g and core.Path(g.name).stem != core.Path(name).stem:
                    st.warning(f"⚠️ The mask name (**{g.name}**) differs from the image name (**{name}**). "
                               "Scores are only meaningful if this mask belongs to this exact image.")
            try:
                img, prob, ms, labels = process(data)
            except Exception as e:
                st.error(f"Could not process this image: {e}"); st.stop()
            tbl = core.nuclei_table(labels); cov = (labels > 0).mean() * 100
            c = st.columns(5)
            kpi(c[0], len(tbl), "Nuclei detected", True); kpi(c[1], f"{cov:.1f}%", "Foreground coverage")
            kpi(c[2], f"{tbl.area.mean():.0f}" if len(tbl) else "–", "Mean area (px)"); kpi(c[3], f"{img.shape[1]}×{img.shape[0]}", "Image size")
            kpi(c[4], f"{ms:.0f} ms", "Inference time")
            sec("Results")
            v = st.columns(4)
            mask = labels > 0; ov = core.overlay(img, labels, color, alpha, contours)
            for col, im, cap in zip(v, [core.to_u8(core.stretch(img)), core.to_u8(mask), ov, core.heatmap(prob)],
                                    ["Original (contrast-stretched)", "Predicted mask", "Instance overlay", "Foreground probability"]):
                col.image(im, caption=cap, width="stretch")
            if gt is not None and gt.shape == mask.shape:
                sec("Accuracy vs ground truth")
                s = core.seg_scores(mask, gt); m = st.columns([1, 1, 1, 1, 2])
                for col, (k, val) in zip(m, s.items()): kpi(col, f"{val:.3f}", k, k == "IoU")
                m[4].image(core.error_map(mask, gt), caption="🟢 correct · 🔴 false alarm · 🔵 missed", width="stretch")
            if len(tbl):
                sec("Nuclei size distribution")
                a, b = st.columns([3, 2])
                fig = go.Figure(go.Histogram(x=tbl.area, nbinsx=30, marker_color="#4F8BF9"))
                fig.add_vline(x=tbl.area.median(), line_dash="dash", line_color="#22d3ee", annotation_text=f"median {tbl.area.median():.0f}")
                a.plotly_chart(style_fig(fig.update_layout(title="Area (px)", bargap=.05)), width="stretch")
                b.dataframe(tbl, height=330, width="stretch", hide_index=True)
            sec("Export")
            d = st.columns(4)
            d[0].download_button("⬇ Mask (PNG)", core.png_bytes(core.to_u8(mask)), f"{name}_mask.png", "image/png", width="stretch")
            d[1].download_button("⬇ Overlay (PNG)", core.png_bytes(ov), f"{name}_overlay.png", "image/png", width="stretch")
            d[2].download_button("⬇ Instances (16-bit PNG)", core.png_bytes(labels.astype(np.uint16)), f"{name}_labels.png", "image/png", width="stretch")
            d[3].download_button("⬇ Nuclei table (CSV)", tbl.to_csv(index=False), f"{name}_nuclei.csv", "text/csv", width="stretch")
        else:
            st.info("⬆ Upload a fluorescence image to segment and count its nuclei.")

# ------------------------------------------------------------------ tab 2
with tab_batch:
    if not model_key:
        st.info("Load the ONNX model from the sidebar to start.")
    else:
        items = pick_input("batch", multiple=True)
        if items and st.button("▶ Run batch", type="primary"):
            rows, masks, bar = [], {}, st.progress(0.0)
            for i, (n, data, gt) in enumerate(items):
                try:
                    img, prob, ms, labels = process(data)
                    t = core.nuclei_table(labels); masks[n] = labels > 0
                    r = {"image": n, "size": f"{img.shape[1]}×{img.shape[0]}", "nuclei": len(t), "coverage_%": round((labels > 0).mean() * 100, 1),
                         "mean_area": round(t.area.mean(), 1) if len(t) else 0, "ms": round(ms)}
                    if gt is not None and gt.shape == labels.shape: r["IoU"] = round(core.seg_scores(labels > 0, gt)["IoU"], 3)
                    rows.append(r)
                except Exception as e:
                    rows.append({"image": n, "error": str(e)})
                bar.progress((i + 1) / len(items))
            st.session_state["batch"] = (pd.DataFrame(rows), masks)
        if "batch" in st.session_state:
            df, masks = st.session_state["batch"]
            ok = df[df.get("nuclei").notna()] if "nuclei" in df else df
            c = st.columns(4); kpi(c[0], len(df), "Images", True); kpi(c[1], int(ok.nuclei.sum()), "Total nuclei")
            kpi(c[2], f"{ok.nuclei.mean():.1f}", "Mean nuclei / image"); kpi(c[3], f"{ok.ms.mean():.0f} ms", "Mean inference")
            st.dataframe(df, width="stretch", hide_index=True)
            fig = go.Figure(go.Bar(x=ok["image"], y=ok.nuclei, marker_color="#4F8BF9"))
            st.plotly_chart(style_fig(fig.update_layout(title="Nuclei per image")), width="stretch")
            d = st.columns(2)
            d[0].download_button("⬇ Report (CSV)", df.to_csv(index=False), "batch_report.csv", "text/csv", width="stretch")
            d[1].download_button("⬇ All masks (ZIP)", core.zip_masks(masks), "masks.zip", "application/zip", width="stretch")

# ------------------------------------------------------------------ tab 3
with tab_cmp:
    if not model_key:
        st.info("Load the ONNX model from the sidebar to start.")
    else:
        items = pick_input("cmp")
        if items:
            name, data, gt = items[0]
            img, prob, ms, labels = process(data)
            results = {"U-Net (ours)": labels > 0} | {k: f(img) for k, f in core.BASELINES.items()}
            cols = st.columns(len(results) + 1)
            cols[0].image(core.to_u8(core.stretch(img)), caption="Original", width="stretch")
            rows = []
            for col, (k, m) in zip(cols[1:], results.items()):
                if gt is not None and gt.shape == m.shape:
                    s = core.seg_scores(m, gt); col.image(core.error_map(m, gt), caption=f"{k} · IoU {s['IoU']:.3f}", width="stretch"); rows.append({"Method": k, **s})
                else:
                    col.image(core.to_u8(m), caption=f"{k} · {m.mean() * 100:.1f}% foreground", width="stretch")
            if rows:
                df = pd.DataFrame(rows).set_index("Method")
                fig = go.Figure([go.Bar(name=c, x=df.index, y=df[c]) for c in ["IoU", "Dice"]])
                st.plotly_chart(style_fig(fig.update_layout(barmode="group", title="This image: U-Net vs classical", yaxis_range=[0, 1])), width="stretch")
            else:
                st.caption("💡 Choose a *Test-set sample* (or upload a ground-truth mask in the Segmentation tab) to see IoU / Dice and error maps.")
        else:
            st.info("⬆ Upload an image to compare the U-Net with Otsu, K-means and Canny.")

# ------------------------------------------------------------------ tab 4
with tab_rep:
    st.caption("Numbers below come from the saved notebook run (50 held-out test images).")
    c = st.columns(6)
    for col, (v, l) in zip(c, [("0.893", "Test IoU"), ("0.943", "Test Dice"), ("0.953", "Precision"), ("0.934", "Recall"), ("4.70", "Counting MAE"), ("1.9 MB", "INT8 model")]):
        kpi(col, v, l, l == "Test IoU")
    a, b = st.columns(2)
    with a:
        meth = ["Otsu", "K-means", "Canny", "U-Net"]
        fig = go.Figure([go.Bar(name="Pooled IoU", x=meth, y=[.814, .815, .518, .893], marker_color="#4F8BF9", text=[.814, .815, .518, .893], textposition="outside"),
                         go.Bar(name="Pooled Dice", x=meth, y=[.898, .898, .683, .943], marker_color="#22d3ee", text=[.898, .898, .683, .943], textposition="outside")])
        st.plotly_chart(style_fig(fig.update_layout(barmode="group", title="U-Net vs classical baselines", yaxis_range=[0, 1.1])), width="stretch")
    with b:
        loss = ["BCE + Dice", "BCE", "Jaccard", "Dice"]
        fig = go.Figure([go.Bar(name="Val IoU", x=loss, y=[.8722, .8702, .8645, .8620], marker_color="#4F8BF9"),
                         go.Bar(name="Val Dice", x=loss, y=[.9283, .9275, .9212, .9190], marker_color="#22d3ee")])
        st.plotly_chart(style_fig(fig.update_layout(barmode="group", title="Loss functions (best validation epoch)", yaxis_range=[.8, .95])), width="stretch")
    a, b = st.columns(2)
    with a:
        z = [[1189351, 83787], [59317, 6385881]]; sh = [[r / sum(row) for r in row] for row in z]
        fig = go.Figure(go.Heatmap(z=sh, x=["Nucleus", "Background"], y=["Nucleus", "Background"], colorscale="Blues", showscale=False,
                                   text=[[f"{s:.1%}<br>{n:,} px" for s, n in zip(rs, rn)] for rs, rn in zip(sh, z)], texttemplate="%{text}"))
        st.plotly_chart(style_fig(fig.update_layout(title="Pixel confusion matrix (rows = truth)", yaxis_autorange="reversed", xaxis_title="Predicted")), width="stretch")
    with b:
        st.markdown("**Counting nuclei**")
        st.dataframe(pd.DataFrame({"MAE": [10.38, 4.70], "Bias": [-10.22, -2.78]}, index=["Connected components", "Watershed (min_distance=8)"]), width="stretch")
        st.markdown("**Architecture:** 4-level U-Net, `same` padding, 16 base filters, BatchNorm, 1 sigmoid output · 1,942,289 parameters (vs 31 M in the original paper).")
        st.markdown("**Data:** DSB2018 / BBBC038 fluorescence subset, 447 train · 50 test. **U-Net beats Otsu on 47 / 50 test images.**")
    with st.expander("⚠️ Limitations"):
        st.markdown("- Single seed per loss: differences of ~0.01 IoU are not conclusive.\n- Pixel metrics only; object-level F1 / AJI not reported.\n"
                    "- Counting under-counts in dense images (bias −2.8 nuclei).\n- Trained on fluorescence only; H&E / brightfield performance is unknown.\n"
                    "- Research use only, not a diagnostic tool.")
