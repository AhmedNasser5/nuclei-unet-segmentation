<div align="center">

# 🔬 NucleiSeg: Nuclei Segmentation & Counting with U-Net

**A lightweight U-Net (1.94 M parameters) that segments and counts cell nuclei in fluorescence microscopy images, exported to a 1.9 MB INT8 ONNX model and served through a Streamlit app.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-ee4c2c) ![ONNX](https://img.shields.io/badge/ONNX-INT8-005ced) ![Streamlit](https://img.shields.io/badge/Streamlit-GUI-ff4b4b) ![Dataset](https://img.shields.io/badge/Dataset-DSB2018-green)

| Test IoU | Test Dice | Precision | Recall | Counting MAE | Parameters | ONNX (INT8) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.893** | **0.943** | **0.953** | **0.934** | **4.70** nuclei | **1.94 M** | **1.9 MB** |

<sub>Pooled pixel metrics on the 50 held-out test images.</sub>

![NucleiSeg Studio](U_Net.png)

</div>

## Overview
Counting and measuring nuclei by hand is slow and subjective. This project trains a compact **U-Net** to label every pixel of a fluorescence image as *nucleus* or *background*, then separates touching nuclei with a **distance-transform watershed** to count them and measure their areas.

The full study is in the notebook: classical baselines → U-Net → loss comparison → error analysis → counting → deployment.

## Features
- **U-Net from scratch** (`same` padding, 16 base filters, BatchNorm, sigmoid output) with a layer-by-layer shape check.
- **Four losses compared** (BCE, Dice, Jaccard, BCE+Dice) under identical settings.
- **Classical baselines** (Otsu, K-means, Canny) evaluated with the same metrics. The U-Net beats Otsu on 47 of 50 test images.
- **Instance counting** with watershed (MAE 4.70 vs 10.38 for connected components).
- **Deployment-ready:** INT8 ONNX model (1.9 MB) running on CPU with ONNX Runtime, no PyTorch needed.
- **NucleiSeg Studio (Streamlit):** single-image segmentation, batch processing, method comparison, optional scoring against a ground-truth mask, and export of masks, overlays and CSV tables.

## Results
| Method | Pooled IoU | Pooled Dice |
|---|:---:|:---:|
| Otsu threshold | 0.814 | 0.898 |
| K-means (k=2) | 0.815 | 0.898 |
| Canny edges | 0.518 | 0.683 |
| **U-Net (BCE + Dice)** | **0.893** | **0.943** |

| Counting method | MAE | Bias |
|---|:---:|:---:|
| Connected components | 10.38 | −10.22 |
| Watershed (`min_distance=8`) | **4.70** | −2.78 |

## Project structure
```
.
├── notebooks/nuclei_unet_project_pro.ipynb   # full study with outputs
├── src/nucleiseg/                            # data, model, losses, metrics, training, inference
├── app/
│   ├── main.py                               # FastAPI web app
│   └── models/nuclei_unet.onnx               # INT8 model (1.9 MB)
├── streamlit_app.py  +  core.py              # NucleiSeg Studio (Streamlit GUI)
├── results/baseline_params.json
├── runs/<loss>/history.json                  # training curves (+ runs/bce_dice/best.pt)
├── docs/screenshots/
├── requirements.txt  /  requirements-gui.txt
└── README.md
```

## Installation
```bash
git clone https://github.com/<your-username>/nuclei-unet-segmentation.git
cd nuclei-unet-segmentation
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
**1. Streamlit app (recommended)**
```bash
streamlit run GUI.py
```
Open http://localhost:8501, then upload a microscopy image. If `app/models/nuclei_unet.onnx` is missing, the sidebar asks you to upload it.

> To see accuracy numbers, upload the matching ground-truth mask (same file name as the image) or pick a *Test-set sample*.

**2. FastAPI app**
```bash
# PYTHONPATH must include src and .
uvicorn app.main:app --port 7860
```

**3. Notebook**
Open `notebooks/nuclei_unet_project_pro.ipynb` and *Run All*. Training is off by default (`TRAIN = False`) and loads the checkpoints in `runs/`. The dataset (27 MB) downloads automatically.

**4. Retrain**
```bash
python -m nucleiseg.train --loss bce_dice --epochs 40
```

## Method in brief
1. **Preprocess:** stretch each image to its 1st–99.8th percentile (raw images are very dark), pad to a multiple of 16.
2. **Predict:** U-Net outputs a per-pixel probability, thresholded at 0.5.
3. **Post-process:** remove tiny objects, fill holes, split touching nuclei with watershed.
4. **Evaluate:** IoU, Dice, precision, recall (accuracy alone is misleading with ~84% background).

## Dataset
[Data Science Bowl 2018 (BBBC038)](https://bbbc.broadinstitute.org/BBBC038), fluorescence subset distributed with [StarDist](https://github.com/stardist/stardist/releases/tag/0.1.0). 447 train / 50 test images, license CC0. Model selection used a fixed validation split (seed 42); the test set was used once for reporting.

## Limitations
- One seed per loss; differences of ~0.01 IoU are not conclusive.
- Pixel metrics only; no object-level F1 / AJI yet.
- Counting under-counts dense images (bias −2.8 nuclei).
- Fluorescence only; H&E and brightfield performance is unknown.
- Research use only, not a diagnostic tool.

## Roadmap
- Multi-seed runs with mean ± std.
- Object-level metrics (F1 @ IoU 0.5, AJI).
- Boundary-aware or StarDist-style head for touching nuclei.

## License & acknowledgements
Code released under the MIT License (add a `LICENSE` file). Data: BBBC038 (CC0). U-Net: Ronneberger et al., 2015.

**Author:** Ahmed Nasser

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Ahmed%20Nasser-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/ahmed-nasser-sayed-897445263)
