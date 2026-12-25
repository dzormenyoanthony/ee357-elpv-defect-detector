"""Live demo: ConvNeXt-Tiny (T1 binary, 300 px, seed 42) defect detection with Grad-CAM on EL solar-cell images.

    .venv/Scripts/python -m streamlit run app/app.py          # from the repo root

Needs the checkpoint at models/convnext_tiny_t1_seed42.pt (or set ELPV_DEMO_CKPT); see README "Running the live demo".
Sample cells are read from the local ELPV clone (scripts/fetch_data.py); uploads work without it.
Preprocessing (train.CellDataset, eval mode) and Grad-CAM (explain.gradcam, target layer stages[-1]) are the exact
code used for the reported results.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from elpv import config  # noqa: E402

MODEL_NAME, TASK, IMG_SIZE = "convnext_tiny", "t1", 300
CKPT = Path(os.environ.get("ELPV_DEMO_CKPT", ROOT / "models" / "convnext_tiny_t1_seed42.pt"))
RUN_DIR = ROOT / "results" / "gradcam" / "convnext_tiny" / "run" / "convnext_tiny-300_t1_locked_seed42_v2"
VERIFY_TOL = 0.02   # max |score difference| vs the committed (GPU, mixed-precision) predictions
# Locked-split test cells, seed-42 outcomes from RUN_DIR/predictions.csv (threshold 0.5)
SAMPLES = [
    (535, "True positive · mono"),
    (642, "True positive · poly"),
    (2423, "False positive · mono"),
    (623, "False positive · poly"),
    (2289, "False negative · poly"),
    (2188, "True negative · mono"),
]
LEVEL_TEXT = {0: "0", 1: "1/3", 2: "2/3", 3: "1"}

CSS = """
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1100px;}
  h1 {font-weight: 600; letter-spacing: -0.01em; margin-bottom: 0.1rem;}
  .sub {color: #5f6368; font-size: 0.95rem; margin-bottom: 1.4rem;}
  .card {border: 1px solid #e3e3df; border-radius: 6px; padding: 0.9rem 1.1rem; background: #ffffff;}
  .card .k {color: #5f6368; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em;}
  .card .v {font-size: 1.55rem; font-weight: 600; margin-top: 0.15rem;}
  .card .s {color: #5f6368; font-size: 0.85rem; margin-top: 0.15rem;}
  .defective {color: #b3261e;}
  .functional {color: #1e6b3a;}
  .note {color: #6b6b6b; font-size: 0.82rem; border-top: 1px solid #e3e3df; padding-top: 0.8rem; margin-top: 1.6rem;}
</style>
"""


@st.cache_resource(show_spinner="Loading ConvNeXt-Tiny checkpoint…")
def load_model(path: str):
    import torch
    from elpv import train
    model = train.build_model(MODEL_NAME, TASK, pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


@st.cache_data
def split_table() -> pd.DataFrame:
    return pd.read_csv(config.SPLIT_CSV).set_index("cell_id")


@st.cache_data
def committed_scores() -> pd.Series:
    p = pd.read_csv(RUN_DIR / "predictions.csv")
    return p.set_index("cell_id")["binary_score"]


def to_uint8_gray(im: Image.Image) -> np.ndarray:
    """Any PIL image -> (300, 300) uint8 grayscale; 16-bit EL images are min-max scaled."""
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im, dtype=np.float64)
        a = (a - a.min()) / max(a.max() - a.min(), 1e-9) * 255
        im = Image.fromarray(a.astype(np.uint8))
    im = im.convert("L")
    if im.size != (IMG_SIZE, IMG_SIZE):
        im = im.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(im, dtype=np.uint8)   # writable copy (torch.from_numpy warns on read-only arrays)


def predict(model, img: np.ndarray):
    """(defect score, Grad-CAM map) with the exact eval preprocessing and target layer used in the reports."""
    import torch
    from elpv import explain, train
    ds = train.CellDataset(img[None], np.zeros(1, dtype=np.float32), train=False, img_size=IMG_SIZE)
    x = ds[0][0].unsqueeze(0)
    with torch.no_grad():
        score = float(torch.sigmoid(model(x)).squeeze())
    cam = explain.gradcam(model, MODEL_NAME, x, torch.device("cpu"))[0]
    return score, cam


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float) -> np.ndarray:
    from matplotlib import colormaps
    if cam.shape != img.shape:
        cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.shape[::-1], Image.BILINEAR)) / 255
    heat = colormaps["inferno"](np.clip(cam, 0, 1))[..., :3]
    gray = np.repeat((img / 255.0)[..., None], 3, axis=2)
    return ((1 - alpha) * gray + alpha * heat).clip(0, 1)


@st.cache_data(show_spinner="Verifying checkpoint against committed predictions…")
def verify(_model, ckpt_mtime: float):
    """Re-score the sample cells and compare with the committed seed-42 test predictions."""
    split, ref = split_table(), committed_scores()
    diffs = []
    for cid, _ in SAMPLES:
        f = config.ELPV_DATA_DIR / split.loc[cid, "path"]
        if not f.exists():
            return None
        score, _ = predict(_model, to_uint8_gray(Image.open(f)))
        diffs.append(abs(score - ref.loc[cid]))
    return max(diffs)


def card(key: str, value: str, sub: str = "", cls: str = "") -> str:
    return (f'<div class="card"><div class="k">{key}</div><div class="v {cls}">{value}</div>'
            f'<div class="s">{sub}</div></div>')


def main():
    st.set_page_config(page_title="EL Defect Detector", page_icon="◻", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("<h1>EL Solar-Cell Defect Detector</h1>", unsafe_allow_html=True)
    st.markdown('<div class="sub">ConvNeXt-Tiny · binary task (T1) · 300 px · seed 42 · '
                "EE 357 Group 31, KNUST</div>", unsafe_allow_html=True)

    if not CKPT.exists():
        st.warning(f"Checkpoint not found: `{CKPT.relative_to(ROOT) if CKPT.is_relative_to(ROOT) else CKPT}`")
        st.markdown("Download `best.pt` from the Kaggle output of notebook 04 and save it as "
                    "`models/convnext_tiny_t1_seed42.pt` (see README, *Running the live demo*).")
        st.stop()
    model = load_model(str(CKPT))

    with st.sidebar:
        st.markdown("**Input**")
        source = st.radio("Source", ["Sample test cell", "Upload image"], label_visibility="collapsed")
        img, meta = None, None
        if source == "Sample test cell":
            labels = [f"#{cid} · {desc}" for cid, desc in SAMPLES]
            pick = st.selectbox("Locked-split test cell", range(len(SAMPLES)), format_func=lambda i: labels[i])
            cid = SAMPLES[pick][0]
            row = split_table().loc[cid]
            f = config.ELPV_DATA_DIR / row["path"]
            if f.exists():
                img = to_uint8_gray(Image.open(f))
                meta = {"cid": cid, "type": row["type"], "level": int(row["level"]), "binary": int(row["binary"]),
                        "ref": float(committed_scores().loc[cid])}
            else:
                st.info("Sample images need the local ELPV clone: run `scripts/fetch_data.py`, or upload an image.")
        else:
            up = st.file_uploader("EL cell image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
            if up is not None:
                raw = Image.open(up)
                if raw.size != (IMG_SIZE, IMG_SIZE):
                    st.caption(f"Resized from {raw.size[0]}×{raw.size[1]} to {IMG_SIZE}×{IMG_SIZE}. The model was "
                               "trained on single, aligned ELPV cells.")
                img = to_uint8_gray(raw)

        st.markdown("**Decision**")
        thr = st.slider("Threshold", 0.05, 0.95, 0.50, 0.01,
                        help="All reported results use the fixed threshold 0.50; other values are for illustration.")
        alpha = st.slider("Overlay opacity", 0.0, 0.8, 0.45, 0.05)

        st.markdown("**Model**")
        dev = verify(model, CKPT.stat().st_mtime)
        if dev is None:
            st.caption("Checkpoint loaded (not verified: ELPV clone missing).")
        elif dev <= VERIFY_TOL:
            st.caption(f"Checkpoint verified against committed test predictions (max |Δ| = {dev:.4f}).")
        else:
            st.error(f"Checkpoint does NOT match the committed run (max |Δ| = {dev:.3f}). Wrong file?")

    if img is None:
        st.markdown("Choose a sample test cell or upload an EL image in the sidebar.")
        return

    score, cam = predict(model, img)
    defective = score >= thr
    c1, c2 = st.columns(2, gap="medium")
    c1.image(img, caption="EL image (model input, 300 × 300)", width="stretch", clamp=True)
    c2.image(overlay(img, cam, alpha), caption="Grad-CAM (stages[-1]), inferno", width="stretch")

    k1, k2, k3 = st.columns(3, gap="medium")
    k1.markdown(card("Prediction", "Defective" if defective else "Functional",
                     f"score {'≥' if defective else '<'} threshold {thr:.2f}",
                     "defective" if defective else "functional"), unsafe_allow_html=True)
    k2.markdown(card("Defect score", f"{score:.3f}", "sigmoid output of the T1 model"), unsafe_allow_html=True)
    if meta:
        truth = "Defective" if meta["binary"] else "Functional"
        k3.markdown(card("ELPV label", truth,
                         f"{meta['type']} · defect-confidence level p = {LEVEL_TEXT[meta['level']]} · "
                         f"committed score {meta['ref']:.3f}"), unsafe_allow_html=True)
    else:
        k3.markdown(card("ELPV label", "n/a", "uploaded image: no ground truth"), unsafe_allow_html=True)

    st.markdown(
        '<div class="note">Predictions are outputs of a ConvNeXt-Tiny model trained on the ELPV dataset '
        "(locked split, seed 42; test ROC-AUC 0.937, F1 0.805 at threshold 0.50). They are not a certified "
        "inspection result. Accuracy is lower on modules unseen in training (grouped-CV ROC-AUC 0.904) and on "
        "images unlike ELPV cells (other cameras, resolutions or whole modules). Grad-CAM is a coarse (9 × 9) "
        "explanation of the model's decision, not a defect segmentation. ELPV images: CC BY-NC-SA 4.0.</div>",
        unsafe_allow_html=True)


main()
