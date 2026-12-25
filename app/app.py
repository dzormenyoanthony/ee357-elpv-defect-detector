"""Live demo: ConvNeXt-Tiny (T1 binary, 300 px, seed 42) defect detection with Grad-CAM on EL solar-cell images.

    .venv/Scripts/python -m streamlit run app/app.py          # from the repo root

Checkpoint: models/convnext_tiny_t1_seed42.pt (or ELPV_DEMO_CKPT). If missing, it is downloaded once from the GitHub
release v1.0 and accepted only if its SHA-256 matches. The six sample cells ship in app/samples/ (ELPV, CC BY-NC-SA 4.0),
so neither the dataset clone nor a manual download is needed on Streamlit Community Cloud.
Preprocessing (train.CellDataset, eval mode) and Grad-CAM (explain.gradcam, target layer stages[-1]) are the exact
code used for the reported results.
"""
import os
import sys
import time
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
CKPT_URL = ("https://github.com/dzormenyoanthony/ee357-elpv-defect-detector/releases/download/v1.0/"
            "convnext_tiny_t1_seed42.pt")
CKPT_SHA256 = "f4297df51b7c7b8ad2018493a0ec457f875de066dc99d454d0e1172b7aa27c96"
CKPT_BYTES = 111341663
SAMPLE_DIR = ROOT / "app" / "samples"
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

HEADER = "KNUST EE 357 · Group 31 · ConvNeXt-Tiny 300 px"
EMERALD, CRIMSON, BORDER, MUTED = "#047857", "#b91c1c", "#e5e7eb", "#6b7280"
INFERNO_STOPS = "#000004 0%, #420a68 20%, #932667 40%, #dd513a 60%, #fca50a 80%, #fcffa4 100%"
IMG_WIDTH = 370      # px per image: header, images, legend and cards fit above the fold on a 1080p screen

# Requested custom styling, scoped to keyed containers (.st-key-*) and our own classes
CSS = f"""
<style>
  .hdr {{margin: 0 0 0.35rem 0;}}
  .hdr .pill {{display: inline-block; font-size: 0.72rem; letter-spacing: 0.04em; color: {MUTED};
              border: 1px solid {BORDER}; border-radius: 999px; padding: 0.12rem 0.6rem; background: #ffffff;}}
  .hdr h1 {{font-size: 1.65rem; font-weight: 650; letter-spacing: -0.015em; margin: 0.35rem 0 0 0; padding: 0;
            line-height: 1.2;}}
  .hdr hr {{border: none; border-top: 1px solid {BORDER}; margin: 0.6rem 0 0 0;}}
  .st-key-img_orig img, .st-key-img_cam img {{border: 1px solid {BORDER}; border-radius: 8px;}}
  .legend {{width: {IMG_WIDTH}px; margin: 0.1rem auto 0 auto;}}
  .legend .bar {{height: 6px; border-radius: 3px; border: 1px solid {BORDER};
                 background: linear-gradient(90deg, {INFERNO_STOPS});}}
  .legend .lab {{display: flex; justify-content: space-between; font-size: 0.72rem; color: {MUTED};
                 margin-top: 0.15rem;}}
  .legend-gap {{height: 22px;}}
  .cap {{text-align: center; font-size: 0.78rem; color: {MUTED}; margin: 0.15rem 0 0 0;}}
  .card {{border: 1px solid {BORDER}; border-radius: 8px; padding: 0.7rem 1rem; background: #ffffff;
           min-height: 132px;
           box-sizing: border-box;}}
  .card .k {{color: {MUTED}; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;}}
  .card .v {{font-size: 1.45rem; font-weight: 650; margin-top: 0.1rem; line-height: 1.25;}}
  .card .s {{color: {MUTED}; font-size: 0.8rem; margin-top: 0.2rem;}}
  .card .defective {{color: {CRIMSON};}}
  .card .functional {{color: {EMERALD};}}
  .badge {{display: inline-block; font-size: 0.66rem; font-weight: 600; letter-spacing: 0.05em;
           border-radius: 999px; padding: 0.08rem 0.5rem; margin-left: 0.45rem; vertical-align: middle;}}
  .badge.ok {{color: {EMERALD}; background: #ecfdf5; border: 1px solid #a7f3d0;}}
  .badge.bad {{color: {CRIMSON}; background: #fef2f2; border: 1px solid #fecaca;}}
  .track {{position: relative; height: 8px; border-radius: 4px; background: #f3f4f6; border: 1px solid {BORDER};
           margin-top: 0.45rem;}}
  .fill {{position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px;}}
  .marker {{position: absolute; top: -4px; width: 2px; height: 14px; background: #111827;}}
  .ticks {{display: flex; justify-content: space-between; font-size: 0.68rem; color: {MUTED}; margin-top: 0.15rem;}}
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


def sample_path(cid: int, rel_path: str):
    """Bundled copy in app/samples/ first, then the local ELPV clone; None if neither exists."""
    for f in (SAMPLE_DIR / Path(rel_path).name, config.ELPV_DATA_DIR / rel_path):
        if f.exists():
            return f
    return None


def download_checkpoint(dest: Path):
    """Fetch the release checkpoint to a temp file and move it into place only if size and SHA-256 match."""
    import hashlib
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    h = hashlib.sha256()
    with urllib.request.urlopen(CKPT_URL, timeout=60) as r, open(tmp, "wb") as out:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            h.update(chunk)
            out.write(chunk)
    if tmp.stat().st_size != CKPT_BYTES or h.hexdigest() != CKPT_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError("downloaded file failed the size/SHA-256 check")
    tmp.replace(dest)


@st.cache_data(show_spinner="Verifying checkpoint against committed predictions…")
def verify(_model, ckpt_mtime: float):
    """Re-score the sample cells and compare with the committed seed-42 test predictions."""
    split, ref = split_table(), committed_scores()
    diffs = []
    for cid, _ in SAMPLES:
        f = sample_path(cid, split.loc[cid, "path"])
        if f is None:
            return None
        score, _ = predict(_model, to_uint8_gray(Image.open(f)))
        diffs.append(abs(score - ref.loc[cid]))
    return max(diffs)


def card(key: str, value: str, sub: str = "", cls: str = "", extra: str = "") -> str:
    return (f'<div class="card"><div class="k">{key}</div><div class="v {cls}">{value}</div>'
            f'<div class="s">{sub}</div>{extra}</div>')


def score_bar(score: float, thr: float, defective: bool) -> str:
    """Horizontal 0-1 bar: fill = defect score, vertical marker = decision threshold."""
    color = CRIMSON if defective else EMERALD
    return (f'<div class="track"><div class="fill" style="width:{100 * score:.1f}%;background:{color};"></div>'
            f'<div class="marker" style="left:calc({100 * thr:.1f}% - 1px);" title="threshold {thr:.2f}"></div>'
            f'</div><div class="ticks"><span>0.00</span><span>threshold {thr:.2f}</span><span>1.00</span></div>')


def legend() -> str:
    return ('<div class="legend"><div class="bar"></div>'
            '<div class="lab"><span>Low</span><span>High model attention</span></div></div>')


def main():
    st.set_page_config(page_title="EL Defect Detector", page_icon="◻", layout="wide")
    st.html(CSS)
    st.html(f'<div class="hdr"><span class="pill">{HEADER}</span><h1>EL Solar-Cell Defect Detector</h1><hr></div>')

    if not CKPT.exists():
        try:
            with st.spinner("Downloading model checkpoint (111 MB, first start only)…"):
                download_checkpoint(CKPT)
        except Exception as e:  # network error or hash mismatch: explain and stop
            st.warning(f"Checkpoint not available ({e}).")
            st.markdown(f"Download it from the [v1.0 release]({CKPT_URL}) and save it as "
                        "`models/convnext_tiny_t1_seed42.pt` (see README, *Running the live demo*).")
            st.stop()
    model = load_model(str(CKPT))

    with st.sidebar:
        st.markdown("**Input**")
        source = st.radio("Source", ["Sample test cell", "Upload image"], label_visibility="collapsed")
        img, meta, upload_size = None, None, None
        if source == "Sample test cell":
            labels = [f"#{cid} · {desc}" for cid, desc in SAMPLES]
            pick = st.selectbox("Locked-split test cell", range(len(SAMPLES)), format_func=lambda i: labels[i])
            cid = SAMPLES[pick][0]
            row = split_table().loc[cid]
            f = sample_path(cid, row["path"])
            if f is not None:
                img = to_uint8_gray(Image.open(f))
                meta = {"cid": cid, "type": row["type"], "level": int(row["level"]), "binary": int(row["binary"]),
                        "ref": float(committed_scores().loc[cid])}
            else:
                st.info("Sample image missing from app/samples/ and no local ELPV clone; upload an image instead.")
        else:
            up = st.file_uploader("EL cell image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
            if up is not None:
                raw = Image.open(up)
                upload_size = raw.size
                img = to_uint8_gray(raw)

        st.markdown("**Decision**")
        thr = st.slider("Threshold", 0.05, 0.95, 0.50, 0.01,
                        help="All reported results use the fixed threshold 0.50; other values are for illustration.")
        alpha = st.slider("Overlay opacity", 0.0, 0.8, 0.45, 0.05)

        st.markdown("**Model**")
        dev = verify(model, CKPT.stat().st_mtime)
        if dev is None:
            st.badge("Checkpoint loaded · not verified", icon=":material/help:", color="gray")
            st.caption("Sample cells missing, so the checkpoint could not be re-scored.")
        elif dev <= VERIFY_TOL:
            st.badge("Checkpoint verified", icon=":material/verified:", color="green")
            st.caption(f"Matches committed seed-42 test predictions (max |Δ| = {dev:.4f}).")
        else:
            st.error(f"Checkpoint does NOT match the committed run (max |Δ| = {dev:.3f}). Wrong file?")

    if img is None:
        st.markdown("Choose a sample test cell or upload an EL image in the sidebar.")
        return

    t0 = time.perf_counter()
    score, cam = predict(model, img)
    latency = time.perf_counter() - t0
    defective = score >= thr

    left, right = st.columns(2, gap="small")
    with left:
        with st.container(key="img_orig", horizontal_alignment="center"):
            st.image(img, width=IMG_WIDTH, clamp=True)
        st.html('<div class="legend-gap"></div><p class="cap">EL image · model input 300 × 300</p>')
    with right:
        with st.container(key="img_cam", horizontal_alignment="center"):
            st.image(overlay(img, cam, alpha), width=IMG_WIDTH)
        st.html(legend() + '<p class="cap">Grad-CAM · ConvNeXt stages[-1]</p>')

    k1, k2, k3 = st.columns(3, gap="small")
    with k1:
        st.html(card("Prediction", "Defective" if defective else "Functional",
                     f"score {'≥' if defective else '<'} threshold {thr:.2f}",
                     "defective" if defective else "functional"))
    with k2:
        st.html(card("Defect score", f"{score:.3f}", "sigmoid output of the T1 model",
                     extra=score_bar(score, thr, defective)))
    with k3:
        if meta:
            truth_def = bool(meta["binary"])
            if truth_def == defective:
                badge = '<span class="badge ok">MATCH</span>'
            elif defective:
                badge = '<span class="badge bad">FALSE ALARM</span>'
            else:
                badge = '<span class="badge bad">MISSED</span>'
            st.html(card("ELPV label", ("Defective" if truth_def else "Functional") + badge,
                         f"{meta['type']} · defect-confidence level p = {LEVEL_TEXT[meta['level']]} · "
                         f"committed score {meta['ref']:.3f}"))
        else:
            w, h = upload_size
            st.html(card("Inference", f"{latency * 1000:.0f} ms",
                         f"input {w} × {h} → {IMG_SIZE} × {IMG_SIZE} · CPU · prediction + Grad-CAM"))

    st.caption("Model outputs from ELPV-trained weights, not a certified inspection result.")
    with st.expander("Model metrics & limitations"):
        st.markdown(
            "- **Model:** ConvNeXt-Tiny, binary task (T1), locked split, seed 42, 300 px input.\n"
            "- **Seed-42 test set:** ROC-AUC 0.937, F1 0.805 at threshold 0.50 (the threshold used for all "
            "reported results).\n"
            "- **Unseen modules:** accuracy is lower on modules not seen in training (grouped-CV ROC-AUC 0.904) "
            "and on images unlike ELPV cells (other cameras, resolutions or whole modules).\n"
            "- **Grad-CAM:** a coarse (9 × 9) explanation of the model's decision, not a defect segmentation.\n"
            "- **Data licence:** ELPV images are CC BY-NC-SA 4.0.")


main()
