"""Two-stage transfer-learning training for ELPV (runs in Kaggle/Colab; CPU only for smoke tests).

Stage 1: backbone frozen (BatchNorm statistics frozen too), only the classifier head trains.
Stage 2: all layers fine-tuned at a lower learning rate, early stopping on val.
The best epoch across both stages is restored before predicting val and test.

Protocols (CLAUDE.md):
  v1  224 px, select/early-stop on val F1 (T1) or QWK (T2/T3), patience 6, <= 25 stage-2 epochs
  v2  300 px, select/early-stop on val LOSS, patience 8, <= 30 stage-2 epochs, T3 cut-points fitted on val
  fixed_epochs=True (grouped CV): no val set; train the given epochs and keep the final weights.

Tasks (see CLAUDE.md):
  t1  binary defective (prob >= 0.5), 1 logit, BCE with pos_weight
  t2  4 defect-confidence levels, softmax, class-weighted cross-entropy
  t3  ordinal/regression on prob, sigmoid output, level-weighted MSE
"""
import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from . import metrics as M

N_LEVELS = M.N_LEVELS
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    model_name: str = "resnet18"
    task: str = "t1"                 # t1 | t2 | t3
    split_name: str = "locked"       # locked | grouped | gcv
    seed: int = 42
    protocol: str = "v2"             # v1 | v2 (see module docstring)
    img_size: int = 300
    batch_size: int = 32
    stage1_epochs: int = 5
    stage2_epochs: int = 30
    lr_stage1: float = 1e-3
    lr_stage2: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 8                # stage-2 early stopping, in epochs
    selection: str = "val_loss"      # val_loss (v2) | metric (v1: F1 for T1, QWK for T2/T3)
    fit_cutpoints: bool = True       # T3: fit level cut-points on val (needs a val set)
    cutpoints: Optional[list] = None  # T3: use these cut-points instead (grouped CV)
    fixed_epochs: bool = False       # train exactly the given epochs, no val, keep final weights
    fold: Optional[int] = None       # grouped-CV fold held out as test
    num_workers: int = 2
    pretrained: bool = True
    amp: bool = True                 # mixed precision on CUDA only
    max_samples: Optional[int] = None  # smoke tests: cap cells per split
    save_checkpoint: bool = False

    @property
    def run_name(self) -> str:
        if self.protocol == "v1":   # legacy names of the committed Phase 3 runs
            return f"{self.model_name}_{self.task}_{self.split_name}_seed{self.seed}"
        split = self.split_name + (f"-f{self.fold}" if self.fold is not None else "")
        return f"{self.model_name}-{self.img_size}_{self.task}_{split}_seed{self.seed}_{self.protocol}"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CellDataset(Dataset):
    """Grayscale uint8 cells -> normalised 3-channel float tensors."""

    def __init__(self, images: np.ndarray, targets: np.ndarray, train: bool, img_size: int):
        self.x = torch.from_numpy(np.ascontiguousarray(images)).unsqueeze(1)  # N,1,H,W uint8
        self.y = torch.as_tensor(targets)
        geo = [v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
               v2.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05))] if train else []
        photo = [v2.ColorJitter(brightness=0.1, contrast=0.1)] if train else []
        self.tf = v2.Compose([*geo, v2.Resize(img_size, antialias=True),
                              v2.ToDtype(torch.float32, scale=True), *photo])
        self.norm = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.tf(self.x[i]).expand(3, -1, -1)
        return self.norm(x), self.y[i]


def build_model(name: str, task: str, pretrained: bool) -> nn.Module:
    return timm.create_model(name, pretrained=pretrained, num_classes=N_LEVELS if task == "t2" else 1)


def set_stage(model: nn.Module, stage: int):
    for p in model.parameters():
        p.requires_grad = stage == 2
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def task_targets(df: pd.DataFrame, task: str) -> np.ndarray:
    """Writable copies (pandas 3 returns read-only arrays, which torch warns about)."""
    if task == "t1":
        return np.array(df["binary"], dtype=np.float32)
    if task == "t2":
        return np.array(df["level"], dtype=np.int64)
    return np.array(df["prob"], dtype=np.float32)


def make_loss(train_df: pd.DataFrame, task: str, device):
    """Class-imbalance-aware loss built from TRAIN labels only."""
    if task == "t1":
        pos = train_df["binary"].sum()
        pos_weight = torch.tensor([(len(train_df) - pos) / max(pos, 1)], device=device)
        return lambda out, y: F.binary_cross_entropy_with_logits(out.squeeze(1), y, pos_weight=pos_weight)
    counts = np.bincount(train_df["level"], minlength=N_LEVELS).astype(np.float32)
    w = torch.tensor(counts.sum() / (N_LEVELS * np.maximum(counts, 1)), device=device)
    if task == "t2":
        return lambda out, y: F.cross_entropy(out, y, weight=w)

    def weighted_mse(out, y):
        level = torch.round(y * (N_LEVELS - 1)).long()
        return (w[level] * (torch.sigmoid(out.squeeze(1)) - y) ** 2).sum() / w[level].sum()
    return weighted_mse


def outputs_to_predictions(out: torch.Tensor, task: str) -> dict:
    """Raw model outputs -> binary_score, prob_pred, level_pred (+ per-level probs for t2)."""
    out = out.float()
    if task == "t1":
        s = torch.sigmoid(out.squeeze(1)).numpy()
        return {"binary_score": s, "prob_pred": s, "level_pred": np.rint(s * (N_LEVELS - 1)).astype(int)}
    if task == "t2":
        p = torch.softmax(out, 1).numpy()
        res = {"binary_score": p[:, 2:].sum(1),                      # P(level >= 2/3) = P(prob >= 0.5)
               "prob_pred": p @ (np.arange(N_LEVELS) / (N_LEVELS - 1)),  # expected prob
               "level_pred": p.argmax(1)}
        res.update({f"p_level{k}": p[:, k] for k in range(N_LEVELS)})
        return res
    s = torch.sigmoid(out.squeeze(1)).numpy()
    return {"binary_score": s, "prob_pred": s, "level_pred": np.rint(s * (N_LEVELS - 1)).astype(int)}


@torch.no_grad()
def predict(model, loader, device, use_amp) -> torch.Tensor:
    model.eval()
    outs = []
    for x, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outs.append(model(x.to(device, non_blocking=True)).float().cpu())
    return torch.cat(outs)


def prediction_frame(df: pd.DataFrame, out: torch.Tensor, task: str) -> pd.DataFrame:
    keep = ["cell_id", "split", "type", "level", "prob", "binary"]
    return pd.concat([df[keep].reset_index(drop=True),
                      pd.DataFrame(outputs_to_predictions(out, task))], axis=1)


def run_experiment(cfg: TrainConfig, images: np.ndarray, df: pd.DataFrame, out_root, log=print) -> dict:
    """Train one configuration and write config.json, history.csv, predictions.csv, metrics.json.

    images: uint8 array (N, H, W) aligned with df rows. df: split CSV columns (incl. `split`).
    """
    t0 = time.time()
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.amp and device.type == "cuda"
    out_dir = Path(out_root) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = {}
    for s in ("train", "val", "test"):
        idx = np.flatnonzero(df["split"].to_numpy() == s)
        if cfg.max_samples:
            idx = np.random.default_rng(cfg.seed).choice(idx, min(cfg.max_samples, len(idx)), replace=False)
            idx.sort()
        if len(idx):
            parts[s] = idx
    has_val = "val" in parts
    if not has_val and not cfg.fixed_epochs:
        raise ValueError("no val cells: use fixed_epochs=True (grouped CV)")
    sub = {s: df.iloc[i].reset_index(drop=True) for s, i in parts.items()}
    g = torch.Generator().manual_seed(cfg.seed)
    loaders = {
        s: DataLoader(CellDataset(images[parts[s]], task_targets(sub[s], cfg.task), s == "train", cfg.img_size),
                      batch_size=cfg.batch_size, shuffle=s == "train", generator=g if s == "train" else None,
                      num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                      persistent_workers=cfg.num_workers > 0)
        for s in parts
    }
    model = build_model(cfg.model_name, cfg.task, cfg.pretrained).to(device)
    loss_fn = make_loss(sub["train"], cfg.task, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best = [], {"score": -np.inf, "state": None, "epoch": None, "stage": None}
    for stage, n_epochs, lr in ((1, cfg.stage1_epochs, cfg.lr_stage1), (2, cfg.stage2_epochs, cfg.lr_stage2)):
        set_stage(model, stage)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1))
        since_best = 0
        for ep in range(1, n_epochs + 1):
            te = time.time()
            lr_now = opt.param_groups[0]["lr"]
            # stage 1 keeps the frozen backbone in eval mode so BatchNorm statistics stay ImageNet's
            model.train(stage == 2)
            tot, n = 0.0, 0
            for x, y in loaders["train"]:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x)
                loss = loss_fn(out.float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * len(x)
                n += len(x)
            sched.step()
            row = {"stage": stage, "epoch": ep, "lr": lr_now, "train_loss": round(tot / n, 5)}

            if not has_val:  # fixed-epoch run: the final epoch is the model
                best = {"score": None, "state": None, "epoch": ep, "stage": stage}
                history.append({**row, "seconds": round(time.time() - te, 1)})
                log(f"[{cfg.run_name}] stage {stage} ep {ep:02d} train_loss {tot / n:.4f}")
                continue
            val_out = predict(model, loaders["val"], device, use_amp)
            val_y = torch.as_tensor(task_targets(sub["val"], cfg.task))
            val_loss = loss_fn(val_out.to(device), val_y.to(device)).item()
            vp = prediction_frame(sub["val"], val_out, cfg.task)
            score = -val_loss if cfg.selection == "val_loss" else M.selection_metric(vp, cfg.task)
            vb = M.binary_metrics(vp["binary"], vp["binary_score"])
            history.append({**row, "val_loss": round(val_loss, 5), "val_selection": score,
                            "val_f1": vb["f1"], "val_roc_auc": vb["roc_auc"],
                            "seconds": round(time.time() - te, 1)})
            improved = score > best["score"]
            if improved:
                best = {"score": score, "state": copy.deepcopy(model.state_dict()), "epoch": ep, "stage": stage}
                since_best = 0
            else:
                since_best += 1
            log(f"[{cfg.run_name}] stage {stage} ep {ep:02d} train_loss {tot / n:.4f} "
                f"val_loss {val_loss:.4f} val_sel {score:.4f}{' *' if improved else ''}")
            if stage == 2 and since_best >= cfg.patience and not cfg.fixed_epochs:
                log(f"[{cfg.run_name}] early stop (no val improvement for {cfg.patience} epochs)")
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    else:
        best["state"] = copy.deepcopy(model.state_dict())
    eval_parts = [s for s in ("val", "test") if s in parts]
    preds = pd.concat([prediction_frame(sub[s], predict(model, loaders[s], device, use_amp), cfg.task)
                       for s in eval_parts], ignore_index=True)

    cut = {}
    if cfg.task == "t3":
        if cfg.cutpoints is not None:
            cut = {"cutpoints": [float(c) for c in cfg.cutpoints], "source": "given"}
        elif cfg.fit_cutpoints and has_val:
            v = preds[preds["split"] == "val"]
            c, q_fit, q_raw = M.fit_cutpoints(v["level"], v["prob_pred"])
            cut = {"cutpoints": c, "source": "fitted_on_val", "val_qwk_fitted": q_fit, "val_qwk_raw": q_raw}
        if cut:
            preds["level_pred_fit"] = M.apply_cutpoints(preds["prob_pred"], cut["cutpoints"])

    result = {
        "run": cfg.run_name, "config": asdict(cfg),
        "best_stage": best["stage"], "best_epoch": best["epoch"], "val_selection": best["score"],
        "t3_cutpoints": cut or None,
        "val": M.evaluate(preds[preds["split"] == "val"], cfg.task),
        "test": M.evaluate(preds[preds["split"] == "test"], cfg.task),
        "n_cells": {s: int(len(i)) for s, i in parts.items()},
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "versions": {"torch": torch.__version__, "timm": timm.__version__},
        "seconds_total": round(time.time() - t0, 1),
    }
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    # 9 significant digits round-trip float32, so ROC/PR-AUC recomputed from the CSV match metrics.json
    preds.to_csv(out_dir / "predictions.csv", index=False, float_format="%.9g")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    if cfg.save_checkpoint:
        (out_dir / "checkpoints").mkdir(exist_ok=True)
        torch.save(best["state"], out_dir / "checkpoints" / "best.pt")
    return result
