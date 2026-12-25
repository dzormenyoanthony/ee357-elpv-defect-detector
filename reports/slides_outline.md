# Slide outline: EE 357 Group 31, "Automated Defect Detection in Solar PV Cells from EL Images"

**Format.** 15 slides plus a backup section, about 15 minutes, with every presenter speaking for 1–2 minutes (see `task_split.md`).

**Sourcing rule.** Every number on a slide comes from the cited file. Never round further than the source does, and always name the split ("locked" or "grouped CV").

| # | Title | Content (bullet ideas) | Visual | Source |
|---|---|---|---|---|
| 1 | Title | Project title, group, course, KNUST, date | KNUST logo, one EL cell image | n/a |
| 2 | Why EL inspection? | Cracks and inactive areas cut PV output; EL makes them visible; manual inspection is slow and subjective | Example defective vs functional cell | `fig02_sample_grid` |
| 3 | The ELPV dataset | 2,624 cells, 300 × 300 px, 1,074 mono / 1,550 poly; 4 **defect-confidence levels** (0, 1/3, 2/3, 1); 31.29% defective at p ≥ 0.5; p = 2/3 is only 4.04% | Label distribution chart | `fig01_label_distribution`, `phase2_eda.md` |
| 4 | Hidden problem: module leakage | No module IDs. We inferred 44 pseudo-modules from file order, found 1,079 near-identical neighbour pairs, and merged the modules into 36 leakage groups. A random split puts 100% of test cells in groups seen in training | Near-identical pair examples; module defect-rate plot | `fig08`, `fig04`, `phase2_eda.md` §3–4 |
| 5 | Two evaluation regimes | Locked 70/15/15 cell-level split (3 seeds) vs grouped 6-fold CV (whole modules held out) | Diagram: cells vs modules | `technical_report.md` §II-C |
| 6 | Three ways to frame the labels | T1 binary; T2 4-class; T3 ordinal regression with raw vs val-fitted cut-points | Small schematic | `technical_report.md` §III-A |
| 7 | Models and training | ResNet18, EfficientNet-B0, ConvNeXt-Tiny; two-stage fine-tuning, same recipe for all; 300 px; chosen on **validation** only; 66 v2 runs on Kaggle T4 GPUs | Pipeline diagram | `technical_report.md` §III-B |
| 8 | Architecture results | Table II rows: val ROC-AUC 0.913 / 0.901 / **0.938**; test F1 0.744 / 0.717 / **0.810**; test ROC-AUC 0.899 / 0.883 / **0.939** | Bar chart or table | `summary_val.md`, `summary_test.md` |
| 9 | Seen vs unseen modules | ROC-AUC drop locked → grouped CV: 0.054 / 0.078 / **0.035**; ConvNeXt grouped CV 0.904; mono 0.862 vs poly 0.932 | ROC figure (locked vs grouped CV panels) | `summary_gcv.md`, `v2_convnext_tiny_300_roc` |
| 10 | Binary vs 4-class vs regression | ConvNeXt T3 ≈ T1 as a detector (AUC 0.937 vs 0.939); T3 best on levels (QWK 0.756 raw, 0.789 fitted); backbone-dependent (ResNet18: T2 better); p = 2/3 hardest | Level confusion matrices | `summary_test.md`, `v2_convnext_tiny_300_confusion_levels` |
| 11 | Mono vs poly | Locked split: similar (AUC 0.955 vs 0.928; p = 0 FP rate 10.2% vs 9.4%). v1's poly false-alarm excess is gone. Grouped CV: mono is the weak spot | Error-by-level figure | `v2_convnext_tiny_300_error_by_level`, `phase4_architectures_v2.md` |
| 12 | What does the model look at? | True positives: maps follow cracks and dark inactive areas | Grad-CAM TP grid | `gradcam_convnext_tiny_TP` |
| 13 | Why does it make mistakes? | False alarms and misses put ≈ 2× the uniform share of saliency on cell borders (0.56–0.65 vs 0.36; TP 0.28–0.35); poly false alarms mostly **not** grain boundaries; sanity check passed | Poly FP panel + sanity curve | `gradcam_convnext_tiny_FP_poly_all`, `_sanity`, `gradcam_convnext_tiny_mass_summary.csv` |
| 14 | Context: original ELPV paper | Deitsch et al. 2019: CNN 88.42%, SVM 82.44% accuracy (75/25 cell split). Ours: ConvNeXt T3 88.07 ± 1.11% (cell split), 85.18% (grouped CV). Comparable, protocols differ | Table V | `literature_comparison.md` |
| 15 | Conclusions and limitations | ConvNeXt-Tiny best; report the grouped-CV figure alongside the cell-level one; mono on unseen modules is the weak spot; limits: one recipe, few seeds, inferred modules, coarse Grad-CAM; next: border masking, per-model tuning, external data | n/a | `technical_report.md` §V–VI |

**Backup slides (for questions):**
- B1: v1 → v2 protocol change and the 224 vs 300 px ablation (`phase4_resnet18_v2.md`).
- B2: EfficientNet-B0 failure diagnosis (`phase4_efficientnet_b0_v2.md`).
- B3: per-fold grouped-CV AUC table (`runs_all.csv`).
- B4: reproducibility (committed splits, run validator, Kaggle notebooks).
