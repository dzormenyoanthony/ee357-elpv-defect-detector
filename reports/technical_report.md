# Automated Defect Detection in Solar PV Cells from Electroluminescence Images: Task Framing, Architecture Comparison and Module-Level Evaluation

**EE 357 · Group 31 · Department of Electrical and Electronic Engineering, KNUST, Kumasi**
*Draft for group review. Every number traces to `results/` (file named in brackets) or to a quoted publication.*

---

**Abstract.** Electroluminescence (EL) imaging reveals cracks and electrically inactive regions in photovoltaic (PV) cells that are invisible to the eye. This report presents a reproducible deep-learning pipeline for classifying defective cells in the public ELPV dataset (2,624 cells, 300 × 300 px, mono- and polycrystalline).

- **Task framings.** We compare three framings of ELPV's four defect-confidence levels: binary (T1), 4-class softmax (T2) and ordinal regression (T3).
- **Architectures.** We compare three ImageNet-pretrained CNNs (ResNet18, EfficientNet-B0, ConvNeXt-Tiny) under one fixed training protocol.
- **Leakage.** ELPV has no module identifiers. We infer 44 pseudo-modules from file order and use near-identical cell detection to merge them into 36 leakage groups. On a random cell-level split, 100% of test cells share a group with training cells.
- **Two evaluation regimes.**
  - A stratified cell-level split (70/15/15, 3 seeds).
  - A module-grouped 6-fold cross-validation (one seed, pooled out-of-fold predictions).
- **Best model.** ConvNeXt-Tiny, chosen on validation, reaches a binary test F1 of 0.810 ± 0.008 and ROC-AUC of 0.939 ± 0.009 on the cell-level split. Under grouped cross-validation it reaches F1 0.758 and ROC-AUC 0.904.
- **Mono cells on unseen modules.** The drop concentrates on monocrystalline cells (grouped-CV ROC-AUC 0.862 vs 0.932 for poly).
- **Grad-CAM.** The method passes a weight-randomisation sanity check. Correct detections focus on cracks and inactive areas inside the cell, while false alarms and misses put about twice the uniform share of their saliency on the cell border.

**Index Terms**: electroluminescence, photovoltaic cells, defect detection, convolutional neural networks, data leakage, Grad-CAM.

---

## I. Introduction

Cracks, broken fingers and inactive regions reduce PV module output and can grow over time. EL imaging excites the cell with a forward current and records the emitted near-infrared light. Defects then appear as dark lines or regions. Inspecting EL images by hand is slow and subjective, so automated classification is attractive for production and field inspection.

**The ELPV benchmark** [1]–[3] provides 2,624 cell images labelled by an expert with a defect probability in {0, 1/3, 2/3, 1}. The paper that introduced it reports 88.42% accuracy for a fine-tuned VGG-19 CNN and 82.44% for an SVM on hand-crafted features [2]. Their protocol uses a stratified random 75/25 split at cell level.

**This report makes four contributions:**
1. **Task framing.** A controlled comparison of binary, 4-class and ordinal-regression framings of the same labels. In the ordinal framing, cut-points can be fitted on validation data.
2. **Architecture comparison.** ResNet18 [4], EfficientNet-B0 [5] and ConvNeXt-Tiny [6] are compared under one protocol, with every metric also broken down by mono vs poly cells.
3. **Leakage analysis.** We show that a random cell-level split leaks module identity, and add a module-grouped cross-validation estimate.
4. **Explainability with a sanity check.** Grad-CAM [7] maps of the chosen model are checked with cascading weight randomisation [8] before being interpreted.

## II. Dataset and Leakage Analysis

### A. Dataset

ELPV (pinned commit `9fbc5da`) contains 2,624 grayscale 8-bit cells at 300 × 300 px: 1,074 mono and 1,550 poly cells [`eda_summary.json`, `reports/phase2_eda.md`]. Its README states that the cells were extracted from 44 modules. The `prob` labels are the annotator's confidence that a defect exists. We call them **defect-confidence levels**, not severity.

**TABLE I. Label distribution (cells)**

| Level p | mono | poly | total | % |
|---|---:|---:|---:|---:|
| 0 | 588 | 920 | 1,508 | 57.47 |
| 1/3 | 117 | 178 | 295 | 11.24 |
| 2/3 | 56 | 50 | 106 | 4.04 |
| 1 | 313 | 402 | 715 | 27.25 |

- **Binary rule.** A cell is defective if p ≥ 0.5. That gives 821 defective cells (31.29%): 34.36% of mono cells and 29.16% of poly cells.
- **Image checks.** There are no exact duplicate files. The 8 low-contrast cells are dark, inactive poly cells with p = 1 and were kept (Fig. 1, `fig01`–`fig03`).

### B. Inferred modules and near-identical cells

ELPV provides no module identifiers, so we inferred them in three steps.

1. **The files are stored module by module.** The cell type changes in 10 contiguous runs. Cutting the runs into 60-cell blocks (a 6 × 10 module) gives exactly 44 pseudo-modules. The ratio of between-block to within-block brightness variance peaks at offset 0 (23.35, against a median of 13.11 at other offsets) [`fig05`].
2. **Near-identical cells are confirmed by structure.** A pHash pre-filter proposes 4,446 candidate pairs. A pair is confirmed when the correlation of its residuals (the cell minus the mean cell of its type) is at least 0.90. The 99.99th percentile for cross-group random pairs is 0.826. This finds 1,079 pairs covering 835 cells [`fig07`, `fig08`].
   - 86.9% of the pairs lie within one pseudo-module. They are physically distinct neighbouring cells with matching grain patterns, not duplicate files.
   - 17.3% of the pairs carry different labels.
3. **Linking modules.** Pseudo-modules connected by at least 3 near-identical pairs are merged, giving **36 leakage groups**. One link is non-adjacent: pseudo-modules 29 ↔ 38, 30 pairs at a constant offset of 542 cells. This is consistent with a module appearing twice in the dataset.

On a random stratified split, 471 near-identical pairs cross the train/val/test boundaries, and **100% of test cells share a leakage group with training cells**. Cell-level results therefore measure performance on modules the model has partly seen. The inferred grouping is a hypothesis, not ground truth.

### C. Splits

- **Locked split** (`elpv_split_seed42.csv`): a random 70/15/15 split stratified by level × type, seed 42. It has 1,836 / 394 / 394 cells and is used for model selection (validation) and the main results.
- **Grouped 6-fold CV** (`elpv_gcv6_seed42.csv`): the 36 leakage groups are assigned to 6 folds of 6 groups each, 360–590 cells per fold. The assignment is a seeded search for balanced fold size and level × type composition.

## III. Methods

### A. Task framings

- **T1, binary.** One logit with class-weighted BCE (positive weight = negatives / positives in train).
- **T2, 4-class.** Softmax over the four levels with class-weighted cross-entropy.
- **T3, ordinal regression.** A sigmoid output trained with level-weighted MSE against p.
  - Levels are recovered in two ways: by raw rounding, round(3p̂), and by three cut-points fitted on the validation set to maximise quadratic-weighted κ (QWK). Both are reported.
- **Binary metrics for T2 and T3.** Both also yield a defect score and are evaluated as binary detectors at the same 0.5 threshold. T3 in this form is the closest analogue of the regression CNN in [2].

### B. Models and training (protocol v2)

- **Models.** ResNet18, EfficientNet-B0 and ConvNeXt-Tiny from timm [9], ImageNet-pretrained. The grayscale input is replicated to 3 channels and normalised with ImageNet statistics, at the native 300 px.
- **Two-stage fine-tuning.**
  - Stage 1: frozen backbone (BatchNorm statistics included), 5 epochs, learning rate 1e-3.
  - Stage 2: all layers, learning rate 1e-4, up to 30 epochs.
  - Both stages use AdamW (weight decay 1e-4) [10] with a cosine schedule, batch size 32 and mixed precision.
- **Model selection and early stopping.** The best epoch is chosen on validation loss, with early stopping after 8 epochs without improvement.
- **Augmentation.** Horizontal and vertical flips, affine transforms (±3°, ±2% translation, 0.95–1.05 scale) and ±10% brightness and contrast.
- **Same recipe for every architecture.** No hyperparameter was tuned per architecture.
- **Grouped CV.** Each fold trains for a fixed number of Stage-2 epochs, equal to the median best epoch of that architecture's locked runs. T3 uses the element-wise median of the locked val-fitted cut-points. No validation data from the held-out fold is used.
- **Protocol v1** (Phase 3 baseline, kept as a record) used 224 px input, batch 64, selection on val F1/QWK, patience 6 and at most 25 Stage-2 epochs.

### C. Metrics and model selection

- **T1 metrics.** Accuracy, precision, recall, F1 (defective = positive), ROC-AUC and PR-AUC, at a fixed threshold of 0.5 that is never tuned.
- **T2/T3 metrics.** Macro-F1, balanced accuracy, QWK and MAE on p.
- **Breakdown.** Every metric is computed overall, for mono and for poly.
- **Reporting.** Locked-split results are mean ± std over seeds 42/43/44. Grouped-CV results are computed on pooled out-of-fold predictions for all 2,624 cells.
- **Selection rule.** The architecture is chosen on **validation** T1 metrics only, and the test set does not influence any choice.
- **Integrity check.** Every run is validated before analysis: split membership, labels, and metrics recomputed from the stored predictions [`scripts/validate_runs.py`; 78/78 runs valid].

### D. Explainability

- **Grad-CAM** [7] is computed at ConvNeXt-Tiny's last stage, a 9 × 9 map upsampled to the cell. It is applied to test cells of the chosen model: the most confident true positives, the highest-scoring false positives and the lowest-scoring false negatives, each for mono and poly. Every false positive is also shown.
- **Faithfulness check.** Following [8], weights are re-initialised cumulatively from the head to the stem, and Spearman ρ is measured against the trained map.
- **Border-mass summary.** The share of each map's mass in the outer 10% border band, where a uniform map gives 0.36 [`scripts/gradcam_analysis.py`].

## IV. Results

### A. Architecture comparison (T1, 300 px)

**TABLE II. Architecture comparison, binary task (T1)** [`summary_val.md`, `summary_test.md`, `summary_gcv.md`]

| | ResNet18 | EfficientNet-B0 | ConvNeXt-Tiny |
|---|---|---|---|
| Val F1 (selection) | 0.760 ± 0.021 | 0.737 ± 0.009 | **0.795 ± 0.028** |
| Val ROC-AUC (selection) | 0.913 ± 0.003 | 0.901 ± 0.008 | **0.938 ± 0.004** |
| Test F1 | 0.744 ± 0.037 | 0.717 ± 0.017 | **0.810 ± 0.008** |
| Test ROC-AUC | 0.899 ± 0.008 | 0.883 ± 0.014 | **0.939 ± 0.009** |
| Test PR-AUC | 0.854 ± 0.016 | 0.824 ± 0.017 | **0.907 ± 0.012** |
| Test precision / recall | 0.793 / 0.702 | 0.739 / 0.699 | 0.766 / 0.860 |
| Grouped CV OOF F1 / ROC-AUC | 0.657 / 0.845 | 0.622 / 0.805 | **0.758 / 0.904** |

- **ConvNeXt-Tiny wins every selection metric on every seed.** Val ROC-AUC is 0.934–0.942, against 0.910–0.915 for ResNet18.
- **It also leads on test and under grouped CV.** Most of its F1 gain comes from recall: false negatives over 3 seeds fall from 111 (ResNet18) to 52, while false positives rise from 68 to 98.
- **EfficientNet-B0 ranks last under the shared recipe.**
  - Its frozen-backbone stage reached only about 0.69 val AUC, against about 0.85 for ResNet18.
  - In 2 of 3 T3 seeds, fine-tuning never improved on Stage 1.
  - We report this as a limitation of the shared protocol, not of the architecture [`reports/phase4_efficientnet_b0_v2.md`].
- **Protocol v1 → v2 (ResNet18).**
  - Test T1 ROC-AUC rose from 0.855 ± 0.023 to 0.899 ± 0.008.
  - Most of that gain comes from the recipe change: at a fixed 224 px, v2 already reaches 0.890 ± 0.006.
  - Native 300 px adds a small but consistent +0.007 to +0.011 test AUC across seeds, with no difference on validation [`reports/phase4_resnet18_v2.md`].

### B. Task framings: T1 vs T2 vs T3

**TABLE III. Task framings, ConvNeXt-Tiny and ResNet18 (locked test)** [`summary_test.md`, `runs_all.csv`]

| | ConvNeXt-Tiny T1 | ConvNeXt-Tiny T2 | ConvNeXt-Tiny T3 | ResNet18 T2 | ResNet18 T3 |
|---|---|---|---|---|---|
| Binary ROC-AUC | 0.939 ± 0.009 | 0.880 ± 0.048 | 0.937 ± 0.003 | 0.896 ± 0.005 | 0.907 ± 0.005 |
| Binary F1 | 0.810 ± 0.008 | 0.719 ± 0.084 | 0.816 ± 0.016 | 0.748 ± 0.013 | 0.760 ± 0.011 |
| Level QWK (raw) | n/a | 0.655 ± 0.094 | 0.756 ± 0.002 | 0.657 ± 0.017 | 0.567 ± 0.027 |
| Level QWK (val-fitted cut-points) | n/a | n/a | 0.789 ± 0.007 | n/a | 0.686 ± 0.036 |
| Level macro-F1 (raw / fitted) | n/a | 0.499 ± 0.080 | 0.499 / 0.517 | 0.508 ± 0.009 | 0.288 / 0.409 |
| Level balanced accuracy (raw) | n/a | 0.540 ± 0.083 | 0.588 ± 0.011 | 0.580 ± 0.024 | 0.439 ± 0.010 |

- **T3 matches T1 as a binary detector** (ConvNeXt AUC 0.937 vs 0.939) and is the most stable framing across seeds.
- **Which framing predicts levels best depends on the backbone.**
  - With ConvNeXt, T3 is best on every level metric. T2 was unstable: 2 of 3 seeds selected a Stage-1 epoch.
  - With ResNet18, T2 is the better level model. T3's raw rounding collapses onto p = 1/3: 545 of 678 true p = 0 test cells, summed over seeds [`v2_resnet18_300_confusion_levels.csv`].
- **Val-fitted cut-points repair that collapse but can trade away the rare p = 2/3 level.** For ResNet18 T3, balanced accuracy falls from 0.439 to 0.395 when cut-points are fitted.
- **p = 2/3 cells (4% of the data) remain the hardest level for every model.** For ConvNeXt T1, the error rate on them is 48% for mono and 67% for poly [`v2_convnext_tiny_300_error_by_level.csv`]. These are cells the annotator was unsure about, so this reflects label uncertainty as much as model error.

### C. Mono vs poly

- **On the locked split, mono and poly perform alike.** ConvNeXt T1 test AUC is 0.955 (mono) vs 0.928 (poly), and the false-alarm rate on p = 0 cells is 10.2% vs 9.4%.
- **The v1 poly false-alarm excess has disappeared under v2.** In the v1 baseline, poly cells made up 77.6% of false positives despite being 61.1% of negatives. Under v2 every architecture's poly share is 58–62% [`v1_resnet18_224_confusion_binary.csv`, `v2_*_300_confusion_binary.csv`].

### D. Module-level generalisation (grouped CV)

**TABLE IV. Locked split vs grouped 6-fold CV, ROC-AUC (T1)** [`summary_test.md`, `summary_gcv.md`]

| | Locked test (3 seeds) | Grouped CV OOF | Drop | Grouped CV mono / poly |
|---|---:|---:|---:|---|
| ResNet18 | 0.899 | 0.845 | 0.054 | 0.766 / 0.885 |
| EfficientNet-B0 | 0.883 | 0.805 | 0.078 | 0.789 / 0.814 |
| ConvNeXt-Tiny | 0.939 | 0.904 | **0.035** | 0.862 / 0.932 |

- **Every model loses accuracy on unseen modules.** ConvNeXt-Tiny loses the least.
- **The loss falls mainly on mono cells.** For ConvNeXt, the grouped-CV false-alarm rate on p = 0 cells is 18.4% for mono vs 8.6% for poly.
- **A possible explanation (not tested):** mono has only 13 leakage groups against 23 for poly, so whole-module hold-out removes more of its appearance variety.
- **Folds vary widely.** ConvNeXt T1 fold ROC-AUC ranges from 0.78 to 0.99 (mean 0.886 ± 0.088), so which modules land in a fold matters.

### E. Context: published ELPV results

**TABLE V. Comparison with the original ELPV paper (context only; protocols differ)** [`literature_comparison.md`; [2] abstract and Sec. 4.10]

| Source | Model | Split | Accuracy (%) | Two-class macro-F1 (%) |
|---|---|---|---:|---:|
| Deitsch et al. [2] | VGG-19 CNN, regression thresholded at 50% | 75/25 cell-level, seed not stated | 88.42 | 88.39 |
| Deitsch et al. [2] | KAZE/VGG features + linear SVM | 75/25 cell-level | 82.44 | 82.52 |
| This work | ConvNeXt-Tiny T3 | 70/15/15 cell-level, 3 seeds | 88.07 ± 1.11 | 86.38 ± 1.23 |
| This work | ConvNeXt-Tiny T1 | 70/15/15 cell-level, 3 seeds | 87.31 ± 0.67 | 85.74 ± 0.69 |
| This work | ConvNeXt-Tiny T3 | grouped 6-fold CV (OOF) | 85.18 | 83.10 |
| This work | ConvNeXt-Tiny T1 | grouped 6-fold CV (OOF) | 83.99 | 81.91 |

- **Our best cell-level result is comparable to, not better than, the published CNN.**
- **The protocols differ** in split proportions, test cells, and possibly in label weighting during evaluation. [2] does not state whether its reported accuracy is sample-weighted.
- **The grouped-CV figures have no published counterpart.** They are the honest estimate for modules not seen in training.
- **Our F1 values are recomputed as the mean of the two class F1 scores to match [2] Sec. 4.2.** Elsewhere in this report, F1 refers to the defective class.

### F. Explainability (ConvNeXt-Tiny, T1, seed 42)

- **The checkpointed model reproduces the reported run exactly** (test ROC-AUC 0.9366).
- **The sanity check passes** [`sanity_cascading_randomization.csv`].
  - Re-initialising the head alone drops the mean ρ to −0.40.
  - |ρ| then stays at or below 0.17 at every deeper stage. The maps depend on the learned weights.

**TABLE VI. Share of Grad-CAM mass in the outer 10% border (uniform map = 0.36)** [`gradcam_convnext_tiny_mass_summary.csv`]

| | TP (most confident) | FP (all) | FN (lowest score) |
|---|---|---|---|
| mono | 0.35 (n = 6) | 0.64 (n = 11) | 0.65 (n = 6) |
| poly | 0.28 (n = 6) | 0.63 (n = 21) | 0.56 (n = 6) |

- **Correct detections focus on the defect.** True-positive maps follow cracks in mono cells and dark inactive fragments in poly cells (Fig. 5).
- **Errors are border-dominated.** 16 of 21 poly false positives and 8 of 11 mono false positives put more than half their mass on the border: corners, busbar ends and edge darkening (Fig. 6).
- **Grain boundaries are not the main driver of poly false alarms.** Only about 3–5 of 21 poly false positives highlight interior dark granular patches.
- **Confound.** The coarse 9 × 9 map and zero-padding effects may favour the border. The contrast with TP maps from the same model argues against a pure artefact, but this is not established.

## V. Discussion and Limitations

1. **Leakage.** Random cell-level splits on ELPV overestimate performance on unseen modules. The grouped-CV estimate (ConvNeXt ROC-AUC 0.904) should be reported next to the cell-level one (0.939). The module inference is circumstantial, because ELPV has no module IDs.
2. **One recipe for all architectures.** The ranking holds "under protocol v2". EfficientNet-B0 in particular would likely benefit from its own hyperparameters, chosen on validation.
3. **Statistical power.** Three seeds on the locked split; one seed and 6 folds for grouped CV, with large fold-to-fold variance. Differences smaller than about two seed standard deviations are not claimed.
4. **Labels.** One expert with a confidence rating [2]. The p = 2/3 class is small (106 cells) and inherently uncertain, and most of its errors are label-limited.
5. **Explainability.** Grad-CAM is coarse at the last stage, the false-positive counts are small (11 mono, 21 poly, one seed), and ELPV has no pixel masks to validate localisation.
6. **Untested remedies.** Masking or cropping the cell border, per-architecture tuning, and evaluating on an external EL dataset.

## VI. Conclusion

- **Binary task (T1).** ConvNeXt-Tiny, chosen on validation, detects defective ELPV cells with a test F1 of 0.810 and ROC-AUC of 0.939 on a cell-level split. On held-out modules, F1 is 0.758 and ROC-AUC 0.904.
- **Regression framing (T3)** matches the binary model at detection and, with ConvNeXt, gives the best defect-confidence level predictions.
- **Mono vs poly.** The two types perform alike on the cell-level split. On unseen modules, monocrystalline cells are the weak point.
- **Grad-CAM** passes a randomisation sanity check. It shows correct decisions grounded in crack and inactive-area evidence, and errors associated with cell borders.

## References

[1] C. Buerhop-Lutz, S. Deitsch, A. Maier, F. Gallwitz, S. Berger, B. Doll, J. Hauch, C. Camus and C. J. Brabec, "A benchmark for visual identification of defective solar cells in electroluminescence imagery," in *Proc. 35th EU PVSEC*, 2018, doi: 10.4229/35thEUPVSEC20182018-5CV.3.15.

[2] S. Deitsch, V. Christlein, S. Berger, C. Buerhop-Lutz, A. Maier, F. Gallwitz and C. Riess, "Automatic classification of defective photovoltaic module cells in electroluminescence images," *Solar Energy*, vol. 185, pp. 455–468, 2019, doi: 10.1016/j.solener.2019.02.067.

[3] S. Deitsch, C. Buerhop-Lutz, E. Sovetkin, A. Steland, A. Maier, F. Gallwitz and C. Riess, "Segmentation of photovoltaic module cells in uncalibrated electroluminescence images," *Machine Vision and Applications*, vol. 32, no. 4, 2021, doi: 10.1007/s00138-021-01191-9.

[4] K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016, pp. 770–778.

[5] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, pp. 6105–6114.

[6] Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie, "A ConvNet for the 2020s," in *Proc. IEEE/CVF CVPR*, 2022, pp. 11976–11986.

[7] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017, pp. 618–626.

[8] J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt and B. Kim, "Sanity checks for saliency maps," in *Proc. NeurIPS*, 2018.

[9] R. Wightman, "PyTorch Image Models (timm)," GitHub repository, 2019. [Online]. Available: https://github.com/huggingface/pytorch-image-models

[10] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.

*Status of the references:* [1]–[3] are copied verbatim from the ELPV README. The figures cited from [2] were checked against its arXiv full text (arXiv:1807.02894, abstract and Secs. 3.2, 4.1, 4.10). The details of [4]–[10] must be checked against the publisher pages by the references owner (`reports/task_split.md`) before submission.

## Figure plan (all files already generated)

| Fig. | Content | File |
|---|---|---|
| 1 | Label distribution and example cells per level × type | `results/figures/fig01_label_distribution`, `fig02_sample_grid` |
| 2 | Pseudo-modules and near-identical neighbours (leakage evidence) | `fig04_module_blocks`, `fig08_near_identical_examples` |
| 3 | ROC curves, ConvNeXt-Tiny: locked vs grouped CV, mono/poly | `results/figures/v2_convnext_tiny_300_roc` |
| 4 | Error rate by defect-confidence level, mono vs poly | `v2_convnext_tiny_300_error_by_level` |
| 5 | Grad-CAM true positives | `results/gradcam/convnext_tiny/figures/gradcam_convnext_tiny_TP` |
| 6 | Grad-CAM, all poly / mono false positives | `gradcam_convnext_tiny_FP_poly_all`, `_FP_mono_all` |
| 7 | Randomisation sanity check | `gradcam_convnext_tiny_sanity` |
| 8 | Level confusion matrices, T2 vs T3 (raw / fitted) | `v2_convnext_tiny_300_confusion_levels` |
