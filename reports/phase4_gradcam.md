# Phase 4 · Grad-CAM on ConvNeXt-Tiny (notebook 04)

**Model.** ConvNeXt-Tiny, T1, locked split, seed 42, protocol v2, 300 px. It was chosen on validation (see `phase4_architectures_v2.md`).

**Grad-CAM setup.** The target layer is `stages[-1]`. Its stride is 32, so each map starts as a 9 × 9 grid (300 → 75 → 37 → 18 → 9) that is upsampled to 300 × 300. Run on a Kaggle Tesla T4 in 294 s.

**Outputs.** `results/gradcam/convnext_tiny/`:
- `figures/`
- `cams.npz`, `cams_fp.npz`
- `selected_cells.csv`, `fp_cells.csv`, `fp_counts.csv`
- `sanity_cascading_randomization.{csv,json}`
- `run/` (the retrained run)

**Quantification.** `scripts/gradcam_analysis.py` writes `results/tables/gradcam_convnext_tiny_mass{,_summary}.csv`.

## 1. Integrity

- **The retrained run passes `validate_runs.py`.**
- **It reproduces the committed run `convnext_tiny-300_t1_locked_seed42_v2` exactly.**
  - The best epoch is the same: Stage 2, epoch 6.
  - Every val and test metric is identical to 4 decimals. Test ROC-AUC is 0.9366 (0.937 rounded), F1 0.8046, mono / poly AUC 0.9543 / 0.9239.
  - The only config difference is `save_checkpoint`.
  - The Grad-CAM maps therefore explain the same model whose metrics are reported.
- **Map files.**
  - `cams.npz` holds 36 maps: 6 per (TP / FP / FN) × (mono / poly).
  - `cams_fp.npz` holds 32 maps: every false positive.
  - All maps are in [0, 1] with no NaNs.
  - The selected cells' scores match `predictions.csv`.
- **False-positive counts** (`fp_counts.csv`) recount exactly from the predictions:

| Type | Negatives (p < 0.5) | False positives | FP rate | Of which p = 0 / p = 1/3 |
|---|---:|---:|---:|---:|
| mono | 105 | 11 | 10.5% | 8 / 3 |
| poly | 165 | 21 | 12.7% | 14 / 7 |

These counts are small; they come from one seed and one test split. They describe this model's test errors and are not a population estimate.

## 2. Sanity check: cascading randomisation (Adebayo et al., 2018)

The check uses 12 test cells (2 per category × type). Weights are re-initialised cumulatively from the head downwards. Spearman ρ is measured between each map and the trained map, computed on 30 × 30 downsampled maps.

| Re-initialised through | none | head | stages.3 | stages.2 | stages.1 | stages.0 | stem |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean ρ | 1.00 | −0.40 | 0.17 | 0.15 | −0.13 | 0.08 | −0.12 |
| std ρ | 0.00 | 0.40 | 0.32 | 0.14 | 0.21 | 0.17 | 0.15 |

- **Passed.** Re-initialising only the classification head already destroys the similarity to the trained map, and |mean ρ| stays ≤ 0.17 at every deeper stage. The maps depend on the learned weights, so they are not just edge detectors of the input.
- **The negative ρ after head re-initialisation is expected for a single-logit model.** A random head reverses the sign of the gradient for some cells, so Grad-CAM highlights complementary regions.
- **Fully randomised networks produce busbar-aligned maps** (figure, last two columns). This is the input-structure effect that Adebayo et al. warn about. The trained maps do not show it.

## 3. What the heatmaps show

**Measure.** The share of each map's mass that falls in the outer 30-pixel border band of the cell (10% per side). A uniform map would put 36% of its mass there.

| Group | n | Border mass, mean (median) | Maps with > 50% border mass | CAM-weighted intensity / cell mean |
|---|---:|---|---:|---:|
| TP mono (most confident) | 6 | 0.35 (0.33) | 0 / 6 | 0.98 |
| TP poly (most confident) | 6 | 0.28 (0.28) | 0 / 6 | 0.88 |
| FP mono, all | 11 | 0.64 (0.72) | 8 / 11 | 0.91 |
| FP poly, all | 21 | 0.63 (0.68) | 16 / 21 | 0.90 |
| FN mono (lowest score) | 6 | 0.65 (0.73) | 5 / 6 | 0.93 |
| FN poly (lowest score) | 6 | 0.56 (0.63) | 4 / 6 | 0.84 |

1. **Correct detections are driven by the defect itself.** In the TP grid, the maps lie along the cracks in mono cells (diagonal crack lines, crack junctions) and on dark, electrically inactive fragments in poly cells. Poly cell #642 is the clearest case: the map follows a single thin crack. TP maps put no more weight on the border than a uniform map would (0.28–0.35 vs 0.36).
2. **Errors are driven by the cell border.** False positives and false negatives put roughly twice the uniform share of their mass on the border, and most of them are dominated by it.
   - Visually, these hot spots sit on cell corners (the cut corners of mono pseudo-square cells), busbar ends and edge darkening. These are cell-geometry or imaging features, not defects.
   - Caveat: a 9 × 9 Grad-CAM grid, zero-padding effects at image edges and upsampling all favour border cells. The contrast with the TP maps from the same model (0.28–0.35) argues against a pure artefact, but the cause is not established.
3. **Poly false alarms are mostly not on grain boundaries.**
   - 16 of 21 poly FP maps are border-dominated. Their hot spots are compact blobs at the edge or corner, not spread over the dark intra-grain structure that covers these cells.
   - Only a few poly FPs focus on the cell interior, for example #627 (p = 1/3) and #559 and #664 (p = 0). These hot spots fall on dark granular patches, which is consistent with grain boundaries or dislocation clusters. That is a minority of about 3–5 of 21 (3 have border mass below the uniform 0.36).
   - CAM-weighted intensity is 0.90 of the cell mean, so the maps do favour darker pixels. But the cell border is also darker, so this measure cannot separate the two explanations.
   - Conclusion: the v1 hypothesis "poly grain structure triggers false alarms" is **not supported** for the chosen model; border and corner appearance is the dominant pattern.
4. **Mono false positives show the same border pattern.** 8 of 11 are border-dominated, mostly at the cut corners and the ends of the top busbar. One (#1450, p = 1/3) is interior; there the model attends to a small dark spot that the annotators also rated as a possible defect.
   - Ten of the 32 false positives (mono and poly together) have p = 1/3, meaning at least one annotator suspected a defect.
5. **False negatives are mostly faint or uncertain defects.**
   - 6 of the 12 FNs shown are p = 2/3 (annotators uncertain), and their images show at most faint features.
   - Most FN maps are border-dominated or weak; the model did not find interior evidence.
   - This matches the error-by-level analysis: p = 2/3 cells are the hardest level.

## 4. Implications for the report

- **The heatmaps support that the model detects real crack and inactive-area evidence when it is right.**
- **Its errors involve cell borders, corners and busbar ends far more than interior texture.** Possible remedies (not tested): masking or cropping the cell border, or edge-aware augmentation.
- **Limits.** Grad-CAM is coarse at this layer. These are qualitative explanations of one model (one seed), and the FP counts are small (11 mono, 21 poly). The border measure is a summary statistic, not a validated localisation metric, because ELPV has no pixel-level defect masks.
