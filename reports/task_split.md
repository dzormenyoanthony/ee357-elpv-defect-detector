# Task split: EE 357 Group 31 (11 members)

**How to use this sheet.**
- Roles were first allocated alphabetically (rows 2–11); the project lead may rearrange them with the group.
- Each member owns one area end to end: the report section, the slides and the Q&A on that topic.
- **The rule for everyone:** copy numbers only from the files listed for your area. Never retype a number from memory, and always name the split (locked or grouped CV).
- Before anything goes into the final report, a second member checks it (column "Checked by").

| # | Member | Area | Report section(s) | Slides | Source files (only these) | Concrete deliverables | Checked by |
|---|---|---|---|---|---|---|---|
| 1 | Anthony Norkplim Dzormenyo (project lead) | Integration, final review, repo owner | Abstract, I, VI | 1, 15 | all reports | Merge all sections, check every number against its cited file, final commit and submission | #11 |
| 2 | AYERTEY, John Damian | Dataset and EDA | II-A | 2, 3 | `reports/phase2_eda.md`, `results/tables/eda_*`, `fig01–fig03` | Dataset description, Table I, Fig. 1; re-run `run_eda.py` and confirm the numbers match | #3 |
| 3 | BLAY, Godfred | Leakage analysis | II-B, II-C | 4, 5 | `phase2_eda.md` §3–5, `fig04–fig08`, `data/README.md` | Explain pseudo-modules, near-identical cells, 36 leakage groups, the two split regimes; Fig. 2 | #2 |
| 4 | DARKO, Erica Obaapa Boamah | Training protocol and notebooks | III-B | 7 | `src/elpv/train.py`, `CLAUDE.md` (protocol table), `notebooks/` | Methods text for the models and training; a pipeline diagram; be able to explain how the notebooks are generated and resumed | #5 |
| 5 | DZAKEY, Jude Eyram Kwaku | Architecture comparison | IV-A (Table II) | 8 | `summary_val.md`, `summary_test.md`, `phase4_architectures_v2.md` | Table II and the selection-on-validation explanation; v1 → v2 note; backup slide B1 | #4 |
| 6 | DZAKPASU, John Selorm | Module-level generalisation | IV-D (Table IV) | 9 | `summary_gcv.md`, `runs_all.csv` (gcv rows), `v2_convnext_tiny_300_roc` | Table IV, per-fold AUC backup slide B3, mono-on-unseen-modules discussion | #7 |
| 7 | ESSUMAN, Priscilla Donkor | Task framings T1 / T2 / T3 | III-A, IV-B (Table III) | 6, 10 | `summary_test.md`, `v2_*_300_confusion_levels.csv` and figures | T1 vs T2 vs T3 comparison; raw vs fitted cut-points; why p = 2/3 is hard | #6 |
| 8 | EZONLE-KANGA, Charles | Mono vs poly and error analysis | IV-C | 11 | `v2_*_300_confusion_binary.csv`, `v2_*_300_error_by_level.csv`, `phase4_error_analysis_v1.md` | Mono vs poly comparison; disappearance of the v1 poly false-alarm excess; Fig. 4 | #9 |
| 9 | GYETUAH, Festus Ampem | Explainability (Grad-CAM) | III-D, IV-F (Table VI) | 12, 13 | `reports/phase4_gradcam.md`, `results/gradcam/convnext_tiny/`, `gradcam_convnext_tiny_mass_summary.csv` | Grad-CAM method, sanity check, TP vs error maps, border finding with its caveat; Figs. 5–7 | #8 |
| 10 | KEELSON, Francis Kenneth Jnr | Literature and references | I (related work), IV-E (Table V), References | 14 | `literature_comparison.md`, Deitsch et al. 2019 (arXiv:1807.02894), `data/README.md` | Check references [4]–[10] against publisher pages (authors, venue, pages, DOI); short related-work paragraph; Table V with its protocol caveats; backup slide B2 | #1 |
| 11 | KLUTSE, Lorraine Kekeli Mamator | Reproducibility, formatting and slide design | V (limitations), IEEE formatting | Slide template, B4 | `README.md`, `scripts/validate_runs.py` | **Fresh-clone test:** follow README §1–2 on your own laptop and confirm "78/78 runs valid" and identical tables (report any step that fails); convert the report to the IEEE template; build the slide deck from `slides_outline.md` with consistent colours (mono blue `#2a78d6`, poly orange `#eb6834`) | #1 |

## Timeline (relative to the project lead's sign-off on this draft)

| When | Milestone |
|---|---|
| Day 1–2 | Everyone reads `technical_report.md` and their source files. #11 runs the fresh-clone test. #10 checks the references. |
| Day 3–4 | Section owners return their edited section and slides. Checkers compare every number with the source file. |
| Day 5 | #1 merges, #11 formats (IEEE template and deck), and the group does a full rehearsal (15 min). |
| Day 6 | Fix rehearsal feedback; #1 makes the final commit and submits. |

## Ground rules

- **Labels:** ELPV `prob` values are "defect-confidence levels", never "severity".
- **No new numbers without code.** If you need a number that is not in `results/`, ask #1. It must come from a committed script, not a calculator or spreadsheet.
- **No test-set tuning.** No result may be chosen or tuned on the test set.
- **Never edit generated files.** That means `results/` and `notebooks/`. Change the code instead and regenerate.
- **Questions on a topic** go first to its owner, then to #1.
