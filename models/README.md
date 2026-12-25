# models/ (weights are gitignored)

`convnext_tiny_t1_seed42.pt`: ConvNeXt-Tiny, T1 binary, locked split, seed 42, protocol v2, 300 px, trained by
`notebooks/04_gradcam.ipynb` (a plain PyTorch `state_dict`, 111,341,663 bytes,
SHA-256 `f4297df51b7c7b8ad2018493a0ec457f875de066dc99d454d0e1172b7aa27c96`).

- `app/app.py` downloads it automatically from the GitHub release **v1.0** if it is missing, and keeps it only if the
  size and hash match. It then checks it against the committed predictions in
  `results/gradcam/convnext_tiny/run/convnext_tiny-300_t1_locked_seed42_v2/predictions.csv`.
- The weights are derived from the ELPV dataset (CC BY-NC-SA 4.0): non-commercial use only, with attribution and
  share-alike.
