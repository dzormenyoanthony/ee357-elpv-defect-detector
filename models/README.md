# models/ (weights are gitignored)

Place the demo checkpoint here as `convnext_tiny_t1_seed42.pt`:
ConvNeXt-Tiny, T1 binary, locked split, seed 42, protocol v2, 300 px, the model trained by `notebooks/04_gradcam.ipynb`
(a plain PyTorch `state_dict`). How to download it from Kaggle: README, "Running the live demo".
The app checks the file against the committed predictions in
`results/gradcam/convnext_tiny/run/convnext_tiny-300_t1_locked_seed42_v2/predictions.csv`.
