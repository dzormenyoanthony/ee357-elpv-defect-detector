| Source | Model | Split | Accuracy (%) | Macro-F1, 2 classes (%) |
|---|---|---|---:|---:|
| Deitsch et al. 2019 | VGG-19 CNN (regression, threshold 50 %) | 75/25 cell-level | 88.42 | 88.39 |
| Deitsch et al. 2019 | KAZE/VGG + linear SVM | 75/25 cell-level | 82.44 | 82.52 |
| this work | convnext_tiny T1 | 6-fold grouped CV (OOF) | 83.99 | 81.91 |
| this work | convnext_tiny T1 | 70/15/15 cell-level | 87.31 ± 0.67 | 85.74 ± 0.69 |
| this work | convnext_tiny T2 | 70/15/15 cell-level | 81.73 ± 5.18 | 79.17 ± 6.07 |
| this work | convnext_tiny T3 | 6-fold grouped CV (OOF) | 85.18 | 83.10 |
| this work | convnext_tiny T3 | 70/15/15 cell-level | 88.07 ± 1.11 | 86.38 ± 1.23 |
| this work | efficientnet_b0 T1 | 6-fold grouped CV (OOF) | 74.39 | 71.44 |
| this work | efficientnet_b0 T1 | 70/15/15 cell-level | 82.66 ± 0.89 | 79.59 ± 1.01 |
| this work | efficientnet_b0 T2 | 70/15/15 cell-level | 78.68 ± 0.44 | 75.87 ± 0.93 |
| this work | efficientnet_b0 T3 | 6-fold grouped CV (OOF) | 73.02 | 64.24 |
| this work | efficientnet_b0 T3 | 70/15/15 cell-level | 70.64 ± 7.97 | 66.82 ± 7.70 |
| this work | resnet18 T1 | 6-fold grouped CV (OOF) | 77.36 | 74.42 |
| this work | resnet18 T1 | 70/15/15 cell-level | 84.86 ± 2.07 | 81.84 ± 2.57 |
| this work | resnet18 T2 | 70/15/15 cell-level | 82.32 ± 1.03 | 80.58 ± 1.00 |
| this work | resnet18 T3 | 6-fold grouped CV (OOF) | 76.56 | 73.82 |
| this work | resnet18 T3 | 70/15/15 cell-level | 84.43 ± 0.64 | 82.25 ± 0.75 |
