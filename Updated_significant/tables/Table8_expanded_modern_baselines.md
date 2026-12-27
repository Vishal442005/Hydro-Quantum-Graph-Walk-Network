# Table 8: Clinical Continuous Detection (FPR/h) & Zero-Shot Cross-Hospital Transfer

| Evaluation | Model | AUROC (%) | PR-AUC (%) | Event Sens @0.75 (%) | FPR/h @0.75 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CHB-MIT Continuous | ML-DGD-Net (Multi-Band) | 65.30 | 25.64 | 91.5 | 366.8 |
| CHB-MIT Continuous | ML-DGD-Net (q=0, Diss) | 63.47 | 23.99 | 94.9 | 458.2 |
| CHB-MIT Continuous | EEGNet | 71.14 | 37.43 | 83.1 | 335.5 |
| Transfer: CHB-MIT -> Siena | ML-DGD-Net (Multi-Band) | 72.00 | 82.79 | - | - |
| Transfer: CHB-MIT -> Siena | ML-DGD-Net (q=0, Diss) | 71.29 | 81.41 | - | - |
| Transfer: CHB-MIT -> Siena | EEGNet | 66.73 | 79.97 | - | - |
| Transfer: CHB-MIT -> Siena | ShallowConvNet | 55.15 | 73.26 | - | - |
