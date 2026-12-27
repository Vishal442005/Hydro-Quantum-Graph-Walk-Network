# Table 5: CHB-MIT Noise & Artifact Stress Pathologies (Unseen Patients)

| Noise / Artifact Condition | ML-DGD-Net AUROC (%) | EEGNet AUROC (%) | Delta (ML-DGD - EEGNet) |
| :--- | :---: | :---: | :---: |
| Clean | 81.90 | 68.46 | +13.44 |
| Pink 1/f (+5 dB) | 64.91 | 66.21 | -1.30 |
| Line Hum (50 Hz) | 81.57 | 67.40 | +14.16 |
| Cauchy (p=2%) | 53.35 | 60.50 | -7.16 |
| Cauchy + MAD Clip | 39.71 | 66.46 | -26.75 |
| Dropout (25%) | 77.89 | 75.84 | +2.05 |
