# Table 4: Unconfounded Operator Ablation (Matched Parameters & Chiral Ring Proof)

| Ablation Variant | Params | CHB-MIT Acc (%) | CHB-MIT F1 (%) | CHB-MIT AUROC (%) | Chiral 0 dB Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A1: Pearson+Heat | 42430 | 73.06 | 71.84 | 80.45 | 50.00 |
| A2: Real Heat (q=0,a=1) | 42430 | 73.02 | 71.71 | 80.42 | 50.00 |
| A3: Unitary (q>0,a=0) | 42430 | 70.73 | 69.04 | 76.40 | 100.00 |
| A4: Real Diss (q=0,a>0) | 42430 | 73.30 | 72.29 | 81.17 | 50.00 |
| A5: Fixed ML-DGD (q=0.25,a=0.25) | 42430 | 69.57 | 68.01 | 75.93 | - |
| A6: Full ML-DGD-Net (learned q,a) | 42430 | 69.64 | 68.24 | 76.25 | 100.00 |
