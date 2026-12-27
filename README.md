# HQGWN / ML-DGD-Net (v3.0): Magnetic-Laplacian Dissipative Graph Diffusion Networks

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

> **Author:** Vishal Chandel (Department of Electronics and Communication Engineering)  
> **ORCID:** [`0009-0006-0552-8551`](https://orcid.org/0009-0006-0552-8551)  
> **Contact:** `vishal442005@outlook.com`

---

## Overview

**ML-DGD-Net / HQGWN** is an operator-first, end-to-end differentiable graph diffusion framework for multi-channel neurophysiological (EEG/ECoG) and radio-frequency (RF I/Q) signal classification:

1. **Hermitian Magnetic Laplacian ($L^{(q)}$):** $L^{(q)} = I - D^{-1/2}(W \odot e^{i q \Theta})D^{-1/2}$ built from analytic phase-locking magnitude $W$, frequency dispersion, and skew-symmetric cross-spectral phase lag $\Theta_{mn} = \arg(\langle z_m z_n^* \rangle)$.
2. **Complex Dissipative Propagator & Analytic CPTP Strang Splitting:**
   - Differentiable Taylor-5 propagator for $K^{(q)}(\tau, \alpha) = \exp\!\big(-(\alpha + i(1-\alpha))\tau L^{(q)}\big)$ with learnable band-wise $(q, \alpha, \tau)$.
   - Unnormalized CPTP Strang-split GKSL integrator (`renormalize=False`) preserving $\mathrm{Tr}(\rho) = 1$ and $\rho \succeq 0$.
3. **Odd-Symmetric Gated Magnetic-Curl & Bures Readout:** Permutation-invariant skew-symmetric curl invariants $C_{ab} = \frac{1}{M}(W_c h)_a^T\,\mathrm{Im}(K^{(q)})\,(W_c h)_b$ with learnable band gates, Von Neumann entropy, purity, Umegaki QKL, and triangle-inequality-pruned Bures prototype indexing.

---

## Verified v3.0 Key Findings (Strictly Leak-Free)

- **Controlled Chiral Traveling-Wave Proof (`results/phase1_hypothesis_results.json`):** `A3` & `A6` ($q > 0$) achieve **100.00% ± 0.00%** across `+10`, `0`, and `−5 dB`, while every symmetric operator (`A1`, `A2`, `A4`, `Riemann-TSM`) remains at **44.8%–50.0% chance**.
- **Unconfounded 4-Band `CHB-MIT` Ablation (`42,430` matched params):** Dissipative `A4` ($q=0, \alpha>0$) achieves **81.17% AUROC / 73.30% Acc**, outperforming classical heat (`A2`: `80.42%`) and unitary (`A3`: `76.40%`).
- **CHB-MIT Scalp EEG (24 patients, 12-Fold LOPO, `results/v3_benchmarks.json`):** **`HQGWN-HGB (Hybrid)`** **77.07% Acc | 74.47% F1 | 83.44% AUROC** (#1 overall); **`ML-DGD-Net (Multi-Band)`** **72.30% Acc | 70.14% F1 | 79.21% AUROC** (#1 neural vs `Dir-GNN`, `MagNet`, `SigMaNet`, `EEGNet`, `ShallowConvNet`, `ST-GCN`, `Riemann-TSM`, `CSP+LDA`).
- **Siena Scalp EEG (9 patients, 9-Fold LOPO):** **`ML-DGD-Net (q=0, Diss)`** **67.65% Acc | 65.18% Bal | 61.02% F1 | 76.73% AUROC** (#1 overall across all 13 models).
- **Zero-Shot Cross-Hospital Transfer (`CHB-MIT → Siena`):** **`ML-DGD-Net (Multi-Band)`** **72.00% AUROC** vs `EEGNet` (`66.73%`) and `ShallowConvNet` (`55.15%`).
- **RadioML 2016.10a (24,750 packets, 11 classes, SNR −10..+18 dB):** **`ML-DGD-Net (q=0, Diss)`** **47.50% Acc / 90.49% AUROC** (#1 graph model vs `SigMaNet` 44.15%, `MagNet` 43.04%, `Dir-GNN` 41.66%), while dedicated temporal backbones (`ResNet1D-RF` 58.82%, `MCLDNN` 57.60%) lead on raw waveforms.
- **Motor Imagery BCI (`BNCI 2014-001/004`, `PhysioNet EEGBCI` + Euclidean Alignment):** Spatial-filter CNNs (`EEGNet`/`ShallowConvNet`) and Riemannian geometry clearly outperform all pure phase-graph GNNs, defining the empirical operating-regime boundary.
- **Krylov-Lanczos Scaling (`M = 128`):** **1.376 ms** vs exact `eigh` **12.627 ms** (**9.18× speedup**, relative error `2.52e-4`).

---

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt
pip install -e .
pytest tests/ -v                                  # 12/12 unit tests passing
python scripts/strict_audit_v3.py                 # Strict content, double-blind & Git hygiene audit
python experiments/run_phase1_hypothesis.py       # Chiral ring proof + unconfounded ablation
python experiments/run_v3_fast_complete.py        # All 7 benchmarks + FPR/h + cross-hospital + stats
python experiments/run_v3_stress_xai_scaling.py   # Noise/artifact stress, QFIM, recourse, scaling
python scripts/generate_v3_all_figures.py         # Regenerate all 14 figures (PNG + PDF)
python scripts/build_v3_manuscripts.py            # Regenerate all 8 tables + 4 venue packages
```

## Citation

See [CITATION.cff](CITATION.cff) for v3.0.0 citation metadata.
