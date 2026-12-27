# Table 6: Evidence-Based Operational Envelope & Regime Recommendations

| Operating Regime | Recommended Operator | Key Evidence | Engineering Note |
| :--- | :---: | :---: | :---: |
| Directed traveling waves / chiral propagation | ML-DGD-Net (q > 0, alpha > 0) | 100.0% vs 50.0% (sym.) across -5..+10 dB | Skew-symmetric magnetic curl isolates direction |
| Heterogeneous cross-patient scalp EEG | Dissipative ML-DGD (gated q -> 0, alpha > 0) | A4 AUROC 81.17% vs A2 80.42%, A3 76.40% | Damps subject-specific laterality flip noise |
| Low-latency continuous monitoring | ML-DGD-Net (Taylor-5 CUDA/CPU) | Continuous FPR/h & Event Sensitivity reported | Use validation-tuned threshold (not 0.5) |
| Heavy-tailed impulsive sensor spikes | ML-DGD-Net + MAD Clipping | See Table 5 Cauchy vs Cauchy+MAD | 5-MAD clipping stabilizes phase velocity |
| High-density arrays (M >= 64) | Krylov-Lanczos propagator (k=12) | Measured M=4..128 scaling in Fig. 14 | Avoids O(M^3) dense eigh bottleneck |
