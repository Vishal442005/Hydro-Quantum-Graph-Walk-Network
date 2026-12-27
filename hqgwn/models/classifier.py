"""
Magnetic-Laplacian Dissipative Graph Diffusion Classifier (HQGWN)
Scikit-learn compliant estimator unifying:
  1. Hermitian Magnetic-Laplacian (phase-flux & shear-weighted) graph construction
  2. CPTP Strang-split Lindblad / GKSL dissipative diffusion
  3. Spectral entropy invariants, Umegaki QKL, and Bures-Wasserstein prototype distances
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.linalg import eigh
from typing import Dict, List, Tuple

from ..hydro.laplacian import (
    build_hydrodynamic_laplacian,
    build_magnetic_laplacian_batch,
    build_hamiltonian,
)
from ..quantum.lindblad import evolve_lindblad_quantum_walk, evolve_lindblad_batch
from ..thermo.entropy import extract_quantum_invariants, extract_quantum_invariants_batch
from ..thermo.qkl import (
    compute_umegaki_qkl,
    compute_bures_distance,
    compute_class_prototypes,
    compute_bures_qkl_batch,
)

class HydroQuantumGraphClassifier(BaseEstimator, ClassifierMixin):
    """
    Magnetic-Laplacian Dissipative Graph Diffusion Classifier (HQGWN).

    Unifies:
      1. Hermitian Magnetic-Laplacian operator L^(q) with directional phase-lag flux
      2. Trace-preserving CPTP Strang-split GKSL dissipative diffusion
      3. Spectral thermodynamic invariants, Umegaki QKL, and Bures prototype geometry
    """
    def __init__(
        self,
        use_hydrodynamic: bool = True,
        use_quantum_walk: bool = True,
        use_quantum_entropy: bool = True,
        gamma_hop: float = 1.2,
        alpha_dephase: float = 0.25,
        walk_time: float = 1.0,
        dt_steps: int = 12,
        beta_shear: float = 2.0,
        q_phase: float = 0.15,
        adaptive_annealing: bool = False,
        use_bures_metric: bool = True,
        operator_mode: str = "hybrid",
        n_estimators: int = 150,
        random_state: int = 42
    ):
        self.use_hydrodynamic = use_hydrodynamic
        self.use_quantum_walk = use_quantum_walk
        self.use_quantum_entropy = use_quantum_entropy
        self.gamma_hop = gamma_hop
        self.alpha_dephase = alpha_dephase
        self.walk_time = walk_time
        self.dt_steps = dt_steps
        self.beta_shear = beta_shear
        self.q_phase = q_phase
        self.adaptive_annealing = adaptive_annealing
        self.use_bures_metric = use_bures_metric
        self.operator_mode = operator_mode
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _effective_q_phase(self) -> float:
        return self.q_phase if (self.use_hydrodynamic and self.use_quantum_walk) else 0.0

    @staticmethod
    def _standardize_and_bandpower(Xb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Channel-wise standardization + 4-band log spectral power (N, M, 4)."""
        Xs = (Xb - Xb.mean(axis=-1, keepdims=True)) / (Xb.std(axis=-1, keepdims=True) + 1e-8)
        fft_mag = np.abs(np.fft.rfft(Xs, axis=-1))
        bands = np.array_split(fft_mag, 4, axis=-1)
        B_pow = np.stack([np.log1p(np.mean(b ** 2, axis=-1)) for b in bands], axis=-1)
        return Xs, B_pow

    def _extract_single_sample(self, X_sample: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Processes a single multi-channel time-series window X_sample of shape (M, L).
        Returns evolved density matrix rho(tau) and base thermodynamic feature vector.
        """
        rho_b, feat_b = self._extract_dataset_features(X_sample[np.newaxis, :, :], batch_size=1)
        return rho_b[0], feat_b[0]

    def _extract_dataset_features(self, X: np.ndarray, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """
        Chunked vectorized extraction of:
          1. Complex Dissipative Magnetic-Laplacian Kernel diffusion K^(q)(tau, alpha) @ B_pow
          2. CPTP Strang-split Lindblad density matrix rho(tau) & spectral invariants
        X: shape (N_samples, M_channels, L_timepoints)
        """
        N = X.shape[0]
        q_eff = self._effective_q_phase()
        alpha_kern = self.alpha_dephase if self.use_quantum_walk else 1.0
        rho_chunks, feat_chunks = [], []

        for start in range(0, N, batch_size):
            Xb = X[start:start + batch_size]
            nb, M, _ = Xb.shape
            Xs, B_pow = self._standardize_and_bandpower(Xb)

            Laplacian_b, energies_b, W_b, z_b = build_magnetic_laplacian_batch(
                Xs,
                use_phase_weights=self.use_hydrodynamic,
                beta_shear=self.beta_shear,
                q_phase=q_eff,
            )
            H_b = build_hamiltonian(Laplacian_b, energies_b, gamma_hop=self.gamma_hop)

            if self.operator_mode in ("gksl_strang", "hybrid"):
                rho_b = evolve_lindblad_batch(
                    H_batch=H_b,
                    Laplacian_batch=Laplacian_b,
                    energies_batch=energies_b,
                    z_batch=z_b if self.use_hydrodynamic else None,
                    walk_time=self.walk_time,
                    dt_steps=self.dt_steps,
                    alpha_dephase=self.alpha_dephase,
                    use_quantum_walk=self.use_quantum_walk,
                    adaptive_annealing=self.adaptive_annealing,
                )
            else:
                # Kernel-only mode: construct initial density matrix for optional prototype readout
                from ..quantum.lindblad import initialize_density_matrix_batch
                rho_b = initialize_density_matrix_batch(energies_b, z_batch=z_b if self.use_hydrodynamic else None)

            # Spectral decomposition of L^(q): real eigenvalues & complex dissipative kernel
            evals_L, evecs_L = np.linalg.eigh(Laplacian_b)
            evals_L = np.real(evals_L)
            kern = np.exp(-(alpha_kern + 1j * (1.0 - alpha_kern)) * self.walk_time * evals_L)
            V_adj = np.swapaxes(evecs_L.conj(), -1, -2)
            K = evecs_L @ (kern[:, :, None] * V_adj)
            KB = np.einsum("nij,njk->nik", K, B_pow)
            B_re = np.real(KB).reshape(nb, -1)

            if self.operator_mode == "kernel":
                if self.use_quantum_entropy:
                    B_im = np.imag(KB).reshape(nb, -1)
                    base_b = np.hstack([B_re, B_im, evals_L])
                else:
                    base_b = np.hstack([B_re, evals_L])
            elif self.operator_mode == "gksl_strang":
                idx = np.arange(M)
                if self.use_quantum_entropy:
                    invariants_b = extract_quantum_invariants_batch(rho_b)
                    base_b = np.hstack([evals_L, invariants_b])
                else:
                    diag_probs = np.real(rho_b[:, idx, idx])
                    base_b = np.hstack([evals_L, diag_probs])
            else:  # hybrid
                if not self.use_quantum_entropy:
                    idx = np.arange(M)
                    diag_probs = np.real(rho_b[:, idx, idx])
                    base_b = np.hstack([B_re, evals_L, diag_probs])
                else:
                    B_im = np.imag(KB).reshape(nb, -1)
                    invariants_b = extract_quantum_invariants_batch(rho_b)
                    base_b = np.hstack([B_re, B_im, evals_L, invariants_b])

            rho_chunks.append(rho_b)
            feat_chunks.append(base_b)

        return np.concatenate(rho_chunks, axis=0), np.concatenate(feat_chunks, axis=0)

    def _compute_quantum_distance_features(self, rho_list: np.ndarray) -> np.ndarray:
        """
        Vectorized computation of Umegaki QKL Divergence and Bures Geodesic distances.
        """
        bq = compute_bures_qkl_batch(rho_list, self.prototypes_, list(self.classes_))
        # bq columns are [bures_0, qkl_0, bures_1, qkl_1, ...]
        qkl_cols = bq[:, 1::2]
        if self.use_bures_metric:
            bures_cols = bq[:, 0::2]
            return np.hstack([qkl_cols, bures_cols])
        return qkl_cols

    def fit_extracted(self, rho_list: np.ndarray, base_feats: np.ndarray, y: np.ndarray):
        """Fits prototypes and downstream classifier on pre-extracted per-sample states (zero leakage)."""
        self.classes_ = np.unique(y)
        self.prototypes_ = compute_class_prototypes(rho_list, y)
        if self.use_quantum_entropy and self.operator_mode != "kernel":
            dist_feats = self._compute_quantum_distance_features(rho_list)
            full_feats = np.hstack([base_feats, dist_feats])
        else:
            full_feats = base_feats
        self.clf_ = HistGradientBoostingClassifier(
            max_iter=self.n_estimators,
            max_depth=4,
            learning_rate=0.06,
            random_state=self.random_state,
        )
        self.clf_.fit(full_feats, y)
        return self

    def transform_extracted(self, rho_list: np.ndarray, base_feats: np.ndarray) -> np.ndarray:
        if self.use_quantum_entropy and self.operator_mode != "kernel":
            dist_feats = self._compute_quantum_distance_features(rho_list)
            return np.hstack([base_feats, dist_feats])
        return base_feats

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fits the HQGWN model:
          1. Evolve all samples into quantum density matrices.
          2. Compute class prototype Gibbs states bar_rho_c.
          3. Extract thermodynamic invariants and quantum relative distances.
          4. Train downstream ensemble classifier.
        """
        rho_list, base_feats = self._extract_dataset_features(X)
        return self.fit_extracted(rho_list, base_feats, y)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transforms input signals into quantum thermodynamic representation vectors.
        """
        rho_list, base_feats = self._extract_dataset_features(X)
        return self.transform_extracted(rho_list, base_feats)

    def predict(self, X: np.ndarray) -> np.ndarray:
        feats = self.transform(X)
        return self.clf_.predict(feats)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        feats = self.transform(X)
        return self.clf_.predict_proba(feats)


MagneticLaplacianDiffusionClassifier = HydroQuantumGraphClassifier
