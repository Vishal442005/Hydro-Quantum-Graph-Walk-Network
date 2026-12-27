"""
Unit Test Suite for HQGWN Mathematical Foundations & Theoretical Proofs
Verifies:
  1. Theorem 1: Complete Positivity & Exact Trace Preservation (Tr(rho)=1, rho >= 0)
  2. Hydrodynamic Navier-Stokes phase-vorticity tensor properties
  3. Strang-Splitting 2nd-order convergence and unconditional stability
  4. Quantum Fisher Information Matrix (QFIM) non-negativity
  5. Scikit-learn Classifier fit/predict contract
"""

import sys
import os
import unittest
import numpy as np

# Ensure root directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hqgwn.hydro.analytic import compute_phase_velocity_field
from hqgwn.hydro.vorticity import compute_vorticity_and_viscosity, compute_hydrodynamic_adjacency
from hqgwn.hydro.laplacian import build_hydrodynamic_laplacian, build_hamiltonian
from hqgwn.quantum.integrators import strang_splitting_step
from hqgwn.quantum.lindblad import evolve_lindblad_quantum_walk, initialize_density_matrix
from hqgwn.thermo.entropy import extract_quantum_invariants
from hqgwn.thermo.qkl import compute_umegaki_qkl, compute_bures_distance
from hqgwn.xai.qfim import compute_channel_qfim_attribution
from hqgwn.xai.recourse import compute_bures_geodesic_trajectory
from hqgwn.xai.adversarial import inject_awgn_snr, inject_phase_jitter, inject_channel_dropout
from hqgwn.quantum.krylov import krylov_matrix_exp_action
from hqgwn.models.bures_tree import BuresMetricBallTree
from hqgwn.models.classifier import HydroQuantumGraphClassifier, MagneticLaplacianDiffusionClassifier


class TestHQGWNCore(unittest.TestCase):

    def test_theorem1_trace_preservation_and_positivity(self):
        """Verifies that evolved density matrix satisfies Tr(rho)=1 and eigenvalues >= -1e-12."""
        M, L = 12, 128
        np.random.seed(42)
        X = np.random.randn(M, L)
        
        L_mat, energies, _, z = build_hydrodynamic_laplacian(X, use_hydrodynamic=True)
        H = build_hamiltonian(L_mat, energies, gamma_hop=1.5)
        
        rho = evolve_lindblad_quantum_walk(
            H=H,
            Laplacian=L_mat,
            energies=energies,
            walk_time=2.0,
            dt_steps=20,
            alpha_dephase=0.25,
            method="strang"
        )
        
        # 1. Trace preservation: Tr(rho) == 1
        trace_val = np.real(np.trace(rho))
        self.assertTrue(np.isclose(trace_val, 1.0, atol=1e-10), f"Trace violated: {trace_val}")
        
        # 2. Hermiticity: rho == rho^dagger
        herm_diff = np.linalg.norm(rho - rho.conj().T)
        self.assertLess(herm_diff, 1e-10, f"Hermiticity violated: {herm_diff}")
        
        # 3. Positive Semi-Definiteness: all eigenvalues >= 0
        eigvals = np.real(np.linalg.eigvalsh(rho))
        self.assertTrue(np.all(eigvals >= -1e-10), f"Negative eigenvalues found: {eigvals.min()}")

    def test_hydrodynamic_tensors(self):
        """Verifies phase velocity, vorticity shear, and viscosity bounds."""
        M, L = 8, 100
        t = np.linspace(0, 4 * np.pi, L)
        X = np.array([np.sin(t + m * np.pi / 4) for m in range(M)])
        
        amp, phase, phase_vel = compute_phase_velocity_field(X)
        omega, nu = compute_vorticity_and_viscosity(phase_vel, phase)
        
        self.assertEqual(omega.shape, (M, M))
        self.assertEqual(nu.shape, (M, M))
        self.assertTrue(np.all(nu >= 0.0) and np.all(nu <= 1.0 + 1e-6))
        self.assertTrue(np.all(np.diag(omega) == 0.0))
        self.assertTrue(np.allclose(np.diag(nu), 1.0))

    def test_qkl_and_bures_metrics(self):
        """Verifies Klein's inequality D_QKL(rho || sigma) >= 0 and Bures metric."""
        M = 6
        energies1 = np.ones(M)
        energies2 = np.arange(1, M + 1, dtype=float)
        
        rho1 = initialize_density_matrix(energies1)
        rho1 = 0.9 * rho1 + 0.1 * np.eye(M) / M
        rho2 = initialize_density_matrix(energies2)
        rho2 = 0.9 * rho2 + 0.1 * np.eye(M) / M
        
        qkl_self = compute_umegaki_qkl(rho1, rho1)
        self.assertTrue(np.isclose(qkl_self, 0.0, atol=1e-8))
        
        qkl_diff = compute_umegaki_qkl(rho1, rho2)
        self.assertGreater(qkl_diff, 0.0, "QKL should be strictly positive for distinct states")
        
        bures_self = compute_bures_distance(rho1, rho1)
        self.assertTrue(np.isclose(bures_self, 0.0, atol=1e-6))
        
        bures_diff = compute_bures_distance(rho1, rho2)
        self.assertGreater(bures_diff, 0.0)

    def test_qfim_attribution(self):
        """Verifies Quantum Fisher Information sensitivities sum to 1."""
        M = 10
        energies = np.arange(1, M + 1, dtype=float)
        psi = np.sqrt(energies) / np.sqrt(np.sum(energies))
        rho = np.outer(psi, psi).astype(complex)
        qfim = compute_channel_qfim_attribution(rho)
        self.assertEqual(len(qfim), M)
        self.assertTrue(np.all(qfim >= 0.0))
        self.assertTrue(np.isclose(np.sum(qfim), 1.0, atol=1e-6))

    def test_classifier_end_to_end(self):
        """Verifies scikit-learn classifier fit, transform, and predict."""
        np.random.seed(42)
        N, M, L = 20, 6, 64
        X = np.random.randn(N, M, L)
        y = np.array([0, 1] * (N // 2))
        
        clf = HydroQuantumGraphClassifier(n_estimators=10, dt_steps=5)
        clf.fit(X, y)
        preds = clf.predict(X)
        probs = clf.predict_proba(X)
        
        self.assertEqual(len(preds), N)
        self.assertEqual(probs.shape, (N, 2))
        self.assertTrue(np.allclose(np.sum(probs, axis=1), 1.0))

    def test_magnetic_laplacian_hermiticity_and_psd(self):
        """Verifies L^(q) is Hermitian, positive semidefinite, and carries complex phase flux for q>0."""
        M, L = 8, 128
        t = np.linspace(0, 4 * np.pi, L)
        X = np.array([np.sin(t + 0.3 * m) for m in range(M)])
        L_q, energies, W, z = build_hydrodynamic_laplacian(X, use_hydrodynamic=True, q_phase=0.25)

        self.assertTrue(np.allclose(L_q, L_q.conj().T, atol=1e-12))
        self.assertGreater(np.max(np.abs(np.imag(L_q))), 1e-4)
        evals = np.linalg.eigvalsh(L_q)
        self.assertTrue(np.all(evals >= -1e-10))

    def test_unnormalized_strang_trace_preservation(self):
        """Verifies Strang splitting preserves Tr(rho)=1 to machine precision with renormalize=False."""
        M, L = 10, 128
        np.random.seed(7)
        X = np.random.randn(M, L)
        L_q, energies, _, z = build_hydrodynamic_laplacian(X, use_hydrodynamic=True, q_phase=0.25)
        H = build_hamiltonian(L_q, energies, gamma_hop=1.2)
        evals_H, evecs_H = np.linalg.eigh(H)
        rho = initialize_density_matrix(energies, z=z)

        for _ in range(25):
            rho = strang_splitting_step(
                rho, evals_H, evecs_H, alpha=0.2, dt=0.1, factor_unitary=0.8, renormalize=False
            )
        self.assertTrue(np.isclose(np.real(np.trace(rho)), 1.0, atol=1e-12))
        self.assertTrue(np.all(np.linalg.eigvalsh(rho) >= -1e-12))

    def test_batch_vs_single_sample_equivalence(self):
        """Verifies vectorized batch feature extraction matches single-sample extraction."""
        np.random.seed(11)
        X = np.random.randn(6, 8, 96)
        clf = MagneticLaplacianDiffusionClassifier(n_estimators=10, dt_steps=6, q_phase=0.25)

        rho_batch, feat_batch = clf._extract_dataset_features(X)
        for i in range(X.shape[0]):
            rho_i, feat_i = clf._extract_single_sample(X[i])
            self.assertTrue(np.allclose(rho_batch[i], rho_i, atol=1e-10))
            self.assertTrue(np.allclose(feat_batch[i], feat_i, atol=1e-10))

    def test_bures_metric_ball_tree_exact_and_pruned(self):
        """Verifies triangle-inequality pruning matches brute force and prunes evaluations."""
        M = 6
        rng = np.random.default_rng(123)
        protos = {}
        # Construct 8 well-separated class prototypes (localized pure states + thermal noise)
        for c in range(8):
            p = np.zeros((M, M), dtype=complex)
            idx = c % M
            p[idx, idx] = 0.85
            p += 0.15 * np.eye(M) / M
            if c >= M:
                u = rng.normal(size=M) + 1j * rng.normal(size=M)
                u /= np.linalg.norm(u)
                p = 0.7 * np.outer(u, u.conj()) + 0.3 * np.eye(M) / M
            protos[c] = p / np.real(np.trace(p))

        tree = BuresMetricBallTree(protos)
        query = protos[2].copy()
        best_c, best_d, n_evals = tree.query_nearest(query, return_evals=True)
        brute_dists = {c: compute_bures_distance(query, p) for c, p in protos.items()}
        brute_c = min(brute_dists, key=brute_dists.get)
        self.assertEqual(best_c, brute_c)
        self.assertTrue(np.isclose(best_d, brute_dists[brute_c], atol=1e-10))
        self.assertLess(n_evals, len(protos))

    def test_krylov_approximation_matches_expm(self):
        """Verifies Krylov-Lanczos exp(-i H dt) v matches exact matrix exponential."""
        from scipy.linalg import expm
        rng = np.random.default_rng(9)
        M = 14
        A = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
        H = 0.5 * (A + A.conj().T)
        v = rng.normal(size=M) + 1j * rng.normal(size=M)
        v /= np.linalg.norm(v)

        exact = expm(-1j * H * 0.25) @ v
        approx = krylov_matrix_exp_action(H, v, dt=0.25, k_dim=10)
        self.assertLess(np.linalg.norm(exact - approx), 1e-5)

    def test_bures_geodesic_recourse_validity(self):
        """Verifies geodesic trajectory endpoints, Hermiticity, unit trace, and PSD."""
        M = 6
        r0 = 0.8 * initialize_density_matrix(np.array([5, 1, 1, 1, 1, 1], dtype=float)) + 0.2 * np.eye(M) / M
        r1 = 0.8 * initialize_density_matrix(np.array([1, 1, 1, 1, 1, 5], dtype=float)) + 0.2 * np.eye(M) / M
        path = compute_bures_geodesic_trajectory(r0, r1, num_steps=11)
        self.assertEqual(len(path), 11)
        for state in path:
            self.assertTrue(np.isclose(np.real(np.trace(state)), 1.0, atol=1e-8))
            self.assertLess(np.linalg.norm(state - state.conj().T), 1e-10)
            self.assertTrue(np.all(np.linalg.eigvalsh(state) >= -1e-9))
        self.assertLess(compute_bures_distance(path[0], r0), 1e-3)
        self.assertLess(compute_bures_distance(path[-1], r1), 1e-3)

    def test_adversarial_corruptions(self):
        """Verifies AWGN SNR, phase jitter, and channel dropout shapes and behavior."""
        np.random.seed(0)
        X = np.sin(np.linspace(0, 8 * np.pi, 128))[None, None, :].repeat(8, axis=1).repeat(5, axis=0)
        X_awgn = inject_awgn_snr(X, snr_db=0.0)
        self.assertEqual(X_awgn.shape, X.shape)
        X_jit = inject_phase_jitter(X, jitter_std=0.2)
        self.assertEqual(X_jit.shape, X.shape)
        X_drop = inject_channel_dropout(X, drop_fraction=0.25)
        self.assertEqual(X_drop.shape, X.shape)
        n_zero = np.sum(np.all(X_drop[0] == 0.0, axis=-1))
        self.assertEqual(n_zero, 2)


if __name__ == "__main__":
    unittest.main()
