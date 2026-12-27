"""
Stage I: Cross-Spectral Phase-Locking Magnitude & Directional Phase-Lag Flux
Computes normalized frequency dispersion weights, Phase-Locking Value (PLV),
and antisymmetric cross-spectral phase lag Theta_mn = arg(<z_m z_n^*>) for
constructing the Hermitian Magnetic Graph Laplacian.
"""

import numpy as np
from typing import Tuple


def compute_vorticity_and_viscosity(
    phase_velocity: np.ndarray,
    phase_unwrapped: np.ndarray,
    z: np.ndarray = None,
    eps: float = 1e-8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes pairwise normalized instantaneous-frequency dispersion omega_tilde in [0, 1]
    and Phase-Locking Value (PLV) nu in [0, 1].
    Supports both single-window (M, L) and batched (..., M, L) inputs.
    """
    M = phase_velocity.shape[-2]

    # 1. Normalized instantaneous-frequency dispersion (BLAS-accelerated, zero 4D allocation)
    v_sq = np.sum(phase_velocity ** 2, axis=-1)
    dot_v = np.einsum("...mt,...nt->...mn", phase_velocity, phase_velocity)
    denom = v_sq[..., :, np.newaxis] + v_sq[..., np.newaxis, :] + eps
    num = np.maximum(v_sq[..., :, np.newaxis] + v_sq[..., np.newaxis, :] - 2.0 * dot_v, 0.0)
    omega_tilde = np.clip(num / denom, 0.0, 1.0)

    diag_mask = np.eye(M, dtype=bool)
    omega_tilde[..., diag_mask] = 0.0

    # 2. Phase-Locking Value (PLV) (BLAS-accelerated, zero 4D allocation)
    if z is not None:
        phasors = z / (np.abs(z) + eps)
    else:
        phasors = np.exp(1j * phase_unwrapped)
    cross_phasor = np.einsum("...mt,...nt->...mn", phasors, phasors.conj()) / phasors.shape[-1]
    nu_viscosity = np.abs(cross_phasor)

    nu_viscosity = np.clip(nu_viscosity, 0.0, 1.0)
    nu_viscosity[..., diag_mask] = 1.0

    return omega_tilde, nu_viscosity


def compute_directional_phase_lag(z: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Computes exact antisymmetric cross-spectral phase lag matrix Theta:
        Theta_mn = arg( sum_t z_m(t) z_n^*(t) / (|z_m(t)| |z_n(t)| + eps) )
    Guarantees Theta_mn = -Theta_nm and Theta_mm = 0, encoding directional
    leader-follower signal propagation for the Hermitian Magnetic Laplacian.
    Supports both (M, L) and batched (N, M, L) arrays.
    """
    M = z.shape[-2]
    phasors = z / (np.abs(z) + eps)
    cross_phasor = np.einsum("...mt,...nt->...mn", phasors, phasors.conj()) / phasors.shape[-1]
    theta = np.angle(cross_phasor)
    # Enforce exact skew-symmetry and zero diagonal
    theta = 0.5 * (theta - np.swapaxes(theta, -1, -2))
    diag_mask = np.eye(M, dtype=bool)
    theta[..., diag_mask] = 0.0
    return theta


def compute_hydrodynamic_adjacency(
    omega_shear: np.ndarray,
    nu_viscosity: np.ndarray,
    beta_shear: float = 2.0
) -> np.ndarray:
    """
    Computes phase-locked & frequency-consistent symmetric edge magnitude matrix:
        W_mn = nu_mn * exp(-beta_shear * omega_tilde_mn)
    """
    M = omega_shear.shape[-1]
    W = nu_viscosity * np.exp(-beta_shear * omega_shear)
    diag_mask = np.eye(M, dtype=bool)
    W[..., diag_mask] = 0.0
    return W
