"""
Stage I & II Interface: Hermitian Magnetic Graph Laplacian & System Generator
Constructs the normalized real Laplacian L_S, directional Hermitian Magnetic
Laplacian L^{(q)} = I - D^{-1/2} (W * exp(i q Theta)) D^{-1/2}, and strictly
Hermitian generator H for dissipative Lindblad/Kraus evolution.
"""

import numpy as np
from typing import Tuple
from .analytic import compute_phase_velocity_field, compute_analytic_signal
from .vorticity import (
    compute_vorticity_and_viscosity,
    compute_hydrodynamic_adjacency,
    compute_directional_phase_lag,
)


def build_hydrodynamic_laplacian(
    X_sample: np.ndarray,
    use_hydrodynamic: bool = True,
    beta_shear: float = 2.0,
    q_phase: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds normalized graph Laplacian, channel energies, adjacency weights, and analytic signal.

    Parameters:
        X_sample: shape (M_channels, L_timepoints)
        use_hydrodynamic: If True, uses PLV + frequency-dispersion weights (and phase lag if q_phase != 0).
                          If False, falls back to Pearson correlation magnitude baseline.
        beta_shear: sensitivity to normalized frequency dispersion
        q_phase: magnetic phase-flux parameter in [0, 1]; q=0 gives real symmetric Laplacian,
                 q>0 gives strictly Hermitian Magnetic Laplacian encoding directional lead-lag flux.
    Returns:
        Laplacian: shape (M, M), real symmetric if q_phase==0 else complex Hermitian
        energies: shape (M,), signal power per channel
        W: shape (M, M), symmetric real edge magnitude matrix in [0, 1]
        z: shape (M, L), complex analytic representation
    """
    M, L = X_sample.shape
    energies = np.mean(X_sample ** 2, axis=1) + 1e-12
    z = compute_analytic_signal(X_sample)

    if not use_hydrodynamic:
        corr = np.abs(np.corrcoef(X_sample))
        np.fill_diagonal(corr, 0.0)
        W = np.nan_to_num(corr, nan=0.0)
        theta = np.zeros((M, M), dtype=float)
    else:
        _, phase_unwrapped, phase_velocity = compute_phase_velocity_field(X_sample)
        omega_shear, nu_viscosity = compute_vorticity_and_viscosity(phase_velocity, phase_unwrapped, z=z)
        W = compute_hydrodynamic_adjacency(omega_shear, nu_viscosity, beta_shear=beta_shear)
        theta = compute_directional_phase_lag(z) if abs(q_phase) > 1e-12 else np.zeros((M, M), dtype=float)

    deg = np.sum(W, axis=1) + 1e-8
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    W_norm = (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]

    if abs(q_phase) > 1e-12:
        W_mag = W_norm * np.exp(1j * q_phase * theta)
        Laplacian = np.eye(M, dtype=complex) - W_mag
        Laplacian = 0.5 * (Laplacian + Laplacian.conj().T)
    else:
        Laplacian = np.eye(M, dtype=float) - W_norm
        Laplacian = 0.5 * (Laplacian + Laplacian.T)

    return Laplacian, energies, W, z


def build_magnetic_laplacian_batch(
    X_batch: np.ndarray,
    use_phase_weights: bool = True,
    beta_shear: float = 2.0,
    q_phase: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized batch construction of Hermitian Magnetic Laplacians across N samples.

    Parameters:
        X_batch: shape (N, M, L)
    Returns:
        L_batch: shape (N, M, M), complex Hermitian Magnetic Laplacian (or real symmetric if q_phase == 0)
        energies: shape (N, M)
        W_batch: shape (N, M, M)
        z_batch: shape (N, M, L)
    """
    N, M, L = X_batch.shape
    energies = np.mean(X_batch ** 2, axis=-1) + 1e-12
    z_batch = compute_analytic_signal(X_batch)

    if not use_phase_weights:
        # Vectorized Pearson correlation magnitude across batch
        X_c = X_batch - np.mean(X_batch, axis=-1, keepdims=True)
        norms = np.sqrt(np.sum(X_c ** 2, axis=-1, keepdims=True)) + 1e-12
        X_n = X_c / norms
        W_batch = np.abs(np.einsum("nmt,nkt->nmk", X_n, X_n))
        diag_mask = np.eye(M, dtype=bool)
        W_batch[:, diag_mask] = 0.0
        W_batch = np.nan_to_num(W_batch, nan=0.0)
        theta_batch = np.zeros((N, M, M), dtype=float)
    else:
        _, phase_unwrapped, phase_velocity = compute_phase_velocity_field(X_batch)
        omega_shear, nu_viscosity = compute_vorticity_and_viscosity(phase_velocity, phase_unwrapped, z=z_batch)
        W_batch = compute_hydrodynamic_adjacency(omega_shear, nu_viscosity, beta_shear=beta_shear)
        theta_batch = compute_directional_phase_lag(z_batch) if abs(q_phase) > 1e-12 else np.zeros((N, M, M), dtype=float)

    deg = np.sum(W_batch, axis=-1) + 1e-8  # (N, M)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    W_norm = d_inv_sqrt[:, :, None] * W_batch * d_inv_sqrt[:, None, :]

    I_M = np.eye(M, dtype=complex)[None, :, :]
    if abs(q_phase) > 1e-12:
        W_mag = W_norm * np.exp(1j * q_phase * theta_batch)
        L_batch = I_M - W_mag
        L_batch = 0.5 * (L_batch + np.swapaxes(L_batch.conj(), -1, -2))
    else:
        L_batch = np.eye(M, dtype=float)[None, :, :] - W_norm
        L_batch = 0.5 * (L_batch + np.swapaxes(L_batch, -1, -2))

    return L_batch, energies, W_batch, z_batch


def build_hamiltonian(
    Laplacian: np.ndarray,
    energies: np.ndarray,
    Omega: np.ndarray = None,
    gamma_hop: float = 1.2,
    alpha_vort: float = 0.4,
) -> np.ndarray:
    """
    Constructs strictly Hermitian generator H = gamma_hop * L^{(q)} + diag(E / max(E))
    (supports both single (M, M) and batched (N, M, M) arrays).
    """
    max_e = np.max(energies, axis=-1, keepdims=True) + 1e-12
    E_norm = energies / max_e

    if Laplacian.ndim == 2:
        H = -gamma_hop * Laplacian + np.diag(E_norm)
        if Omega is not None:
            Omega_skew = 0.5 * (Omega - Omega.T)
            H = H + 1j * alpha_vort * Omega_skew
        return 0.5 * (H + H.conj().T)

    # Batched (N, M, M)
    M = Laplacian.shape[-1]
    diag_E = np.zeros_like(Laplacian, dtype=complex)
    idx = np.arange(M)
    diag_E[:, idx, idx] = E_norm
    H = -gamma_hop * Laplacian + diag_E
    if Omega is not None:
        Omega_skew = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
        H = H + 1j * alpha_vort * Omega_skew
    return 0.5 * (H + np.swapaxes(H.conj(), -1, -2))
