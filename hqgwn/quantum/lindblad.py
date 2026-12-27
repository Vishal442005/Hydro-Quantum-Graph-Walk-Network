"""
Stage II: Stochastic Lindblad Quantum Walk (SLQW) Evolution
Evolves density matrix rho(t) under GKSL master equation using Strang-splitting.
Includes spatial phase-amplitude modulated state initialization:
    psi_{0, m} = sqrt(E_m) * exp(i * theta_m(0)) / sqrt(sum E_k)
Ensures probability amplitude correctly reflects channel power while spatial phases
activate the unitary commutator [H, rho] to drive true quantum wave propagation.
"""

import numpy as np
from scipy.linalg import expm, eigh
from .integrators import strang_splitting_step

def initialize_density_matrix(energies: np.ndarray, z: np.ndarray = None) -> np.ndarray:
    """
    Initializes pure state density matrix rho(0) = |psi_0><psi_0|.
    Encodes both channel power and instantaneous spatial phase:
        psi_{0, m} = sqrt(E_m) * exp(i * theta_m(0)) / sqrt(sum E_k)
    This guarantees:
      1. Diagonal probability |psi_{0, m}|^2 is proportional to channel signal energy.
      2. Relative phase differences exp(i (theta_m - theta_n)) activate [H, rho] != 0.
      3. Wave propagation dynamically probes the hydrodynamic graph topology.
    """
    M = len(energies)
    energy_sum = np.sum(energies)
    if energy_sum < 1e-12:
        return np.eye(M, dtype=complex) / M
        
    amp = np.sqrt(energies) / np.sqrt(energy_sum)
    
    if z is not None:
        # Extract initial spatial phase angle of each channel at t=0
        phase_0 = np.angle(z[:, 0])
        psi_0 = amp * np.exp(1j * phase_0)
    else:
        psi_0 = amp.astype(complex)
        
    norm_psi = np.linalg.norm(psi_0)
    if norm_psi > 1e-12:
        psi_0 = psi_0 / norm_psi
    return np.outer(psi_0, psi_0.conj())

def evolve_lindblad_quantum_walk(
    H: np.ndarray,
    Laplacian: np.ndarray,
    energies: np.ndarray,
    z: np.ndarray = None,
    walk_time: float = 1.5,
    dt_steps: int = 15,
    alpha_dephase: float = 0.15,
    use_quantum_walk: bool = True,
    adaptive_annealing: bool = False,
    method: str = "strang"
) -> np.ndarray:
    """
    Evolves quantum density matrix rho(t) over interval [0, walk_time].
    
    Parameters:
        H: System Hamiltonian (M, M)
        Laplacian: Hydrodynamic graph Laplacian (M, M)
        energies: Channel energies (M,)
        z: Complex analytic signal (M, L)
        walk_time: Total propagation horizon tau
        dt_steps: Number of integration time steps
        alpha_dephase: Lindblad dephasing coupling alpha in [0, 1]
        use_quantum_walk: If False, executes classical Markov diffusion baseline
        adaptive_annealing: If True, uses dynamic alpha(t) schedule
        method: "strang" (default, exact CPTP) or "rk4"
    Returns:
        rho(tau): Evolved density matrix of shape (M, M)
    """
    M = Laplacian.shape[0]
    
    # Ablation Baseline: Classical Markov Diffusive Random Walk
    if not use_quantum_walk:
        P_diff = expm(-walk_time * Laplacian)
        p0 = energies / (np.sum(energies) + 1e-12)
        p_classical = P_diff @ p0
        p_classical = np.maximum(p_classical, 1e-12)
        p_classical /= np.sum(p_classical)
        return np.diag(p_classical).astype(complex)
        
    rho = initialize_density_matrix(energies, z=z)
    dt = walk_time / max(dt_steps, 1)
    
    # Pre-diagonalize H once for Strang splitting: O(M^3) once, then O(M^2) per step
    eigvals_H, eigvecs_H = eigh(H)
    factor_u = 1.0 - alpha_dephase
    
    for step in range(dt_steps):
        t_current = step * dt
        if adaptive_annealing:
            # Quantum annealing: start coherent, finish dissipative
            alpha_curr = 0.01 + (alpha_dephase - 0.01) * (0.5 * (1.0 - np.cos(np.pi * t_current / walk_time)))
            factor_u = 1.0 - alpha_curr
        else:
            alpha_curr = alpha_dephase
            
        rho = strang_splitting_step(
            rho=rho,
            eigvals_H=eigvals_H,
            eigvecs_H=eigvecs_H,
            alpha=alpha_curr,
            dt=dt,
            factor_unitary=factor_u
        )
        
    return rho


def initialize_density_matrix_batch(energies_batch: np.ndarray, z_batch: np.ndarray = None) -> np.ndarray:
    """
    Vectorized initialization of pure-state density matrices for a batch (N, M).
    Returns rho_0 of shape (N, M, M).
    """
    N, M = energies_batch.shape
    energy_sum = np.sum(energies_batch, axis=1, keepdims=True)
    safe_sum = np.maximum(energy_sum, 1e-12)
    amp = np.sqrt(np.maximum(energies_batch, 0.0)) / np.sqrt(safe_sum)

    if z_batch is not None:
        phase_0 = np.angle(z_batch[:, :, 0])
        psi_0 = amp * np.exp(1j * phase_0)
    else:
        psi_0 = amp.astype(complex)

    norms = np.linalg.norm(psi_0, axis=1, keepdims=True)
    psi_0 = np.where(norms > 1e-12, psi_0 / np.maximum(norms, 1e-12), 1.0 / np.sqrt(M))
    rho_batch = np.einsum("ni,nj->nij", psi_0, psi_0.conj())

    # Fallback for zero-energy samples -> maximally mixed state
    zero_mask = (energy_sum[:, 0] < 1e-12)
    if np.any(zero_mask):
        rho_batch[zero_mask] = np.eye(M, dtype=complex) / M
    return rho_batch


def evolve_lindblad_batch(
    H_batch: np.ndarray,
    Laplacian_batch: np.ndarray,
    energies_batch: np.ndarray,
    z_batch: np.ndarray = None,
    walk_time: float = 1.5,
    dt_steps: int = 15,
    alpha_dephase: float = 0.15,
    use_quantum_walk: bool = True,
    adaptive_annealing: bool = False,
) -> np.ndarray:
    """
    Batched CPTP Lindblad / Strang-splitting evolution for (N, M, M) operators.
    Executes batched eigendecomposition once and propagates all N samples in parallel.
    """
    N, M, _ = Laplacian_batch.shape

    if not use_quantum_walk:
        # Classical continuous-time Markov heat diffusion: p(t) = exp(-t L) p0
        evals_L, evecs_L = np.linalg.eigh(Laplacian_batch)
        exp_evals = np.exp(-walk_time * np.real(evals_L))
        p0 = energies_batch / (np.sum(energies_batch, axis=1, keepdims=True) + 1e-12)
        # V @ diag(exp(-t*lambda)) @ V^H @ p0
        proj = np.einsum("nmi,nm->ni", evecs_L.conj(), p0)
        p_classical = np.real(np.einsum("nmi,ni,ni->nm", evecs_L, exp_evals, proj))
        p_classical = np.maximum(p_classical, 1e-12)
        p_classical /= np.sum(p_classical, axis=1, keepdims=True)
        rho_out = np.zeros((N, M, M), dtype=complex)
        idx = np.arange(M)
        rho_out[:, idx, idx] = p_classical
        return rho_out

    rho = initialize_density_matrix_batch(energies_batch, z_batch=z_batch)
    dt = walk_time / max(dt_steps, 1)

    # Pre-diagonalize H_batch once: shape (N, M), (N, M, M)
    eigvals_H, eigvecs_H = np.linalg.eigh(H_batch)
    V_adj = np.swapaxes(eigvecs_H.conj(), -1, -2)
    idx = np.arange(M)

    for step in range(dt_steps):
        t_current = step * dt
        if adaptive_annealing:
            alpha_curr = 0.01 + (alpha_dephase - 0.01) * (0.5 * (1.0 - np.cos(np.pi * t_current / walk_time)))
        else:
            alpha_curr = alpha_dephase
        factor_u = 1.0 - alpha_curr
        decay_half = np.exp(-0.5 * alpha_curr * dt)

        # 1. Half-step dephasing E^{dt/2}
        diag_vals = rho[:, idx, idx].copy()
        rho *= decay_half
        rho[:, idx, idx] = diag_vals

        # 2. Full-step unitary rotation U^{dt} in H-eigenbasis
        phase_factors = np.exp(-1j * factor_u * eigvals_H * dt)  # (N, M)
        rho_in_H = V_adj @ rho @ eigvecs_H
        rho_rot_H = phase_factors[:, :, None] * rho_in_H * phase_factors[:, None, :].conj()
        rho = eigvecs_H @ rho_rot_H @ V_adj
        rho = 0.5 * (rho + np.swapaxes(rho.conj(), -1, -2))

        # 3. Second half-step dephasing E^{dt/2}
        diag_vals2 = rho[:, idx, idx].copy()
        rho *= decay_half
        rho[:, idx, idx] = diag_vals2
        rho = 0.5 * (rho + np.swapaxes(rho.conj(), -1, -2))

    return rho
