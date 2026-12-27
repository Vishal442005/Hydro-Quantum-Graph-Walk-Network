"""
Stage I: Analytic Signal & Regularized Phase-Velocity Operator
Computes complex analytic representation z_m(t) = x_m(t) + i H{x_m(t)}
and regularized instantaneous phase velocity across single or batched windows.
"""

import numpy as np
from scipy.signal import hilbert
from scipy.fft import next_fast_len


def compute_analytic_signal(X: np.ndarray) -> np.ndarray:
    """
    Computes complex analytic representation z_m(t) = x_m(t) + i H{x_m(t)}.

    Parameters:
        X: shape (M_channels, L_timepoints) or (N_samples, M_channels, L_timepoints)
    Returns:
        Complex analytic signal of identical shape.
    """
    L = X.shape[-1]
    n_fft = next_fast_len(L)
    if n_fft == L:
        return hilbert(X, axis=-1)
    return hilbert(X, N=n_fft, axis=-1)[..., :L]


def compute_phase_velocity_field(X: np.ndarray, eps: float = 1e-8):
    """
    Computes amplitude envelope, unwrapped phase, and regularized instantaneous phase velocity:
        v_m(t) = (Re(z) * d Im(z)/dt - Im(z) * d Re(z)/dt) / (|z| + eps)

    Supports both single-sample (M, L) and batched (N, M, L) arrays.
    """
    z = compute_analytic_signal(X)
    amplitude = np.abs(z) + eps
    phase_unwrapped = np.unwrap(np.angle(z), axis=-1)

    z_dot = np.gradient(z, axis=-1)
    re_z = np.real(z)
    im_z = np.imag(z)
    re_z_dot = np.real(z_dot)
    im_z_dot = np.imag(z_dot)

    phase_velocity = (re_z * im_z_dot - im_z * re_z_dot) / amplitude
    return amplitude, phase_unwrapped, phase_velocity
