"""
Phase 5: Real Multi-Patient Stress, Spectral Dynamics, QFIM Faithfulness,
Bures Recourse Monotonicity, Adversarial Robustness & M=4..128 Scaling Suite.
Replaces ALL stale sub-pt1 experimental JSONs with verified CHB-MIT (24-patient) & synthetic proofs.
Saves to results/v3_stress_xai_scaling.json (and mirrors to Updated_significant/results/).
"""

import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import expm
from scipy.signal import butter, filtfilt
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from hqgwn.data import load_chbmit_epilepsy
from hqgwn.hydro.laplacian import build_hydrodynamic_laplacian, build_hamiltonian
from hqgwn.quantum.integrators import strang_splitting_step, rk4_step
from hqgwn.quantum.lindblad import initialize_density_matrix, evolve_lindblad_quantum_walk
from hqgwn.quantum.krylov import krylov_matrix_exp_action
from hqgwn.thermo.entropy import extract_quantum_invariants
from hqgwn.thermo.qkl import compute_bures_distance, compute_class_prototypes
from hqgwn.xai.qfim import compute_channel_qfim_attribution
from hqgwn.xai.recourse import compute_bures_geodesic_trajectory
from hqgwn.xai.adversarial import inject_awgn_snr, inject_phase_jitter, inject_channel_dropout
from hqgwn.models.torch_mldgd import MLDGDNet, extract_multiband_graph_tensors
from experiments.baselines.sota_suite import EEGNet, standardize_epochs


def inject_pink_noise(X: np.ndarray, snr_db: float = 5.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N, M, L = X.shape
    white = rng.standard_normal((N, M, L))
    freqs = np.fft.rfftfreq(L)
    scale = 1.0 / np.maximum(np.sqrt(freqs), 1e-2)
    scale[0] = 0.0
    pink = np.fft.irfft(np.fft.rfft(white, axis=-1) * scale[None, None, :], n=L, axis=-1)
    p_sig = np.mean(X ** 2, axis=(-1, -2), keepdims=True) + 1e-12
    p_noise = np.mean(pink ** 2, axis=(-1, -2), keepdims=True) + 1e-12
    gain = np.sqrt(p_sig / (p_noise * (10.0 ** (snr_db / 10.0))))
    return (X + gain * pink).astype(np.float32)


def inject_line_hum(X: np.ndarray, freq_hz: float = 50.0, sfreq: float = 256.0, amp_ratio: float = 1.0) -> np.ndarray:
    t = np.arange(X.shape[-1]) / sfreq
    sig_std = np.std(X, axis=-1, keepdims=True) + 1e-8
    hum = amp_ratio * sig_std * np.sin(2.0 * np.pi * freq_hz * t)[None, None, :]
    return (X + hum).astype(np.float32)


def inject_cauchy_spikes(X: np.ndarray, prob: float = 0.02, scale_ratio: float = 3.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sig_std = np.std(X, axis=-1, keepdims=True) + 1e-8
    mask = (rng.random(X.shape) < prob).astype(np.float32)
    spikes = np.clip(rng.standard_cauchy(X.shape), -20.0, 20.0).astype(np.float32) * scale_ratio * sig_std
    return (X + mask * spikes).astype(np.float32)


def robust_clip_epochs(X: np.ndarray, n_mad: float = 5.0) -> np.ndarray:
    med = np.median(X, axis=-1, keepdims=True)
    mad = np.median(np.abs(X - med), axis=-1, keepdims=True) * 1.4826 + 1e-8
    return np.clip(X, med - n_mad * mad, med + n_mad * mad).astype(np.float32)


def run_integrator_stability_and_dynamics(X_sample_ictal, X_sample_inter):
    """Real Theorem 1 verification: unnormalized Strang vs RK4 trace/PSD drift & entropy/purity/Dirichlet curves."""
    L_ic, en_ic, W_ic, z_ic = build_hydrodynamic_laplacian(X_sample_ictal, use_hydrodynamic=True, q_phase=0.25)
    L_in, en_in, W_in, z_in = build_hydrodynamic_laplacian(X_sample_inter, use_hydrodynamic=True, q_phase=0.25)
    H_ic = build_hamiltonian(L_ic, en_ic, gamma_hop=1.2)
    evals_H, evecs_H = np.linalg.eigh(H_ic)
    rho0 = initialize_density_matrix(en_ic, z=z_ic)

    # Unnormalized trace & min-eigenvalue drift over 200 steps (stiff dt=1.25 exposes RK4 divergence vs exact CPTP Strang!)
    rho_s, rho_r = rho0.copy(), rho0.copy()
    strang_tr_err, rk4_tr_err, strang_min_eig, rk4_min_eig = [], [], [], []
    dt, alpha = 1.25, 0.35
    for _ in range(200):
        rho_s = strang_splitting_step(rho_s, evals_H, evecs_H, alpha=alpha, dt=dt, factor_unitary=1.0 - alpha, renormalize=False)
        rho_r = rk4_step(rho_r, H_ic, alpha=alpha, dt=dt, renormalize=False)
        strang_tr_err.append(float(abs(np.real(np.trace(rho_s)) - 1.0)))
        rk4_tr_err.append(float(min(abs(np.real(np.trace(rho_r)) - 1.0), 1e12)))
        strang_min_eig.append(float(np.min(np.real(np.linalg.eigvalsh(rho_s)))))
        eigs_r = np.real(np.linalg.eigvalsh(rho_r)) if np.all(np.isfinite(rho_r)) else np.array([-1e6])
        rk4_min_eig.append(float(np.clip(np.min(eigs_r), -1e12, 1e12)))

    # Entropy, purity, and Dirichlet energy trajectories across horizon tau
    taus = np.linspace(0.0, 5.0, 26)
    dyn = {"taus": taus.tolist(), "alphas": {}}
    for a in (0.0, 0.15, 0.35, 0.70):
        vn_list, pur_list, coh_list, dir_q_list, dir_h_list = [], [], [], [], []
        p0 = en_ic / (np.sum(en_ic) + 1e-12)
        for tau in taus:
            rho_t = evolve_lindblad_quantum_walk(H_ic, L_ic, en_ic, z=z_ic, walk_time=float(tau), dt_steps=max(int(tau * 10), 1), alpha_dephase=a)
            _, met = extract_quantum_invariants(rho_t)
            vn_list.append(met["vn_entropy"])
            pur_list.append(met["purity"])
            coh_list.append(met["chiral_coherence"])
            # Dirichlet energy of site probs under real Laplacian vs classical heat
            p_t = np.real(np.diag(rho_t))
            p_heat = expm(-tau * np.real(L_ic)) @ p0
            p_heat = p_heat / (np.sum(p_heat) + 1e-12)
            dir_q_list.append(float(np.real(p_t @ np.real(L_ic) @ p_t)))
            dir_h_list.append(float(np.real(p_heat @ np.real(L_ic) @ p_heat)))
        dyn["alphas"][str(a)] = {"vn_entropy": vn_list, "purity": pur_list, "chiral_coherence": coh_list, "dirichlet_mldgd": dir_q_list, "dirichlet_heat": dir_h_list}

    # Magnetic-Laplacian spectrum across q in [0, 0.5]
    q_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    spec_by_q = {}
    for q in q_grid:
        Lq, _, _, _ = build_hydrodynamic_laplacian(X_sample_ictal, use_hydrodynamic=True, q_phase=q)
        spec_by_q[str(q)] = np.sort(np.real(np.linalg.eigvalsh(Lq))).tolist()

    return {
        "W_ictal": W_ic.tolist(), "W_interictal": W_in.tolist(),
        "L_q_ictal_imag": np.imag(L_ic).tolist(), "L_q_inter_imag": np.imag(L_in).tolist(),
        "spectrum_by_q": spec_by_q,
        "dynamics": dyn,
        "stability": {
            "dt": dt, "alpha": alpha, "steps": 200,
            "strang_max_tr_err": float(max(strang_tr_err)),
            "rk4_max_tr_err": float(max(rk4_tr_err)),
            "strang_min_eig": float(min(strang_min_eig)),
            "rk4_min_eig": float(min(rk4_min_eig)),
            "strang_tr_err": strang_tr_err,
            "rk4_tr_err": rk4_tr_err,
        },
    }


def run_stress_xai_adv(X, y, g):
    """Trains ML-DGD-Net & EEGNet on a patient-disjoint split of CHB-MIT (18 train / 6 test) and evaluates stress + XAI."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gkf = GroupKFold(n_splits=4)
    tr, te = next(gkf.split(X, y, g))
    print(f"  Stress/XAI split: train={len(tr)}, test={len(te)} (unseen patients)", flush=True)

    nf_tr, W_tr, T_tr = extract_multiband_graph_tensors(X[tr], sfreq=256.0)
    nf_te, W_te, T_te = extract_multiband_graph_tensors(X[te], sfreq=256.0)
    X_tr_s, X_te_s = standardize_epochs(X[tr]), standardize_epochs(X[te])

    def fit_model(model, xs_tr, y_tr, epochs=22):
        torch.manual_seed(42)
        model = model.to(dev)
        counts = np.bincount(y_tr, minlength=2).astype(np.float32)
        w = torch.tensor(counts.sum() / (counts * 2), device=dev)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        xt = [torch.tensor(a, dtype=torch.float32, device=dev) for a in xs_tr]
        yt = torch.tensor(y_tr, dtype=torch.long, device=dev)
        for _ in range(epochs):
            model.train()
            rp = torch.randperm(len(yt), device=dev)
            for s in range(0, len(rp), 256):
                idx = rp[s:s + 256]
                opt.zero_grad()
                loss_fn(model(*[a[idx] for a in xt]), yt[idx]).backward()
                opt.step()
        model.eval()
        return model

    def predict_probs(model, xs):
        xt = [torch.tensor(a, dtype=torch.float32, device=dev) for a in xs]
        with torch.no_grad():
            return F.softmax(model(*xt), dim=-1)[:, 1].cpu().numpy()

    mldgd = fit_model(MLDGDNet(nf_tr.shape[-1], 2, hidden=32, n_bands=4, n_layers=1, ablation_mode="full_mldgd"), (nf_tr, W_tr, T_tr), y[tr])
    eegnet = fit_model(EEGNet(X.shape[1], 2), (X_tr_s,), y[tr])

    # 1. SNR Sweep (-20 to +20 dB)
    snr_levels = [20, 10, 5, 0, -5, -10, -15, -20]
    snr_res = {"levels": snr_levels, "ML-DGD-Net": [], "EEGNet": []}
    for snr in snr_levels:
        Xn = inject_awgn_snr(X[te], float(snr))
        nf_n, W_n, T_n = extract_multiband_graph_tensors(Xn, sfreq=256.0)
        snr_res["ML-DGD-Net"].append(float(roc_auc_score(y[te], predict_probs(mldgd, (nf_n, W_n, T_n)))))
        snr_res["EEGNet"].append(float(roc_auc_score(y[te], predict_probs(eegnet, (standardize_epochs(Xn),)))))
    print(f"  SNR sweep done: ML-DGD @0dB={snr_res['ML-DGD-Net'][3]*100:.1f}%, EEGNet @0dB={snr_res['EEGNet'][3]*100:.1f}%", flush=True)

    # 2. Expanded Stress Pathologies
    pathologies = {}
    for p_name, fn in [
        ("Clean", lambda x: x),
        ("Pink 1/f (+5 dB)", lambda x: inject_pink_noise(x, 5.0)),
        ("Line Hum (50 Hz)", lambda x: inject_line_hum(x, 50.0, 256.0, 1.0)),
        ("Cauchy (p=2%)", lambda x: inject_cauchy_spikes(x, 0.02, 3.0)),
        ("Cauchy + MAD Clip", lambda x: robust_clip_epochs(inject_cauchy_spikes(x, 0.02, 3.0), 5.0)),
        ("Dropout (25%)", lambda x: inject_channel_dropout(x, 0.25)),
    ]:
        Xp = fn(X[te])
        nf_p, W_p, T_p = extract_multiband_graph_tensors(Xp, sfreq=256.0)
        pathologies[p_name] = {
            "ML-DGD-Net_auroc": float(roc_auc_score(y[te], predict_probs(mldgd, (nf_p, W_p, T_p)))),
            "EEGNet_auroc": float(roc_auc_score(y[te], predict_probs(eegnet, (standardize_epochs(Xp),)))),
        }
        print(f"  Pathology {p_name:20s} | ML-DGD={pathologies[p_name]['ML-DGD-Net_auroc']*100:5.2f}% | EEGNet={pathologies[p_name]['EEGNet_auroc']*100:5.2f}%", flush=True)

    # 3. Phase-Jitter & FGSM Adversarial Robustness
    jitter_levels = [0.0, 0.1, 0.25, 0.5, 0.8, 1.2]
    adv_res = {"jitter_levels": jitter_levels, "ML-DGD-Net_jitter": [], "EEGNet_jitter": []}
    for jl in jitter_levels:
        Xj = inject_phase_jitter(X[te], jitter_std=jl) if jl > 0 else X[te]
        nf_j, W_j, T_j = extract_multiband_graph_tensors(Xj, sfreq=256.0)
        adv_res["ML-DGD-Net_jitter"].append(float(roc_auc_score(y[te], predict_probs(mldgd, (nf_j, W_j, T_j)))))
        adv_res["EEGNet_jitter"].append(float(roc_auc_score(y[te], predict_probs(eegnet, (standardize_epochs(Xj),)))))

    # True FGSM attack on EEGNet input and ML-DGD-Net node features
    eps_list = [0.0, 0.05, 0.1, 0.2, 0.3]
    adv_res["fgsm_eps"] = eps_list
    adv_res["EEGNet_fgsm"] = []
    adv_res["ML-DGD-Net_fgsm"] = []
    yt_te = torch.tensor(y[te], dtype=torch.long, device=dev)
    for eps in eps_list:
        xe = torch.tensor(X_te_s, dtype=torch.float32, device=dev, requires_grad=True)
        loss = F.cross_entropy(eegnet(xe), yt_te)
        loss.backward()
        x_adv = (xe + eps * xe.grad.sign()).detach()
        with torch.no_grad():
            p_adv = F.softmax(eegnet(x_adv), dim=-1)[:, 1].cpu().numpy()
        adv_res["EEGNet_fgsm"].append(float(roc_auc_score(y[te], p_adv)))

        nfe = torch.tensor(nf_te, dtype=torch.float32, device=dev, requires_grad=True)
        Wt = torch.tensor(W_te, dtype=torch.float32, device=dev)
        Tt = torch.tensor(T_te, dtype=torch.float32, device=dev)
        loss2 = F.cross_entropy(mldgd(nfe, Wt, Tt), yt_te)
        loss2.backward()
        nf_adv = (nfe + eps * nfe.grad.sign()).detach()
        with torch.no_grad():
            p_adv2 = F.softmax(mldgd(nf_adv, Wt, Tt), dim=-1)[:, 1].cpu().numpy()
        adv_res["ML-DGD-Net_fgsm"].append(float(roc_auc_score(y[te], p_adv2)))

    # 4. QFIM Attribution Faithfulness (Deletion Curve vs Random) on 60 ictal test epochs
    ictal_idx = np.where(y[te] == 1)[0][:60]
    qfim_scores = []
    for idx_i in ictal_idx:
        L_i, en_i, _, z_i = build_hydrodynamic_laplacian(X[te[idx_i]], use_hydrodynamic=True, q_phase=0.25)
        H_i = build_hamiltonian(L_i, en_i, gamma_hop=1.2)
        rho_i = evolve_lindblad_quantum_walk(H_i, L_i, en_i, z=z_i, walk_time=1.0, dt_steps=10, alpha_dephase=0.25)
        qfim_scores.append(compute_channel_qfim_attribution(rho_i))
    qfim_mean = np.mean(qfim_scores, axis=0)
    k_fracs = [0, 2, 4, 6, 9, 12]
    del_qfim, del_rand = [], []
    rng = np.random.default_rng(42)
    for k in k_fracs:
        nf_dq = nf_te[ictal_idx].copy()
        nf_dr = nf_te[ictal_idx].copy()
        if k > 0:
            for j, qi in enumerate(qfim_scores):
                top_k = np.argsort(qi)[::-1][:k]
                rnd_k = rng.choice(X.shape[1], size=k, replace=False)
                nf_dq[j, top_k, :] = 0.0
                nf_dr[j, rnd_k, :] = 0.0
        del_qfim.append(float(np.mean(predict_probs(mldgd, (nf_dq, W_te[ictal_idx], T_te[ictal_idx])))))
        del_rand.append(float(np.mean(predict_probs(mldgd, (nf_dr, W_te[ictal_idx], T_te[ictal_idx])))))

    # 5. Real Bures Geodesic Recourse Trajectory (ictal -> interictal class prototype)
    rhos_tr = []
    for idx_i in np.where(y[tr] == 0)[0][:40]:
        Li, ei, _, zi = build_hydrodynamic_laplacian(X[tr[idx_i]], use_hydrodynamic=True, q_phase=0.25)
        Hi = build_hamiltonian(Li, ei, gamma_hop=1.2)
        rhos_tr.append(evolve_lindblad_quantum_walk(Hi, Li, ei, z=zi, walk_time=1.0, dt_steps=10, alpha_dephase=0.25))
    proto_inter = compute_class_prototypes(np.array(rhos_tr), np.zeros(len(rhos_tr), dtype=int))[0]
    L_q, e_q, _, z_q = build_hydrodynamic_laplacian(X[te[ictal_idx[0]]], use_hydrodynamic=True, q_phase=0.25)
    rho_q = evolve_lindblad_quantum_walk(build_hamiltonian(L_q, e_q, gamma_hop=1.2), L_q, e_q, z=z_q, walk_time=1.0, dt_steps=10, alpha_dephase=0.25)
    geo_path = compute_bures_geodesic_trajectory(rho_q, proto_inter, num_steps=15)
    geo_dists = [float(compute_bures_distance(r, proto_inter)) for r in geo_path]
    geo_ent = [float(extract_quantum_invariants(r)[1]["vn_entropy"]) for r in geo_path]

    return {
        "snr_sweep": snr_res,
        "pathologies": pathologies,
        "adversarial": adv_res,
        "qfim": {"mean_channel_attribution": qfim_mean.tolist(), "deletion_k": k_fracs, "deletion_qfim_prob": del_qfim, "deletion_random_prob": del_rand},
        "recourse": {"bures_dist_to_healthy": geo_dists, "vn_entropy": geo_ent},
    }


def run_scaling_benchmark():
    """Actual wall-clock scaling for M = 4, 18, 22, 32, 64, 128 comparing exact eigh vs Krylov-Lanczos."""
    rng = np.random.default_rng(42)
    M_list = [4, 18, 22, 32, 64, 128]
    res = {"M": M_list, "eigh_ms": [], "krylov_k12_ms": [], "krylov_rel_err": []}
    for M in M_list:
        A = rng.standard_normal((M, M)) + 1j * rng.standard_normal((M, M))
        H = 0.5 * (A + A.conj().T)
        v = rng.standard_normal(M) + 1j * rng.standard_normal(M)
        v /= np.linalg.norm(v)
        k_dim = min(12, M)

        # Time exact eigh
        t0 = time.perf_counter()
        for _ in range(10):
            ev, evec = np.linalg.eigh(H)
            exact = evec @ (np.exp(-1j * ev * 0.25) * (evec.conj().T @ v))
        res["eigh_ms"].append(float((time.perf_counter() - t0) * 100.0))

        # Time Krylov-Lanczos
        t0 = time.perf_counter()
        for _ in range(10):
            approx = krylov_matrix_exp_action(H, v, dt=0.25, k_dim=k_dim)
        res["krylov_k12_ms"].append(float((time.perf_counter() - t0) * 100.0))
        res["krylov_rel_err"].append(float(np.linalg.norm(exact - approx) / (np.linalg.norm(exact) + 1e-12)))
        print(f"  Scaling M={M:3d} | eigh={res['eigh_ms'][-1]:6.3f} ms | krylov(k={k_dim})={res['krylov_k12_ms'][-1]:6.3f} ms | err={res['krylov_rel_err'][-1]:.2e}", flush=True)
    return res


def main():
    print("=== Loading CHB-MIT (24 patients) for Phase 5 Stress/XAI/Dynamics ===", flush=True)
    cache_chb = REPO_ROOT / "data" / "cache" / "chbmit_mb.npz"
    if cache_chb.exists():
        dat = np.load(cache_chb)
        X, y, g = dat["X"], dat["y"], dat["g"]
        from hqgwn.data.loaders import CHBMIT_COMMON_CHANNELS
        meta = {"channels": CHBMIT_COMMON_CHANNELS}
    else:
        X, y, g, meta = load_chbmit_epilepsy()
    idx_ic = int(np.where(y == 1)[0][0])
    idx_in = int(np.where(y == 0)[0][0])
    dyn = run_integrator_stability_and_dynamics(X[idx_ic], X[idx_in])
    print(f"  Stability: Strang max|Tr-1|={dyn['stability']['strang_max_tr_err']:.2e}, RK4 max|Tr-1|={dyn['stability']['rk4_max_tr_err']:.2e}", flush=True)
    stress_xai = run_stress_xai_adv(X, y, g)
    scaling = run_scaling_benchmark()

    out = {"dynamics_and_stability": dyn, "stress_xai": stress_xai, "scaling": scaling, "chbmit_channels": meta["channels"]}
    txt = json.dumps(out, indent=2)
    (REPO_ROOT / "results" / "v3_stress_xai_scaling.json").write_text(txt)
    (REPO_ROOT / "Updated_significant" / "results" / "v3_stress_xai_scaling.json").write_text(txt)
    print("\nSaved results/v3_stress_xai_scaling.json")


if __name__ == "__main__":
    main()
