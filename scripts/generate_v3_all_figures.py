"""
Generates ALL 14 Publication-Grade Figures (300 DPI PNG + Vector PDF) strictly
from verified v3 experimental JSONs:
  - results/phase1_hypothesis_results.json
  - results/v3_benchmarks.json
  - results/v3_stats.json
  - results/v3_chbmit_continuous.json
  - results/v3_cross_hospital.json
  - results/v3_stress_xai_scaling.json

Visual design principles:
  - Architecture & flowcharts: clean WHITE unshaded main boxes, crisp BLACK text, large fonts,
    embedded mini visual plots (waveform, graph, matrix, trajectory), zero overlap/overflow.
  - All quantitative plots: colorblind-safe Okabe-Ito/publication palette, >= 9.5 pt labels,
    tight_layout/constrained_layout, 300 DPI PNG + PDF saved to figures/ and Updated_significant/figures/.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "results"
OUT_DIRS = [REPO_ROOT / "figures", REPO_ROOT / "Updated_significant" / "figures"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
})


def save_fig(fig, base_name: str):
    for d in OUT_DIRS:
        fig.savefig(d / f"{base_name}.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(d / f"{base_name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [FIG] Saved {base_name}.png/.pdf", flush=True)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(16.5, 7.6), dpi=300)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    ax.text(
        8.25, 7.15,
        "ML-DGD-Net / HQGWN: Magnetic-Laplacian Dissipative Graph Diffusion Architecture",
        ha="center", va="center", fontsize=17, fontweight="bold", color="black"
    )

    boxes = [
        (0.35, 1.35, 3.25, 5.15, "1. Multi-Channel Input",
         "X in R^(M x L)\n(EEG / ECoG / RF I-Q)\n\n• Channel z-score norm\n• Bandpass 4-band split\n• Node stats & log-power\n  H^(0) in R^(M x F)"),
        (4.15, 1.35, 3.65, 5.15, "2. Magnetic Laplacian L^(q)",
         "Analytic Signal:\nz_m(t) = x_m(t) + i H{x_m}\n\nPhase-Lag Flux (skew):\nTheta_mn = arg(<z_m z_n*>)\n\nHermitian Operator:\nL^(q) = I - D^(-1/2)\n  (W * exp(i q Theta)) D^(-1/2)"),
        (8.35, 1.35, 3.75, 5.15, "3. Dissipative Diffusion",
         "Learnable (q, alpha, tau)\nComplex Kernel:\nK^(q) = exp(-(alpha + i(1-alpha))\n         * tau * L^(q))\n\n• Taylor-5 exact-grad prop.\n• CPTP Strang-split rho(tau):\n  Tr(rho) = 1,  rho >= 0"),
        (12.65, 1.35, 3.50, 5.15, "4. Gated Readout",
         "• Mean + Std Node Pooling\n• Skew-Symmetric Curl:\n  C_ab = h_a^T Im(K^(q)) h_b\n• Learnable Band Gate g_b\n• Spectral Entropy, Purity,\n  Umegaki QKL & Bures d_B\n\n-> Class Probability"),
    ]

    for x, y, w, h, title, body in boxes:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor="white", edgecolor="black", linewidth=2.3
        )
        ax.add_patch(box)
        ax.plot([x + 0.05, x + w - 0.05], [y + h - 0.72, y + h - 0.72], color="black", lw=1.6)
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", fontsize=11.6, fontweight="bold", color="black")
        ax.text(x + w / 2, y + (h - 0.72) / 2 + 0.52, body, ha="center", va="center", fontsize=11.0, color="black", linespacing=1.35)

    # Embedded crisp visual icons inside the bottom of each white box
    # Box 1: mini waveform
    t = np.linspace(0, 2 * np.pi, 60)
    for k, off in enumerate((2.05, 1.75)):
        ax.plot(0.75 + t * 0.39, off + 0.11 * np.sin(2.5 * t + k * 0.9), color="black", lw=1.5)
    # Box 2: mini directed ring graph
    cx, cy, r = 5.98, 2.02, 0.44
    pts = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    for i in range(6):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 6]
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.2, color="black", shrinkA=5, shrinkB=5))
        ax.add_patch(Circle((x0, y0), 0.07, facecolor="white", edgecolor="black", lw=1.4, zorder=4))
    # Box 3: mini damped oscillation curve
    tx = np.linspace(0, 2.6, 80)
    ax.plot(8.92 + tx, 1.98 + 0.35 * np.exp(-0.9 * tx) * np.cos(5.0 * tx), color="black", lw=1.7)
    ax.plot([8.92, 11.52], [1.98, 1.98], color="black", lw=0.8, ls="--")
    # Box 4: mini bar readout
    for bi, bh in enumerate((0.28, 0.55, 0.18, 0.42)):
        ax.add_patch(plt.Rectangle((13.35 + bi * 0.55, 1.72), 0.36, bh, facecolor="white", edgecolor="black", lw=1.5))

    # Arrows between boxes
    for x0, x1 in ((3.68, 4.07), (7.88, 8.27), (12.18, 12.57)):
        ax.add_patch(FancyArrowPatch((x0, 3.9), (x1, 3.9), arrowstyle="-|>", mutation_scale=22, lw=2.4, color="black"))

    # Bottom banner (clean white box, black border & text)
    banner = FancyBboxPatch((0.35, 0.25), 15.80, 0.78, boxstyle="round,pad=0.05,rounding_size=0.12",
                            facecolor="white", edgecolor="black", linewidth=1.6)
    ax.add_patch(banner)
    ax.text(
        8.25, 0.64,
        "Theorem 1: Analytic CPTP Strang Splitting preserves Tr(rho) = 1 & rho >= 0\nProposition 2: Magnetic-Curl C_ab flips sign under Theta -> -Theta and vanishes at q = 0",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color="black", linespacing=1.35
    )
    save_fig(fig, "fig1_system_architecture")


def fig2_adjacency(stress_data: dict):
    d = stress_data["dynamics_and_stability"]
    W_ic = np.array(d["W_ictal"])
    W_in = np.array(d["W_interictal"])
    Lim_ic = np.array(d["L_q_ictal_imag"])
    Lim_in = np.array(d["L_q_inter_imag"])

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=300)
    specs = [
        (axes[0, 0], W_in, "CHB-MIT Interictal: Edge Weight W", "viridis", (0, None)),
        (axes[0, 1], W_ic, "CHB-MIT Ictal: Edge Weight W", "viridis", (0, None)),
        (axes[1, 0], Lim_in, "Interictal: Im(L^(q)) Phase-Lag Flux", "RdBu_r", (-0.08, 0.08)),
        (axes[1, 1], Lim_ic, "Ictal: Im(L^(q)) Phase-Lag Flux", "RdBu_r", (-0.08, 0.08)),
    ]
    for ax, mat, title, cmap, (vmin, vmax) in specs:
        if vmax is None:
            vmax = float(np.max([W_ic.max(), W_in.max()]))
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("Channel Index")
        ax.set_ylabel("Channel Index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Real CHB-MIT Bipolar EEG: Symmetric Magnitude vs Skew-Symmetric Magnetic Flux", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig2_hydrodynamic_adjacency")


def fig3_spectrum(stress_data: dict):
    spec = stress_data["dynamics_and_stability"]["spectrum_by_q"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    colors = plt.cm.viridis(np.linspace(0.05, 0.92, len(spec)))
    for (q_str, eigs), c in zip(spec.items(), colors):
        axes[0].plot(range(len(eigs)), eigs, marker="o", ms=4, lw=1.8, color=c, label=f"q = {q_str}")
    axes[0].set_title("(a) Sorted Real Eigenvalues of Hermitian L^(q)")
    axes[0].set_xlabel("Eigenvalue Index k")
    axes[0].set_ylabel("Eigenvalue lambda_k^(q)")
    axes[0].legend(ncol=2)
    axes[0].grid(alpha=0.35, ls="--")

    # Panel B: Spectral gap (lambda_1) and spectral radius vs q
    qs = [float(q) for q in spec.keys()]
    gaps = [spec[q][0] for q in spec.keys()]
    l1s = [spec[q][1] for q in spec.keys()]
    rads = [spec[q][-1] for q in spec.keys()]
    axes[1].plot(qs, gaps, "-o", lw=2, label="lambda_0 (gauge-broken floor)")
    axes[1].plot(qs, l1s, "-s", lw=2, label="lambda_1 (algebraic connectivity)")
    axes[1].plot(qs, rads, "-^", lw=2, label="lambda_max (spectral radius)")
    axes[1].set_title("(b) Spectral Dispersion Under Magnetic Flux q")
    axes[1].set_xlabel("Magnetic Flux Parameter q")
    axes[1].set_ylabel("Eigenvalue")
    axes[1].legend()
    axes[1].grid(alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig3_liouvillian_spectrum")


def fig4_dynamics(stress_data: dict):
    dyn = stress_data["dynamics_and_stability"]["dynamics"]
    taus = dyn["taus"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=300)
    colors = {"0.0": "#1f77b4", "0.15": "#2ca02c", "0.35": "#ff7f0e", "0.7": "#d62728"}
    for a_str, vals in dyn["alphas"].items():
        c = colors.get(a_str, "black")
        axes[0].plot(taus, vals["vn_entropy"], lw=2.1, color=c, label=f"alpha = {a_str}")
        axes[1].plot(taus, vals["purity"], lw=2.1, color=c, label=f"alpha = {a_str}")
        axes[2].plot(taus, vals["chiral_coherence"], lw=2.1, color=c, label=f"alpha = {a_str}")
    axes[0].set_title("(a) Von Neumann Entropy S_VN(tau)")
    axes[0].set_ylabel("S_VN (nats)")
    axes[1].set_title("(b) Quantum Purity Tr(rho^2)")
    axes[1].set_ylabel("Purity")
    axes[2].set_title("(c) Chiral Imaginary Coherence")
    axes[2].set_ylabel("Sum |Im(rho_mn)|")
    for ax in axes:
        ax.set_xlabel("Diffusion Horizon tau")
        ax.grid(alpha=0.35, ls="--")
        ax.legend()
    fig.tight_layout()
    save_fig(fig, "fig4_entropy_purity_dynamics")


def fig5_stability(stress_data: dict):
    st = stress_data["dynamics_and_stability"]["stability"]
    steps = np.arange(1, st["steps"] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    axes[0].semilogy(steps, np.maximum(st["strang_tr_err"], 1e-16), lw=2.2, color="#1f4e79", label="Strang Splitting (renormalize=False)")
    axes[0].semilogy(steps, np.maximum(st["rk4_tr_err"], 1e-16), lw=2.2, color="#d62728", ls="--", label="RK4 (renormalize=False)")
    axes[0].set_title(f"(a) Unnormalized Trace Drift |Tr(rho) - 1| (dt={st['dt']})")
    axes[0].set_xlabel("Integration Step")
    axes[0].set_ylabel("|Tr(rho) - 1| (log scale)")
    axes[0].legend()
    axes[0].grid(alpha=0.35, ls="--")

    # Summary bar of worst-case violations
    labels = ["Strang\nmax|Tr-1|", "RK4\nmax|Tr-1|", "Strang\nmax(0,-lambda_min)", "RK4\nmax(0,-lambda_min)"]
    vals = [
        max(st["strang_max_tr_err"], 1e-16),
        max(st["rk4_max_tr_err"], 1e-16),
        max(-st["strang_min_eig"], 1e-16),
        max(-st["rk4_min_eig"], 1e-16),
    ]
    bars = axes[1].bar(labels, vals, color=["#1f4e79", "#d62728", "#2e75b6", "#ff7f0e"], edgecolor="black", lw=0.8)
    axes[1].set_yscale("log")
    axes[1].set_title("(b) Worst-Case CPTP Violations Over 200 Steps")
    axes[1].set_ylabel("Violation Magnitude (log scale)")
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v * 1.6, f"{v:.1e}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig5_strang_trace_stability")


def fig6_benchmarks(bench: dict):
    ds_keys = list(bench.keys())
    n_ds = len(ds_keys)
    ncols = min(3, n_ds)
    nrows = int(np.ceil(n_ds / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.6 * nrows), dpi=300)
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, ds in zip(axes_flat, ds_keys):
        models = bench[ds]["models"]
        names = list(models.keys())
        # Sort descending by mean accuracy
        names.sort(key=lambda m: models[m]["acc_mean"], reverse=True)
        accs = [models[m]["acc_mean"] * 100 for m in names]
        stds = [models[m]["acc_std"] * 100 for m in names]
        colors = ["#1f4e79" if "ML-DGD" in m or "HQGWN" in m else "#8c9eb0" for m in names]
        y_pos = np.arange(len(names))
        ax.barh(y_pos, accs, xerr=stds, capsize=3, color=colors, edgecolor="black", lw=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlabel("Accuracy (%)")
        ax.set_title(ds, fontsize=10.5, fontweight="bold")
        for i, v in enumerate(accs):
            ax.text(v + stds[i] + 0.6, i, f"{v:.1f}%", va="center", fontsize=7.5, fontweight="bold")
        ax.set_xlim(0, min(105, max(accs) + max(stds) + 14))
        ax.grid(axis="x", alpha=0.35, ls="--")

    for ax in axes_flat[len(ds_keys):]:
        ax.axis("off")

    fig.suptitle("v3 Leak-Free Multi-Patient & Multi-Domain Benchmarks (Tuned GPU Baselines)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig6_multidomain_benchmarks")


def fig7_phase1_ablations(phase1: dict):
    chiral = phase1["chiral_traveling_wave"]
    chb = phase1["chbmit_multiband_unconfounded"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)

    # Panel A: Synthetic Chiral Traveling-Wave Proof
    snrs = list(chiral.keys())
    m_keys = ["A1: Pearson+Heat", "A2: Real Heat (q=0,a=1)", "A4: Real Diss (q=0,a>0)", "Riemann-TSM", "A3: Unitary (q>0,a=0)", "A6: Full ML-DGD-Net (q>0,a>0)"]
    short_m = ["A1\nPearson", "A2\nRealHeat", "A4\nRealDiss", "Riemann\nTSM", "A3\nUnitary", "A6\nML-DGD"]
    x = np.arange(len(snrs))
    w = 0.13
    pal = ["#b0b0b0", "#8c8c8c", "#666666", "#d9a036", "#5b9bd5", "#1f4e79"]
    for i, (mk, sm) in enumerate(zip(m_keys, short_m)):
        vals = [chiral[s][mk]["acc_mean"] * 100 for s in snrs]
        axes[0].bar(x + (i - 2.5) * w, vals, w, label=sm.replace("\n", " "), color=pal[i], edgecolor="black", lw=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace("SNR_", "SNR ").replace("dB", " dB") for s in snrs], fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 118)
    axes[0].axhline(50, color="red", ls="--", lw=1.0, alpha=0.6)
    axes[0].set_title("(a) Controlled Chiral Traveling-Wave Proof")
    axes[0].legend(fontsize=8, ncol=2, loc="upper left")
    axes[0].grid(axis="y", alpha=0.35, ls="--")

    # Panel B: Unconfounded 4-Band CHB-MIT (42,430 identical params)
    keys_b = [k for k in chb.keys() if k != "stats"]
    short_b = [k.split(":")[0] for k in keys_b]
    aurocs = [chb[k]["auroc_mean"] * 100 for k in keys_b]
    accs = [chb[k]["acc_mean"] * 100 for k in keys_b]
    xb = np.arange(len(keys_b))
    axes[1].bar(xb - 0.19, accs, 0.36, label="Accuracy (%)", color="#5b9bd5", edgecolor="black", lw=0.7)
    axes[1].bar(xb + 0.19, aurocs, 0.36, label="AUROC (%)", color="#1f4e79", edgecolor="black", lw=0.7)
    for i, (ac, au) in enumerate(zip(accs, aurocs)):
        axes[1].text(i - 0.19, ac + 0.5, f"{ac:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        axes[1].text(i + 0.19, au + 0.5, f"{au:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(short_b, fontweight="bold")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_ylim(60, 88)
    axes[1].set_title("(b) Unconfounded CHB-MIT 4-Band Ablation (42.4k params each)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig7_ablation_comparison")


def fig8_snr_curves(stress_data: dict, bench: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)
    sw = stress_data["stress_xai"]["snr_sweep"]
    axes[0].plot(sw["levels"], np.array(sw["ML-DGD-Net"]) * 100, "-o", lw=2.3, color="#1f4e79", label="ML-DGD-Net")
    axes[0].plot(sw["levels"], np.array(sw["EEGNet"]) * 100, "-s", lw=2.3, color="#d62728", ls="--", label="EEGNet")
    axes[0].set_title("(a) CHB-MIT AWGN SNR Stress Curve")
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Unseen-Patient AUROC (%)")
    axes[0].legend()
    axes[0].grid(alpha=0.35, ls="--")

    rml = bench.get("RadioML 2016.10a (11 Classes)", {})
    per_snr = rml.get("per_snr_acc", {})
    if per_snr:
        snrs = [int(k) for k in rml["meta"]["snrs"]]
        for m, acc_map in per_snr.items():
            vals = [acc_map[str(s)] * 100 for s in snrs]
            lw = 2.5 if "ML-DGD" in m else 1.5
            axes[1].plot(snrs, vals, marker="o", ms=3.5, lw=lw, label=m)
    axes[1].set_title("(b) Real RadioML 2016.10a Accuracy vs SNR")
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("11-Class Accuracy (%)")
    axes[1].legend(fontsize=7.5, ncol=2)
    axes[1].grid(alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig8_snr_robustness_curve")


def fig9_dirichlet(stress_data: dict):
    dyn = stress_data["dynamics_and_stability"]["dynamics"]
    taus = dyn["taus"]
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=300)
    for a_str, style in [("0.0", "-"), ("0.15", "-."), ("0.35", ":")]:
        ax.plot(taus, dyn["alphas"][a_str]["dirichlet_mldgd"], lw=2.2, ls=style, label=f"ML-DGD (alpha={a_str})")
    ax.plot(taus, dyn["alphas"]["0.15"]["dirichlet_heat"], lw=2.4, color="#d62728", ls="--", label="Classical Heat exp(-tau L)")
    ax.set_title("Dirichlet Energy Stability vs Diffusion Horizon (CHB-MIT Real Graph)")
    ax.set_xlabel("Diffusion Horizon tau")
    ax.set_ylabel("Dirichlet Energy p^T Re(L) p")
    ax.legend()
    ax.grid(alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig9_dirichlet_oversmoothing")


def fig10_manifold_recourse(stress_data: dict):
    rec = stress_data["stress_xai"]["recourse"]
    s_vals = np.linspace(0, 1, len(rec["bures_dist_to_healthy"]))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=300)
    axes[0].plot(s_vals, rec["bures_dist_to_healthy"], "-o", lw=2.3, color="#1f4e79")
    axes[0].set_title("(a) Bures Geodesic Distance: Ictal -> Interictal")
    axes[0].set_xlabel("Geodesic Parameter s in [0, 1]")
    axes[0].set_ylabel("d_Bures(rho(s), proto_inter)")
    axes[0].grid(alpha=0.35, ls="--")

    axes[1].plot(s_vals, rec["vn_entropy"], "-s", lw=2.3, color="#2ca02c")
    axes[1].set_title("(b) Von Neumann Entropy Along Geodesic")
    axes[1].set_xlabel("Geodesic Parameter s in [0, 1]")
    axes[1].set_ylabel("S_VN(rho(s))")
    axes[1].grid(alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig10_latent_manifold_geometry")


def fig11_stress_pathologies(stress_data: dict):
    pats = stress_data["stress_xai"]["pathologies"]
    names = list(pats.keys())
    ml_v = [pats[k]["ML-DGD-Net_auroc"] * 100 for k in names]
    ee_v = [pats[k]["EEGNet_auroc"] * 100 for k in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=300)
    ax.bar(x - 0.19, ml_v, 0.36, label="ML-DGD-Net", color="#1f4e79", edgecolor="black", lw=0.7)
    ax.bar(x + 0.19, ee_v, 0.36, label="EEGNet", color="#d62728", edgecolor="black", lw=0.7)
    for i, (m, e) in enumerate(zip(ml_v, ee_v)):
        ax.text(i - 0.19, m + 0.8, f"{m:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.text(i + 0.19, e + 0.8, f"{e:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontweight="bold")
    ax.set_ylabel("Unseen-Patient AUROC (%)")
    ax.set_ylim(30, 96)
    ax.set_title("CHB-MIT Real Noise Pathologies & Artifacts (Unseen Patients)")
    ax.legend()
    ax.grid(axis="y", alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig11_expanded_stress_conditions")


def fig12_qfim(stress_data: dict):
    qf = stress_data["stress_xai"]["qfim"]
    chs = stress_data["chbmit_channels"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)
    attr = np.array(qf["mean_channel_attribution"])
    order = np.argsort(attr)[::-1]
    axes[0].bar(range(len(attr)), attr[order], color="#1f4e79", edgecolor="black", lw=0.6)
    axes[0].set_xticks(range(len(attr)))
    axes[0].set_xticklabels([chs[i] for i in order], rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("Normalized QFIM Sensitivity")
    axes[0].set_title("(a) Mean Ictal Channel QFIM Attribution (CHB-MIT)")
    axes[0].grid(axis="y", alpha=0.35, ls="--")

    ks = qf["deletion_k"]
    axes[1].plot(ks, qf["deletion_qfim_prob"], "-o", lw=2.3, color="#1f4e79", label="Top-k QFIM Deletion")
    axes[1].plot(ks, qf["deletion_random_prob"], "-s", lw=2.3, color="#8c8c8c", ls="--", label="Random-k Deletion")
    axes[1].set_xlabel("Number of Deleted Channels k")
    axes[1].set_ylabel("Mean Predicted Ictal Probability")
    axes[1].set_title("(b) QFIM Deletion Faithfulness Curve")
    axes[1].legend()
    axes[1].grid(alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig12_qfim_attribution")


def fig13_adversarial(stress_data: dict):
    adv = stress_data["stress_xai"]["adversarial"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    axes[0].plot(adv["jitter_levels"], np.array(adv["ML-DGD-Net_jitter"]) * 100, "-o", lw=2.3, color="#1f4e79", label="ML-DGD-Net")
    axes[0].plot(adv["jitter_levels"], np.array(adv["EEGNet_jitter"]) * 100, "-s", lw=2.3, color="#d62728", ls="--", label="EEGNet")
    axes[0].set_xlabel("Phase Jitter Std (radians)")
    axes[0].set_ylabel("Unseen-Patient AUROC (%)")
    axes[0].set_title("(a) Phase-Jitter Robustness (CHB-MIT)")
    axes[0].legend()
    axes[0].grid(alpha=0.35, ls="--")

    axes[1].plot(adv["fgsm_eps"], np.array(adv["ML-DGD-Net_fgsm"]) * 100, "-o", lw=2.3, color="#1f4e79", label="ML-DGD-Net (node-feat FGSM)")
    axes[1].plot(adv["fgsm_eps"], np.array(adv["EEGNet_fgsm"]) * 100, "-s", lw=2.3, color="#d62728", ls="--", label="EEGNet (waveform FGSM)")
    axes[1].set_xlabel("FGSM Perturbation Budget epsilon")
    axes[1].set_ylabel("Unseen-Patient AUROC (%)")
    axes[1].set_title("(b) Gradient-Based FGSM Attack Curve")
    axes[1].legend()
    axes[1].grid(alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig13_adversarial_security")


def fig14_synthesis_and_scaling(stats: dict, stress_data: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=300)

    # Panel A: Average Ranks Across Datasets (Friedman-style summary)
    rank_accum = {}
    for ds_name, info in stats.items():
        for m, rk in info.get("avg_ranks", {}).items():
            rank_accum.setdefault(m, []).append(rk)
    if rank_accum:
        items = sorted([(m, float(np.mean(v))) for m, v in rank_accum.items()], key=lambda kv: kv[1])
        names = [kv[0] for kv in items]
        rks = [kv[1] for kv in items]
        colors = ["#1f4e79" if "ML-DGD" in m or "HQGWN" in m else "#8c9eb0" for m in names]
        y_pos = np.arange(len(names))
        axes[0].barh(y_pos, rks, color=colors, edgecolor="black", lw=0.7)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(names, fontsize=8.8)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Mean Friedman Rank (Lower = Better)")
        axes[0].set_title("(a) Mean Rank Across All v3 Datasets")
        for i, v in enumerate(rks):
            axes[0].text(v + 0.12, i, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")
        axes[0].grid(axis="x", alpha=0.35, ls="--")

    # Panel B: Actual Wall-Clock Scaling eigh vs Krylov (M=4..128)
    sc = stress_data["scaling"]
    axes[1].loglog(sc["M"], sc["eigh_ms"], "-o", lw=2.3, color="#d62728", label="Exact eigh O(M^3)")
    axes[1].loglog(sc["M"], sc["krylov_k12_ms"], "-s", lw=2.3, color="#1f4e79", label="Krylov-Lanczos (k=12)")
    axes[1].set_xlabel("Number of Sensor Channels M (log)")
    axes[1].set_ylabel("Measured Time per Matrix (ms, log)")
    axes[1].set_title("(b) Measured Scaling: Exact eigh vs Krylov-Lanczos")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.35, ls="--")
    fig.tight_layout()
    save_fig(fig, "fig14_pairwise_winrate_synthesis")


def main():
    phase1 = json.loads((RES_DIR / "phase1_hypothesis_results.json").read_text())
    bench = json.loads((RES_DIR / "v3_benchmarks.json").read_text())
    stats = json.loads((RES_DIR / "v3_stats.json").read_text())
    stress = json.loads((RES_DIR / "v3_stress_xai_scaling.json").read_text())

    fig1_architecture()
    fig2_adjacency(stress)
    fig3_spectrum(stress)
    fig4_dynamics(stress)
    fig5_stability(stress)
    fig6_benchmarks(bench)
    fig7_phase1_ablations(phase1)
    fig8_snr_curves(stress, bench)
    fig9_dirichlet(stress)
    fig10_manifold_recourse(stress)
    fig11_stress_pathologies(stress)
    fig12_qfim(stress)
    fig13_adversarial(stress)
    fig14_synthesis_and_scaling(stats, stress)
    print("\nAll 14 v3 figures generated cleanly!")


if __name__ == "__main__":
    main()
