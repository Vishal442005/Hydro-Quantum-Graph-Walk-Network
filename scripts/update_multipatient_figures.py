"""
Generates updated publication-grade figures (300 DPI PNG + PDF) for:
  - fig1_system_architecture: Operator-First ML-DGD Architecture (clean white boxes, black text, large fonts, zero overlap)
  - fig6_multidomain_benchmarks: 5-Dataset x 8-Model Leak-Free Benchmark Comparison
  - fig7_ablation_comparison: 6-Variant Operator Ablation Suite (A1-A6) on CHB-MIT & RadioML
Outputs to both figures/ and Updated_significant/figures/.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [REPO_ROOT / "figures", REPO_ROOT / "Updated_significant" / "figures"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)


def save_fig(fig, base_name: str):
    for d in OUT_DIRS:
        fig.savefig(d / f"{base_name}.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(d / f"{base_name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {base_name}.png/.pdf")


def draw_fig1_architecture():
    fig, ax = plt.subplots(figsize=(15, 6.8), dpi=300)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(
        7.5, 6.4,
        "HQGWN: Magnetic-Laplacian Dissipative Graph Diffusion Architecture",
        ha="center", va="center", fontsize=16, fontweight="bold", color="black"
    )

    stages = [
        (0.4, 1.3, 2.5, 4.3, "Input Signal",
         "Multi-Channel\nTime Series\nX in R^(M x L)\n\nChannel Z-Score\n+ 4-Band FFT\nPower B in R^(M x 4)"),
        (3.4, 1.3, 3.0, 4.3, "Stage I: Operator",
         "Analytic Signal\nz_m = x_m + i H{x_m}\n\nPhase-Lag Flux:\nTheta_mn = arg(<z_m z_n*>)\n\nMagnetic Laplacian:\nL^(q) = I - D^(-1/2)\n  (W * e^(iq Theta)) D^(-1/2)"),
        (6.9, 1.3, 3.3, 4.3, "Stage II: Diffusion",
         "Dissipative Kernel:\nK^(q)(tau, alpha) =\n exp(-(alpha + i(1-alpha)) tau L^(q))\n\nCPTP Strang Splitting:\nTr(rho) = 1, rho >= 0\n\nDiffused Features:\nRe(K^(q) B), Im(K^(q) B)"),
        (10.7, 1.3, 3.8, 4.3, "Stage III: Readout",
         "Spectral & Bures Geometry:\n- Full Spectrum eig(L^(q))\n- Von Neumann Entropy S_VN\n- Purity & Chiral Coherence\n- Umegaki QKL D_QKL\n- Bures Distance d_Bures\n\nClassifier -> Class Prediction"),
    ]

    for x, y, w, h, title, body in stages:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor="white", edgecolor="black", linewidth=2.0
        )
        ax.add_patch(box)
        ax.plot([x + 0.08, x + w - 0.08], [y + h - 0.65, y + h - 0.65], color="black", lw=1.2)
        ax.text(x + w / 2, y + h - 0.33, title, ha="center", va="center", fontsize=13, fontweight="bold", color="black")
        ax.text(x + w / 2, y + (h - 0.65) / 2, body, ha="center", va="center", fontsize=10.5, color="black", linespacing=1.35)

    arrows = [(2.95, 3.45, 3.35, 3.45), (6.45, 3.45, 6.85, 3.45), (10.25, 3.45, 10.65, 3.45)]
    for x0, y0, x1, y1 in arrows:
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=20, lw=2.2, color="black")
        ax.add_patch(arr)

    ax.text(
        7.5, 0.55,
        "Theorem 1: Analytic CPTP Strang Splitting guarantees Tr(rho) = 1 and rho >= 0 without post-hoc renormalization | Inference Latency: 0.438 ms/sample (CHB-MIT)",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color="black"
    )
    save_fig(fig, "fig1_system_architecture")


def draw_fig6_benchmarks(bench_data: dict):
    datasets = list(bench_data.keys())
    models = ["HQGWN (ML-DGD)", "MagNet", "Dir-GNN", "SigMaNet", "ShallowConvNet", "ST-GCN", "Riemann-TSM", "Riemann-MDM"]
    colors = ["#1f4e79", "#2e75b6", "#5b9bd5", "#70ad47", "#ed7d31", "#a5a5a5", "#ffc000", "#7f6000"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), dpi=300)

    # Panel A: Accuracy across all 5 datasets
    ax = axes[0]
    x = np.arange(len(datasets))
    width = 0.095
    for idx, m in enumerate(models):
        vals = [bench_data[d]["models"].get(m, {}).get("acc_mean", 0.0) * 100 for d in datasets]
        offset = (idx - len(models) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=m, color=colors[idx], edgecolor="black", linewidth=0.6)
        if m == "HQGWN (ML-DGD)":
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold", rotation=90)

    short_names = [d.replace(" (24 Patients)", "\n(24 Pat.)").replace(" (9 Subjects)", "\n(9 Subj.)").replace(" (30 Subjects)", "\n(30 Subj.)").replace(" (11 Classes)", "\n(11 Cls.)") for d in datasets]
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=11.5, fontweight="bold")
    ax.set_title("(a) Leak-Free Patient/Subject-Disjoint Accuracy", fontsize=12.5, fontweight="bold")
    ax.set_ylim(0, 92)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: CHB-MIT (24 Patients) Detailed Acc / F1 / AUROC
    ax2 = axes[1]
    chb = bench_data["CHB-MIT (24 Patients)"]["models"]
    y_pos = np.arange(len(models))
    accs = [chb[m]["acc_mean"] * 100 for m in models]
    aurocs = [chb[m]["auroc_mean"] * 100 for m in models]
    h = 0.36
    ax2.barh(y_pos - h / 2, accs, h, label="Accuracy (%)", color="#1f4e79", edgecolor="black", lw=0.6)
    ax2.barh(y_pos + h / 2, aurocs, h, label="AUROC (%)", color="#ed7d31", edgecolor="black", lw=0.6)
    for i, (ac, au) in enumerate(zip(accs, aurocs)):
        ax2.text(ac + 0.8, i - h / 2, f"{ac:.1f}%", va="center", fontsize=8.5, fontweight="bold")
        ax2.text(au + 0.8, i + h / 2, f"{au:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(models, fontsize=10, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Score (%)", fontsize=11.5, fontweight="bold")
    ax2.set_title("(b) CHB-MIT (24 Patients): Accuracy vs AUROC", fontsize=12.5, fontweight="bold")
    ax2.set_xlim(0, 102)
    ax2.legend(loc="lower right", fontsize=9.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    save_fig(fig, "fig6_multidomain_benchmarks")


def draw_fig7_ablations(abl_data: dict):
    ds_list = ["CHB-MIT (24 Patients)", "RadioML 2016.10a (11 Classes)"]
    variants = [
        "A1: Pearson + Markov",
        "A2: Real Shear + Heat Diff",
        "A3: Unitary Walk (alpha=0)",
        "A4: Real Lap + Lindblad",
        "A5: MagLap + Diag Probs",
        "A6: Full ML-DGD (q>0, alpha>0, Bures)",
    ]
    short_v = ["A1\nPearson", "A2\nReal Heat", "A3\nUnitary", "A4\nReal+Lind", "A5\nDiagOnly", "A6\nFull ML-DGD"]
    colors = ["#a5a5a5", "#7f7f7f", "#5b9bd5", "#2e75b6", "#ed7d31", "#1f4e79"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    for ax, ds in zip(axes, ds_list):
        info = abl_data[ds]
        accs = [info[v]["acc_mean"] * 100 for v in variants]
        stds = [info[v]["acc_std"] * 100 for v in variants]
        bars = ax.bar(np.arange(len(variants)), accs, yerr=stds, capsize=4, color=colors, edgecolor="black", lw=0.8)
        for b, val in zip(bars, accs):
            ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(np.arange(len(variants)))
        ax.set_xticklabels(short_v, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
        ax.set_title(f"Ablations: {ds}", fontsize=12, fontweight="bold")
        ax.set_ylim(min(accs) - 8, max(accs) + 10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    save_fig(fig, "fig7_ablation_comparison")


def main():
    bench = json.loads((REPO_ROOT / "results" / "multipatient_benchmarks.json").read_text())
    abl = json.loads((REPO_ROOT / "results" / "ablation_multipatient.json").read_text())
    draw_fig1_architecture()
    draw_fig6_benchmarks(bench)
    draw_fig7_ablations(abl)


if __name__ == "__main__":
    main()
