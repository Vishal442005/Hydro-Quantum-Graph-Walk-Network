"""
Fast, Crash-Proof, Incrementally-Saved v3.0 Master Benchmark Runner.
Uses cached features, saves JSON after EVERY model, and runs cleanly on RTX 2050.
Produces:
  - results/v3_benchmarks.json
  - results/v3_stats.json
  - results/v3_chbmit_continuous.json
  - results/v3_cross_hospital.json
"""

import gc
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import GroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from hqgwn.data import (
    load_chbmit_epilepsy,
    load_bnci_motor_imagery,
    load_eegbci_motor_imagery,
    load_radioml_2016,
)
from hqgwn.data.preprocessing import (
    euclidean_alignment,
    load_siena_epilepsy_sliced,
)
from hqgwn.models.torch_mldgd import MLDGDNet, extract_multiband_graph_tensors
from hqgwn.models.classifier import MagneticLaplacianDiffusionClassifier
from experiments.baselines.neural_and_riemannian import (
    RiemannianMDMBaseline,
    RiemannianTSMBaseline,
    _MagNet,
    _DirGNN,
    _SigMaNet,
    _STGCN,
)
from experiments.baselines.sota_suite import (
    FilterBankRiemannTSM,
    CSPLDABaseline,
    EEGNet,
    FullShallowConvNet,
    ResNet1DRF,
    MCLDNN,
    standardize_epochs,
    compute_full_metrics,
    train_eval_torch_fair,
)
from experiments.run_v3_benchmarks import (
    save_json,
    agg_metrics,
    prepare_graph_tensors_from_mb,
    compute_stats_report,
    eval_chbmit_continuous_fpr,
    eval_cross_hospital_transfer,
    eval_radioml_full,
)

RESULTS_DIR = REPO_ROOT / "results"
CACHE_DIR = REPO_ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_json_or_empty(name: str) -> dict:
    p = RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


def run_eeg_fast(v3_bench: dict, name: str, X, y, g, sfreq: float, n_classes: int = 2, n_splits: int = 6, epochs: int = 22, use_ea: bool = False):
    print(f"\n================ {name} ================", flush=True)
    if use_ea:
        X = euclidean_alignment(X, g)
    Xs = standardize_epochs(X)
    n_ch = X.shape[1]

    cache_key = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_").replace("-", "_")
    cfile = CACHE_DIR / f"{cache_key}.npz"
    if cfile.exists():
        d = np.load(cfile)
        nf, W_mb, T_mb = d["nf"], d["W_mb"], d["T_mb"]
        print(f"  Loaded cache {cfile.name}: X={X.shape}, nf={nf.shape}", flush=True)
    elif "CHB-MIT" in name and (CACHE_DIR / "chbmit_mb.npz").exists():
        d = np.load(CACHE_DIR / "chbmit_mb.npz")
        nf, W_mb, T_mb = d["nf"], d["W_mb"], d["T_mb"]
        print(f"  Loaded chbmit_mb.npz: X={X.shape}, nf={nf.shape}", flush=True)
    else:
        t0 = time.time()
        nf, W_mb, T_mb = extract_multiband_graph_tensors(X, sfreq=sfreq)
        np.savez_compressed(cfile, nf=nf, W_mb=W_mb, T_mb=T_mb)
        print(f"  Extracted & cached {cfile.name} in {time.time()-t0:.1f}s", flush=True)

    nf_t, Lre_t, Lim_t, Lsig_t, Ain_t, Aout_t, Wnorm_t = prepare_graph_tensors_from_mb(nf, W_mb, T_mb, Xs=Xs)
    Wmb_t = torch.tensor(W_mb, dtype=torch.float32)
    Tmb_t = torch.tensor(T_mb, dtype=torch.float32)
    X_t = torch.tensor(Xs, dtype=torch.float32)

    n_splits_eff = min(n_splits, len(np.unique(g)))
    gkf = GroupKFold(n_splits=n_splits_eff)
    splits = [(tr, te) for tr, te in gkf.split(X, y, g) if len(np.unique(y[tr])) == n_classes and len(np.unique(y[te])) >= 2]

    ds_out = v3_bench.get(name, {
        "meta": {"n_samples": int(len(X)), "n_channels": int(n_ch), "n_timepoints": int(X.shape[2]),
                 "n_groups": int(len(np.unique(g))), "n_classes": int(n_classes), "n_folds": len(splits), "eucl_align": use_ea},
        "models": {},
    })
    ds_out["meta"]["n_folds"] = len(splits)

    models_spec = [
        ("ML-DGD-Net (Multi-Band)", "torch", lambda: MLDGDNet(nf.shape[-1], n_classes, hidden=32, n_bands=4, n_layers=1, ablation_mode="full_mldgd"), (nf_t, Wmb_t, Tmb_t)),
        ("ML-DGD-Net (q=0, Diss)", "torch", lambda: MLDGDNet(nf.shape[-1], n_classes, hidden=32, n_bands=4, n_layers=1, ablation_mode="real_diss"), (nf_t, Wmb_t, Tmb_t)),
        ("MagNet", "torch", lambda: _MagNet(n_ch, nf.shape[-1], n_classes, hidden=32), (nf_t, Lre_t, Lim_t)),
        ("Dir-GNN", "torch", lambda: _DirGNN(nf.shape[-1], n_classes, hidden=32), (nf_t, Ain_t, Aout_t)),
        ("SigMaNet", "torch", lambda: _SigMaNet(nf.shape[-1], n_classes, hidden=32), (nf_t, Lsig_t, Lim_t)),
        ("ST-GCN", "torch", lambda: _STGCN(n_ch, n_classes, hidden=32), (X_t, Wnorm_t)),
        ("EEGNet", "torch", lambda: EEGNet(n_ch, n_classes), (X_t,)),
        ("ShallowConvNet", "torch", lambda: FullShallowConvNet(n_ch, n_classes, f_temp=24), (X_t,)),
        ("HQGWN-HGB (Hybrid)", "hqgwn", None, None),
        ("FB-Riemann-TSM", "sk", lambda: FilterBankRiemannTSM(sfreq=sfreq), None),
        ("Riemann-TSM", "sk", lambda: RiemannianTSMBaseline(), None),
        ("Riemann-MDM", "sk", lambda: RiemannianMDMBaseline(), None),
        ("CSP+LDA", "sk", lambda: CSPLDABaseline(n_components=min(6, n_ch - 1)), None),
    ]

    for m_name, kind, fn, tensors in models_spec:
        if m_name in ds_out["models"] and ds_out["models"][m_name].get("n_folds") == len(splits):
            print(f"  [SKIP-DONE] {m_name}", flush=True)
            continue
        t_m = time.time()
        folds = []
        try:
            if kind == "hqgwn":
                proto = MagneticLaplacianDiffusionClassifier(q_phase=0.15, alpha_dephase=0.25, walk_time=1.0, operator_mode="hybrid")
                rho_all, base_all = proto._extract_dataset_features(X)
                for tr, te in splits:
                    clf = MagneticLaplacianDiffusionClassifier(q_phase=0.15, alpha_dephase=0.25, walk_time=1.0, operator_mode="hybrid")
                    clf.fit_extracted(rho_all[tr], base_all[tr], y[tr])
                    t1 = time.perf_counter()
                    ft = clf.transform_extracted(rho_all[te], base_all[te])
                    probs = clf.clf_.predict_proba(ft)
                    lat = (time.perf_counter() - t1) * 1000.0 / max(len(te), 1)
                    fm = compute_full_metrics(y[te], probs, threshold=0.5)
                    fm["latency_ms"] = float(lat)
                    fm["params"] = 0
                    folds.append(fm)
                del rho_all, base_all
            elif kind == "sk":
                for tr, te in splits:
                    clf = fn().fit(X[tr], y[tr])
                    t1 = time.perf_counter()
                    probs = clf.predict_proba(X[te])
                    lat = (time.perf_counter() - t1) * 1000.0 / max(len(te), 1)
                    fm = compute_full_metrics(y[te], probs, threshold=0.5)
                    fm["latency_ms"] = float(lat)
                    fm["params"] = 0
                    folds.append(fm)
            else:
                for f_i, (tr, te) in enumerate(splits):
                    fm = train_eval_torch_fair(
                        fn, tensors, y, tr, te, n_classes=n_classes,
                        epochs=epochs, batch_size=256, lr=4e-3, patience=6, seed=42 + f_i, groups=g
                    )
                    folds.append(fm)
        except Exception as e:
            print(f"  [WARN] {m_name} failed: {e}", flush=True)
            continue

        if folds:
            agg = agg_metrics(folds)
            ds_out["models"][m_name] = agg
            v3_bench[name] = ds_out
            save_json("v3_benchmarks.json", v3_bench)
            au = f"{agg['auroc_mean']*100:5.2f}%" if agg["auroc_mean"] is not None else "  N/A "
            print(f"  {m_name:24s} | Acc={agg['acc_mean']*100:5.2f}+/-{agg['acc_std']*100:4.2f}% | Bal={agg['bal_acc_mean']*100:5.2f}% | F1={agg['f1_mean']*100:5.2f}% | AUROC={au} | ({time.time()-t_m:.1f}s)", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    v3_bench[name] = ds_out
    save_json("v3_benchmarks.json", v3_bench)
    return v3_bench


def main():
    v3_bench = load_json_or_empty("v3_benchmarks.json")

    # 1. CHB-MIT (12-Fold LOPO) — uses cached chbmit_mb.npz!
    dat = np.load(CACHE_DIR / "chbmit_mb.npz")
    v3_bench = run_eeg_fast(v3_bench, "CHB-MIT (12-Fold LOPO)", dat["X"], dat["y"], dat["g"], sfreq=256.0, n_classes=2, n_splits=12, epochs=22, use_ea=False)
    del dat; gc.collect()

    # 2. Siena Scalp EEG (9-Fold LOPO)
    Xs, ys, gs, ms = load_siena_epilepsy_sliced(max_interictal_per_patient=120)
    if ms["n_patients"] >= 3:
        v3_bench = run_eeg_fast(v3_bench, f"Siena ({ms['n_patients']}-Fold LOPO)", Xs, ys, gs, sfreq=256.0, n_classes=2, n_splits=min(9, ms["n_patients"]), epochs=22, use_ea=False)
    del Xs, ys, gs; gc.collect()

    # 3. BNCI 2014-001 Binary + EA (9-Fold LOSO)
    Xb1, yb1, gb1, _ = load_bnci_motor_imagery("001-2014", binary_only=True)
    v3_bench = run_eeg_fast(v3_bench, "BNCI 2014-001 Binary+EA (LOSO)", Xb1, yb1, gb1, sfreq=250.0, n_classes=2, n_splits=9, epochs=22, use_ea=True)
    del Xb1, yb1, gb1; gc.collect()

    # 4. BNCI 2014-001 4-Class + EA (9-Fold LOSO)
    Xb4, yb4, gb4, _ = load_bnci_motor_imagery("001-2014", binary_only=False)
    v3_bench = run_eeg_fast(v3_bench, "BNCI 2014-001 4-Class+EA (LOSO)", Xb4, yb4, gb4, sfreq=250.0, n_classes=4, n_splits=9, epochs=22, use_ea=True)
    del Xb4, yb4, gb4; gc.collect()

    # 5. BNCI 2014-004 Binary + EA (9-Fold LOSO)
    Xb2, yb2, gb2, _ = load_bnci_motor_imagery("004-2014", binary_only=True)
    v3_bench = run_eeg_fast(v3_bench, "BNCI 2014-004+EA (LOSO)", Xb2, yb2, gb2, sfreq=250.0, n_classes=2, n_splits=9, epochs=18, use_ea=True)
    del Xb2, yb2, gb2; gc.collect()

    # 6. PhysioNet EEGBCI (30 Subjects + EA, 6-Fold)
    Xe, ye, ge, _ = load_eegbci_motor_imagery(n_subjects=30)
    v3_bench = run_eeg_fast(v3_bench, "EEGBCI 30-Subj+EA (6-Fold)", Xe, ye, ge, sfreq=160.0, n_classes=2, n_splits=6, epochs=22, use_ea=True)
    del Xe, ye, ge; gc.collect()

    # 7. RadioML 2016.10a (11 Classes, SNR -10..+18 dB)
    if "RadioML 2016.10a (11 Classes)" not in v3_bench:
        v3_bench["RadioML 2016.10a (11 Classes)"] = eval_radioml_full()
        save_json("v3_benchmarks.json", v3_bench)

    # 8. Continuous CHB-MIT FPR/h & Cross-Hospital CHB-MIT -> Siena
    if not (RESULTS_DIR / "v3_chbmit_continuous.json").exists():
        v3_cont = eval_chbmit_continuous_fpr()
        save_json("v3_chbmit_continuous.json", v3_cont)

    if not (RESULTS_DIR / "v3_cross_hospital.json").exists():
        v3_transfer = eval_cross_hospital_transfer()
        save_json("v3_cross_hospital.json", v3_transfer)

    # 9. Holm-Bonferroni & Friedman Statistics
    stats = compute_stats_report(v3_bench)
    save_json("v3_stats.json", stats)
    print("\nALL V3 BENCHMARKS, CONTINUOUS FPR/h, CROSS-HOSPITAL & STATS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
