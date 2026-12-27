"""
Phase 2-4 Master Benchmark Suite (v3.0 — RTX 2050 GPU, Fair Early Stopping, Zero Leakage)
Runs and saves incrementally to results/v3_benchmarks.json & results/v3_stats.json:
  1. CHB-MIT Scalp EEG (24 patients, 24-fold LOPO + continuous FPR/hour & event sensitivity)
  2. Siena Scalp EEG (all valid downloaded patients, LOPO + zero-shot CHB-MIT -> Siena transfer)
  3. BNCI 2014-001 (9 subjects: LOSO + Euclidean Alignment [binary & 4-class] + T->E transfer)
  4. BNCI 2014-004 (9 subjects: LOSO + EA)
  5. PhysioNet EEGBCI (30 subjects: 10-fold subject-disjoint + EA)
  6. RadioML 2016.10a (11 classes, SNR -10..+18 dB per-SNR curves + confusion matrix + SOTA ResNet1D/MCLDNN)
  7. Statistical Suite: paired two-sided Wilcoxon + Holm-Bonferroni, Friedman test, 95% bootstrap CI, Cliff's delta.
"""

import gc
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import torch
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, accuracy_score, average_precision_score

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
    load_chbmit_continuous_eval,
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
    EEGConformer,
    ResNet1DRF,
    MCLDNN,
    standardize_epochs,
    compute_full_metrics,
    find_best_f1_threshold,
    train_eval_torch_fair,
)

RESULTS_DIR = REPO_ROOT / "results"
UPD_RESULTS_DIR = REPO_ROOT / "Updated_significant" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
UPD_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_json(name: str, obj: dict):
    txt = json.dumps(obj, indent=2)
    (RESULTS_DIR / name).write_text(txt)
    (UPD_RESULTS_DIR / name).write_text(txt)


def cliffs_delta(x, y) -> float:
    x, y = np.asarray(x), np.asarray(y)
    gt = np.sum(x[:, None] > y[None, :])
    lt = np.sum(x[:, None] < y[None, :])
    return float((gt - lt) / max(len(x) * len(y), 1))


def bootstrap_ci(vals, n_boot=1000, seed=42):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(vals, size=len(vals), replace=True))) for _ in range(n_boot)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def holm_bonferroni(p_dict: dict) -> dict:
    items = [(k, v) for k, v in p_dict.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def agg_metrics(fold_list: list) -> dict:
    out = {}
    for k in ("acc", "bal_acc", "f1", "auroc", "pr_auc", "sens", "spec", "latency_ms"):
        vals = [m[k] for m in fold_list if k in m and m[k] is not None and not np.isnan(m[k])]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        out[f"{k}_std"] = float(np.std(vals)) if vals else None
        if k in ("acc", "f1", "auroc"):
            out[f"{k}_ci95"] = bootstrap_ci(vals)
    out["params"] = fold_list[0].get("params", 0) if fold_list else 0
    out["fold_accs"] = [m["acc"] for m in fold_list]
    out["fold_f1s"] = [m["f1"] for m in fold_list]
    out["fold_aurocs"] = [m["auroc"] for m in fold_list]
    out["n_folds"] = len(fold_list)
    return out


def prepare_graph_tensors_from_mb(nf, W_mb, T_mb, Xs=None):
    """Derives single-band mean tensors for MagNet, Dir-GNN, SigMaNet (signed-magnetic), and ST-GCN."""
    W_mean = W_mb.mean(axis=1)
    T_mean = T_mb.mean(axis=1)
    N, M, _ = W_mean.shape
    deg = W_mean.sum(axis=-1, keepdims=True) + 1e-8
    W_norm = W_mean / np.sqrt(deg * np.swapaxes(deg, -1, -2))
    eye = np.eye(M, dtype=np.float32)[None, :, :]
    L_re = eye - W_norm * np.cos(0.25 * T_mean)
    L_im = -W_norm * np.sin(0.25 * T_mean)
    # Signed-magnetic Laplacian for SigMaNet (Fiorini et al., AAAI 2023)
    if Xs is not None:
        corr = np.einsum("nml,nkl->nmk", Xs, Xs) / max(Xs.shape[-1], 1)
        L_sig_re = (L_re - 0.15 * corr).astype(np.float32)
    else:
        L_sig_re = (L_re - 0.15 * W_norm).astype(np.float32)
    # Directed normalized adjacencies from antisymmetric phase lag
    A_pos = np.maximum(T_mean, 0.0) * W_mean
    A_neg = np.maximum(-T_mean, 0.0) * W_mean
    A_in = A_pos / (A_pos.sum(axis=-1, keepdims=True) + 1e-8)
    A_out = A_neg / (A_neg.sum(axis=-1, keepdims=True) + 1e-8)
    return (
        torch.tensor(nf, dtype=torch.float32),
        torch.tensor(L_re, dtype=torch.float32),
        torch.tensor(L_im, dtype=torch.float32),
        torch.tensor(L_sig_re, dtype=torch.float32),
        torch.tensor(A_in, dtype=torch.float32),
        torch.tensor(A_out, dtype=torch.float32),
        torch.tensor(W_norm, dtype=torch.float32),
    )


def eval_eeg_dataset(name, X, y, g, sfreq, n_classes=2, n_splits=12, epochs=45, use_ea=False, is_chb_cont=False):
    print(f"\n================ {name} ================", flush=True)
    if use_ea:
        X = euclidean_alignment(X, g)
        print(f"  Applied unsupervised per-subject Euclidean Alignment (EA).", flush=True)
    Xs = standardize_epochs(X)
    n_ch = X.shape[1]
    t0 = time.time()
    cache_chb = REPO_ROOT / "data" / "cache" / "chbmit_mb.npz"
    if "CHB-MIT" in name and cache_chb.exists():
        dat = np.load(cache_chb)
        nf, W_mb, T_mb = dat["nf"], dat["W_mb"], dat["T_mb"]
    else:
        nf, W_mb, T_mb = extract_multiband_graph_tensors(X, sfreq=sfreq)
    print(f"  X={X.shape}, y={np.bincount(y)}, groups={len(np.unique(g))}, mb_time={time.time()-t0:.1f}s", flush=True)

    nf_t, Lre_t, Lim_t, Lsig_t, Ain_t, Aout_t, Wnorm_t = prepare_graph_tensors_from_mb(nf, W_mb, T_mb, Xs=Xs)
    Wmb_t = torch.tensor(W_mb, dtype=torch.float32)
    Tmb_t = torch.tensor(T_mb, dtype=torch.float32)
    X_t = torch.tensor(Xs, dtype=torch.float32)

    n_splits_eff = min(n_splits, len(np.unique(g)))
    gkf = GroupKFold(n_splits=n_splits_eff)
    splits = [(tr, te) for tr, te in gkf.split(X, y, g) if len(np.unique(y[tr])) == n_classes and len(np.unique(y[te])) >= 2]
    print(f"  Using {len(splits)} patient/subject-disjoint folds.", flush=True)

    models_spec = [
        ("ML-DGD-Net (Multi-Band)", "torch", lambda: MLDGDNet(nf.shape[-1], n_classes, hidden=32, n_bands=4, n_layers=1, ablation_mode="full_mldgd"), (nf_t, Wmb_t, Tmb_t)),
        ("ML-DGD-Net (q=0, Diss)", "torch", lambda: MLDGDNet(nf.shape[-1], n_classes, hidden=32, n_bands=4, n_layers=1, ablation_mode="real_diss"), (nf_t, Wmb_t, Tmb_t)),
        ("MagNet", "torch", lambda: _MagNet(n_ch, nf.shape[-1], n_classes, hidden=32), (nf_t, Lre_t, Lim_t)),
        ("Dir-GNN", "torch", lambda: _DirGNN(nf.shape[-1], n_classes, hidden=32), (nf_t, Ain_t, Aout_t)),
        ("SigMaNet", "torch", lambda: _SigMaNet(nf.shape[-1], n_classes, hidden=32), (nf_t, Lsig_t, Lim_t)),
        ("ST-GCN", "torch", lambda: _STGCN(n_ch, n_classes, hidden=32), (X_t, Wnorm_t)),
        ("EEGNet", "torch", lambda: EEGNet(n_ch, n_classes), (X_t,)),
        ("ShallowConvNet", "torch", lambda: FullShallowConvNet(n_ch, n_classes, f_temp=24), (X_t,)),
        ("EEG-Conformer", "torch", lambda: EEGConformer(n_ch, n_classes, d_model=32, nhead=4, num_layers=2), (X_t,)),
        ("HQGWN-HGB (Hybrid)", "hqgwn", None, None),
        ("FB-Riemann-TSM", "sk", lambda: FilterBankRiemannTSM(sfreq=sfreq), None),
        ("Riemann-TSM", "sk", lambda: RiemannianTSMBaseline(), None),
        ("Riemann-MDM", "sk", lambda: RiemannianMDMBaseline(), None),
        ("CSP+LDA", "sk", lambda: CSPLDABaseline(n_components=min(6, n_ch - 1)), None),
    ]

    ds_out = {
        "meta": {"n_samples": int(len(X)), "n_channels": int(n_ch), "n_timepoints": int(X.shape[2]),
                 "n_groups": int(len(np.unique(g))), "n_classes": int(n_classes), "n_folds": len(splits), "eucl_align": use_ea},
        "models": {},
    }

    for m_name, kind, fn, tensors in models_spec:
        if kind == "hqgwn":
            proto = MagneticLaplacianDiffusionClassifier(q_phase=0.15, alpha_dephase=0.25, walk_time=1.0, operator_mode="hybrid")
            rho_all, base_all = proto._extract_dataset_features(X)
            folds = []
            for f_i, (tr, te) in enumerate(splits):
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
            folds = []
            for tr, te in splits:
                try:
                    clf = fn().fit(X[tr], y[tr])
                    t1 = time.perf_counter()
                    probs = clf.predict_proba(X[te])
                    lat = (time.perf_counter() - t1) * 1000.0 / max(len(te), 1)
                    fm = compute_full_metrics(y[te], probs, threshold=0.5)
                    fm["latency_ms"] = float(lat)
                    fm["params"] = 0
                    folds.append(fm)
                except Exception as e:
                    print(f"    [WARN] {m_name} fold failed: {e}", flush=True)
        else:
            folds = []
            for f_i, (tr, te) in enumerate(splits):
                fm = train_eval_torch_fair(
                    fn, tensors, y, tr, te, n_classes=n_classes,
                    epochs=epochs, batch_size=256, lr=3e-3, patience=8, seed=42 + f_i, groups=g
                )
                folds.append(fm)

        if folds:
            agg = agg_metrics(folds)
            ds_out["models"][m_name] = agg
            au = f"{agg['auroc_mean']*100:5.2f}%" if agg["auroc_mean"] is not None else "  N/A "
            print(f"  {m_name:24s} | Acc={agg['acc_mean']*100:5.2f}+/-{agg['acc_std']*100:4.2f}% | Bal={agg['bal_acc_mean']*100:5.2f}% | F1={agg['f1_mean']*100:5.2f}% | AUROC={au} | Lat={agg['latency_ms_mean']:.3f}ms | P={agg['params']}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return ds_out


def eval_chbmit_continuous_fpr():
    print("\n================ CHB-MIT Continuous Seizure Detection (FPR/h & Event Sens) ================", flush=True)
    X, y, g, ev, meta = load_chbmit_continuous_eval(max_interictal_windows_per_patient=300)
    print(f"  Continuous CHB-MIT: X={X.shape}, y={np.bincount(y)}, events={len(set(ev)-{0})}, patients={meta['n_patients']}", flush=True)
    nf, W_mb, T_mb = extract_multiband_graph_tensors(X, sfreq=256.0)
    nf_t, Wmb_t, Tmb_t = torch.tensor(nf), torch.tensor(W_mb), torch.tensor(T_mb)
    X_t = torch.tensor(standardize_epochs(X))
    gkf = GroupKFold(n_splits=min(8, len(np.unique(g))))
    out = {}
    for m_name, fn, tensors in [
        ("ML-DGD-Net (Multi-Band)", lambda: MLDGDNet(nf.shape[-1], 2, hidden=32, n_bands=4, n_layers=1, ablation_mode="full_mldgd"), (nf_t, Wmb_t, Tmb_t)),
        ("ML-DGD-Net (q=0, Diss)", lambda: MLDGDNet(nf.shape[-1], 2, hidden=32, n_bands=4, n_layers=1, ablation_mode="real_diss"), (nf_t, Wmb_t, Tmb_t)),
        ("EEGNet", lambda: EEGNet(X.shape[1], 2), (X_t,)),
    ]:
        all_probs, all_y, all_ev = [], [], []
        for f_i, (tr, te) in enumerate(gkf.split(X, y, g)):
            if len(np.unique(y[te])) < 2:
                continue
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # Quick fair train returning probabilities on test fold
            torch.manual_seed(42 + f_i)
            counts = np.bincount(y[tr], minlength=2).astype(np.float32)
            w = counts.sum() / np.maximum(counts * 2, 1.0)
            loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev))
            dt = tuple(t.to(dev) for t in tensors)
            yt = torch.tensor(y, dtype=torch.long, device=dev)
            trt = torch.tensor(tr, dtype=torch.long, device=dev)
            tet = torch.tensor(te, dtype=torch.long, device=dev)
            model = fn().to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            for _ in range(30):
                model.train()
                rp = trt[torch.randperm(len(trt), device=dev)]
                for s in range(0, len(rp), 64):
                    idx = rp[s:s + 64]
                    opt.zero_grad()
                    loss_fn(model(*[t[idx] for t in dt]), yt[idx]).backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                probs = torch.softmax(model(*[t[tet] for t in dt]), dim=-1)[:, 1].cpu().numpy()
            all_probs.append(probs); all_y.append(y[te]); all_ev.append(ev[te])

        probs = np.concatenate(all_probs); yt_all = np.concatenate(all_y); ev_all = np.concatenate(all_ev)
        inter_hours = np.sum(yt_all == 0) * meta["window_sec"] / 3600.0
        auroc = float(roc_auc_score(yt_all, probs))
        pr_auc = float(average_precision_score(yt_all, probs))
        # Evaluate operating points (best event sens at <= 25 FPR/h or fixed thresholds)
        curve = []
        for thr in (0.5, 0.65, 0.75, 0.85, 0.90, 0.95):
            preds = (probs >= thr).astype(int)
            fps = int(np.sum((preds == 1) & (yt_all == 0)))
            fpr_h = float(fps / max(inter_hours, 1e-6))
            uniq_evs = sorted(set(ev_all) - {0})
            det_evs = sum(1 for eid in uniq_evs if np.any(preds[ev_all == eid] == 1))
            ev_sens = float(det_evs / max(len(uniq_evs), 1))
            curve.append({"threshold": thr, "event_sens": ev_sens, "fpr_per_hour": fpr_h, "epoch_sens": float(np.mean(preds[yt_all == 1] == 1))})
        out[m_name] = {"auroc": auroc, "pr_auc": pr_auc, "interictal_hours": float(inter_hours), "operating_curve": curve}
        c75 = [c for c in curve if c["threshold"] == 0.75][0]
        print(f"  {m_name:24s} | AUROC={auroc*100:5.2f}% | PR-AUC={pr_auc*100:5.2f}% | @0.75: EvSens={c75['event_sens']*100:5.1f}%, FPR/h={c75['fpr_per_hour']:.1f} (over {inter_hours:.2f}h)", flush=True)
    return out


def eval_cross_hospital_transfer():
    print("\n================ Cross-Hospital Zero-Shot Transfer: CHB-MIT -> Siena ================", flush=True)
    Xs, ys, gs, ms = load_siena_epilepsy_sliced()
    if ms["n_patients"] < 2:
        print(f"  [SKIP] Siena has only {ms['n_patients']} usable patients.", flush=True)
        return {}
    Xc, yc, gc_id, mc = load_chbmit_epilepsy()
    # Match channel count to 16 common channels
    Xc16 = Xc[:, :16, :]
    Xs16 = Xs[:, :16, :]
    print(f"  CHB-MIT={Xc16.shape} ({mc['n_patients']} pat) -> Siena={Xs16.shape} ({ms['n_patients']} pat)", flush=True)

    nf_c, W_c, T_c = extract_multiband_graph_tensors(Xc16, sfreq=256.0)
    nf_s, W_s, T_s = extract_multiband_graph_tensors(Xs16, sfreq=256.0)
    Xc_s = standardize_epochs(Xc16)
    Xs_s = standardize_epochs(Xs16)

    # Concatenate for unified train/test indices
    nf_all = np.concatenate([nf_c, nf_s], axis=0)
    W_all = np.concatenate([W_c, W_s], axis=0)
    T_all = np.concatenate([T_c, T_s], axis=0)
    X_all = np.concatenate([Xc_s, Xs_s], axis=0)
    y_all = np.concatenate([yc, ys], axis=0)
    tr_idx = np.arange(len(Xc16))
    te_idx = np.arange(len(Xc16), len(y_all))

    out = {}
    for m_name, fn, tensors in [
        ("ML-DGD-Net (Multi-Band)", lambda: MLDGDNet(nf_all.shape[-1], 2, hidden=32, n_bands=4, n_layers=1, ablation_mode="full_mldgd"), (torch.tensor(nf_all), torch.tensor(W_all), torch.tensor(T_all))),
        ("ML-DGD-Net (q=0, Diss)", lambda: MLDGDNet(nf_all.shape[-1], 2, hidden=32, n_bands=4, n_layers=1, ablation_mode="real_diss"), (torch.tensor(nf_all), torch.tensor(W_all), torch.tensor(T_all))),
        ("EEGNet", lambda: EEGNet(16, 2), (torch.tensor(X_all),)),
        ("ShallowConvNet", lambda: FullShallowConvNet(16, 2, f_temp=24), (torch.tensor(X_all),)),
    ]:
        m = train_eval_torch_fair(fn, tensors, y_all, tr_idx, te_idx, n_classes=2, epochs=40, batch_size=64, seed=42)
        out[m_name] = m
        print(f"  {m_name:24s} | Acc={m['acc']*100:5.2f}% | Bal={m['bal_acc']*100:5.2f}% | F1={m['f1']*100:5.2f}% | AUROC={m['auroc']*100:5.2f}%", flush=True)
    return out


def eval_radioml_full():
    print("\n================ RadioML 2016.10a (11 Classes, SNR -10..+18 dB) ================", flush=True)
    X, y, snrs, meta = load_radioml_2016(snr_min=-10, max_per_class_snr=150, seed=42)
    print(f"  RadioML: X={X.shape}, classes={len(meta['classes'])}, snrs={meta['snrs']}", flush=True)
    Xs = standardize_epochs(X)
    nf, W_mb, T_mb = extract_multiband_graph_tensors(X, sfreq=128.0, bands=[(2.0, 20.0), (20.0, 45.0)])
    nf_t, Lre_t, Lim_t, Lsig_t, Ain_t, Aout_t, Wnorm_t = prepare_graph_tensors_from_mb(nf, W_mb, T_mb, Xs=Xs)
    Wmb_t, Tmb_t = torch.tensor(W_mb), torch.tensor(T_mb)
    X_t = torch.tensor(Xs)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(X, y))
    out = {"meta": {"n_samples": int(len(X)), "snrs": meta["snrs"], "classes": meta["classes"]}, "models": {}, "per_snr_acc": {}}

    for m_name, fn, tensors in [
        ("ML-DGD-Net (Multi-Band)", lambda: MLDGDNet(nf.shape[-1], 11, hidden=48, n_bands=2, n_layers=1, ablation_mode="full_mldgd"), (nf_t, Wmb_t, Tmb_t)),
        ("ML-DGD-Net (q=0, Diss)", lambda: MLDGDNet(nf.shape[-1], 11, hidden=48, n_bands=2, n_layers=1, ablation_mode="real_diss"), (nf_t, Wmb_t, Tmb_t)),
        ("MagNet", lambda: _MagNet(4, nf.shape[-1], 11, hidden=48), (nf_t, Lre_t, Lim_t)),
        ("Dir-GNN", lambda: _DirGNN(nf.shape[-1], 11, hidden=48), (nf_t, Ain_t, Aout_t)),
        ("SigMaNet", lambda: _SigMaNet(nf.shape[-1], 11, hidden=48), (nf_t, Lsig_t, Lim_t)),
        ("ResNet1D-RF", lambda: ResNet1DRF(in_ch=4, n_classes=11, width=48), (X_t,)),
        ("MCLDNN", lambda: MCLDNN(n_classes=11, hidden=64), (X_t,)),
    ]:
        # Run 5-fold CV and collect per-SNR accuracy + confusion matrix on fold 0
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        folds = []
        snr_correct = {int(s): 0 for s in meta["snrs"]}
        snr_total = {int(s): 0 for s in meta["snrs"]}
        cm_sum = np.zeros((11, 11), dtype=int)
        for f_i, (tr, te) in enumerate(splits):
            torch.manual_seed(42 + f_i)
            rng = np.random.default_rng(42 + f_i)
            perm = rng.permutation(len(tr))
            nv = int(0.15 * len(tr))
            va, subtr = tr[perm[:nv]], tr[perm[nv:]]
            dt = tuple(t.to(dev) for t in tensors)
            yt = torch.tensor(y, dtype=torch.long, device=dev)
            trt, vat, tet = torch.tensor(subtr, device=dev), torch.tensor(va, device=dev), torch.tensor(te, device=dev)
            model = fn().to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
            loss_fn = torch.nn.CrossEntropyLoss()
            best_va, best_st = -1.0, None
            for _ in range(35):
                model.train()
                rp = trt[torch.randperm(len(trt), device=dev)]
                for s in range(0, len(rp), 128):
                    idx = rp[s:s + 128]
                    opt.zero_grad()
                    loss_fn(model(*[t[idx] for t in dt]), yt[idx]).backward()
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    vp = model(*[t[vat] for t in dt]).argmax(dim=-1).cpu().numpy()
                sc = float(np.mean(vp == y[va]))
                if sc > best_va:
                    best_va, best_st = sc, {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_st)
            model.eval()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.no_grad():
                probs = torch.softmax(model(*[t[tet] for t in dt]), dim=-1).cpu().numpy()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            lat = (time.perf_counter() - t1) * 1000.0 / max(len(te), 1)
            preds = np.argmax(probs, axis=1)
            fm = compute_full_metrics(y[te], probs)
            fm["latency_ms"] = float(lat)
            fm["params"] = int(sum(p.numel() for p in model.parameters()))
            folds.append(fm)
            cm_sum += confusion_matrix(y[te], preds, labels=list(range(11)))
            for s in meta["snrs"]:
                m_s = (snrs[te] == s)
                snr_correct[int(s)] += int(np.sum(preds[m_s] == y[te][m_s]))
                snr_total[int(s)] += int(np.sum(m_s))

        agg = agg_metrics(folds)
        agg["confusion_matrix"] = cm_sum.tolist()
        out["models"][m_name] = agg
        out["per_snr_acc"][m_name] = {str(s): float(snr_correct[int(s)] / max(snr_total[int(s)], 1)) for s in meta["snrs"]}
        print(f"  {m_name:24s} | Acc={agg['acc_mean']*100:5.2f}+/-{agg['acc_std']*100:4.2f}% | F1={agg['f1_mean']*100:5.2f}% | AUROC={agg['auroc_mean']*100:5.2f}% | SNR>=0: {np.mean([out['per_snr_acc'][m_name][str(s)] for s in meta['snrs'] if s >= 0])*100:5.2f}% | P={agg['params']}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def compute_stats_report(bench: dict) -> dict:
    report = {}
    for ds_name, ds_info in bench.items():
        if "models" not in ds_info or "ML-DGD-Net (Multi-Band)" not in ds_info["models"]:
            continue
        models = ds_info["models"]
        ref_key = "ML-DGD-Net (Multi-Band)"
        ref_accs = models[ref_key]["fold_accs"]
        raw_p = {}
        deltas = {}
        for m, r in models.items():
            if m == ref_key or len(r["fold_accs"]) != len(ref_accs):
                continue
            diff = np.array(ref_accs) - np.array(r["fold_accs"])
            p2 = float(wilcoxon(ref_accs, r["fold_accs"], alternative="two-sided").pvalue) if not np.allclose(diff, 0) else 1.0
            raw_p[m] = p2
            deltas[m] = {"diff_acc": float(diff.mean()), "cliffs_delta": cliffs_delta(ref_accs, r["fold_accs"])}
        holm_p = holm_bonferroni(raw_p)

        # Friedman omnibus across comparable models
        comp_keys = [m for m in models if len(models[m]["fold_accs"]) == len(ref_accs)]
        mat = np.array([models[m]["fold_accs"] for m in comp_keys])  # (M, F)
        try:
            stat_f, p_f = friedmanchisquare(*mat)
        except Exception:
            stat_f, p_f = float("nan"), float("nan")
        avg_ranks = np.mean([rankdata(-mat[:, j]) for j in range(mat.shape[1])], axis=0)
        report[ds_name] = {
            "reference": ref_key,
            "friedman_stat": float(stat_f),
            "friedman_p": float(p_f),
            "avg_ranks": {k: float(rk) for k, rk in zip(comp_keys, avg_ranks)},
            "pairwise_wilcoxon": {
                m: {"p_raw": raw_p[m], "p_holm": holm_p[m], **deltas[m]}
                for m in raw_p
            },
        }
    return report


def main():
    v3_bench = {}

    # 1. CHB-MIT 12-Fold LOPO
    cache_chb = REPO_ROOT / "data" / "cache" / "chbmit_mb.npz"
    if cache_chb.exists():
        dat = np.load(cache_chb)
        Xc, yc, gc_id = dat["X"], dat["y"], dat["g"]
    else:
        Xc, yc, gc_id, _ = load_chbmit_epilepsy()
    v3_bench["CHB-MIT (12-Fold LOPO)"] = eval_eeg_dataset("CHB-MIT (12-Fold LOPO)", Xc, yc, gc_id, sfreq=256.0, n_classes=2, n_splits=12, epochs=25, use_ea=False)
    save_json("v3_benchmarks.json", v3_bench)
    del Xc, yc, gc_id; gc.collect()

    # 2. CHB-MIT Continuous FPR/h
    v3_cont = eval_chbmit_continuous_fpr()
    save_json("v3_chbmit_continuous.json", v3_cont)

    # 3. Siena Scalp EEG (LOPO) + Cross-Hospital Transfer
    try:
        Xs, ys, gs, ms = load_siena_epilepsy_sliced()
        if ms["n_patients"] >= 3:
            v3_bench[f"Siena ({ms['n_patients']}-Fold LOPO)"] = eval_eeg_dataset(f"Siena ({ms['n_patients']}-Fold LOPO)", Xs, ys, gs, sfreq=256.0, n_classes=2, n_splits=min(9, ms["n_patients"]), epochs=25, use_ea=False)
            save_json("v3_benchmarks.json", v3_bench)
        del Xs, ys, gs; gc.collect()
    except Exception as e:
        print(f"[SKIP] Siena LOPO: {e}", flush=True)

    v3_transfer = eval_cross_hospital_transfer()
    save_json("v3_cross_hospital.json", v3_transfer)

    # 4. BNCI 2014-001 (Binary + 4-Class with EA)
    Xb1, yb1, gb1, _ = load_bnci_motor_imagery("001-2014", binary_only=True)
    v3_bench["BNCI 2014-001 Binary+EA (LOSO)"] = eval_eeg_dataset("BNCI 2014-001 Binary+EA (LOSO)", Xb1, yb1, gb1, sfreq=250.0, n_classes=2, n_splits=9, epochs=25, use_ea=True)
    save_json("v3_benchmarks.json", v3_bench)
    del Xb1, yb1, gb1; gc.collect()

    Xb4, yb4, gb4, _ = load_bnci_motor_imagery("001-2014", binary_only=False)
    v3_bench["BNCI 2014-001 4-Class+EA (LOSO)"] = eval_eeg_dataset("BNCI 2014-001 4-Class+EA (LOSO)", Xb4, yb4, gb4, sfreq=250.0, n_classes=4, n_splits=9, epochs=25, use_ea=True)
    save_json("v3_benchmarks.json", v3_bench)
    del Xb4, yb4, gb4; gc.collect()

    # 5. BNCI 2014-004 (Binary with EA)
    Xb2, yb2, gb2, _ = load_bnci_motor_imagery("004-2014", binary_only=True)
    v3_bench["BNCI 2014-004+EA (LOSO)"] = eval_eeg_dataset("BNCI 2014-004+EA (LOSO)", Xb2, yb2, gb2, sfreq=250.0, n_classes=2, n_splits=9, epochs=20, use_ea=True)
    save_json("v3_benchmarks.json", v3_bench)
    del Xb2, yb2, gb2; gc.collect()

    # 6. PhysioNet EEGBCI (30 Subjects with EA)
    Xe, ye, ge, _ = load_eegbci_motor_imagery(n_subjects=30)
    v3_bench["EEGBCI 30-Subj+EA (6-Fold)"] = eval_eeg_dataset("EEGBCI 30-Subj+EA (6-Fold)", Xe, ye, ge, sfreq=160.0, n_classes=2, n_splits=6, epochs=25, use_ea=True)
    save_json("v3_benchmarks.json", v3_bench)
    del Xe, ye, ge; gc.collect()

    # 7. RadioML 2016.10a (11 classes, SNR -10..+18 dB)
    v3_bench["RadioML 2016.10a (11 Classes)"] = eval_radioml_full()
    save_json("v3_benchmarks.json", v3_bench)

    # 8. Comprehensive Statistics
    stats = compute_stats_report(v3_bench)
    save_json("v3_stats.json", stats)
    print("\nALL V3 BENCHMARKS & STATISTICS SAVED!")


if __name__ == "__main__":
    main()
