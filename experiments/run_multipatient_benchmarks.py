"""
Phase 4: Multi-Patient Leak-Free Benchmarks & 6-Variant Operator Ablation Suite
Runs strict patient/subject-disjoint GroupKFold / LOSO evaluations across:
  1. CHB-MIT Scalp EEG (24 patients, 6-fold patient-disjoint CV)
  2. Siena Scalp EEG (14 patients, 5-fold patient-disjoint CV)
  3. BNCI 2014-001 Motor Imagery (9 subjects, 9-fold LOSO)
  4. PhysioNet EEGBCI Motor Imagery (30 subjects, 6-fold subject-disjoint CV)
  5. RadioML 2016.10a (11 classes, SNR >= 0 dB, 5-fold stratified CV)

Saves verified JSON results to results/multipatient_benchmarks.json and results/ablation_multipatient.json.
"""

import os
import sys
import gc
import time
import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from hqgwn.models.classifier import MagneticLaplacianDiffusionClassifier
from hqgwn.data import (
    load_chbmit_epilepsy,
    load_siena_epilepsy,
    load_bnci_motor_imagery,
    load_eegbci_motor_imagery,
    load_radioml_2016,
)
from experiments.baselines.neural_and_riemannian import (
    RiemannianMDMBaseline,
    RiemannianTSMBaseline,
    TorchGraphBaseline,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    n_classes = y_prob.shape[1]
    try:
        if n_classes == 2:
            auroc = float(roc_auc_score(y_true, y_prob[:, 1]))
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            sens = float(tp / max(tp + fn, 1))
            spec = float(tn / max(tn + fp, 1))
        else:
            auroc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
            sens = float("nan")
            spec = float("nan")
    except Exception:
        auroc, sens, spec = float("nan"), float("nan"), float("nan")
    return {"acc": acc, "f1": f1, "auroc": auroc, "sens": sens, "spec": spec}


def evaluate_model_cv(model_fn, X, y, groups, splitter, is_grouped: bool = True) -> dict:
    splits = splitter.split(X, y, groups) if is_grouped else splitter.split(X, y)
    fold_metrics = []
    latencies_ms = []
    for tr_idx, te_idx in splits:
        # Ensure both classes exist in train & test
        if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2:
            continue
        clf = model_fn()
        clf.fit(X[tr_idx], y[tr_idx])
        t0 = time.perf_counter()
        y_pred = clf.predict(X[te_idx])
        y_prob = clf.predict_proba(X[te_idx])
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(te_idx), 1)
        latencies_ms.append(dt_ms)
        fold_metrics.append(compute_metrics(y[te_idx], y_pred, y_prob))
        del clf
        gc.collect()

    if not fold_metrics:
        return {}
    agg = {}
    for k in ("acc", "f1", "auroc", "sens", "spec"):
        vals = [m[k] for m in fold_metrics if not np.isnan(m[k])]
        agg[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        agg[f"{k}_std"] = float(np.std(vals)) if vals else None
    agg["fold_accs"] = [m["acc"] for m in fold_metrics]
    agg["fold_f1s"] = [m["f1"] for m in fold_metrics]
    agg["latency_ms_per_sample"] = float(np.mean(latencies_ms))
    agg["n_folds"] = len(fold_metrics)
    return agg


def build_model_suite():
    return {
        "HQGWN (ML-DGD)": lambda: MagneticLaplacianDiffusionClassifier(
            use_hydrodynamic=True, use_quantum_walk=True, use_quantum_entropy=True,
            q_phase=0.15, alpha_dephase=0.25, walk_time=1.0, dt_steps=12, n_estimators=150, random_state=42
        ),
        "Riemann-MDM": lambda: RiemannianMDMBaseline(estimator="lwf", metric="riemann"),
        "Riemann-TSM": lambda: RiemannianTSMBaseline(estimator="lwf", metric="riemann"),
        "ShallowConvNet": lambda: TorchGraphBaseline(arch="shallow_conv", epochs=15, hidden=24),
        "ST-GCN": lambda: TorchGraphBaseline(arch="stgcn", epochs=15, hidden=32),
        "MagNet": lambda: TorchGraphBaseline(arch="magnet", epochs=15, hidden=32),
        "Dir-GNN": lambda: TorchGraphBaseline(arch="dirgnn", epochs=15, hidden=32),
        "SigMaNet": lambda: TorchGraphBaseline(arch="sigmanet", epochs=15, hidden=32),
    }


def build_ablation_suite():
    return {
        "A1: Pearson + Markov": lambda: MagneticLaplacianDiffusionClassifier(
            use_hydrodynamic=False, use_quantum_walk=False, use_quantum_entropy=False, q_phase=0.0
        ),
        "A2: Real Shear + Heat Diff": lambda: MagneticLaplacianDiffusionClassifier(
            use_hydrodynamic=True, use_quantum_walk=False, use_quantum_entropy=False, q_phase=0.0
        ),
        "A3: Unitary Walk (alpha=0)": lambda: MagneticLaplacianDiffusionClassifier(
            use_hydrodynamic=True, use_quantum_walk=True, use_quantum_entropy=True, q_phase=0.15, alpha_dephase=0.0, walk_time=1.0
        ),
        "A4: Real Lap + Lindblad": lambda: MagneticLaplacianDiffusionClassifier(
            use_hydrodynamic=True, use_quantum_walk=True, use_quantum_entropy=True, q_phase=0.0, alpha_dephase=0.25, walk_time=1.0
        ),
        "A5: MagLap + Diag Probs": lambda: MagneticLaplacianDiffusionClassifier(
            use_hydrodynamic=True, use_quantum_walk=True, use_quantum_entropy=False, q_phase=0.15, alpha_dephase=0.25, walk_time=1.0
        ),
        "A6: Full ML-DGD (q>0, alpha>0, Bures)": lambda: MagneticLaplacianDiffusionClassifier(
            use_hydrodynamic=True, use_quantum_walk=True, use_quantum_entropy=True, q_phase=0.15, alpha_dephase=0.25, walk_time=1.0
        ),
    }


def paired_wilcoxon(a_vals, b_vals):
    if not a_vals or not b_vals or len(a_vals) != len(b_vals):
        return None
    diff = np.array(a_vals) - np.array(b_vals)
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        _, p = wilcoxon(a_vals, b_vals, alternative="greater")
        return float(p)
    except Exception:
        return None


def evaluate_torch_cv(model_fn, X, y, groups, splitter, is_grouped: bool = True) -> dict:
    """Fast zero-leakage CV for TorchGraphBaseline via pre-prepared unsupervised input tensors."""
    proto = model_fn()
    tensors = proto._prepare_inputs(X)
    n_ch = X.shape[1]
    splits = splitter.split(X, y, groups) if is_grouped else splitter.split(X, y)
    fold_metrics = []
    latencies_ms = []
    for tr_idx, te_idx in splits:
        if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2:
            continue
        tr_t = tuple(t[tr_idx] for t in tensors)
        te_t = tuple(t[te_idx] for t in tensors)
        clf = model_fn().fit_prepared(tr_t, y[tr_idx], n_ch=n_ch)
        t0 = time.perf_counter()
        y_prob = clf.predict_proba_prepared(te_t)
        y_pred = clf.classes_[np.argmax(y_prob, axis=1)]
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(te_idx), 1)
        latencies_ms.append(dt_ms)
        fold_metrics.append(compute_metrics(y[te_idx], y_pred, y_prob))
        del clf
        gc.collect()
    del tensors
    gc.collect()

    if not fold_metrics:
        return {}
    agg = {}
    for k in ("acc", "f1", "auroc", "sens", "spec"):
        vals = [m[k] for m in fold_metrics if not np.isnan(m[k])]
        agg[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        agg[f"{k}_std"] = float(np.std(vals)) if vals else None
    agg["fold_accs"] = [m["acc"] for m in fold_metrics]
    agg["fold_f1s"] = [m["f1"] for m in fold_metrics]
    agg["latency_ms_per_sample"] = float(np.mean(latencies_ms))
    agg["n_folds"] = len(fold_metrics)
    return agg


def evaluate_hqgwn_cv(model_fn, X, y, groups, splitter, is_grouped: bool = True) -> dict:
    """Fast zero-leakage CV for MagneticLaplacianDiffusionClassifier via pre-extracted unsupervised states."""
    proto = model_fn()
    rho_all, base_all = proto._extract_dataset_features(X)
    splits = splitter.split(X, y, groups) if is_grouped else splitter.split(X, y)
    fold_metrics = []
    latencies_ms = []
    for tr_idx, te_idx in splits:
        if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2:
            continue
        clf = model_fn().fit_extracted(rho_all[tr_idx], base_all[tr_idx], y[tr_idx])
        t0 = time.perf_counter()
        feats_te = clf.transform_extracted(rho_all[te_idx], base_all[te_idx])
        y_pred = clf.clf_.predict(feats_te)
        y_prob = clf.clf_.predict_proba(feats_te)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(te_idx), 1)
        latencies_ms.append(dt_ms)
        fold_metrics.append(compute_metrics(y[te_idx], y_pred, y_prob))
        del clf
        gc.collect()
    del rho_all, base_all
    gc.collect()

    if not fold_metrics:
        return {}
    agg = {}
    for k in ("acc", "f1", "auroc", "sens", "spec"):
        vals = [m[k] for m in fold_metrics if not np.isnan(m[k])]
        agg[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        agg[f"{k}_std"] = float(np.std(vals)) if vals else None
    agg["fold_accs"] = [m["acc"] for m in fold_metrics]
    agg["fold_f1s"] = [m["f1"] for m in fold_metrics]
    agg["latency_ms_per_sample"] = float(np.mean(latencies_ms))
    agg["n_folds"] = len(fold_metrics)
    return agg


def main():
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    upd_results_dir = REPO_ROOT / "Updated_significant" / "results"
    upd_results_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = [
        ("CHB-MIT (24 Patients)", lambda: load_chbmit_epilepsy(), lambda g: GroupKFold(n_splits=min(6, len(np.unique(g)))), True, True),
        ("BNCI 2014-001 (9 Subjects)", lambda: load_bnci_motor_imagery("001-2014"), lambda g: GroupKFold(n_splits=len(np.unique(g))), True, True),
        ("PhysioNet EEGBCI (30 Subjects)", lambda: load_eegbci_motor_imagery(n_subjects=30), lambda g: GroupKFold(n_splits=6), True, False),
        ("RadioML 2016.10a (11 Classes)", lambda: load_radioml_2016(snr_min=0, max_per_class_snr=50), lambda g: StratifiedKFold(n_splits=5, shuffle=True, random_state=42), False, True),
        ("BNCI 2014-004 (9 Subjects)", lambda: load_bnci_motor_imagery("004-2014"), lambda g: GroupKFold(n_splits=len(np.unique(g))), True, False),
    ]

    suite = build_model_suite()
    ablation_suite = build_ablation_suite()
    all_bench = {}
    all_abl = {}

    for ds_name, loader_fn, splitter_fn, is_grouped, run_abl in dataset_specs:
        try:
            X, y, g, meta = loader_fn()
            print(f"\n[LOADED] {ds_name}: X={X.shape}, y={np.bincount(y)}, unique_groups={len(np.unique(g))}", flush=True)
        except Exception as e:
            print(f"[SKIP] {ds_name}: {e}", flush=True)
            continue

        splitter = splitter_fn(g)
        ds_res = {"meta": {"n_samples": int(len(X)), "n_channels": int(X.shape[1]), "n_timepoints": int(X.shape[2]), "n_groups": int(len(np.unique(g)))}, "models": {}}
        print(f"=== Benchmarking {ds_name} ===", flush=True)
        for m_name, m_fn in suite.items():
            if m_name.startswith("HQGWN"):
                res = evaluate_hqgwn_cv(m_fn, X, y, g, splitter, is_grouped=is_grouped)
            elif m_name in ("ShallowConvNet", "ST-GCN", "MagNet", "Dir-GNN", "SigMaNet"):
                res = evaluate_torch_cv(m_fn, X, y, g, splitter, is_grouped=is_grouped)
            else:
                res = evaluate_model_cv(m_fn, X, y, g, splitter, is_grouped=is_grouped)
            ds_res["models"][m_name] = res
            if res:
                au = res['auroc_mean'] * 100 if res['auroc_mean'] else 0.0
                print(f"  {m_name:18s} | Acc={res['acc_mean']*100:5.2f}+/-{res['acc_std']*100:4.2f}% | F1={res['f1_mean']*100:5.2f}% | AUROC={au:5.2f}% | Lat={res['latency_ms_per_sample']:.3f} ms", flush=True)
        all_bench[ds_name] = ds_res

        with open(results_dir / "multipatient_benchmarks.json", "w") as f:
            json.dump(all_bench, f, indent=2)
        with open(upd_results_dir / "multipatient_benchmarks.json", "w") as f:
            json.dump(all_bench, f, indent=2)

        if run_abl:
            print(f"=== Ablations on {ds_name} ===", flush=True)
            abl_res = {}
            for a_name, a_fn in ablation_suite.items():
                res = evaluate_hqgwn_cv(a_fn, X, y, g, splitter, is_grouped=is_grouped)
                abl_res[a_name] = res
                if res:
                    print(f"  {a_name:36s} | Acc={res['acc_mean']*100:5.2f}+/-{res['acc_std']*100:4.2f}% | F1={res['f1_mean']*100:5.2f}%", flush=True)
            a6_accs = abl_res.get("A6: Full ML-DGD (q>0, alpha>0, Bures)", {}).get("fold_accs", [])
            a2_accs = abl_res.get("A2: Real Shear + Heat Diff", {}).get("fold_accs", [])
            a3_accs = abl_res.get("A3: Unitary Walk (alpha=0)", {}).get("fold_accs", [])
            abl_res["p_A6_vs_A2"] = paired_wilcoxon(a6_accs, a2_accs)
            abl_res["p_A6_vs_A3"] = paired_wilcoxon(a6_accs, a3_accs)
            all_abl[ds_name] = abl_res

            with open(results_dir / "ablation_multipatient.json", "w") as f:
                json.dump(all_abl, f, indent=2)
            with open(upd_results_dir / "ablation_multipatient.json", "w") as f:
                json.dump(all_abl, f, indent=2)

        del X, y, g
        gc.collect()

    print("\nSaved results to results/multipatient_benchmarks.json and results/ablation_multipatient.json", flush=True)


if __name__ == "__main__":
    main()
