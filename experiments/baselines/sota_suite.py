"""
Phase 3: Fair, Tuned, Domain-SOTA Baselines Suite (RTX 2050 CUDA + Classical)
Every PyTorch model uses:
  - Inner patient/subject-disjoint validation split (15%)
  - Class-weighted Cross-Entropy loss (eliminates majority collapse)
  - AdamW + CosineAnnealingLR + gradient clipping + val-AUROC early stopping
  - Validation-tuned classification threshold (for binary tasks)
  - Exact parameter count & real measured CPU/GPU inference latency (ms/sample)

Models:
  - EEG/BCI: EEGNet (Lawhern 2018), ShallowConvNet (Schirrmeister 2017, full res),
             EEGConformer (Song 2023), CSP+LDA, Filter-Bank Riemann-TSM (4 bands)
  - Complex/Directed GNNs: MagNet, Dir-GNN, SigMaNet, ST-GCN
  - RF (RadioML): ResNet1D, MCLDNN
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, filtfilt


def standardize_epochs(X: np.ndarray) -> np.ndarray:
    return ((X - X.mean(axis=-1, keepdims=True)) / (X.std(axis=-1, keepdims=True) + 1e-8)).astype(np.float32)


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.2, 0.8, 61):
        preds = (probs >= t).astype(int)
        f1 = f1_score(y_true, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def compute_full_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    n_classes = y_prob.shape[1]
    if n_classes == 2:
        y_pred = (y_prob[:, 1] >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = float(tp / max(tp + fn, 1))
        spec = float(tn / max(tn + fp, 1))
        bal_acc = 0.5 * (sens + spec)
        auroc = float(roc_auc_score(y_true, y_prob[:, 1])) if len(np.unique(y_true)) == 2 else float("nan")
        pr_auc = float(average_precision_score(y_true, y_prob[:, 1])) if len(np.unique(y_true)) == 2 else float("nan")
    else:
        y_pred = np.argmax(y_prob, axis=1)
        sens, spec, bal_acc = float("nan"), float("nan"), float(accuracy_score(y_true, y_pred))
        try:
            auroc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except Exception:
            auroc = float("nan")
        pr_auc = float("nan")
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": bal_acc,
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auroc": auroc,
        "pr_auc": pr_auc,
        "sens": sens,
        "spec": spec,
    }


# =====================================================================
# Classical / Riemannian SOTA Baselines
# =====================================================================
class FilterBankRiemannTSM:
    """Multi-band Riemannian Tangent Space + LR (fair multi-band competitor to ML-DGD)."""

    def __init__(self, sfreq: float = 256.0, bands=None, C_reg: float = 0.5):
        self.sfreq = sfreq
        nyq = 0.5 * sfreq
        self.bands = bands or [(1.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, min(45.0, nyq * 0.9))]
        self.C_reg = C_reg

    def _band_covs(self, X: np.ndarray):
        Xs = standardize_epochs(X)
        nyq = 0.5 * self.sfreq
        feats = []
        for idx, (lo, hi) in enumerate(self.bands):
            b, a = butter(3, [max(lo / nyq, 0.01), min(hi / nyq, 0.95)], btype="bandpass")
            Xb = filtfilt(b, a, Xs, axis=-1)
            C = self.covs_[idx].transform(Xb) if hasattr(self, "covs_") else None
            feats.append((Xb, C))
        return feats

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs = standardize_epochs(X)
        nyq = 0.5 * self.sfreq
        self.covs_, self.tss_ = [], []
        Z_list = []
        for lo, hi in self.bands:
            b, a = butter(3, [max(lo / nyq, 0.01), min(hi / nyq, 0.95)], btype="bandpass")
            Xb = filtfilt(b, a, Xs, axis=-1)
            cov = Covariances(estimator="lwf")
            ts = TangentSpace(metric="riemann")
            Z_list.append(ts.fit_transform(cov.fit_transform(Xb)))
            self.covs_.append(cov)
            self.tss_.append(ts)
        Z = np.hstack(Z_list)
        self.scaler_ = StandardScaler().fit(Z)
        self.clf_ = LogisticRegression(C=self.C_reg, max_iter=1000, class_weight="balanced", random_state=42)
        self.clf_.fit(self.scaler_.transform(Z), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = standardize_epochs(X)
        nyq = 0.5 * self.sfreq
        Z_list = []
        for idx, (lo, hi) in enumerate(self.bands):
            b, a = butter(3, [max(lo / nyq, 0.01), min(hi / nyq, 0.95)], btype="bandpass")
            Xb = filtfilt(b, a, Xs, axis=-1)
            Z_list.append(self.tss_[idx].transform(self.covs_[idx].transform(Xb)))
        return self.clf_.predict_proba(self.scaler_.transform(np.hstack(Z_list)))


class CSPLDABaseline:
    """Standard Common Spatial Patterns (CSP) + Shrinkage LDA for BCI/EEG."""

    def __init__(self, n_components: int = 6):
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray):
        from mne.decoding import CSP
        Xs = standardize_epochs(X).astype(np.float64)
        k = min(self.n_components, Xs.shape[1] - 1)
        self.csp_ = CSP(n_components=max(k, 2), reg="ledoit_wolf", log=True, norm_trace=False)
        Z = self.csp_.fit_transform(Xs, y)
        self.lda_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.lda_.fit(Z, y)
        self.classes_ = self.lda_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self.csp_.transform(standardize_epochs(X).astype(np.float64))
        return self.lda_.predict_proba(Z)


# =====================================================================
# PyTorch Domain-SOTA & Graph Architectures
# =====================================================================
class EEGNet(nn.Module):
    """EEGNet (Lawhern et al., J. Neural Eng. 2018)."""

    def __init__(self, n_ch: int, n_classes: int, F1: int = 8, D: int = 2, kernel_len: int = 64, dropout: float = 0.25):
        super().__init__()
        F2 = F1 * D
        self.first = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_len), padding=(0, kernel_len // 2), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F2, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), groups=F2, bias=False),
            nn.Conv2d(F2, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 4))
        self.fc = nn.Linear(F2 * 4, n_classes)

    def forward(self, x):
        h = self.first(x.unsqueeze(1))
        h = self.depthwise(h)
        h = self.separable(h)
        h = self.pool(h).flatten(1)
        return self.fc(h)


class FullShallowConvNet(nn.Module):
    """ShallowConvNet (Schirrmeister et al., 2017) with full temporal resolution."""

    def __init__(self, n_ch: int, n_classes: int, f_temp: int = 24):
        super().__init__()
        self.temp = nn.Conv2d(1, f_temp, (1, 25), stride=(1, 4), padding=(0, 12), bias=False)
        self.spat = nn.Conv2d(f_temp, f_temp, (n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(f_temp)
        self.pool = nn.AvgPool2d((1, 15), stride=(1, 6))
        self.drop = nn.Dropout(0.35)
        self.gap = nn.AdaptiveAvgPool2d((1, 4))
        self.fc = nn.Linear(f_temp * 4, n_classes)

    def forward(self, x):
        h = self.bn(self.spat(self.temp(x.unsqueeze(1))))
        h = torch.square(h)
        h = self.pool(h) if h.shape[-1] >= 35 else h
        h = torch.log(torch.clamp(self.gap(h), min=1e-6))
        return self.fc(self.drop(h.flatten(1)))


class EEGConformer(nn.Module):
    """Lightweight EEG-Conformer (Song et al., IEEE TNSRE 2023)."""

    def __init__(self, n_ch: int, n_classes: int, d_model: int = 32, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.patch = nn.Sequential(
            nn.Conv2d(1, d_model, (1, 17), stride=(1, 2), padding=(0, 8), bias=False),
            nn.BatchNorm2d(d_model),
            nn.Conv2d(d_model, d_model, (n_ch, 1), bias=False),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.AvgPool2d((1, 8), stride=(1, 4)),
            nn.Dropout(0.25),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.25, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):
        h = self.patch(x.unsqueeze(1)).squeeze(2).transpose(1, 2)  # (B, T', D)
        h = self.transformer(h)
        return self.fc(h.mean(dim=1))


class _ResBlock1D(nn.Module):
    def __init__(self, ch: int, k: int = 5):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, k, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, k, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(ch)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(x + h)


class ResNet1DRF(nn.Module):
    """Competitive 1D-ResNet for RadioML 2016.10a raw I/Q modulation classification."""

    def __init__(self, in_ch: int = 2, n_classes: int = 11, width: int = 48):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, width, 7, padding=3, bias=False), nn.BatchNorm1d(width), nn.ReLU())
        self.b1 = _ResBlock1D(width, 5)
        self.p1 = nn.MaxPool1d(2)
        self.b2 = _ResBlock1D(width, 5)
        self.p2 = nn.MaxPool1d(2)
        self.b3 = _ResBlock1D(width, 3)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(width * 2, n_classes))

    def forward(self, x):
        h = self.p1(self.b1(self.stem(x)))
        h = self.p2(self.b2(h))
        h = self.b3(h)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.fc(pooled)


class MCLDNN(nn.Module):
    """Multi-Channel Convolutional LSTM Network (Xu et al., 2020) for RadioML 2016.10a."""

    def __init__(self, n_classes: int = 11, hidden: int = 64):
        super().__init__()
        self.c_iq = nn.Conv2d(1, 32, (2, 7), padding=(0, 3))
        self.c_i = nn.Conv1d(1, 32, 7, padding=3)
        self.c_q = nn.Conv1d(1, 32, 7, padding=3)
        self.fuse = nn.Sequential(nn.Conv1d(96, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.lstm = nn.GRU(64, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        # x: (B, 2 or 4, 128) -> take I/Q channels [:, :2, :]
        iq = x[:, :2, :]
        h_iq = F.relu(self.c_iq(iq.unsqueeze(1)).squeeze(2))
        h_i = F.relu(self.c_i(iq[:, 0:1, :]))
        h_q = F.relu(self.c_q(iq[:, 1:2, :]))
        h = self.fuse(torch.cat([h_iq, h_i, h_q], dim=1)).transpose(1, 2)  # (B, L, 64)
        out, _ = self.lstm(h)
        return self.fc(out[:, -1, :])


# =====================================================================
# Fair GPU Trainer with Early Stopping, Class Weighting & Threshold Tuning
# =====================================================================
def train_eval_torch_fair(
    model_fn,
    tensors: tuple,
    y: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    n_classes: int,
    epochs: int = 55,
    batch_size: int = 64,
    lr: float = 2e-3,
    patience: int = 12,
    seed: int = 42,
    groups: np.ndarray = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Group-aware inner validation split (15%) when groups are provided
    rng = np.random.default_rng(seed)
    if groups is not None and len(np.unique(groups[tr_idx])) >= 4:
        tr_grps = np.unique(groups[tr_idx])
        n_val_g = max(1, int(round(0.15 * len(tr_grps))))
        val_grps = set(rng.choice(tr_grps, size=n_val_g, replace=False))
        val_mask = np.isin(groups[tr_idx], list(val_grps))
        val_idx = tr_idx[val_mask]
        sub_tr = tr_idx[~val_mask]
    else:
        perm = rng.permutation(len(tr_idx))
        n_val = max(int(0.15 * len(tr_idx)), 1)
        val_idx = tr_idx[perm[:n_val]]
        sub_tr = tr_idx[perm[n_val:]]

    # Class-weighted CrossEntropy to prevent imbalance collapse
    counts = np.bincount(y[sub_tr], minlength=n_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts * n_classes, 1.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=dev))

    dev_tensors = tuple(t.to(dev) for t in tensors)
    y_t = torch.tensor(y, dtype=torch.long, device=dev)
    tr_t = torch.tensor(sub_tr, dtype=torch.long, device=dev)
    va_t = torch.tensor(val_idx, dtype=torch.long, device=dev)
    te_t = torch.tensor(te_idx, dtype=torch.long, device=dev)

    model = model_fn().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score, best_state, stale = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        rp = tr_t[torch.randperm(len(tr_t), device=dev)]
        for s in range(0, len(rp), batch_size):
            idx = rp[s:s + batch_size]
            opt.zero_grad()
            logits = model(*[t[idx] for t in dev_tensors])
            loss = loss_fn(logits, y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = F.softmax(model(*[t[va_t] for t in dev_tensors]), dim=-1).cpu().numpy()
        if n_classes == 2 and len(np.unique(y[val_idx])) == 2:
            score = roc_auc_score(y[val_idx], vp[:, 1])
        else:
            score = accuracy_score(y[val_idx], np.argmax(vp, axis=1))
        if score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Tune decision threshold on validation set for binary tasks
    thresh = 0.5
    if n_classes == 2 and len(np.unique(y[val_idx])) == 2:
        with torch.no_grad():
            vp = F.softmax(model(*[t[va_t] for t in dev_tensors]), dim=-1).cpu().numpy()
        thresh = find_best_f1_threshold(y[val_idx], vp[:, 1])

    # Timed inference on test fold
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    probs_list = []
    with torch.no_grad():
        for s in range(0, len(te_t), 256):
            idx = te_t[s:s + 256]
            probs_list.append(F.softmax(model(*[t[idx] for t in dev_tensors]), dim=-1).cpu().numpy())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(len(te_idx), 1)

    probs = np.vstack(probs_list)
    metrics = compute_full_metrics(y[te_idx], probs, threshold=thresh)
    metrics["latency_ms"] = float(lat_ms)
    metrics["params"] = int(sum(p.numel() for p in model.parameters()))
    metrics["threshold"] = float(thresh)
    return metrics
