"""
Authentic Baselines for Multi-Patient & Multi-Domain Benchmarks:
  1. Fixed Barachant Riemannian Baselines (pyriemann Covariances('lwf') + MDM / TangentSpace+LR)
  2. ShallowConvNet (Schirrmeister et al., 2017) in PyTorch
  3. ST-GCN (Spatio-Temporal Graph Conv Net) in PyTorch
  4. MagNet (Zhang et al., NeurIPS 2021) Complex Magnetic-Laplacian GNN in PyTorch
  5. Dir-GNN (Rossi et al., LoG 2023) Directed Graph Neural Network in PyTorch
  6. SigMaNet (Fiorini et al., 2023) Signed-Magnetic Laplacian GNN in PyTorch
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from pyriemann.estimation import Covariances
from pyriemann.classification import MDM
from pyriemann.tangentspace import TangentSpace

from hqgwn.hydro.laplacian import build_magnetic_laplacian_batch


def _standardize_epochs(X: np.ndarray) -> np.ndarray:
    """Channel-wise zero-mean unit-variance per epoch to prevent scale collapse (e.g. Volts vs uV)."""
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True) + 1e-8
    return (X - mean) / std


# =====================================================================
# 1. Fixed Barachant Riemannian Baselines (pyriemann)
# =====================================================================
class RiemannianMDMBaseline(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator: str = "lwf", metric: str = "riemann"):
        self.estimator = estimator
        self.metric = metric

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs = _standardize_epochs(X)
        self.cov_ = Covariances(estimator=self.estimator)
        self.mdm_ = MDM(metric=self.metric)
        C = self.cov_.fit_transform(Xs)
        self.mdm_.fit(C, y)
        self.classes_ = self.mdm_.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        C = self.cov_.transform(_standardize_epochs(X))
        return self.mdm_.predict(C)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        C = self.cov_.transform(_standardize_epochs(X))
        return self.mdm_.predict_proba(C)


class RiemannianTSMBaseline(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator: str = "lwf", metric: str = "riemann", C_reg: float = 1.0):
        self.estimator = estimator
        self.metric = metric
        self.C_reg = C_reg

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xs = _standardize_epochs(X)
        self.cov_ = Covariances(estimator=self.estimator)
        self.ts_ = TangentSpace(metric=self.metric)
        self.scaler_ = StandardScaler()
        self.clf_ = LogisticRegression(C=self.C_reg, max_iter=1000, random_state=42)
        C = self.cov_.fit_transform(Xs)
        Z = self.ts_.fit_transform(C)
        Z = self.scaler_.fit_transform(Z)
        self.clf_.fit(Z, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(self.ts_.transform(self.cov_.transform(_standardize_epochs(X))))
        return self.clf_.predict(Z)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(self.ts_.transform(self.cov_.transform(_standardize_epochs(X))))
        return self.clf_.predict_proba(Z)


# =====================================================================
# 2. PyTorch Neural & Complex/Directed GNN Architectures
# =====================================================================
class _ShallowConvNet(nn.Module):
    def __init__(self, n_ch: int, n_classes: int, f_temp: int = 24):
        super().__init__()
        self.temp_conv = nn.Conv2d(1, f_temp, kernel_size=(1, 15), stride=(1, 4), padding=(0, 7), bias=False)
        self.spat_conv = nn.Conv2d(f_temp, f_temp, kernel_size=(n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(f_temp)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(f_temp, n_classes)

    def forward(self, x):
        # x: (B, M, L) -> (B, 1, M, L)
        h = self.temp_conv(x.unsqueeze(1))
        h = self.spat_conv(h)
        h = self.bn(h)
        h = torch.square(h)
        h = torch.log(torch.clamp(h.mean(dim=-1).squeeze(-1), min=1e-6))
        return self.fc(self.drop(h))


class _STGCN(nn.Module):
    def __init__(self, n_ch: int, n_classes: int, hidden: int = 32):
        super().__init__()
        self.t1 = nn.Conv1d(1, hidden, kernel_size=9, stride=4, padding=4)
        self.g1 = nn.Linear(hidden, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x, adj):
        # x: (B, M, L), adj: (B, M, M) real normalized
        B, M, L = x.shape
        h = F.gelu(self.t1(x[:, :, ::2].reshape(B * M, 1, -1)))
        h = h.mean(dim=-1).reshape(B, M, -1)
        h = F.gelu(self.g1(torch.bmm(adj, h)))
        h = self.bn(h.mean(dim=1))
        return self.fc(h)


class _MagNet(nn.Module):
    """Complex Hermitian Magnetic-Laplacian GNN (Zhang et al., NeurIPS 2021)."""
    def __init__(self, n_ch: int, in_feats: int, n_classes: int, hidden: int = 32):
        super().__init__()
        self.enc_re = nn.Linear(in_feats, hidden)
        self.enc_im = nn.Linear(in_feats, hidden)
        self.w1_re = nn.Linear(hidden, hidden, bias=False)
        self.w1_im = nn.Linear(hidden, hidden, bias=False)
        self.w2_re = nn.Linear(hidden, hidden, bias=False)
        self.w2_im = nn.Linear(hidden, hidden, bias=False)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def _complex_conv(self, h_re, h_im, L_re, L_im, w_re, w_im):
        # L * h = (L_re h_re - L_im h_im) + i (L_re h_im + L_im h_re)
        lh_re = torch.bmm(L_re, h_re) - torch.bmm(L_im, h_im)
        lh_im = torch.bmm(L_re, h_im) + torch.bmm(L_im, h_re)
        out_re = w_re(lh_re) - w_im(lh_im)
        out_im = w_re(lh_im) + w_im(lh_re)
        return F.relu(out_re), F.relu(out_im)

    def forward(self, node_feats, L_re, L_im):
        h_re = F.relu(self.enc_re(node_feats))
        h_im = F.relu(self.enc_im(node_feats))
        h_re, h_im = self._complex_conv(h_re, h_im, L_re, L_im, self.w1_re, self.w1_im)
        h_re, h_im = self._complex_conv(h_re, h_im, L_re, L_im, self.w2_re, self.w2_im)
        pooled = torch.cat([h_re.mean(dim=1), h_im.mean(dim=1)], dim=-1)
        return self.fc(pooled)


class _DirGNN(nn.Module):
    """Directed Graph Neural Network (Rossi et al., LoG 2023) with bidirectional aggregation."""
    def __init__(self, in_feats: int, n_classes: int, hidden: int = 32):
        super().__init__()
        self.enc = nn.Linear(in_feats, hidden)
        self.w_self1 = nn.Linear(hidden, hidden)
        self.w_in1 = nn.Linear(hidden, hidden, bias=False)
        self.w_out1 = nn.Linear(hidden, hidden, bias=False)
        self.w_self2 = nn.Linear(hidden, hidden)
        self.w_in2 = nn.Linear(hidden, hidden, bias=False)
        self.w_out2 = nn.Linear(hidden, hidden, bias=False)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, node_feats, A_in, A_out):
        h = F.gelu(self.enc(node_feats))
        h = F.gelu(self.w_self1(h) + self.w_in1(torch.bmm(A_in, h)) + self.w_out1(torch.bmm(A_out, h)))
        h = F.gelu(self.w_self2(h) + self.w_in2(torch.bmm(A_in, h)) + self.w_out2(torch.bmm(A_out, h)))
        return self.fc(h.mean(dim=1))


class _SigMaNet(nn.Module):
    """Signed-Magnetic Laplacian GNN (Fiorini et al., 2023)."""
    def __init__(self, in_feats: int, n_classes: int, hidden: int = 32):
        super().__init__()
        self.net = _MagNet(0, in_feats, n_classes, hidden=hidden)

    def forward(self, node_feats, L_re, L_im):
        return self.net(node_feats, L_re, L_im)


# =====================================================================
# 3. Sklearn-Compliant PyTorch Wrapper
# =====================================================================
class TorchGraphBaseline(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        arch: str = "magnet",
        epochs: int = 15,
        batch_size: int = 128,
        lr: float = 3e-3,
        hidden: int = 32,
        q_phase: float = 0.25,
        random_state: int = 42,
    ):
        self.arch = arch
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.hidden = hidden
        self.q_phase = q_phase
        self.random_state = random_state

    def _prepare_inputs(self, X: np.ndarray):
        Xs = _standardize_epochs(X)
        N, M, L = Xs.shape
        if self.arch == "shallow_conv":
            return (torch.tensor(Xs, dtype=torch.float32),)

        # Build node summary features (band/temporal stats: mean, std, rms, peak, 4 spectral quantiles)
        fft_mag = np.abs(np.fft.rfft(Xs, axis=-1))
        bands = np.array_split(fft_mag, 4, axis=-1)
        band_pow = np.stack([np.log1p(np.mean(b ** 2, axis=-1)) for b in bands], axis=-1)  # (N, M, 4)
        t_stats = np.stack([
            Xs.mean(axis=-1),
            Xs.std(axis=-1),
            np.sqrt(np.mean(Xs ** 2, axis=-1)),
            np.max(np.abs(Xs), axis=-1),
        ], axis=-1)
        node_feats = np.concatenate([t_stats, band_pow], axis=-1)  # (N, M, 8)

        # Chunk magnetic Laplacian construction to cap peak RAM
        L_chunks, W_chunks = [], []
        for s in range(0, N, 32):
            Lq_c, _, W_c, _ = build_magnetic_laplacian_batch(Xs[s:s + 32], use_phase_weights=True, q_phase=self.q_phase)
            L_chunks.append(Lq_c)
            W_chunks.append(W_c)
        L_q = np.concatenate(L_chunks, axis=0)
        W_b = np.concatenate(W_chunks, axis=0)
        if self.arch == "stgcn":
            # Normalized real adjacency from W_b
            deg = np.sum(W_b, axis=-1, keepdims=True) + 1e-8
            A_norm = W_b / np.sqrt(deg * np.swapaxes(deg, -1, -2))
            return (
                torch.tensor(Xs, dtype=torch.float32),
                torch.tensor(A_norm, dtype=torch.float32),
            )
        elif self.arch in ("magnet", "sigmanet"):
            if self.arch == "sigmanet":
                # Signed-magnetic: incorporate signed Pearson correlation into real part
                corr = np.einsum("nml,nkl->nmk", Xs, Xs) / max(L, 1)
                L_q = L_q - 0.1 * corr
            return (
                torch.tensor(node_feats, dtype=torch.float32),
                torch.tensor(np.real(L_q), dtype=torch.float32),
                torch.tensor(np.imag(L_q), dtype=torch.float32),
            )
        elif self.arch == "dirgnn":
            # Directed adjacency from positive/negative imaginary phase-lag flux
            im_flux = np.imag(L_q)
            A_pos = np.maximum(-im_flux, 0.0)
            A_neg = np.maximum(im_flux, 0.0)
            A_in = A_pos / (A_pos.sum(axis=-1, keepdims=True) + 1e-8)
            A_out = A_neg / (A_neg.sum(axis=-1, keepdims=True) + 1e-8)
            return (
                torch.tensor(node_feats, dtype=torch.float32),
                torch.tensor(A_in, dtype=torch.float32),
                torch.tensor(A_out, dtype=torch.float32),
            )
        raise ValueError(f"Unknown arch: {self.arch}")

    def _build_model(self, n_ch: int, n_classes: int, in_feats: int = 8) -> nn.Module:
        if self.arch == "shallow_conv":
            return _ShallowConvNet(n_ch, n_classes, f_temp=self.hidden)
        if self.arch == "stgcn":
            return _STGCN(n_ch, n_classes, hidden=self.hidden)
        if self.arch == "magnet":
            return _MagNet(n_ch, in_feats, n_classes, hidden=self.hidden)
        if self.arch == "dirgnn":
            return _DirGNN(in_feats, n_classes, hidden=self.hidden)
        if self.arch == "sigmanet":
            return _SigMaNet(in_feats, n_classes, hidden=self.hidden)
        raise ValueError(f"Unknown arch: {self.arch}")

    def fit(self, X: np.ndarray, y: np.ndarray):
        tensors = self._prepare_inputs(X)
        return self.fit_prepared(tensors, y, n_ch=X.shape[1])

    def fit_prepared(self, tensors: tuple, y: np.ndarray, n_ch: int):
        torch.manual_seed(self.random_state)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.device_ = torch.device("cpu")

        y_t = torch.tensor(y_idx, dtype=torch.long)
        N = len(y_t)
        self.model_ = self._build_model(n_ch, len(self.classes_)).to(self.device_)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()

        self.model_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(N)
            for s in range(0, N, self.batch_size):
                idx = perm[s:s + self.batch_size]
                xs = [t[idx] for t in tensors]
                yb = y_t[idx]
                opt.zero_grad()
                logits = self.model_(*xs)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
        return self

    def predict_proba_prepared(self, tensors: tuple) -> np.ndarray:
        self.model_.eval()
        probs_list = []
        n_samples = len(tensors[0])
        with torch.no_grad():
            for i in range(0, n_samples, 256):
                xs = [t[i:i + 256].to(self.device_) for t in tensors]
                logits = self.model_(*xs)
                probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs_list)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba_prepared(self._prepare_inputs(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.model_.parameters() if p.requires_grad)
