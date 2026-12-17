"""1-D CNNs used in the revision (PyTorch implementation).

CNNFeat : the architecture of the submitted manuscript, applied to a p x 1 feature vector
          Conv1D(64,k3) -> Conv1D(128,k3) -> Conv1D(256,k3) (ReLU, 'same') -> Flatten
          -> Dense(128, ReLU) -> Dropout(0.5) -> Dense(C)
CNNRaw  : beat-level network for MIT-BIH, input 192 x 2
          3 x [Conv1D(32/64/128, k=7/5/3, no bias) -> BatchNorm -> ReLU -> MaxPool(2)]
          -> GlobalAvgPool -> [concat RR] -> Dropout(0.5) -> Dense(64, ReLU) -> Dense(C)
Training: Adam(lr=1e-3), cross-entropy (optionally class-balanced), batch 128,
          early stopping on validation loss with best weights restored; the validation
          set is a stratified 10 % of the TRAINING data.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

torch.set_num_threads(max(1, torch.get_num_threads()))


class CNNFeat(nn.Module):
    def __init__(self, n_in: int, n_cls: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding="same"), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding="same"), nn.ReLU(),
            nn.Conv1d(128, 256, 3, padding="same"), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(256 * n_in, 128), nn.ReLU(), nn.Dropout(0.5),
                                  nn.Linear(128, n_cls))

    def forward(self, x, rr=None):          # x: (B, p)
        return self.head(self.conv(x[:, None, :]))


class CNNRaw(nn.Module):
    def __init__(self, n_rr: int, n_cls: int, in_ch: int = 2):
        super().__init__()
        layers, c = [], in_ch
        for f, k in [(32, 7), (64, 5), (128, 3)]:
            layers += [nn.Conv1d(c, f, k, padding="same", bias=False), nn.BatchNorm1d(f), nn.ReLU(), nn.MaxPool1d(2)]
            c = f
        self.conv = nn.Sequential(*layers)
        self.n_rr = n_rr
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(128 + n_rr, 64), nn.ReLU(), nn.Linear(64, n_cls))

    def forward(self, x, rr=None):          # x: (B, 192, 2)
        z = self.conv(x.transpose(1, 2)).mean(dim=2)
        if self.n_rr:
            z = torch.cat([z, rr], dim=1)
        return self.head(z)


def _tensors(X, idx):
    if isinstance(X, (list, tuple)):
        return [torch.as_tensor(np.asarray(x[idx]), dtype=torch.float32) for x in X]
    return [torch.as_tensor(np.asarray(X[idx]), dtype=torch.float32)]


def fit(model: nn.Module, X, y: np.ndarray, seed: int, epochs: int = 40, patience: int = 6,
        balanced: bool = True, batch: int = 128, lr: float = 1e-3) -> nn.Module:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=0.1, stratify=y, random_state=seed)
    w = None
    if balanced:
        cls = np.unique(y[tr])
        cw = np.ones(int(y.max()) + 1)
        cw[cls] = compute_class_weight("balanced", classes=cls, y=y[tr])
        w = torch.as_tensor(cw, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xva = _tensors(X, va)
    yva = torch.as_tensor(y[va], dtype=torch.long)
    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(tr)
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            xb = _tensors(X, b)
            opt.zero_grad()
            loss = loss_fn(model(*xb), torch.as_tensor(y[b], dtype=torch.long))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(*Xva), yva).item()
        if vl < best - 1e-5:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model


def predict_proba(model: nn.Module, X, batch: int = 2048) -> np.ndarray:
    model.eval()
    n = len(X[0]) if isinstance(X, (list, tuple)) else len(X)
    out = []
    with torch.no_grad():
        for s in range(0, n, batch):
            xb = _tensors(X, np.arange(s, min(n, s + batch)))
            out.append(torch.softmax(model(*xb), dim=1).numpy())
    return np.concatenate(out)
