"""Regression of noisy few-path labels on the parameters (Huge and Savine, 2020).

The labels are unbiased estimates of (A, K), so least squares over many parameter
points learns the price legs. Values only: the pathwise derivative of a discontinuous
payoff misses the jump terms and is biased.

Loss: MSE on standardised labels, equal weight on A and K.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch

from autocall.surrogate.model import SurrogateMLP


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 8192
    lr: float = 2e-3
    min_lr: float = 1e-5
    max_epochs: int = 120  # length of the cosine schedule
    stop_patience: int = 20
    max_seconds: float = 330.0
    val_fraction: float = 0.05
    seed: int = 0


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train_surrogate(model: SurrogateMLP, x: np.ndarray, y: np.ndarray, cfg: TrainConfig, device: str) -> dict:
    """Fit `model` in place on (x, y); returns the training history and summary."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(x.shape[0])
    n_val = max(1, int(round(cfg.val_fraction * x.shape[0])))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    model.to(device)
    to = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    with torch.no_grad():
        xtr, ytr = model.normalise(to(x[tr_idx])), model.standardise(to(y[tr_idx]))
        xva, yva = model.normalise(to(x[val_idx])), model.standardise(to(y[val_idx]))

    opt = torch.optim.Adam(model.net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs, eta_min=cfg.min_lr)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    def val_loss() -> np.ndarray:
        model.eval()
        with torch.no_grad():
            se = torch.zeros(2, device=device)
            for s in range(0, xva.shape[0], 65536):
                se += ((model.net(xva[s : s + 65536]) - yva[s : s + 65536]) ** 2).sum(dim=0)
        model.train()
        return (se / xva.shape[0]).cpu().numpy()

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_loss_A": [], "val_loss_K": [], "lr": []}
    best, best_state, best_epoch, since_best = np.inf, None, 0, 0
    t0 = time.perf_counter()
    n_tr = xtr.shape[0]
    stop_reason = "max_epochs"
    for epoch in range(1, cfg.max_epochs + 1):
        order = torch.randperm(n_tr, generator=gen).to(device)
        tot = torch.zeros((), device=device)
        for s in range(0, n_tr, cfg.batch_size):
            idx = order[s : s + cfg.batch_size]
            loss = ((model.net(xtr[idx]) - ytr[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * idx.shape[0]
        vl = val_loss()
        v = float(vl.mean())
        history["epoch"].append(epoch)
        history["train_loss"].append(float(tot) / n_tr)
        history["val_loss"].append(v)
        history["val_loss_A"].append(float(vl[0]))
        history["val_loss_K"].append(float(vl[1]))
        history["lr"].append(opt.param_groups[0]["lr"])
        sched.step()
        if v < best * (1 - 1e-5):
            best, best_epoch, since_best = v, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            since_best += 1
        if since_best >= cfg.stop_patience:
            stop_reason = "early_stopping"
            break
        if time.perf_counter() - t0 > cfg.max_seconds:
            stop_reason = "time_budget"
            break

    model.load_state_dict(best_state)
    model.eval()
    return {
        "history": history,
        "best_epoch": best_epoch,
        "epochs_run": history["epoch"][-1],
        "best_val_loss": best,
        "stop_reason": stop_reason,
        "train_seconds": time.perf_counter() - t0,
        "n_train": int(n_tr),
        "n_val": int(n_val),
        "device": device,
        "val_index": val_idx,
    }
