"""Training loop with early stopping and checkpointing."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from volsurf.models import build_model
from volsurf.models.losses import SurfaceLoss
from volsurf.models.neural import Ensemble, Shrunk
from volsurf.surface.build import SurfaceHistory
from volsurf.surface.grid import SurfaceGrid
from volsurf.training.dataset import Normalizer, Split, SurfaceWindows, chronological_split


@dataclass
class TrainConfig:
    model: str = "convlstm"
    model_kwargs: dict = field(default_factory=dict)
    lookback: int = 20
    horizon: int = 1
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 10
    grad_clip: float = 1.0
    lam_calendar: float = 1.0
    lam_butterfly: float = 1.0
    val_frac: float = 0.15
    test_frac: float = 0.15
    use_exo: bool = True  # feed spot returns and realised vols next to the surfaces
    factors: int = 0  # > 0: network works on this many principal components
    shrink: bool = True  # scale forecasts by alpha in [0, 1] fitted on validation
    n_seeds: int = 1  # > 1 trains an ensemble and averages it
    seed: int = 0
    threads: int = 0  # 0 = torch default


@dataclass
class TrainResult:
    model: torch.nn.Module
    windows: SurfaceWindows
    split: Split
    history: list[dict]  # history of the first ensemble member
    config: TrainConfig
    best_epoch: int


def _to_tensors(arrays):
    return [torch.from_numpy(a) for a in arrays]


@torch.no_grad()
def predict_changes(model, x_surf, x_exo, batch_size=256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x_surf), batch_size):
        out.append(model(x_surf[i : i + batch_size], x_exo[i : i + batch_size]))
    return torch.cat(out).numpy()


def factor_basis(windows: SurfaceWindows, train_idx: np.ndarray, k: int):
    """PCA of the normalised training surfaces -> (encoder, decoder) for FactorWrapper."""
    n = windows.norm
    hi = int(train_idx.max())
    X = ((windows.iv[: hi + 1] - n.iv_mean) / n.iv_std).reshape(hi + 1, -1)
    _, _, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    comp = vt[:k]
    # a change of 1 in score j moves normalised level by comp[j]; convert that
    # to the normalised-change units the loss works in
    decoder = comp * (n.iv_std / n.dy_std).reshape(1, -1)
    return comp, decoder


def fit_alpha(pred: np.ndarray, real: np.ndarray, horizon: int, n_se: float = 1.0) -> float:
    """How much of a forecast change to keep, from held-out data.

    beta = least squares scale of the forecast change against the real change.
    We keep only what the evidence supports: alpha = beta - n_se * se(beta),
    clipped to [0, 1]. The standard error uses one number per date and a
    Newey-West correction, because forecasts on nearby dates overlap. A model
    with no real signal gets alpha ~ 0 and falls back to persistence.
    """
    n = len(pred)
    a = (pred * real).reshape(n, -1).sum(1)
    b = (pred * pred).reshape(n, -1).sum(1)
    if b.sum() <= 0:
        return 0.0
    beta = a.sum() / b.sum()
    e = a - beta * b
    lags = max(horizon, 1)
    var = e @ e
    for lag in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag])
    se = np.sqrt(max(var, 0.0)) / b.sum()
    return float(np.clip(beta - n_se * se, 0.0, 1.0))


def shrinkage_alpha(model, windows: SurfaceWindows, idx: np.ndarray) -> float:
    xs, xe, y, _ = windows.arrays(idx)
    p = predict_changes(model, torch.from_numpy(xs), torch.from_numpy(xe))
    return fit_alpha(p, y, windows.horizon)


def _make_model(cfg: TrainConfig, grid, n_exo: int):
    return build_model(
        cfg.model, grid.shape, n_exo, cfg.lookback, factors=cfg.factors, **cfg.model_kwargs
    )


def fit_one(windows: SurfaceWindows, split: Split, cfg: TrainConfig, seed: int, verbose=True):
    """Train one network on split.train with early stopping on split.val."""
    torch.manual_seed(seed)
    norm = windows.norm
    xs_tr, xe_tr, y_tr, today_tr = _to_tensors(windows.arrays(split.train))
    xs_va, xe_va, y_va, today_va = _to_tensors(windows.arrays(split.val))

    grid = windows.hist.grid
    model = _make_model(cfg, grid, xe_tr.shape[-1])
    if cfg.factors:
        model.set_basis(*factor_basis(windows, split.train, cfg.factors))
    loss_fn = SurfaceLoss(grid, norm.dy_std, cfg.lam_calendar, cfg.lam_butterfly)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)

    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        # Persistence predicts zero change, so its normalised MSE is mean(y^2).
        print(
            f"model={cfg.model} seed={seed} params={n_params:,} train={len(split.train)} "
            f"val={len(split.val)}  persistence val mse={float(y_va.pow(2).mean()):.4f}"
        )

    best_val, best_state, best_epoch, bad_epochs = np.inf, None, -1, 0
    history = []
    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(xs_tr))
        sums = {"total": 0.0, "mse": 0.0, "calendar": 0.0, "butterfly": 0.0}
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i : i + cfg.batch_size]
            pred = model(xs_tr[b], xe_tr[b])
            loss, parts = loss_fn(pred, y_tr[b], today_tr[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            for key in sums:
                if key in parts:
                    sums[key] += parts[key].item() * len(b)
        sched.step()

        pred_va = torch.from_numpy(predict_changes(model, xs_va, xe_va))
        with torch.no_grad():
            val_loss, val_parts = loss_fn(pred_va, y_va, today_va)
        row = {
            "epoch": epoch,
            **{f"train_{k}": v / len(perm) for k, v in sums.items()},
            "val_mse": val_parts["mse"].item(),
            "val_total": val_loss.item(),
            "seconds": time.time() - t0,
        }
        history.append(row)
        if verbose:
            print(
                f"  epoch {epoch:3d}  train {row['train_mse']:.4f}  val {row['val_mse']:.4f}"
                f"  ({row['seconds']:.1f}s)"
            )

        if row["val_total"] < best_val - 1e-6:
            best_val, best_epoch, bad_epochs = row["val_total"], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                if verbose:
                    print(f"  early stop, best epoch {best_epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def train(
    hist: SurfaceHistory,
    cfg: TrainConfig,
    out_dir: str | Path | None = None,
    verbose=True,
    split: Split | None = None,
):
    """Train a model (or a seed ensemble). The normaliser only sees training dates."""
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    windows = SurfaceWindows(hist, cfg.lookback, cfg.horizon, cfg.use_exo)
    if split is None:
        split = chronological_split(
            len(hist), cfg.lookback, cfg.horizon, cfg.val_frac, cfg.test_frac
        )
    windows.fit_normalizer(split.train)

    members, first_history, first_best = [], None, -1
    for i in range(cfg.n_seeds):
        model, history, best_epoch = fit_one(windows, split, cfg, cfg.seed + i, verbose)
        members.append(model)
        if first_history is None:
            first_history, first_best = history, best_epoch
    model = members[0] if cfg.n_seeds == 1 else Ensemble(members)
    alpha = shrinkage_alpha(model, windows, split.val) if cfg.shrink else 1.0
    if verbose and cfg.shrink:
        print(f"  shrinkage alpha fitted on validation: {alpha:.3f}")
    model = Shrunk(model, alpha)

    result = TrainResult(model, windows, split, first_history, cfg, first_best)
    if out_dir is not None:
        save_checkpoint(result, out_dir)
    return result


def save_checkpoint(result: TrainResult, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid = result.windows.hist.grid
    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "config": asdict(result.config),
            "normalizer": result.windows.norm.to_dict(),
            "grid": {"tenors_days": list(grid.tenors_days), "moneyness": list(grid.moneyness)},
            "n_exo": int(result.windows.exo.shape[1]),
            "best_epoch": result.best_epoch,
        },
        out / "model.pt",
    )
    (out / "history.json").write_text(json.dumps(result.history, indent=1))
    return out / "model.pt"


def load_checkpoint(path: str | Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    grid = SurfaceGrid(tuple(ckpt["grid"]["tenors_days"]), tuple(ckpt["grid"]["moneyness"]))
    members = [_make_model(cfg, grid, ckpt["n_exo"]) for _ in range(cfg.n_seeds)]
    model = Shrunk(members[0] if cfg.n_seeds == 1 else Ensemble(members))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, Normalizer.from_dict(ckpt["normalizer"]), grid
