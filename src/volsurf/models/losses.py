"""Training loss with no-arbitrage penalties.

A network trained only on squared error can output surfaces that no market
could produce: total variance that falls with maturity (calendar arbitrage) or
a smile so bent that the implied density goes negative (butterfly arbitrage).
We add soft penalties for both, computed on the predicted surface in a fully
differentiable way, so the network learns to stay inside the arbitrage-free
region.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from volsurf.surface.grid import SurfaceGrid, calendar_interp


class ArbitragePenalty(nn.Module):
    def __init__(self, grid: SurfaceGrid):
        super().__init__()
        lo, hi, frac = calendar_interp(grid)
        k = grid.k()
        self.register_buffer("tau", torch.tensor(grid.tau, dtype=torch.float32))
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.long))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.long))
        self.register_buffer("frac", torch.tensor(frac, dtype=torch.float32))
        self.register_buffer("k_mid", torch.tensor(k[:, 1:-1], dtype=torch.float32))
        self.register_buffer("dk", torch.tensor(k[:, 1:2] - k[:, 0:1], dtype=torch.float32))
        self.n_rows = grid.shape[0]

    def total_variance(self, iv: torch.Tensor) -> torch.Tensor:
        return iv.clamp_min(1e-4) ** 2 * self.tau[:, None]

    def calendar(self, w: torch.Tensor) -> torch.Tensor:
        """Mean squared relative calendar violation, (B, T, M) -> (B,)."""
        B = w.shape[0]
        nxt_rows = w[:, 1:, :]  # (B, T-1, M)
        lo = self.lo.expand(B, -1, -1)
        hi = self.hi.expand(B, -1, -1)
        nxt = (
            torch.gather(nxt_rows, 2, lo) * (1 - self.frac)
            + torch.gather(nxt_rows, 2, hi) * self.frac
        )
        cur = w[:, :-1, :]
        rel_gap = (nxt - cur) / cur.detach().clamp_min(1e-6)
        return torch.relu(-rel_gap).pow(2).mean(dim=(1, 2))

    def butterfly(self, w: torch.Tensor) -> torch.Tensor:
        """Mean squared negative part of Durrleman's g, (B, T, M) -> (B,)."""
        wc = w[..., 1:-1].clamp_min(1e-8)
        w1 = (w[..., 2:] - w[..., :-2]) / (2 * self.dk)
        w2 = (w[..., 2:] - 2 * w[..., 1:-1] + w[..., :-2]) / self.dk**2
        k = self.k_mid
        g = (1 - k * w1 / (2 * wc)) ** 2 - 0.25 * w1**2 * (1 / wc + 0.25) + 0.5 * w2
        return torch.relu(-g).pow(2).mean(dim=(1, 2))

    def forward(self, iv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.total_variance(iv)
        return self.calendar(w).mean(), self.butterfly(w).mean()


class SurfaceLoss(nn.Module):
    """MSE on the normalised change + lambda * (calendar + butterfly penalties)."""

    def __init__(self, grid: SurfaceGrid, dy_std: np.ndarray, lam_calendar=1.0, lam_butterfly=1.0):
        super().__init__()
        self.arb = ArbitragePenalty(grid)
        self.register_buffer("dy_std", torch.tensor(dy_std, dtype=torch.float32))
        self.lam_calendar = lam_calendar
        self.lam_butterfly = lam_butterfly

    def forward(self, pred_norm, target_norm, today_iv):
        mse = (pred_norm - target_norm).pow(2).mean()
        parts = {"mse": mse}
        total = mse
        if self.lam_calendar or self.lam_butterfly:
            iv_pred = today_iv + pred_norm * self.dy_std
            cal, fly = self.arb(iv_pred)
            total = total + self.lam_calendar * cal + self.lam_butterfly * fly
            parts.update(calendar=cal, butterfly=fly)
        parts["total"] = total
        return total, parts
