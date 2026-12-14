"""Neural surface forecasters.

All models share one interface:

    forward(x_surf, x_exo) -> predicted normalised change, shape (B, T, M)

    x_surf  (B, L, T, M)  last L normalised surfaces
    x_exo   (B, L, F)     last L days of market features

They all predict the change of the surface (residual forecasting), so a model
that outputs zeros is exactly the persistence forecast. The final layer is
initialised at zero so training starts from persistence and has to earn any
deviation from it.
"""

from __future__ import annotations

import torch
from torch import nn


def _zero_init(layer: nn.Module) -> nn.Module:
    for p in layer.parameters():
        nn.init.zeros_(p)
    return layer


class MLPForecaster(nn.Module):
    """Flatten the recent surfaces and features, then a feed-forward network."""

    def __init__(self, grid_shape, n_exo, lookback, hidden=256, depth=3, dropout=0.1, use_days=5):
        super().__init__()
        T, M = grid_shape
        self.grid_shape = grid_shape
        self.use_days = min(use_days, lookback)
        d_in = self.use_days * (T * M + n_exo)
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.head = _zero_init(nn.Linear(d, T * M))

    def forward(self, x_surf, x_exo):
        B = x_surf.shape[0]
        s = x_surf[:, -self.use_days :].reshape(B, -1)
        e = x_exo[:, -self.use_days :].reshape(B, -1)
        out = self.head(self.body(torch.cat([s, e], dim=1)))
        return out.view(B, *self.grid_shape)


class LSTMForecaster(nn.Module):
    """Each day becomes one vector (surface + features); an LSTM reads the sequence."""

    def __init__(self, grid_shape, n_exo, lookback, hidden=128, layers=2, dropout=0.1):
        super().__init__()
        T, M = grid_shape
        self.grid_shape = grid_shape
        self.embed = nn.Sequential(nn.Linear(T * M + n_exo, hidden), nn.GELU())
        self.lstm = nn.LSTM(
            hidden,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + T * M, hidden), nn.GELU(), _zero_init(nn.Linear(hidden, T * M))
        )

    def forward(self, x_surf, x_exo):
        B, L = x_surf.shape[:2]
        seq = torch.cat([x_surf.reshape(B, L, -1), x_exo], dim=2)
        h, _ = self.lstm(self.embed(seq))
        last_surface = x_surf[:, -1].reshape(B, -1)
        out = self.head(torch.cat([h[:, -1], last_surface], dim=1))
        return out.view(B, *self.grid_shape)


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hid_ch, kernel=3):
        super().__init__()
        self.hid_ch = hid_ch
        self.conv = nn.Conv2d(in_ch + hid_ch, 4 * hid_ch, kernel, padding=kernel // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = torch.chunk(self.conv(torch.cat([x, h], dim=1)), 4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTMForecaster(nn.Module):
    """Treat each surface as a small image (tenor x moneyness).

    Convolutions share weights across the grid, so the model learns local
    patterns (a bump in the smile, a kink in the term structure) that hold
    anywhere on the surface. Market features are broadcast to extra channels.
    The tenor and moneyness of each point are added as coordinate channels so
    the network still knows where on the surface it is.
    """

    def __init__(self, grid_shape, n_exo, lookback, hidden=32, layers=2, kernel=3):
        super().__init__()
        T, M = grid_shape
        self.grid_shape = grid_shape
        tt = torch.linspace(-1, 1, T)[:, None].expand(T, M)
        mm = torch.linspace(-1, 1, M)[None, :].expand(T, M)
        self.register_buffer("coords", torch.stack([tt, mm])[None])  # (1, 2, T, M)
        in_ch = 1 + n_exo + 2
        self.cells = nn.ModuleList(
            [ConvLSTMCell(in_ch if i == 0 else hidden, hidden, kernel) for i in range(layers)]
        )
        self.head = nn.Sequential(
            nn.Conv2d(hidden + 1 + 2, hidden, 3, padding=1),
            nn.GELU(),
            _zero_init(nn.Conv2d(hidden, 1, 1)),
        )

    def forward(self, x_surf, x_exo):
        B, L, T, M = x_surf.shape
        coords = self.coords.expand(B, -1, -1, -1)
        states = [
            (x_surf.new_zeros(B, c.hid_ch, T, M), x_surf.new_zeros(B, c.hid_ch, T, M))
            for c in self.cells
        ]
        for t in range(L):
            exo = x_exo[:, t, :, None, None].expand(-1, -1, T, M)
            inp = torch.cat([x_surf[:, t : t + 1], exo, coords], dim=1)
            for i, cell in enumerate(self.cells):
                states[i] = cell(inp, states[i])
                inp = states[i][0]
        last = torch.cat([inp, x_surf[:, -1:], coords], dim=1)
        return self.head(last)[:, 0]


class FactorWrapper(nn.Module):
    """Run a network in factor space instead of on the full grid.

    The surface is projected onto K principal components (fitted on training
    data), the inner network forecasts the change of the K factor scores, and
    the result is mapped back to the grid. With a weak signal this matters a
    lot: the network has K outputs instead of T*M, and grid-point noise that
    lies outside the main factors is ignored.

    encoder  (K, T*M)  scores = flattened normalised surface @ encoder.T
    decoder  (K, T*M)  normalised change = score change @ decoder
    """

    def __init__(self, inner: nn.Module, n_factors: int, grid_shape):
        super().__init__()
        T, M = grid_shape
        self.inner = inner
        self.grid_shape = grid_shape
        self.register_buffer("encoder", torch.zeros(n_factors, T * M))
        self.register_buffer("decoder", torch.zeros(n_factors, T * M))

    def set_basis(self, encoder, decoder):
        self.encoder.copy_(torch.as_tensor(encoder, dtype=torch.float32))
        self.decoder.copy_(torch.as_tensor(decoder, dtype=torch.float32))

    def forward(self, x_surf, x_exo):
        B, L = x_surf.shape[:2]
        scores = x_surf.reshape(B, L, -1) @ self.encoder.T  # (B, L, K)
        d_scores = self.inner(scores[..., None], x_exo)[..., 0]  # (B, K)
        return (d_scores @ self.decoder).view(B, *self.grid_shape)


class Shrunk(nn.Module):
    """Scale a forecast of the change by alpha in [0, 1] (shrink toward persistence)."""

    def __init__(self, model: nn.Module, alpha: float = 1.0):
        super().__init__()
        self.model = model
        self.register_buffer("alpha", torch.tensor(float(alpha)))

    def forward(self, x_surf, x_exo):
        return self.alpha * self.model(x_surf, x_exo)


MODEL_REGISTRY = {
    "mlp": MLPForecaster,
    "lstm": LSTMForecaster,
    "convlstm": ConvLSTMForecaster,
}


def build_model(
    name: str, grid_shape, n_exo: int, lookback: int, factors: int = 0, **kwargs
) -> nn.Module:
    """Build a forecaster. factors > 0 wraps it to work on K principal components."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {name!r}, choose from {sorted(MODEL_REGISTRY)}")
    if factors:
        if name == "convlstm":
            raise ValueError("convlstm works on the full grid; use factors: 0")
        inner = MODEL_REGISTRY[name]((factors, 1), n_exo, lookback, **kwargs)
        return FactorWrapper(inner, factors, grid_shape)
    return MODEL_REGISTRY[name](grid_shape, n_exo, lookback, **kwargs)


class Ensemble(nn.Module):
    """Average of several networks trained with different seeds.

    When the signal is weak, single networks latch onto different bits of noise.
    Averaging them cancels much of that noise and gives a steadier forecast.
    """

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x_surf, x_exo):
        return torch.stack([m(x_surf, x_exo) for m in self.members]).mean(0)
