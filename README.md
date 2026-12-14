# Neural Volatility Surface Forecaster

Pull option chain data, build the implied volatility surface across strikes and
expiries, and train neural networks to forecast how the surface moves next.

```
option quotes ──► clean + forwards ──► implied vols ──► SVI fit per expiry ──► fixed grid
                                                                                   │
           forecast ◄── neural net (MLP / LSTM / ConvLSTM) ◄── last 20 surfaces ◄──┘
```

<!-- RESULTS -->

## What is in here

| Step | What happens | Code |
|---|---|---|
| 1. Data | Live chains from Yahoo, historical files (OptionsDX, Cboe DataShop), or a built-in market simulator | `data/` |
| 2. Implied vol | Forward and discount factor backed out of put-call parity, then Black-76 inversion with a safeguarded Newton solver | `pricing/`, `surface/prep.py` |
| 3. Smile fit | Raw SVI per expiry, fitted with the quasi-explicit method plus no-arbitrage penalties | `surface/svi.py` |
| 4. Surface | Every day mapped onto the same tenor × moneyness grid, calendar-arbitrage safe | `surface/grid.py`, `surface/build.py` |
| 5. Models | Persistence and PCA-factor VAR baselines; MLP, LSTM and ConvLSTM networks | `models/` |
| 6. Loss | MSE plus differentiable calendar and butterfly arbitrage penalties | `models/losses.py` |
| 7. Evaluation | Out-of-sample RMSE, R² vs persistence, Diebold-Mariano test, arbitrage rate, calm vs stressed days | `evaluation/` |

## Quick start

```bash
git clone https://github.com/MelvTheGoat/Neural.git
cd Neural
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev,live,plots]"

# 1. make 8 years of synthetic option chains (about 6 million quotes)
volsurf simulate --days 2000 --out data/synthetic_chain.csv.gz

# 2. fit a surface for every day
volsurf build --source data/synthetic_chain.csv.gz --out data/surfaces.npz

# 3. train the networks
volsurf train --config configs/mlp.yaml      --out runs/mlp
volsurf train --config configs/lstm.yaml     --out runs/lstm
volsurf train --config configs/convlstm.yaml --out runs/convlstm

# 4. compare everything on the test period, write tables and charts
volsurf evaluate --runs runs/mlp runs/lstm runs/convlstm --out reports

# 5. forecast tomorrow's surface from the latest day
volsurf forecast --run runs/convlstm

# charts of the surface and its history
volsurf plot --out reports/figures
```

Run the tests with `pytest`.

## Using real market data

**Free, going forward (Yahoo).** Yahoo only gives today's chain, not history. Save a
snapshot every trading day and the history builds up by itself:

```bash
volsurf fetch --ticker SPY --out data/live
# cron, every weekday 15 minutes before the US close:
# 45 15 * * 1-5  cd /path/to/Neural && volsurf fetch --ticker SPY --out data/live
volsurf build --source data/live --out data/surfaces_spy.npz
```

**Historical files.** `volsurf build` reads a file, a folder or a glob and detects the format:

- OptionsDX end-of-day files (SPX, SPY, QQQ ...; call and put on one row)
- Cboe DataShop "Option EOD Summary" files
- Any CSV/Parquet with the standard columns: `date, expiry, strike, option_type, bid, ask, underlying_price`
  (`volume`, `open_interest` optional)

```bash
volsurf build --source "data/optionsdx/spx_eod_*.txt" --out data/surfaces_spx.npz
```

Everything after `build` works the same whatever the source.

## How it works

### 1. From quotes to implied vols

For each day and expiry:

- Drop bad quotes: no bid, crossed markets, spreads wider than 60% of the mid, fewer than 5 days to expiry.
- **Forward and discount from put-call parity.** For a call and put at the same strike,
  `C − P = D·(F − K)`. That is a straight line in K, so a fit gives the discount factor D
  (slope) and the forward F (intercept). No need to guess the interest rate or dividends.
  One expiry alone gives a noisy D, so we fit one smooth curve `−ln D(T) = r₁T + r₂T²`
  across all expiries of the day and re-derive each forward from it.
- Keep **out-of-the-money** options only (puts below the forward, calls above). They are
  the liquid side and contain pure time value.
- Invert mid, bid and ask prices to implied vols with **Black-76**. The solver is a Newton
  method inside a bracket that always contains the answer, so it is fast near the root and
  never diverges. Prices outside no-arbitrage bounds return NaN.

### 2. Fitting the smile (SVI)

Each expiry is described by 5 numbers with the raw SVI formula (Gatheral, 2004):

```
w(k) = a + b · ( ρ·(k − m) + √((k − m)² + s²) )        w = σ²·T,  k = ln(K/F)
```

The fit:

1. **Quasi-explicit search** (Zeliade, 2009). For fixed `(m, s)` the formula is linear in the
   other three parameters, so they are solved exactly with least squares. Only a 2-D search
   over `(m, s)` is left. The search objective includes a butterfly-arbitrage penalty, so it
   prefers smooth smiles over sharp kinks.
2. **Polish** with weighted least squares in vol space. Quotes with a tight bid/ask count
   more. Penalties keep the smile free of arbitrage:
   - **Butterfly**: Durrleman's condition `g(k) ≥ 0`, so the implied probability density is never negative.
   - **Moment bound**: `b·(1 + |ρ|)·T ≤ 4` (Roger Lee).
   - Variance never goes negative.

Each day's fit is warm-started from the day before, and days run in parallel.

### 3. The fixed grid

Expiries change every day, so the model can't see raw smiles. Every surface is put on the
same grid:

- **Tenors**: 14d, 1m, 2m, 3m, 6m, 9m, 1y, 18m, 2y
- **Moneyness**: `x = ln(K/F)/√T` from −0.6 to +0.2. Scaling by √T means every tenor covers a
  similar number of standard deviations.

Between listed expiries, total variance is interpolated linearly in time at fixed strike.
Before that, a running maximum across expiries removes small calendar violations from
noisy fits. That keeps the output free of calendar arbitrage.

### 4. Models

All models see the **last 20 surfaces** plus market features (1-day and 5-day return,
5-day and 21-day realised vol). They predict the **change** in the surface, not its level.
Surfaces are very persistent, so "tomorrow = today" is already a strong forecast. A model
only adds value if it can explain part of the change.

| Model | Idea |
|---|---|
| `persistence` | Tomorrow = today. The benchmark to beat. |
| `pca_var` | 5 principal components (level, skew, term structure ...) + a ridge VAR(2) on their changes. The classic approach (Cont & da Fonseca, 2002). |
| `mlp` | Last 5 surfaces and features flattened into a feed-forward network. |
| `lstm` | Each day becomes one vector; an LSTM reads the 20-day sequence. |
| `convlstm` | Each surface is a small image (tenor × moneyness). A convolutional LSTM learns local patterns that hold anywhere on the surface, with coordinate channels so it still knows where it is. |

Every network's last layer starts at zero, so an untrained network *is* the persistence
forecast. Training has to earn every deviation from it.

### 5. Loss with no-arbitrage penalties

A network trained only on squared error can output surfaces no market could produce. The
loss adds two differentiable penalties on the predicted surface:

- **Calendar**: total variance must not fall as maturity grows at a fixed strike. The grid
  rows have different strikes, so row `i+1` is read at the strikes of row `i` with fixed
  interpolation weights (precomputed, so it is cheap and exact).
- **Butterfly**: Durrleman's `g(k) ≥ 0` with finite differences along each smile.

```
loss = MSE(predicted change, real change) + λ_cal · calendar + λ_fly · butterfly
```

### 6. Evaluation

Data is split by time: 70% train, 15% validation (early stopping), 15% test. Samples whose
target would cross into the next block are dropped, and the scaling is fitted on training
dates only, so nothing from the future leaks in. All models are scored on the same test days.

- **RMSE / MAE** in vol points (1 vol point = 1% implied vol)
- **R² vs persistence**: share of the persistence error the model removes
- **Direction hit rate** on the 30-day ATM vol
- **Diebold-Mariano test** vs persistence with a Newey-West variance and the Harvey-Leybourne-Newbold correction
- **Arbitrage-free %** of forecast surfaces
- Errors on **calm vs stressed** days (top 20% of ATM vol)

## The market simulator

Free historical option data is hard to find, so the project ships with a simulator to
develop and test the full pipeline end to end. It is built to move like a real equity
index surface:

- Spot follows stochastic volatility with jumps. Variance mean-reverts, and spot and
  variance move in opposite directions (the leverage effect).
- Variance can jump on crash days and then decays over weeks.
- The ATM term structure comes from expected future variance: upward sloping in calm
  markets, inverted after a spike.
- Skew and curvature have their own mean-reverting dynamics and steepen after sell-offs.
- Every day's surface is an arbitrage-free SSVI surface. A realistic set of weekly,
  monthly and quarterly expiries is priced, with bid/ask spreads, tick rounding and
  quote noise.

The pipeline treats this exactly like real data. It has to back out forwards, invert vols
and fit SVI from noisy quotes. Because the true surface is known, we can also measure the
error the surface construction adds (`tests/test_build.py`).

## Project layout

```
src/volsurf/
  pricing/        Black-Scholes / Black-76, implied vol solver
  data/           schema, simulator, Yahoo fetcher, file loaders
  surface/        quote cleaning, SVI, SSVI, grid, arbitrage checks, batch builder
  models/         neural networks, baselines, arbitrage-aware loss
  training/       windowed dataset, chronological splits, training loop
  evaluation/     metrics, Diebold-Mariano, report
  viz/            charts
  cli.py          the volsurf command
configs/          model settings (YAML)
tests/            pytest suite
```

## Limitations

- The headline results are on simulated data. The same commands run on real data. Expect
  real-data gains over persistence to be smaller: daily surface moves are mostly noise.
- Yahoo quotes can be stale outside market hours. Fetch near the close.
- American-style options (like SPY) are treated as European. For index options (SPX) this is
  exact; for ETFs the early-exercise premium of OTM options is small.

## References

- J. Gatheral (2004). A parsimonious arbitrage-free implied volatility parameterization.
- J. Gatheral, A. Jacquier (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*.
- Zeliade Systems (2009). Quasi-explicit calibration of Gatheral's SVI model.
- R. Lee (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance*.
- R. Cont, J. da Fonseca (2002). Dynamics of implied volatility surfaces. *Quantitative Finance*.
- X. Shi et al. (2015). Convolutional LSTM network. *NeurIPS*.
- F. Diebold, R. Mariano (1995). Comparing predictive accuracy. *JBES*.
