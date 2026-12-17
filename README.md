# Neural Volatility Surface Forecaster

Pull option chain data, build the implied volatility surface across strikes and
expiries, and train neural networks to forecast how the surface moves next.

```
option quotes ──► clean + forwards ──► implied vols ──► SVI fit per expiry ──► fixed grid
                                                                                   │
           forecast ◄── neural net (MLP / LSTM / ConvLSTM) ◄── last 20 surfaces ◄──┘
```

<p align="center">
  <img src="docs/images/surface_calm.png" width="49%">
  <img src="docs/images/surface_stressed.png" width="49%">
</p>

## Live data

A scheduled GitHub Action saves the real SPY option chain every trading day, about 30
minutes before the close ([`data/live/`](data/live/)). Every Friday a second Action rebuilds
the surfaces from all real days so far and writes
[`reports/live/summary.md`](reports/live/summary.md) with the
[latest real surface](reports/live/surface_latest.png). Once 25 trading days are in, the
summary also tests the models, trained on simulated data only, on real days they have never
seen. The results below are still all from the simulator.

## Results

12 simulated years of daily option chains from the built-in market simulator: 3,000 trading days,
about 3,800 listed quotes and 21 expiries a day (about 1,300 usable out-of-the-money quotes
after cleaning). See [the simulator](#the-market-simulator) for
why, and [using real market data](#using-real-market-data) to run it on real chains.

### 1. Surface construction

Because the simulator knows the true surface, we can measure the error added by the whole
quotes → forwards → implied vols → SVI → grid pipeline:

| | |
|---|---|
| SVI fit error vs market quotes | **0.036 vol points** on average |
| Error vs the true surface | **0.012 vol points** median, 0.033 mean |
| Days with calendar arbitrage | **0 of 3,000** |
| Days with butterfly arbitrage | **0 of 3,000** |

The largest errors sit in the far call wing (x = +0.2, 0.11 vol points on average across
tenors, 0.26 at 1 month), where quotes run out and the fit has to extrapolate. Full numbers
in [`reports/construction.md`](reports/construction.md).

<p align="center"><img src="docs/images/smiles.png" width="70%"></p>

### 2. Forecasting

Walk-forward backtest, 4 folds, 1,190 test days (the last 40% of the history), every model
refitted on every fold. **R² vs persistence** is the share of the "no change" error a model
removes. The **oracle** knows the simulator's hidden state, so it marks the most that *any*
model could achieve.

<p align="center"><img src="docs/images/results_r2.png" width="75%"></p>

| Horizon | Best model | R² vs persistence | Oracle ceiling | Share of ceiling captured |
|---|---|---:|---:|---:|
| 1 day | LSTM | +1.0% | +1.4% | ~70% |
| 5 days | LSTM | +2.2% | +5.2% | ~40% |
| 21 days | MLP | +3.9% | +10.6% | ~35% |

<details>
<summary>Full table (RMSE in vol points, Diebold-Mariano p-value vs persistence, direction hit rate on 30d ATM vol)</summary>

| horizon | model | RMSE (vol pts) | R² vs persistence | DM p-value | hit rate |
|---:|---|---:|---:|---:|---:|
| 1d | persistence | 0.784 | +0.000 | – | – |
| 1d | pca_var | 0.785 | -0.001 | 0.861 | 50.8% |
| 1d | mlp | 0.786 | -0.004 | 0.335 | 50.8% |
| 1d | lstm | 0.780 | +0.010 | 0.0629 | 51.1% |
| 1d | convlstm | 0.788 | -0.008 | 0.28 | 49.3% |
| 1d | oracle | 0.779 | +0.014 | 0.00404 | 51.3% |
| 5d | persistence | 1.627 | +0.000 | – | – |
| 5d | pca_var | 1.633 | -0.008 | 0.691 | 53.5% |
| 5d | mlp | 1.642 | -0.018 | 0.339 | 51.9% |
| 5d | lstm | 1.608 | +0.022 | 0.245 | 55.9% |
| 5d | convlstm | 1.692 | -0.082 | 0.0585 | 57.0% |
| 5d | oracle | 1.584 | +0.052 | 0.00431 | 55.0% |
| 21d | persistence | 2.678 | +0.000 | – | – |
| 21d | pca_var | 2.761 | -0.063 | 0.329 | 55.9% |
| 21d | mlp | 2.625 | +0.039 | 0.296 | 55.6% |
| 21d | lstm | 2.703 | -0.019 | 0.739 | 51.8% |
| 21d | convlstm | 2.830 | -0.117 | 0.239 | 56.2% |
| 21d | oracle | 2.532 | +0.106 | 0.0226 | 56.1% |

Per-fold numbers, calm vs stressed errors and charts are in [`reports/`](reports/).
</details>

**What this shows**

- **Most of a daily surface move is unpredictable.** Even the oracle only removes 1.4% of
  the 1-day error. Predictability grows with the horizon (5.2% at 5 days, 10.6% at 21 days),
  because mean reversion builds up while the noise grows only with the square root of time.
- **The best networks capture roughly a third to two thirds of what is capturable.** The LSTM
  leads at 1 and 5 days; the factor MLP leads at 21 days and is positive or flat in every
  fold. None of the learned models is statistically significant at the 5% level over the
  roughly 1,190 test days (the oracle is). That is the honest result for a signal this small.
- **Working in factor space is what makes the networks robust.** The ConvLSTM, which works
  on the full grid, does well in the other folds (+7% to +11% at 21 days) but collapses in
  the simulated high-vol stretch in fold 3 (−51%). The factor models degrade gracefully.
- **Every forecast surface is free of static arbitrage** (100% for every model and horizon).
- **More inputs made forecasts worse.** In development runs, adding spot returns and
  realised vols (`use_exo: true`) hurt out of sample, so they are off by default. The surface
  already carries the market state.

<p align="center"><img src="docs/images/forecast_path_21d.png" width="90%"></p>


## What is in here

| Step | What happens | Code |
|---|---|---|
| 1. Data | Live chains from Yahoo, historical files (OptionsDX, Cboe DataShop), or a built-in market simulator | `data/` |
| 2. Implied vol | Forward and discount factor backed out of put-call parity, then Black-76 inversion with a safeguarded Newton solver | `pricing/`, `surface/prep.py` |
| 3. Smile fit | Raw SVI per expiry, fitted with the quasi-explicit method plus no-arbitrage penalties | `surface/svi.py` |
| 4. Surface | Every day mapped onto the same tenor × moneyness grid, calendar-arbitrage safe | `surface/grid.py`, `surface/build.py` |
| 5. Models | Persistence and PCA-factor VAR baselines; MLP, LSTM and ConvLSTM networks, seed ensembles, shrinkage toward persistence | `models/`, `training/` |
| 6. Loss | MSE plus differentiable calendar and butterfly arbitrage penalties | `models/losses.py` |
| 7. Evaluation | Walk-forward backtest, R² vs persistence, Diebold-Mariano test, arbitrage rate, calm vs stressed days, and an oracle ceiling | `evaluation/` |

## Quick start

```bash
git clone https://github.com/MelvTheGoat/Neural.git
cd Neural
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev,live,plots]"

# 1. make 12 years of synthetic option chains (about 11 million quotes)
volsurf simulate --days 3000 --out data/chain.csv.gz

# 2. fit a surface for every day (about 15 minutes on 4 cores)
volsurf build --source data/chain.csv.gz --out data/surfaces.npz

# 3. walk-forward backtest of every model at 1, 5 and 21 days (writes reports/h*/)
bash scripts/run_experiments.sh data/surfaces.npz data/chain_state.csv

# 4. train a model on all the data and forecast the next surface
volsurf train --config configs/lstm.yaml --horizon 5 --all-data --out runs/lstm
volsurf forecast --run runs/lstm --out reports/forecast.png

# charts of the surface and its history
volsurf plot --out reports/figures
```

Or just `make all`. Run the tests with `pytest`. The README charts and the construction
report come from `python scripts/readme_figures.py` and `python scripts/construction_report.py`.

## Using real market data

**Free, going forward (Yahoo).** Yahoo only gives today's chain, not history. Save a
snapshot every trading day and the history builds up by itself. This repo does that with
two GitHub Actions:

- [`fetch.yml`](.github/workflows/fetch.yml) runs `volsurf live-fetch` on weekdays. GitHub
  cron is in UTC, so it is scheduled at 19:30 and 20:30 UTC and a guard lets through only
  the run that lands between 15:00 and 16:00 in New York. The snapshot is checked before
  it is committed: too few quotes, too few expiries or mostly zero bids fail the run, so a
  bad day shows up red instead of as an empty file. On market holidays it saves nothing.
- [`live-summary.yml`](.github/workflows/live-summary.yml) runs `volsurf live-summary` on
  Fridays and commits `reports/live/`.

Scheduled Actions only run from the repository's default branch, and they need
Settings → Actions → General → Workflow permissions → "Read and write". Both workflows can
also be started by hand from the Actions tab.

Yahoo sometimes blocks or rate-limits requests from GitHub's servers. If the fetch keeps
failing there, run the same command from your own machine with cron:

```bash
# every weekday at 15:30 New York time (set the machine's time zone, or adjust)
30 15 * * 1-5  cd /path/to/Neural && volsurf live-fetch --ticker SPY --out data/live && git add data/live && git commit -qm "data: SPY chain $(date +\%F)" && git push -q
```

To work with the real days yourself:

```bash
volsurf build --source data/live --out data/surfaces_spy.npz
volsurf live-summary --source data/live --out reports/live --runs models/h5/mlp models/h5/lstm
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

All models see the **last 20 surfaces** and predict the **change** in the surface over
the horizon, not its level. Surfaces are very persistent, so "no change" is already a
strong forecast. A model only adds value if it can explain part of the change.

| Model | Idea |
|---|---|
| `persistence` | Tomorrow = today. The benchmark to beat. |
| `pca_var` | 5 principal components (level, skew, term structure ...) + a ridge VAR(2) on their changes. The classic approach (Cont & da Fonseca, 2002). |
| `mlp` | Feed-forward network on the last 5 days, in factor space. |
| `lstm` | An LSTM reads 20 days of factor scores. |
| `convlstm` | Each surface is a small image (tenor × moneyness). A convolutional LSTM learns local patterns that hold anywhere on the surface, with coordinate channels so it still knows where it is. Works on the full grid. |

Daily surface changes are mostly noise, so the design choices are about **not fitting noise**:

- **Start at persistence.** Every network's last layer starts at zero, so an untrained
  network *is* the persistence forecast. Training has to earn every deviation from it.
- **Factor space.** The MLP and LSTM project each surface onto 6 principal components
  (fitted on training dates only) and forecast those 6 numbers instead of 81 noisy grid
  points.
- **Seed ensembles.** Each model is an average of several networks trained with different
  seeds. They latch onto different noise, and averaging cancels much of it.
- **Shrinkage toward persistence.** After training, the forecast change is scaled by
  α ∈ [0, 1], fitted on the validation block. α is the lower end of a one-standard-error
  band (Newey-West), so the model only keeps the part of its signal that held up on unseen
  data. A model with no real skill gets α ≈ 0 and falls back to persistence. The PCA
  baseline gets the same treatment.
- **Surfaces only.** Spot returns and realised vols can be added as inputs
  (`use_exo: true`). In the backtest they made forecasts worse: the relationships they
  pick up change from one regime to the next. The surface already carries the market
  state. So they are off by default.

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

### 6. Evaluation: walk-forward backtest

One train/test split is not enough here. With a 21-day target, a single test block holds
only about 20 independent observations, so the result depends on which market regime
lands in it. So the backtest rolls forward through time:

```
fold 1:  |-------- train --------|- val -|== test ==|
fold 2:  |------------ train ------------|- val -|== test ==|
fold 3:  |---------------- train ----------------|- val -|== test ==|
fold 4:  |-------------------- train --------------------|- val -|== test ==|
```

- **train**: all dates before the validation block (expanding window)
- **val**: the year before the fold, for early stopping and shrinkage
- **test**: the next unseen block. The 4 test blocks cover the last 40% of the history.

Gaps of `horizon` days between blocks mean no target overlaps the next block. Scaling and
PCA are fitted on training dates only. Every model, baselines included, is refitted on
every fold with the same data. Test forecasts from all folds are pooled and scored together:

- **RMSE / MAE** in vol points (1 vol point = 1% implied vol)
- **R² vs persistence**: share of the persistence error the model removes
- **Direction hit rate** on the 30-day ATM vol
- **Diebold-Mariano test** vs persistence with a Newey-West variance and the Harvey-Leybourne-Newbold correction
- **Arbitrage-free %** of forecast surfaces
- Errors on **calm vs stressed** days (top 20% of ATM vol)
- **Oracle** (simulated data only): the forecast you would make if you knew the hidden
  market state exactly. Each state variable is moved to its expected value at the horizon
  and the true surface is rebuilt. No model can know the hidden state, so this is the
  **ceiling** on how predictable the surface is.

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
  live.py         daily fetch guard, snapshot check, weekly real-data summary
  cli.py          the volsurf command
configs/          model settings (YAML)
data/live/        real SPY snapshots, one per trading day (written by the fetch Action)
models/h5/        MLP and LSTM trained on simulated data, used for the real-data test
reports/live/     weekly real-data summary (written by the summary Action)
scripts/          experiment runner, summary table, construction report, README charts
docs/images/      charts used in this README
tests/            pytest suite
```

## Limitations

- The headline results are on simulated data. The same commands run on real data. Real
  surfaces have sources of predictability the simulator does not have (the volatility risk
  premium, stale quotes, event calendars), and also more noise.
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
