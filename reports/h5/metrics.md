Test period 2025-10-10 to 2027-07-02 (446 days), horizon 5 day(s).
Errors in implied vol points. PCA explains 99.97% of surface variance with 5 factors.

| model | RMSE | MAE | RMSE 30d ATM | RMSE calm | RMSE stressed | R² vs persistence | Direction hit rate | DM stat | DM p-value | Arbitrage-free % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| persistence | 1.734 | 1.309 | 1.935 | 1.704 | 1.846 | +0.000 | – | – | – | 100.0 |
| pca_var | 1.720 | 1.295 | 1.964 | 1.704 | 1.784 | +0.015 | 55.4% | -0.327 | 0.744 | 100.0 |
| mlp | 1.715 | 1.287 | 1.915 | 1.691 | 1.806 | +0.021 | 58.3% | -1.161 | 0.246 | 100.0 |
| lstm | 1.726 | 1.278 | 1.978 | 1.720 | 1.750 | +0.009 | 55.2% | -0.157 | 0.876 | 100.0 |
