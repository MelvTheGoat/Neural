Test period 2025-09-22 to 2027-07-02 (444 days), horizon 21 day(s).
Errors in implied vol points. PCA explains 99.97% of surface variance with 5 factors.

| model | RMSE | MAE | RMSE 30d ATM | RMSE calm | RMSE stressed | R² vs persistence | Direction hit rate | DM stat | DM p-value | Arbitrage-free % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| persistence | 2.944 | 2.246 | 3.410 | 2.725 | 3.692 | +0.000 | – | – | – | 100.0 |
| pca_var | 2.982 | 2.249 | 3.598 | 3.007 | 2.881 | -0.026 | 54.3% | 0.162 | 0.871 | 100.0 |
| mlp | 2.943 | 2.236 | 3.486 | 2.790 | 3.485 | +0.001 | 57.4% | -0.021 | 0.983 | 100.0 |
| lstm | 3.281 | 2.539 | 4.082 | 3.374 | 2.881 | -0.242 | 45.9% | 1.384 | 0.167 | 100.0 |
