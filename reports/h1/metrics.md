Test period 2025-10-15 to 2027-07-02 (447 days), horizon 1 day(s).
Errors in implied vol points. PCA explains 99.97% of surface variance with 5 factors.

| model | RMSE | MAE | RMSE 30d ATM | RMSE calm | RMSE stressed | R² vs persistence | Direction hit rate | DM stat | DM p-value | Arbitrage-free % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| persistence | 0.755 | 0.576 | 0.834 | 0.728 | 0.856 | +0.000 | – | – | – | 100.0 |
| pca_var | 0.751 | 0.572 | 0.834 | 0.724 | 0.849 | +0.012 | 51.2% | -1.042 | 0.298 | 100.0 |
| mlp | 0.754 | 0.575 | 0.833 | 0.725 | 0.858 | +0.004 | 49.2% | -0.761 | 0.447 | 100.0 |
| lstm | 0.755 | 0.576 | 0.839 | 0.726 | 0.857 | +0.002 | 49.2% | -0.187 | 0.852 | 100.0 |
