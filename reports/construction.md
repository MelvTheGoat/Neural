Surface construction on simulated data (errors in vol points).

| | |
|---|---|
| Days | 3,000 |
| Listed quotes per day | 3,812 |
| Listed expiries per day | 21 |
| Usable OTM quotes per day after cleaning | 1,312 |
| SVI fit error vs market quotes | 0.036 |
| Error vs the true surface, median | 0.012 |
| Error vs the true surface, mean | 0.033 |
| Days with calendar arbitrage | 0 |
| Days with butterfly arbitrage | 0 |
| Largest mean error | 0.255 at tenor 1m, x = +0.2 |
| Mean error in the far call wing (x = +0.2, all tenors) | 0.113 |

Mean error by grid point (rows = tenor, columns = moneyness x):

| tenor | -0.6 | -0.5 | -0.4 | -0.3 | -0.2 | -0.1 | +0.0 | +0.1 | +0.2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14d | 0.056 | 0.048 | 0.040 | 0.031 | 0.023 | 0.018 | 0.021 | 0.041 | 0.234 |
| 1m | 0.086 | 0.076 | 0.065 | 0.054 | 0.045 | 0.039 | 0.041 | 0.059 | 0.255 |
| 2m | 0.062 | 0.055 | 0.047 | 0.040 | 0.034 | 0.031 | 0.032 | 0.041 | 0.150 |
| 3m | 0.029 | 0.025 | 0.022 | 0.020 | 0.017 | 0.017 | 0.019 | 0.023 | 0.103 |
| 6m | 0.009 | 0.008 | 0.008 | 0.009 | 0.009 | 0.010 | 0.013 | 0.014 | 0.073 |
| 9m | 0.006 | 0.006 | 0.007 | 0.008 | 0.008 | 0.010 | 0.012 | 0.013 | 0.052 |
| 1y | 0.006 | 0.007 | 0.007 | 0.008 | 0.009 | 0.011 | 0.014 | 0.014 | 0.054 |
| 18m | 0.009 | 0.009 | 0.009 | 0.009 | 0.010 | 0.010 | 0.013 | 0.014 | 0.050 |
| 2y | 0.007 | 0.007 | 0.008 | 0.009 | 0.010 | 0.011 | 0.014 | 0.013 | 0.045 |
