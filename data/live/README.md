# Live SPY snapshots

One file per trading day, `SPY_YYYY-MM-DD.csv.gz`, saved by the scheduled
[`fetch.yml`](../../.github/workflows/fetch.yml) workflow about 30 minutes before the US close.
Columns follow the standard chain schema in `src/volsurf/data/schema.py`.
