| condition | import numba | 1st compile | 2nd compile | total compile |
|---|---|---|---|---|
| cold | 83 ms | aggregate 124 ms | – | 124 ms |
| warmed | 83 ms | trivial 56 ms | aggregate 80 ms | 136 ms |
| deg->agg | 83 ms | degree 98 ms | aggregate 61 ms | 160 ms |
| agg->deg | 82 ms | aggregate 124 ms | degree 35 ms | 160 ms |
