Worst case vs best fixed backend over held-out workloads and N = 1..10^5:

| error factor c | 0.1 | 0.25 | 0.5 | 1 | 2 | 4 | 10 |
|---|---|---|---|---|---|---|---|
| numpy error, predicted NumPy | 8.58× | 5.51× | 3.03× | 2.03× | 3.10× | 5.46× | 12.56× |
| numpy error, measured NumPy | 1.95× | 1.95× | 1.95× | 1.95× | 1.95× | 1.95× | 1.95× |
| compile error, predicted NumPy | 10.18× | 4.64× | 2.81× | 2.03× | 2.75× | 3.93× | 5.90× |
| theory: 1 + max(c, 1/c) | 11.00× | 5.00× | 3.00× | 2.00× | 3.00× | 5.00× | 11.00× |
