Train: V in [100, 10000, 1000000], trials [0, 1, 2] (108 rows). Test: V in [1000, 100000], trials [3, 4] (48 rows).
Fitted compile cost: aggregate 130 ms, degree 105 ms
Selector planning overhead: 1.0 us per decision.

| Latency prediction error | median | worst |
|---|---|---|
| aggregate / jit | 27% | 53% |
| aggregate / numpy | 6% | 21% |
| degree / jit | 6% | 20% |
| degree / numpy | 9% | 28% |

| op | V | E | break-even measured | break-even predicted | N=1 | N=10 | N=100 | N=1000 |
|---|---|---|---|---|---|---|---|---|
| aggregate | 1,000 | 2,000 | 20,648 | 17,319 | numpy ✓ | numpy ✓ | numpy ✓ | numpy ✓ |
| aggregate | 1,000 | 10,000 | 3,300 | 3,600 | numpy ✓ | numpy ✓ | numpy ✓ | numpy ✓ |
| aggregate | 1,000 | 50,000 | 683 | 726 | numpy ✓ | numpy ✓ | numpy ✓ | jit ✓ |
| aggregate | 100,000 | 200,000 | 317 | 207 | numpy ✓ | numpy ✓ | numpy ✓ | jit ✓ |
| aggregate | 100,000 | 1,000,000 | 36 | 38 | numpy ✓ | numpy ✓ | jit ✓ | jit ✓ |
| aggregate | 100,000 | 5,000,000 | 7 | 8 | numpy ✓ | jit ✓ | jit ✓ | jit ✓ |
| degree | 1,000 | 2,000 | 206,146 | 230,008 | numpy ✓ | numpy ✓ | numpy ✓ | numpy ✓ |
| degree | 1,000 | 10,000 | 210,745 | 230,008 | numpy ✓ | numpy ✓ | numpy ✓ | numpy ✓ |
| degree | 1,000 | 50,000 | 225,280 | 230,008 | numpy ✓ | numpy ✓ | numpy ✓ | numpy ✓ |
| degree | 100,000 | 200,000 | never | 88,660 | numpy ✓ | numpy ✓ | numpy ✓ | numpy ✓ |
| degree | 100,000 | 1,000,000 | 269,111 | 88,660 | numpy ✓ | numpy ✓ | numpy ✓ | numpy ✓ |
| degree | 100,000 | 5,000,000 | 345,807 | 88,660 | numpy ✓ | numpy ✓ | numpy ✓ | numpy ✓ |

Selector matched the oracle in 48/48 held-out cases.

| Strategy | time vs oracle (geo. mean) | worst case | summed time |
|---|---|---|---|
| selector | 1.01x | 1.05x | 5.53 s |
| always numpy | 1.16x | 8.11x | 31.31 s |
| always jit | 89.89x | 5871.96x | 10.11 s |
| oracle | 1.00x | 1.00x | 5.53 s |
