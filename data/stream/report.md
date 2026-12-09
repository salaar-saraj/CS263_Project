## Real runs (median of trials; ratio to best fixed backend)

| stream | N | numpy | jit | graph-ski | stream-ski | counter-100 | counter-1000 |
|---|---|---|---|---|---|---|---|
| tiny | 10 | 1.00x | 1361.21x | 1.10x | 1.35x | 0.84x | 0.79x |
| tiny | 100 | 1.00x | 230.94x | 1.24x | 1.24x | 1.10x | 1.12x |
| tiny | 1,000 | 1.00x | 19.97x | 1.04x | 1.05x | 20.38x (JIT) | 1.02x |
| tiny | 10,000 | 1.00x | 2.21x | 1.05x | 1.03x | 2.36x (JIT) | 2.39x (JIT) |
| small | 10 | 1.00x | 94.35x | 0.95x | 1.00x | 0.95x | 0.95x |
| small | 100 | 1.00x | 10.32x | 1.00x | 1.01x | 0.99x | 1.01x |
| small | 1,000 | 1.04x | 1.00x | 1.03x | 1.05x | 1.09x (JIT) | 1.04x |
| small | 10,000 | 3.92x | 1.00x | 3.95x | 1.36x (JIT) | 1.04x (JIT) | 1.35x (JIT) |
| mixed | 10 | 1.00x | 74.54x | 0.98x | 1.02x | 1.02x | 0.98x |
| mixed | 100 | 1.00x | 8.28x | 1.01x | 1.02x | 1.00x | 1.01x |
| mixed | 1,000 | 1.44x | 1.00x | 1.44x | 1.79x (JIT) | 1.09x (JIT) | 1.43x |
| mixed | 10,000 | 4.22x | 1.00x | 3.98x (JIT) | 1.23x (JIT) | 1.03x (JIT) | 1.35x (JIT) |

| policy | geo. mean | worst |
|---|---|---|
| numpy | 1.31x | 4.22x |
| jit | 11.93x | 1361.21x |
| graph-ski | 1.34x | 3.98x |
| stream-ski | 1.16x | 1.79x |
| counter-100 | 1.40x | 20.38x |
| counter-1000 | 1.15x | 2.39x |

Replay vs real runs (numpy, stream-ski, counter-100; 36 cases): median error 8%, worst 64%.

## Hinted replay (ratio to best fixed in hindsight; worst over planned N in [100, 1000, 10000] and all streams)

| actual / hinted calls | trust 0 | trust 0.25 | trust 0.5 | trust 1 |
|---|---|---|---|---|
| 0.01 | 87.15x | 1.00x | 1.00x | 1.00x |
| 0.0333 | 25.08x | 3.48x | 1.00x | 1.00x |
| 0.1 | 8.98x | 1.23x | 1.45x | 1.80x |
| 0.333 | 1.90x | 2.33x | 1.33x | 1.66x |
| 1 | 1.01x | 1.20x | 1.40x | 1.80x |
| 3 | 1.90x | 1.90x | 1.90x | 1.70x |
| 10 | 2.83x | 3.06x | 2.03x | 1.80x |

| trust | worst when hint exact | worst over all hint errors | geo. mean |
|---|---|---|---|
| 0 | 1.01x | 87.15x | 1.36x |
| 0.25 | 1.20x | 3.48x | 1.12x |
| 0.5 | 1.40x | 2.03x | 1.08x |
| 1 | 1.80x | 1.80x | 1.10x |
