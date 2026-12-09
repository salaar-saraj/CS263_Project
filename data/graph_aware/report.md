## joint: time relative to the better fixed policy

| case | N | best (s) | numpy | jit | alone | marginal | joint |
|---|---|---|---|---|---|---|---|
| similar | 30 | 0.0192 | 1.00x | 21.12x | 1.15x | 1.13x | 1.16x |
| similar | 100 | 0.0592 | 1.00x | 7.15x | 1.10x | 1.04x | 1.05x |
| similar | 300 | 0.174 | 1.00x | 2.59x | 1.03x | 1.03x | 1.01x |
| similar | 1,000 | 0.518 | 1.10x | 1.00x | 1.13x | 1.12x | 1.55x |
| similar | 3,000 | 0.742 | 2.28x | 1.00x | 1.93x | 1.80x | 1.44x |
| similar | 10,000 | 1.46 | 3.83x | 1.00x | 1.57x | 1.43x | 1.28x |
| mixed | 30 | 0.0196 | 1.00x | 25.88x | 1.17x | 1.20x | 1.15x |
| mixed | 100 | 0.0608 | 1.00x | 8.62x | 1.08x | 1.11x | 1.06x |
| mixed | 300 | 0.179 | 1.00x | 3.22x | 1.04x | 1.02x | 1.02x |
| mixed | 1,000 | 0.587 | 1.00x | 1.27x | 1.03x | 1.02x | 1.38x |
| mixed | 3,000 | 1.27 | 1.39x | 1.00x | 1.18x | 1.10x | 0.89x |
| mixed | 10,000 | 3 | 1.93x | 1.00x | 0.83x | 0.78x | 0.69x |
| **geo. mean** | | | 1.31x | 2.90x | 1.16x | 1.13x | 1.11x |
| **worst** | | | 3.83x | 25.88x | 1.93x | 1.80x | 1.55x |

## large: time relative to the better fixed policy

| case | N | best (s) | jit | learned |
|---|---|---|---|---|
| uniform:1000000:edge | 10 | 2.56 | 1.00x | 1.52x |
| uniform:1000000:edge | 50 | 12 | 1.00x | 1.10x |
| power law:1000000:edge | 10 | 1.69 | 1.00x | 1.75x |
| power law:1000000:edge | 50 | 7.67 | 1.00x | 1.18x |
| community:1000000:edge | 10 | 2.53 | 1.00x | 1.50x |
| community:1000000:edge | 50 | 11.9 | 1.00x | 1.12x |
| loose community:1000000:edge | 10 | 2.56 | 1.00x | 1.51x |
| loose community:1000000:edge | 50 | 11.9 | 1.00x | 1.11x |
| mesh:1000000:edge | 10 | 2.54 | 1.00x | 1.51x |
| mesh:1000000:edge | 50 | 12 | 1.00x | 1.11x |
| mesh, good order:1000000:edge | 10 | 0.514 | 1.00x | 3.40x |
| mesh, good order:1000000:edge | 50 | 1.85 | 1.00x | 1.65x |
| **geo. mean** | | | 1.00x | 1.45x |
| **worst** | | | 1.00x | 3.40x |
