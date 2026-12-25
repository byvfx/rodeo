# Time step before and after the contact kernels and the line search change

GPU: NVIDIA RTX 4000 Ada Generation Laptop GPU. 3 runs per variant, alternating, one step from each start state. Mean over the starts, then mean (smallest to largest) over the runs. End states: the largest distance of any vertex from the first run of `before`, any start.

Commits: `before` 552cfd9, `kernels` bddd4e5, `kernels_ls` 08f59b9.

## pile50_newton (50 bodies, 2490 triangles)

| variant | ms/step | speedup | iterations | ms/iteration | speedup | energy evaluations/iteration | not converged | end states, mm |
|---|---|---|---|---|---|---|---|---|
| before | 797 (774 to 824) | 1.00 | 26.0 (26.0 to 26.0) | 30.6 | 1.00 | 2.4 | 0 of 9 | 8e-10 |
| kernels | 383 (346 to 421) | 2.08 | 26.0 (26.0 to 26.0) | 14.7 | 2.08 | 2.4 | 0 of 9 | 1.2e-12 |
| kernels_ls | 403 (359 to 482) | 1.98 | 26.0 (26.0 to 26.0) | 15.5 | 1.98 | 2.4 | 0 of 9 | 1.2e-12 |

## pile50_cg (50 bodies, 2490 triangles)

| variant | ms/step | speedup | iterations | ms/iteration | speedup | energy evaluations/iteration | not converged | end states, mm |
|---|---|---|---|---|---|---|---|---|
| before | 861 (802 to 923) | 1.00 | 25.3 (25.3 to 25.3) | 34.0 | 1.00 | 2.4 | 0 of 9 | 1.3e-08 |
| kernels | 415 (388 to 448) | 2.07 | 25.3 (25.3 to 25.3) | 16.4 | 2.07 | 2.4 | 0 of 9 | 9.9e-07 |
| kernels_ls | 423 (416 to 429) | 2.03 | 25.3 (25.3 to 25.3) | 16.7 | 2.03 | 2.4 | 0 of 9 | 5.9e-07 |

## pile1000_cg (1000 bodies, 51242 triangles)

| variant | ms/step | speedup | iterations | ms/iteration | speedup | energy evaluations/iteration | not converged | end states, mm |
|---|---|---|---|---|---|---|---|---|
| before | 2462 (2241 to 2573) | 1.00 | 62.0 (60.5 to 63.0) | 39.7 | 1.00 | 2.5 | 0 of 6 | 0.0014 |
| kernels | 1314 (1261 to 1380) | 1.87 | 61.3 (60.5 to 63.0) | 21.4 | 1.85 | 2.5 | 0 of 6 | 0.002 |
| kernels_ls | 1339 (1325 to 1364) | 1.84 | 60.7 (60.0 to 61.0) | 22.1 | 1.80 | 2.5 | 0 of 6 | 0.0027 |

## scaffold_cg (165 bodies, 64340 triangles)

| variant | ms/step | speedup | iterations | ms/iteration | speedup | energy evaluations/iteration | not converged | end states, mm |
|---|---|---|---|---|---|---|---|---|
| before | 11154 (10284 to 11902) | 1.00 | 138.5 (127.5 to 146.5) | 80.5 | 1.00 | 7.6 | 0 of 6 | 0.0022 |
| kernels | 6092 (6065 to 6137) | 1.83 | 142.0 (134.0 to 153.0) | 43.0 | 1.87 | 8.1 | 0 of 6 | 0.0065 |
| kernels_ls | 5523 (4959 to 6210) | 2.02 | 137.0 (116.0 to 156.0) | 40.5 | 1.99 | 4.2 | 0 of 6 | 2.2 |

## One step repeated: scaffold_cg, start 0, 14 times

Usual end state: within 0.1 mm of the first run of `before`. Energy in the solver's units, against the usual state's.

| variant | usual end state | another one: distance mm (energy difference) | not converged |
|---|---|---|---|
| kernels | 13 | 1: 2.24 (-6.6e-02) | 0 |
| kernels_ls | 14 | 0 | 0 |
