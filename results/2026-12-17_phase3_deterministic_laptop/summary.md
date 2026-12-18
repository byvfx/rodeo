# Seeds and run-to-run variation

mean ± standard deviation (smallest to largest). Seeds: [0, 1, 2, 3, 4]; 5 runs of seed 0. GPU: NVIDIA RTX 4000 Ada Generation Laptop GPU. --deterministic: ['True'].

### wall_break

wall_break / newton (configs/phase3_glue.yaml): 61 bodies, 31050 triangles, 225 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 2773 ± 27 (2750 to 2822) | 2566 ± 206 (2307 to 2822) |
| iterations | 41.9 ± 0.0 (41.9 to 41.9) | 40.4 ± 2.5 (37.2 to 44.2) |
| residual (median) | 8.6e-07 ± 0.0e+00 (8.6e-07 to 8.6e-07) | 8.0e-07 ± 3.2e-07 (4.2e-07 to 1.4e-06) |
| residual (max) | 3.3e+01 ± 0.0e+00 (3.3e+01 to 3.3e+01) | 5.1e+01 ± 5.3e+01 (5.3e-01 to 1.5e+02) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 210 ± 0 (210 to 210) | 204 ± 10 (189 to 213) |
| first break step | 5 ± 0 (5 to 5) | 5 ± 0 (5 to 5) |
| creep mm/s | 1361.5 ± 0.0 (1361.5 to 1361.5) | 876.6 ± 330.3 (420.4 to 1361.5) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0 · 0; 0.5 s: 0 · 0; 1.0 s: 0 · 0; 2.0 s: 0 · 0

### glass_drop

glass_drop / newton (configs/phase3_handoff.yaml): 50 bodies, 3048 triangles, 90 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 343 ± 4 (338 to 351) | 345 ± 4 (339 to 351) |
| iterations | 6.1 ± 0.0 (6.1 to 6.1) | 6.1 ± 0.0 (6.1 to 6.1) |
| residual (median) | 2.2e-08 ± 0.0e+00 (2.2e-08 to 2.2e-08) | 2.2e-08 ± 0.0e+00 (2.2e-08 to 2.2e-08) |
| residual (max) | 9.7e-05 ± 0.0e+00 (9.7e-05 to 9.7e-05) | 9.7e-05 ± 0.0e+00 (9.7e-05 to 9.7e-05) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 22 ± 0 (22 to 22) | 22 ± 0 (22 to 22) |
| first break step | 2 ± 0 (2 to 2) | 2 ± 0 (2 to 2) |
| creep mm/s | 162.3 ± 0.0 (162.3 to 162.3) | 162.3 ± 0.0 (162.3 to 162.3) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0 · 0; 0.5 s: 0 · 0; 1.0 s: 0 · 0; 2.0 s: 0 · 0

### slab_break

slab_break / newton (configs/phase3_handoff.yaml): 43 bodies, 13440 triangles, 109 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 485 ± 71 (446 to 627) | 2032 ± 826 (446 to 2749) |
| iterations | 7.7 ± 0.0 (7.7 to 7.7) | 10.7 ± 2.4 (7.7 to 13.3) |
| residual (median) | 2.4e-07 ± 0.0e+00 (2.4e-07 to 2.4e-07) | 1.9e-07 ± 1.0e-07 (8.9e-09 to 3.0e-07) |
| residual (max) | 2.5e+01 ± 0.0e+00 (2.5e+01 to 2.5e+01) | 4.2e+01 ± 2.1e+01 (2.5e+01 to 8.2e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 35 ± 0 (35 to 35) | 44 ± 6 (35 to 54) |
| first break step | 6 ± 0 (6 to 6) | 6 ± 0 (6 to 6) |
| creep mm/s | 29.5 ± 0.0 (29.5 to 29.5) | 149.2 ± 238.6 (3.2 to 623.6) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0 · 0; 0.5 s: 0 · 0; 1.0 s: 0 · 0; 2.0 s: 0 · 0

### pile50_newton

pile50 / newton (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 1293 ± 114 (1106 to 1455) | 1150 ± 193 (904 to 1455) |
| iterations | 18.7 ± 0.0 (18.7 to 18.7) | 19.7 ± 2.6 (16.7 to 23.7) |
| residual (median) | 3.5e-08 ± 0.0e+00 (3.5e-08 to 3.5e-08) | 4.6e-08 ± 2.0e-08 (1.2e-08 to 7.0e-08) |
| residual (max) | 1.5e+00 ± 0.0e+00 (1.5e+00 to 1.5e+00) | 2.0e+00 ± 2.2e+00 (5.1e-01 to 6.3e+00) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 4.2 ± 0.0 (4.2 to 4.2) | 73.0 ± 92.6 (2.2 to 233.4) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0 · 0; 0.5 s: 0 · 0; 1.0 s: 0 · 0; 2.0 s: 0 · 0

### pile50_hybrid

pile50 / g5_h10 (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 844 ± 31 (801 to 876) | 827 ± 27 (787 to 868) |
| iterations | 23.9 ± 0.0 (23.9 to 23.9) | 23.7 ± 0.2 (23.5 to 23.9) |
| residual (median) | 1.3e-07 ± 0.0e+00 (1.3e-07 to 1.3e-07) | 1.4e-07 ± 2.9e-08 (1.1e-07 to 1.9e-07) |
| residual (max) | 5.3e+00 ± 0.0e+00 (5.3e+00 to 5.3e+00) | 7.0e+00 ± 3.3e+00 (4.0e+00 to 1.3e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 4.1 ± 0.0 (4.1 to 4.1) | 26.3 ± 24.7 (3.1 to 70.5) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0 · 0; 0.5 s: 0 · 0; 1.0 s: 0 · 0; 2.0 s: 0 · 0

### stack20_newton

stack20 / newton (configs/phase3_stacks.yaml): 20 bodies, 7680 triangles, 0 constraints. 5 of 5 runs complete.

| metric | 5 runs of seed 0 | 1 seeds |
|---|---|---|
| ms/step | 905 ± 24 (892 to 952) | — |
| iterations | 3.9 ± 0.0 (3.9 to 3.9) | — |
| residual (median) | 5.8e-07 ± 0.0e+00 (5.8e-07 to 5.8e-07) | — |
| residual (max) | 3.2e-06 ± 0.0e+00 (3.2e-06 to 3.2e-06) | — |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | — |
| creep mm/s | 0.8 ± 0.0 (0.8 to 0.8) | — |
| top drift mm | 0.58 ± 0.00 (0.58 to 0.58) | — |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0 · 0; 0.5 s: 0 · 0; 1.0 s: 0 · 0; 2.0 s: 0 · 0

### stack20_hybrid

stack20 / g5_h10 (configs/phase3_stacks.yaml): 20 bodies, 7680 triangles, 0 constraints. 5 of 5 runs complete.

| metric | 5 runs of seed 0 | 1 seeds |
|---|---|---|
| ms/step | 902 ± 95 (794 to 1048) | — |
| iterations | 22.6 ± 0.0 (22.6 to 22.6) | — |
| residual (median) | 3.0e-07 ± 0.0e+00 (3.0e-07 to 3.0e-07) | — |
| residual (max) | 2.2e+01 ± 0.0e+00 (2.2e+01 to 2.2e+01) | — |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | — |
| creep mm/s | 1.2 ± 0.0 (1.2 to 1.2) | — |
| top drift mm | 0.28 ± 0.00 (0.28 to 0.28) | — |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0 · 0; 0.5 s: 0 · 0; 1.0 s: 0 · 0; 2.0 s: 0 · 0

