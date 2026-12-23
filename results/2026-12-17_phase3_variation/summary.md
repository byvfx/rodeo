# Seeds and run-to-run variation

mean ± standard deviation (smallest to largest). Seeds: [0, 1, 2, 3, 4]; 5 runs of seed 0. GPU: NVIDIA GeForce RTX 4070 Ti SUPER.

### wall_break

wall_break / newton (configs/phase3_glue.yaml): 61 bodies, 31050 triangles, 225 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 1484 ± 172 (1328 to 1753) | 1588 ± 260 (1319 to 2013) |
| iterations | 34.7 ± 3.4 (31.7 to 40.6) | 38.7 ± 4.4 (33.2 to 45.9) |
| residual (median) | 9.5e-07 ± 2.1e-07 (6.6e-07 to 1.3e-06) | 8.0e-07 ± 1.9e-07 (5.1e-07 to 1.0e-06) |
| residual (max) | 3.3e+01 ± 1.6e-12 (3.3e+01 to 3.3e+01) | 2.1e+01 ± 2.3e+01 (2.5e+00 to 6.2e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 211 ± 2 (209 to 215) | 204 ± 10 (190 to 215) |
| first break step | 5 ± 0 (5 to 5) | 5 ± 0 (5 to 5) |
| creep mm/s | 600.4 ± 154.7 (478.5 to 864.1) | 613.9 ± 146.9 (417.0 to 864.1) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0.333 · 2.9; 0.5 s: 3.48 · 45.5; 1.0 s: 24 · 296; 2.0 s: 31 · 621

### glass_drop

glass_drop / newton (configs/phase3_handoff.yaml): 50 bodies, 3048 triangles, 90 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 250 ± 2 (247 to 252) | 252 ± 2 (250 to 254) |
| iterations | 6.1 ± 0.0 (6.1 to 6.1) | 6.1 ± 0.0 (6.1 to 6.1) |
| residual (median) | 2.2e-08 ± 3.4e-10 (2.1e-08 to 2.2e-08) | 2.2e-08 ± 9.2e-11 (2.2e-08 to 2.2e-08) |
| residual (max) | 9.8e-05 ± 7.8e-07 (9.7e-05 to 9.9e-05) | 9.8e-05 ± 9.5e-07 (9.7e-05 to 9.9e-05) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 22 ± 0 (22 to 22) | 22 ± 0 (22 to 22) |
| first break step | 2 ± 0 (2 to 2) | 2 ± 0 (2 to 2) |
| creep mm/s | 162.4 ± 0.0 (162.3 to 162.4) | 162.4 ± 0.0 (162.3 to 162.4) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 5.17e-06 · 0.000728; 0.5 s: 2.29e-05 · 0.000321; 1.0 s: 0.000325 · 0.000714; 2.0 s: 0.00165 · 0.00356

### slab_break

slab_break / newton (configs/phase3_handoff.yaml): 43 bodies, 13440 triangles, 109 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 302 ± 2 (299 to 304) | 642 ± 222 (304 to 964) |
| iterations | 7.6 ± 0.0 (7.6 to 7.6) | 9.7 ± 2.1 (7.6 to 13.4) |
| residual (median) | 2.4e-07 ± 4.6e-10 (2.4e-07 to 2.5e-07) | 1.8e-07 ± 1.0e-07 (8.9e-09 to 3.1e-07) |
| residual (max) | 2.5e+01 ± 1.7e-11 (2.5e+01 to 2.5e+01) | 4.2e+01 ± 2.1e+01 (2.5e+01 to 8.2e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 35 ± 0 (35 to 35) | 44 ± 6 (35 to 54) |
| first break step | 6 ± 0 (6 to 6) | 6 ± 0 (6 to 6) |
| creep mm/s | 29.5 ± 0.0 (29.5 to 29.5) | 138.4 ± 245.2 (3.2 to 628.5) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 7.94e-12 · 1.83e-11; 0.5 s: 6.75e-08 · 2.52e-05; 1.0 s: 1.58e-07 · 3e-05; 2.0 s: 9.61e-08 · 3e-05

### pile50_newton

pile50 / newton (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 545 ± 2 (541 to 548) | 559 ± 62 (488 to 635) |
| iterations | 18.9 ± 0.1 (18.7 to 19.1) | 19.5 ± 2.5 (16.7 to 23.8) |
| residual (median) | 3.7e-08 ± 1.9e-09 (3.5e-08 to 4.0e-08) | 4.8e-08 ± 1.9e-08 (1.6e-08 to 6.9e-08) |
| residual (max) | 1.5e+00 ± 1.8e-05 (1.5e+00 to 1.5e+00) | 2.0e+00 ± 2.2e+00 (5.1e-01 to 6.3e+00) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 4.2 ± 0.0 (4.2 to 4.2) | 72.6 ± 92.0 (2.2 to 231.5) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0 · 0.000126; 0.5 s: 2.97e-06 · 0.0231; 1.0 s: 2.89e-05 · 0.042; 2.0 s: 2.89e-05 · 0.042

### pile50_hybrid

pile50 / g5_h10 (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 407 ± 14 (390 to 423) | 400 ± 27 (355 to 429) |
| iterations | 23.7 ± 0.2 (23.5 to 23.9) | 23.7 ± 0.4 (23.1 to 24.2) |
| residual (median) | 1.4e-07 ± 3.5e-08 (7.8e-08 to 1.8e-07) | 1.5e-07 ± 2.8e-08 (1.2e-07 to 1.9e-07) |
| residual (max) | 7.7e+00 ± 8.3e+00 (2.6e+00 to 2.4e+01) | 1.3e+01 ± 5.6e+00 (8.8e+00 to 2.4e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 4.8 ± 1.3 (3.6 to 7.0) | 42.3 ± 66.1 (3.1 to 173.4) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 3.69e-13 · 1.94; 0.5 s: 4.33 · 157; 1.0 s: 5.08 · 384; 2.0 s: 4.88 · 419

### stack20_newton

stack20 / newton (configs/phase3_stacks.yaml): 20 bodies, 7680 triangles, 0 constraints. 5 of 5 runs complete.

| metric | 5 runs of seed 0 | 1 seeds |
|---|---|---|
| ms/step | 178 ± 5 (171 to 186) | — |
| iterations | 3.9 ± 0.0 (3.8 to 3.9) | — |
| residual (median) | 5.8e-07 ± 2.0e-09 (5.8e-07 to 5.8e-07) | — |
| residual (max) | 3.2e-06 ± 1.0e-07 (3.1e-06 to 3.4e-06) | — |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | — |
| creep mm/s | 0.8 ± 0.0 (0.8 to 0.8) | — |
| top drift mm | 0.58 ± 0.00 (0.58 to 0.58) | — |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0.036 · 0.646; 0.5 s: 0.0175 · 0.591; 1.0 s: 0.0286 · 0.65; 2.0 s: 0.295 · 1.5

### stack20_hybrid

stack20 / g5_h10 (configs/phase3_stacks.yaml): 20 bodies, 7680 triangles, 0 constraints. 5 of 5 runs complete.

| metric | 5 runs of seed 0 | 1 seeds |
|---|---|---|
| ms/step | 400 ± 17 (380 to 426) | — |
| iterations | 23.1 ± 0.2 (22.9 to 23.4) | — |
| residual (median) | 2.9e-07 ± 2.3e-08 (2.7e-07 to 3.3e-07) | — |
| residual (max) | 7.8e+01 ± 9.7e+01 (1.8e+01 to 2.7e+02) | — |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | — |
| creep mm/s | 6.4 ± 3.0 (3.1 to 10.0) | — |
| top drift mm | 2.52 ± 1.66 (0.96 to 5.67) | — |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 2.86 · 5.55; 0.5 s: 3.81 · 8.27; 1.0 s: 2.13 · 5.51; 2.0 s: 2.9 · 6.21

