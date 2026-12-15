# Seeds and run-to-run variation

mean ± standard deviation (smallest to largest). Seeds: [0, 1, 2, 3, 4]; 5 runs of seed 0. GPU: NVIDIA RTX 4000 Ada Generation Laptop GPU.

### wall_break

wall_break / newton (configs/phase3_glue.yaml): 61 bodies, 31050 triangles, 225 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 1957 ± 244 (1636 to 2391) | 1975 ± 124 (1840 to 2180) |
| iterations | 35.1 ± 4.3 (30.1 to 43.0) | 35.4 ± 1.3 (34.0 to 37.5) |
| residual (median) | 1.0e-06 ± 1.3e-07 (8.0e-07 to 1.2e-06) | 7.7e-07 ± 6.6e-08 (6.9e-07 to 8.6e-07) |
| residual (max) | 3.3e+01 ± 2.2e-12 (3.3e+01 to 3.3e+01) | 2.2e+01 ± 2.8e+01 (7.4e-01 to 7.3e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 209 ± 4 (202 to 213) | 203 ± 11 (188 to 213) |
| first break step | 5 ± 0 (5 to 5) | 5 ± 0 (5 to 5) |
| creep mm/s | 1055.8 ± 399.9 (478.7 to 1528.2) | 602.8 ± 372.2 (277.6 to 1324.7) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 5.18 · 21.5; 0.5 s: 26.9 · 201; 1.0 s: 111 · 477; 2.0 s: 71.3 · 501

### glass_drop

glass_drop / newton (configs/phase3_handoff.yaml): 50 bodies, 3048 triangles, 90 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 309 ± 7 (299 to 319) | 304 ± 4 (300 to 311) |
| iterations | 6.1 ± 0.0 (6.1 to 6.1) | 6.1 ± 0.0 (6.1 to 6.1) |
| residual (median) | 2.2e-08 ± 2.6e-10 (2.2e-08 to 2.2e-08) | 2.2e-08 ± 3.1e-10 (2.2e-08 to 2.2e-08) |
| residual (max) | 9.9e-05 ± 4.1e-12 (9.9e-05 to 9.9e-05) | 9.8e-05 ± 7.8e-07 (9.7e-05 to 9.9e-05) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 22 ± 0 (22 to 22) | 22 ± 0 (22 to 22) |
| first break step | 2 ± 0 (2 to 2) | 2 ± 0 (2 to 2) |
| creep mm/s | 162.4 ± 0.0 (162.4 to 162.4) | 162.4 ± 0.0 (162.3 to 162.4) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 1.12e-07 · 3.02e-05; 0.5 s: 3.51e-07 · 0.000122; 1.0 s: 3.37e-06 · 0.000122; 2.0 s: 1.79e-05 · 0.000122

### slab_break

slab_break / newton (configs/phase3_handoff.yaml): 43 bodies, 13440 triangles, 109 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 378 ± 11 (367 to 395) | 869 ± 277 (369 to 1218) |
| iterations | 7.6 ± 0.0 (7.6 to 7.6) | 10.2 ± 2.2 (7.6 to 13.0) |
| residual (median) | 2.4e-07 ± 4.6e-10 (2.4e-07 to 2.5e-07) | 1.7e-07 ± 1.0e-07 (8.9e-09 to 3.0e-07) |
| residual (max) | 2.5e+01 ± 1.7e-09 (2.5e+01 to 2.5e+01) | 4.2e+01 ± 2.1e+01 (2.5e+01 to 8.2e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 35 ± 0 (35 to 35) | 44 ± 6 (35 to 54) |
| first break step | 6 ± 0 (6 to 6) | 6 ± 0 (6 to 6) |
| creep mm/s | 29.5 ± 0.0 (29.5 to 29.5) | 132.7 ± 233.7 (3.2 to 599.7) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 2.19e-09 · 4.32e-09; 0.5 s: 7.91e-08 · 2.73e-05; 1.0 s: 1.63e-07 · 3.25e-05; 2.0 s: 8.16e-08 · 3.25e-05

### pile50_newton

pile50 / newton (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 681 ± 28 (651 to 728) | 711 ± 116 (595 to 901) |
| iterations | 18.9 ± 0.1 (18.7 to 19.0) | 20.3 ± 3.2 (16.7 to 24.3) |
| residual (median) | 3.9e-08 ± 2.7e-09 (3.5e-08 to 4.3e-08) | 4.8e-08 ± 2.2e-08 (1.2e-08 to 7.1e-08) |
| residual (max) | 1.5e+00 ± 1.5e-05 (1.5e+00 to 1.5e+00) | 2.0e+00 ± 2.2e+00 (5.1e-01 to 6.3e+00) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 4.2 ± 0.0 (4.2 to 4.2) | 72.5 ± 91.9 (2.2 to 231.5) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 3.47e-15 · 0.000456; 0.5 s: 6.83e-06 · 0.0143; 1.0 s: 6.33e-05 · 1.38; 2.0 s: 6.33e-05 · 1.38

### pile50_hybrid

pile50 / g5_h10 (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 9 of 9 runs complete.

| metric | 5 runs of seed 0 | 5 seeds |
|---|---|---|
| ms/step | 479 ± 27 (443 to 522) | 462 ± 37 (416 to 523) |
| iterations | 23.7 ± 0.2 (23.5 to 24.0) | 23.5 ± 0.3 (23.1 to 23.8) |
| residual (median) | 1.2e-07 ± 4.4e-08 (7.1e-08 to 1.9e-07) | 9.5e-08 ± 5.6e-08 (3.9e-08 to 1.9e-07) |
| residual (max) | 1.1e+01 ± 2.8e+00 (6.4e+00 to 1.4e+01) | 1.2e+01 ± 4.6e+00 (8.5e+00 to 2.1e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 10.7 ± 13.6 (3.8 to 37.8) | 100.7 ± 194.1 (1.9 to 488.9) |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0.000224 · 0.593; 0.5 s: 6.84 · 96.2; 1.0 s: 7.23 · 174; 2.0 s: 7.23 · 174

### stack20_newton

stack20 / newton (configs/phase3_stacks.yaml): 20 bodies, 7680 triangles, 0 constraints. 5 of 5 runs complete.

| metric | 5 runs of seed 0 | 1 seeds |
|---|---|---|
| ms/step | 421 ± 9 (407 to 433) | — |
| iterations | 4.0 ± 0.3 (3.8 to 4.6) | — |
| residual (median) | 5.5e-07 ± 5.7e-08 (4.4e-07 to 5.9e-07) | — |
| residual (max) | 3.3e-06 ± 8.6e-08 (3.2e-06 to 3.4e-06) | — |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | — |
| creep mm/s | 0.7 ± 0.1 (0.5 to 0.8) | — |
| top drift mm | 0.49 ± 0.18 (0.12 to 0.58) | — |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 0.0221 · 0.549; 0.5 s: 0.0168 · 0.523; 1.0 s: 0.0194 · 0.621; 2.0 s: 0.409 · 0.826

### stack20_hybrid

stack20 / g5_h10 (configs/phase3_stacks.yaml): 20 bodies, 7680 triangles, 0 constraints. 5 of 5 runs complete.

| metric | 5 runs of seed 0 | 1 seeds |
|---|---|---|
| ms/step | 516 ± 29 (488 to 570) | — |
| iterations | 23.1 ± 0.2 (22.8 to 23.3) | — |
| residual (median) | 3.2e-07 ± 2.7e-08 (2.7e-07 to 3.6e-07) | — |
| residual (max) | 6.6e+01 ± 1.9e+01 (4.3e+01 to 9.4e+01) | — |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | — |
| creep mm/s | 7.6 ± 4.2 (3.3 to 14.9) | — |
| top drift mm | 3.92 ± 1.53 (2.12 to 6.17) | — |

Bodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): 0.25 s: 1.69 · 8.75; 0.5 s: 1.17 · 5.52; 1.0 s: 1.01 · 6.22; 2.0 s: 1.23 · 5.4

