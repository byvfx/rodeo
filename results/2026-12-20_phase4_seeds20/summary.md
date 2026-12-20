# Seeds and run-to-run variation

mean ± standard deviation (smallest to largest). Seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; 1 runs of seed 0. GPU: NVIDIA GeForce RTX 4070 Ti SUPER. --deterministic: ['False'].

### wall_break

wall_break / newton (configs/phase3_glue.yaml): 61 bodies, 31050 triangles, 225 constraints. 20 of 20 runs complete.

| metric | 1 runs of seed 0 | 20 seeds |
|---|---|---|
| ms/step | 658 ± 0 (658 to 658) | 577 ± 43 (503 to 658) |
| iterations | 19.3 ± 0.0 (19.3 to 19.3) | 17.7 ± 1.1 (15.9 to 20.3) |
| residual (median) | 2.4e-06 ± 0.0e+00 (2.4e-06 to 2.4e-06) | 1.6e-06 ± 5.0e-07 (1.0e-06 to 2.8e-06) |
| residual (max) | 2.8e+01 ± 0.0e+00 (2.8e+01 to 2.8e+01) | 8.5e+00 ± 1.6e+01 (1.9e-05 to 6.6e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 209 ± 0 (209 to 209) | 204 ± 9 (189 to 220) |
| first break step | 5 ± 0 (5 to 5) | 5 ± 0 (4 to 5) |
| creep mm/s | 1685.2 ± 0.0 (1685.2 to 1685.2) | 724.4 ± 309.4 (428.8 to 1685.2) |
### slab_break

slab_break / newton (configs/phase3_handoff.yaml): 43 bodies, 13440 triangles, 109 constraints. 20 of 20 runs complete.

| metric | 1 runs of seed 0 | 20 seeds |
|---|---|---|
| ms/step | 298 ± 0 (298 to 298) | 338 ± 36 (238 to 393) |
| iterations | 8.8 ± 0.0 (8.8 to 8.8) | 9.7 ± 1.1 (6.6 to 11.6) |
| residual (median) | 1.4e-07 ± 0.0e+00 (1.4e-07 to 1.4e-07) | 3.9e-07 ± 1.7e-07 (6.6e-08 to 6.6e-07) |
| residual (max) | 2.5e+01 ± 0.0e+00 (2.5e+01 to 2.5e+01) | 4.3e+01 ± 2.5e+01 (9.8e+00 to 9.3e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 35 ± 0 (35 to 35) | 42 ± 12 (25 to 72) |
| first break step | 6 ± 0 (6 to 6) | 6 ± 0 (6 to 6) |
| creep mm/s | 32.8 ± 0.0 (32.8 to 32.8) | 19.7 ± 39.9 (3.0 to 188.2) |
### pile50_newton

pile50 / newton (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 20 of 20 runs complete.

| metric | 1 runs of seed 0 | 20 seeds |
|---|---|---|
| ms/step | 285 ± 0 (285 to 285) | 295 ± 20 (266 to 340) |
| iterations | 11.6 ± 0.0 (11.6 to 11.6) | 12.0 ± 0.7 (10.9 to 13.8) |
| residual (median) | 4.6e-07 ± 0.0e+00 (4.6e-07 to 4.6e-07) | 4.4e-07 ± 1.9e-07 (5.1e-08 to 7.3e-07) |
| residual (max) | 1.8e-05 ± 0.0e+00 (1.8e-05 to 1.8e-05) | 2.0e-05 ± 3.3e-06 (1.6e-05 to 2.6e-05) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 3.8 ± 0.0 (3.8 to 3.8) | 26.4 ± 39.4 (2.1 to 122.9) |
### pile50_hybrid

pile50 / g5_h10 (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 20 of 20 runs complete.

| metric | 1 runs of seed 0 | 20 seeds |
|---|---|---|
| ms/step | 446 ± 0 (446 to 446) | 441 ± 19 (409 to 481) |
| iterations | 23.9 ± 0.0 (23.9 to 23.9) | 23.9 ± 0.3 (23.5 to 24.6) |
| residual (median) | 1.6e-07 ± 0.0e+00 (1.6e-07 to 1.6e-07) | 1.6e-07 ± 3.9e-08 (7.3e-08 to 2.2e-07) |
| residual (max) | 1.2e+01 ± 0.0e+00 (1.2e+01 to 1.2e+01) | 1.0e+01 ± 4.7e+00 (3.4e+00 to 1.9e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 94.9 ± 0.0 (94.9 to 94.9) | 82.9 ± 135.0 (2.3 to 588.2) |
