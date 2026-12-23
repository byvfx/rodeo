# Seeds and run-to-run variation

mean ± standard deviation (smallest to largest). Seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]; 1 runs of seed 0. GPU: NVIDIA GeForce RTX 4070 Ti SUPER. --deterministic: ['False'].

### wall_break

wall_break / newton (configs/phase3_glue.yaml): 61 bodies, 31050 triangles, 225 constraints. 20 of 20 runs complete.

| metric | 1 runs of seed 0 | 20 seeds |
|---|---|---|
| ms/step | 1557 ± 0 (1557 to 1557) | 1490 ± 222 (1102 to 1974) |
| iterations | 35.6 ± 0.0 (35.6 to 35.6) | 34.6 ± 4.3 (27.3 to 43.7) |
| residual (median) | 1.1e-06 ± 0.0e+00 (1.1e-06 to 1.1e-06) | 8.2e-07 ± 2.6e-07 (3.6e-07 to 1.4e-06) |
| residual (max) | 3.3e+01 ± 0.0e+00 (3.3e+01 to 3.3e+01) | 1.3e+01 ± 1.8e+01 (4.3e-01 to 6.2e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 211 ± 0 (211 to 211) | 202 ± 10 (187 to 219) |
| first break step | 5 ± 0 (5 to 5) | 5 ± 0 (4 to 5) |
| creep mm/s | 710.2 ± 0.0 (710.2 to 710.2) | 674.2 ± 270.3 (376.0 to 1531.9) |
### slab_break

slab_break / newton (configs/phase3_handoff.yaml): 43 bodies, 13440 triangles, 109 constraints. 20 of 20 runs complete.

| metric | 1 runs of seed 0 | 20 seeds |
|---|---|---|
| ms/step | 315 ± 0 (315 to 315) | 807 ± 240 (315 to 1133) |
| iterations | 7.6 ± 0.0 (7.6 to 7.6) | 11.0 ± 2.4 (6.6 to 15.8) |
| residual (median) | 2.4e-07 ± 0.0e+00 (2.4e-07 to 2.4e-07) | 2.1e-07 ± 9.1e-08 (8.9e-09 to 3.7e-07) |
| residual (max) | 2.5e+01 ± 0.0e+00 (2.5e+01 to 2.5e+01) | 3.9e+01 ± 2.2e+01 (9.9e+00 to 9.4e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 35 ± 0 (35 to 35) | 44 ± 13 (25 to 77) |
| first break step | 6 ± 0 (6 to 6) | 6 ± 0 (6 to 6) |
| creep mm/s | 29.5 ± 0.0 (29.5 to 29.5) | 60.8 ± 139.8 (2.8 to 635.4) |
### pile50_newton

pile50 / newton (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 20 of 20 runs complete.

| metric | 1 runs of seed 0 | 20 seeds |
|---|---|---|
| ms/step | 549 ± 0 (549 to 549) | 625 ± 85 (463 to 777) |
| iterations | 18.8 ± 0.0 (18.8 to 18.8) | 21.1 ± 2.7 (16.3 to 25.8) |
| residual (median) | 3.6e-08 ± 0.0e+00 (3.6e-08 to 3.6e-08) | 7.3e-08 ± 5.9e-08 (1.2e-08 to 2.5e-07) |
| residual (max) | 1.5e+00 ± 0.0e+00 (1.5e+00 to 1.5e+00) | 1.2e+00 ± 1.1e+00 (3.6e-01 to 5.4e+00) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 4.2 ± 0.0 (4.2 to 4.2) | 57.4 ± 99.9 (2.1 to 345.0) |
### pile50_hybrid

pile50 / g5_h10 (configs/phase3_stacks.yaml): 50 bodies, 18874 triangles, 0 constraints. 20 of 20 runs complete.

| metric | 1 runs of seed 0 | 20 seeds |
|---|---|---|
| ms/step | 415 ± 0 (415 to 415) | 423 ± 30 (381 to 502) |
| iterations | 23.6 ± 0.0 (23.6 to 23.6) | 23.7 ± 0.4 (23.2 to 24.9) |
| residual (median) | 1.1e-07 ± 0.0e+00 (1.1e-07 to 1.1e-07) | 1.2e-07 ± 3.2e-08 (7.6e-08 to 2.1e-07) |
| residual (max) | 2.9e+00 ± 0.0e+00 (2.9e+00 to 2.9e+00) | 1.3e+01 ± 1.2e+01 (2.9e+00 to 5.9e+01) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) | 0.000 ± 0.000 (0.000 to 0.000) |
| creep mm/s | 4.6 ± 0.0 (4.6 to 4.6) | 76.3 ± 199.3 (2.3 to 888.5) |
