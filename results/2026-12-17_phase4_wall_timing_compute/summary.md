# Houdini wall: before and after the inset fix

mean ± standard deviation (smallest to largest). Scene results/2026-12-14_phase4_bridge/wall/scene.npz; 5 runs per variant, alternating. GPU: NVIDIA GeForce RTX 4070 Ti SUPER.

### old_inset (5b4393e)

5 of 5 runs complete.

| metric | runs |
|---|---|
| ms/step (mean) | 1074 ± 151 (919 to 1263) |
| ms/step (median) | 585 ± 70 (486 to 684) |
| iterations (mean) | 26.2 ± 4.0 (22.1 to 31.2) |
| iterations (max) | 300 ± 0 (300 to 300) |
| residual (median) | 3.8e-07 ± 9.0e-08 (2.5e-07 to 5.1e-07) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 95 ± 5 (85 to 99) |
| triangles | 24760 ± 0 (24760 to 24760) |

### new_inset (d654955)

5 of 5 runs complete.

| metric | runs |
|---|---|
| ms/step (mean) | 984 ± 78 (893 to 1099) |
| ms/step (median) | 475 ± 15 (456 to 489) |
| iterations (mean) | 23.1 ± 2.1 (20.6 to 26.5) |
| iterations (max) | 300 ± 0 (300 to 300) |
| residual (median) | 2.7e-07 ± 4.6e-08 (2.0e-07 to 3.4e-07) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 91 ± 8 (77 to 99) |
| triangles | 24818 ± 0 (24818 to 24818) |

### new_inset, --deterministic

2 runs; largest difference between their rollouts (positions and deformation, every frame): 0. ms/step (mean): 1097, 1107

