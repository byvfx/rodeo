# Houdini wall: before and after the inset fix

mean ± standard deviation (smallest to largest). Scene results/2026-12-14_phase4_bridge/wall/scene.npz; 5 runs per variant, alternating. GPU: NVIDIA RTX 4000 Ada Generation Laptop GPU.

### old_inset (5b4393e)

5 of 5 runs complete.

| metric | runs |
|---|---|
| ms/step (mean) | 1491 ± 209 (1277 to 1884) |
| ms/step (median) | 833 ± 86 (725 to 915) |
| iterations (mean) | 23.6 ± 1.5 (21.2 to 25.8) |
| iterations (max) | 300 ± 0 (300 to 300) |
| residual (median) | 3.1e-07 ± 3.1e-08 (2.7e-07 to 3.4e-07) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 96 ± 1 (95 to 99) |
| triangles | 24760 ± 0 (24760 to 24760) |

### new_inset (d654955)

5 of 5 runs complete.

| metric | runs |
|---|---|
| ms/step (mean) | 1433 ± 87 (1299 to 1539) |
| ms/step (median) | 745 ± 74 (658 to 867) |
| iterations (mean) | 23.1 ± 1.3 (21.6 to 25.4) |
| iterations (max) | 300 ± 0 (300 to 300) |
| residual (median) | 3.1e-07 ± 7.2e-08 (2.4e-07 to 4.4e-07) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 88 ± 10 (72 to 101) |
| triangles | 24818 ± 0 (24818 to 24818) |

### new_inset, --deterministic

2 runs; largest difference between their rollouts (positions and deformation, every frame): 0. ms/step (mean): 1591, 1602

