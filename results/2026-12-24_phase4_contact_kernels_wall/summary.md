# Houdini wall: before and after the contact kernels and the line search change

mean ± standard deviation (smallest to largest). Scene results/2026-12-14_phase4_bridge/wall/scene.npz; 3 runs per variant, alternating. GPU: NVIDIA RTX 4000 Ada Generation Laptop GPU.

### before (552cfd9)

3 of 3 runs complete.

| metric | runs |
|---|---|
| ms/step (mean) | 722 ± 9 (716 to 735) |
| ms/step (median) | 376 ± 12 (366 to 393) |
| iterations (mean) | 15.5 ± 0.0 (15.5 to 15.5) |
| iterations (max) | 300 ± 0 (300 to 300) |
| residual (median) | 5.9e-07 ± 1.4e-08 (5.7e-07 to 6.0e-07) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 79 ± 0 (79 to 79) |
| triangles | 24818 ± 0 (24818 to 24818) |

### after (08f59b9)

3 of 3 runs complete.

| metric | runs |
|---|---|
| ms/step (mean) | 323 ± 11 (314 to 339) |
| ms/step (median) | 224 ± 12 (211 to 239) |
| iterations (mean) | 15.5 ± 0.0 (15.4 to 15.5) |
| iterations (max) | 300 ± 0 (300 to 300) |
| residual (median) | 5.9e-07 ± 1.1e-08 (5.8e-07 to 6.0e-07) |
| penetration mm | 0.000 ± 0.000 (0.000 to 0.000) |
| broken | 79 ± 0 (79 to 79) |
| triangles | 24818 ± 0 (24818 to 24818) |

### after, --deterministic

2 runs; largest difference between their rollouts (positions and deformation, every frame): 0. ms/step (mean): 485, 510

