# Phase 1 rollouts in Houdini, Blender and Godot

Largest difference between what each application shows and the simulation file, in micrometres,
over five frames per rollout (Godot: up to ten). stretch dropped is how far a vertex moves when the affine
matrix is replaced by its nearest rotation (Blender and Godot only hold rotations). Godot rotation is the
largest difference in a rotation-matrix entry. – means not run.

## reference

| rollout | pieces | tris | frames | Houdini µm | Blender µm | stretch dropped µm | Godot µm | Godot rotation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| drop_block | 1 | 384 | 121 | 0.056 | 0.014 | 0.057 | 0.000 | 8.0e-008 |
| drop_nedo_balanced | 1 | 384 | 121 | 0.065 | 0.014 | 0.112 | 0.000 | 2.5e-008 |
| drop_nedo_points | 1 | 384 | 121 | 0.063 | 0.017 | 0.448 | 0.000 | 3.0e-008 |
| drop_nedo_raw | 1 | 384 | 121 | 0.069 | 0.014 | 0.112 | 0.000 | 2.9e-008 |
| drop_newton | 1 | 384 | 121 | 0.053 | 0.014 | 0.057 | 0.000 | 5.8e-008 |
| hulls50_block | 50 | 2490 | 121 | 0.063 | 0.025 | 0.019 | 0.000 | 2.4e-007 |
| hulls50_nedo_balanced | 50 | 2490 | 121 | 0.067 | 0.018 | 0.117 | 0.000 | 3.0e-008 |
| hulls50_nedo_points | 50 | 2490 | 121 | 0.077 | 0.019 | 0.116 | 0.000 | 3.0e-008 |
| hulls50_nedo_raw | 50 | 2490 | 121 | 0.071 | 0.018 | 0.202 | 0.000 | 3.0e-008 |
| hulls50_newton | 50 | 2490 | 121 | 0.068 | 0.028 | 0.048 | 0.000 | 2.6e-007 |
| pile50_block | 50 | 18874 | 121 | 0.287 | 0.060 | 1.588 | 0.000 | 2.5e-007 |
| pile50_nedo_balanced | 50 | 18874 | 121 | 0.171 | 0.045 | 2.161 | 0.000 | 3.0e-008 |
| pile50_nedo_points | 50 | 18874 | 121 | 0.188 | 0.049 | 0.577 | 0.000 | 3.0e-008 |
| pile50_nedo_raw | 50 | 18874 | 121 | 0.165 | 0.047 | 1.050 | 0.000 | 3.0e-008 |
| pile50_newton | 50 | 18874 | 121 | 0.222 | 0.066 | 2.039 | 0.000 | 2.3e-007 |
| stack20_block | 20 | 7680 | 121 | 0.496 | 0.061 | 1.200 | 0.000 | 3.0e-008 |
| stack20_nedo_balanced | 20 | 7680 | 121 | 0.486 | 0.059 | 1.210 | 0.000 | 2.8e-008 |
| stack20_nedo_points | 20 | 7680 | 121 | 0.591 | 0.061 | 0.547 | 0.000 | 3.0e-008 |
| stack20_nedo_raw | 20 | 7680 | 121 | 0.345 | 0.061 | 1.197 | 0.000 | 3.0e-008 |
| stack20_newton | 20 | 7680 | 121 | 0.526 | 0.060 | 1.196 | 0.000 | 3.0e-008 |
| stack20y_block | 20 | 7680 | 121 | 0.414 | 0.061 | 1.195 | 0.000 | 3.0e-008 |
| stack20y_nedo_balanced | 20 | 7680 | 121 | 0.407 | 0.061 | 1.200 | 0.000 | 3.0e-008 |
| stack20y_nedo_points | 20 | 7680 | 121 | 0.410 | 0.060 | 0.137 | 0.000 | 3.0e-008 |
| stack20y_nedo_raw | 20 | 7680 | 121 | 0.556 | 0.061 | 1.199 | 0.000 | 3.0e-008 |
| stack20y_newton | 20 | 7680 | 121 | 0.275 | 0.059 | 1.196 | 0.000 | 2.9e-008 |
| stack5_block | 5 | 1920 | 121 | 0.035 | 0.016 | 0.276 | 0.000 | 8.9e-016 |
| stack5_nedo_balanced | 5 | 1920 | 121 | 0.128 | 0.017 | 0.277 | 0.000 | 1.3e-008 |
| stack5_nedo_points | 5 | 1920 | 121 | 0.120 | 0.016 | 0.176 | 0.000 | 3.0e-008 |
| stack5_nedo_raw | 5 | 1920 | 121 | 0.076 | 0.016 | 0.276 | 0.000 | 8.6e-009 |
| stack5_newton | 5 | 1920 | 121 | 0.035 | 0.016 | 0.276 | 0.000 | 8.9e-016 |
| wall_block | 39 | 15936 | 121 | 0.155 | 0.036 | 0.342 | 0.000 | 3.0e-008 |
| wall_nedo_balanced | 39 | 15936 | 121 | 0.168 | 0.034 | 0.347 | 0.000 | 2.9e-008 |
| wall_nedo_points | 39 | 15936 | 121 | 0.151 | 0.036 | 0.249 | 0.000 | 3.0e-008 |
| wall_nedo_raw | 39 | 15936 | 121 | 0.191 | 0.036 | 0.347 | 0.000 | 3.0e-008 |
| wall_newton | 39 | 15936 | 121 | 0.158 | 0.036 | 0.345 | 0.000 | 3.0e-008 |

## avbd

| rollout | pieces | tris | frames | Houdini µm | Blender µm | stretch dropped µm | Godot µm | Godot rotation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| drop_avbd_tuned_fps120_it10 | 1 | 384 | 121 | – | 0.009 | 0.000 | 0.000 | 1.6e-007 |
| drop_avbd_tuned_fps120_it30 | 1 | 384 | 121 | – | 0.030 | 0.000 | 0.000 | 2.2e-007 |
| drop_avbd_tuned_fps300_it10 | 1 | 384 | 121 | – | 0.034 | 0.000 | 0.000 | 2.5e-007 |
| drop_avbd_tuned_fps300_it30 | 1 | 384 | 121 | – | 0.009 | 0.000 | 0.000 | 3.1e-007 |
| drop_nedo_world_gap5_fps120_it10 | 1 | 384 | 121 | – | 0.019 | 0.000 | 0.000 | 7.4e-008 |
| drop_nedo_world_gap5_fps120_it30 | 1 | 384 | 121 | – | 0.008 | 0.000 | 0.000 | 5.3e-008 |
| hulls50_avbd_tuned_fps120_it10 | 50 | 2490 | 121 | – | 0.024 | 0.000 | 0.000 | 2.8e-007 |
| hulls50_avbd_tuned_fps120_it30 | 50 | 2490 | 121 | – | 0.019 | 0.000 | 0.000 | 3.4e-007 |
| hulls50_avbd_tuned_fps300_it10 | 50 | 2490 | 121 | – | 0.022 | 0.000 | 0.000 | 3.0e-007 |
| hulls50_avbd_tuned_fps300_it30 | 50 | 2490 | 121 | – | 0.026 | 0.000 | 0.000 | 3.3e-007 |
| hulls50_nedo_world_gap5_fps120_it10 | 50 | 2490 | 121 | – | 0.026 | 0.000 | 0.000 | 2.8e-007 |
| hulls50_nedo_world_gap5_fps120_it30 | 50 | 2490 | 121 | – | 0.024 | 0.000 | 0.000 | 3.3e-007 |
| nn_stack5_avbd_tuned_fps120_it10 | 5 | 60 | 121 | – | 0.026 | 0.000 | 0.000 | 9.5e-008 |
| nn_stack5_avbd_tuned_fps120_it30 | 5 | 60 | 121 | – | 0.027 | 0.000 | 0.000 | 1.1e-007 |
| nn_stack5_avbd_tuned_fps300_it10 | 5 | 60 | 121 | – | 0.005 | 0.000 | 0.000 | 3.0e-008 |
| nn_stack5_avbd_tuned_fps300_it30 | 5 | 60 | 121 | – | 0.005 | 0.000 | 0.000 | 3.0e-008 |
| nn_stack5_nedo_world_gap5_fps120_it10 | 5 | 60 | 121 | – | 0.006 | 0.000 | 0.000 | 2.9e-008 |
| nn_stack5_nedo_world_gap5_fps120_it30 | 5 | 60 | 121 | – | 0.005 | 0.000 | 0.000 | 3.0e-008 |
| pile50_avbd_tuned_fps120_it10 | 50 | 18874 | 121 | – | 0.060 | 0.000 | 0.000 | 3.5e-007 |
| pile50_avbd_tuned_fps120_it30 | 50 | 18874 | 121 | – | 0.059 | 0.000 | 0.000 | 3.1e-007 |
| pile50_avbd_tuned_fps300_it10 | 50 | 18874 | 121 | – | 0.058 | 0.000 | 0.000 | 2.8e-007 |
| pile50_avbd_tuned_fps300_it30 | 50 | 18874 | 121 | – | 0.054 | 0.000 | 0.000 | 2.2e-007 |
| pile50_nedo_world_gap5_fps120_it10 | 50 | 18874 | 121 | – | 0.073 | 0.000 | 0.000 | 3.7e-007 |
| pile50_nedo_world_gap5_fps120_it30 | 50 | 18874 | 121 | – | 0.058 | 0.000 | 0.000 | 2.7e-007 |
| stack20_avbd_tuned_fps120_it10 | 20 | 7680 | 121 | – | 0.045 | 0.000 | 0.000 | 2.4e-007 |
| stack20_avbd_tuned_fps120_it30 | 20 | 7680 | 121 | – | 0.038 | 0.000 | 0.000 | 3.2e-007 |
| stack20_avbd_tuned_fps300_it10 | 20 | 7680 | 121 | – | 0.040 | 0.000 | 0.000 | 2.0e-007 |
| stack20_avbd_tuned_fps300_it30 | 20 | 7680 | 121 | – | 0.037 | 0.000 | 0.000 | 2.6e-007 |
| stack20_nedo_world_gap5_fps120_it10 | 20 | 7680 | 121 | – | 0.043 | 0.000 | 0.000 | 2.4e-007 |
| stack20_nedo_world_gap5_fps120_it30 | 20 | 7680 | 121 | – | 0.004 | 0.000 | 0.000 | 3.0e-008 |
| stack20y_avbd_tuned_fps120_it10 | 20 | 7680 | 121 | – | 0.041 | 0.000 | 0.000 | 2.8e-007 |
| stack20y_avbd_tuned_fps120_it30 | 20 | 7680 | 121 | – | 0.048 | 0.000 | 0.000 | 2.9e-007 |
| stack20y_avbd_tuned_fps300_it10 | 20 | 7680 | 121 | – | 0.026 | 0.000 | 0.000 | 2.0e-007 |
| stack20y_avbd_tuned_fps300_it30 | 20 | 7680 | 121 | – | 0.036 | 0.000 | 0.000 | 1.5e-007 |
| stack20y_nedo_world_gap5_fps120_it10 | 20 | 7680 | 121 | – | 0.032 | 0.000 | 0.000 | 2.5e-007 |
| stack20y_nedo_world_gap5_fps120_it30 | 20 | 7680 | 121 | – | 0.004 | 0.000 | 0.000 | 3.0e-008 |
| stack5_avbd_tuned_fps120_it10 | 5 | 1920 | 121 | – | 0.004 | 0.000 | 0.000 | 3.0e-008 |
| stack5_avbd_tuned_fps120_it30 | 5 | 1920 | 121 | – | 0.004 | 0.000 | 0.000 | 3.0e-008 |
| stack5_avbd_tuned_fps300_it10 | 5 | 1920 | 121 | – | 0.004 | 0.000 | 0.000 | 3.0e-008 |
| stack5_avbd_tuned_fps300_it30 | 5 | 1920 | 121 | – | 0.003 | 0.000 | 0.000 | 3.0e-008 |
| stack5_nedo_world_gap5_fps120_it10 | 5 | 1920 | 121 | – | 0.004 | 0.000 | 0.000 | 2.9e-008 |
| stack5_nedo_world_gap5_fps120_it30 | 5 | 1920 | 121 | – | 0.004 | 0.000 | 0.000 | 2.9e-008 |
| wall_avbd_tuned_fps120_it10 | 39 | 15936 | 121 | – | 0.072 | 0.000 | 0.000 | 2.9e-007 |
| wall_avbd_tuned_fps120_it30 | 39 | 15936 | 121 | – | 0.058 | 0.000 | 0.000 | 2.7e-007 |
| wall_avbd_tuned_fps300_it10 | 39 | 15936 | 121 | – | 0.006 | 0.000 | 0.000 | 3.0e-008 |
| wall_avbd_tuned_fps300_it30 | 39 | 15936 | 121 | – | 0.006 | 0.000 | 0.000 | 3.0e-008 |
| wall_nedo_world_gap5_fps120_it10 | 39 | 15936 | 121 | – | 0.005 | 0.000 | 0.000 | 3.0e-008 |
| wall_nedo_world_gap5_fps120_it30 | 39 | 15936 | 121 | – | 0.004 | 0.000 | 0.000 | 2.8e-008 |

