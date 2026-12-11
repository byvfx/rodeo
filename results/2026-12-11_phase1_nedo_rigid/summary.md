| scene | bodies | solver | iters | status | standing | ms/step | residual start → end (median) | end, last 0.5 s | pen mm | creep m/s | top drift mm | top drop mm | max disp mm |
|---|---:|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| drop | 1 | nedo_world | 10 | complete | – | 0.77 | 8.2e-05 → 3.2e-05 | 2.9e-05 | 0.000 | 0.0000 | 50.42 | 326.26 | 330.1 |
| drop | 1 | nedo_world | 20 | complete | – | 1.89 | 1.1e-04 → 4.1e-05 | 3.9e-05 | 0.000 | 0.0000 | 63.60 | 326.26 | 332.4 |
| drop | 1 | nedo_world | 30 | complete | – | 2.68 | 2.0e-04 → 1.0e-04 | 1.1e-04 | 0.000 | 0.0000 | 136.35 | 326.26 | 353.6 |
| drop | 1 | nedo_artic | 10 | complete | – | 0.83 | 8.2e-05 → 3.2e-05 | 2.9e-05 | 0.000 | 0.0000 | 50.42 | 326.26 | 330.1 |
| drop | 1 | nedo_artic | 20 | complete | – | 1.82 | 1.1e-04 → 4.1e-05 | 3.9e-05 | 0.000 | 0.0000 | 63.60 | 326.26 | 332.4 |
| drop | 1 | nedo_artic | 30 | complete | – | 2.17 | 2.0e-04 → 1.0e-04 | 1.1e-04 | 0.000 | 0.0000 | 136.35 | 326.26 | 353.6 |
| drop | 1 | avbd | 10 | complete | – | 0.19 | – | – | 0.000 | 0.0000 | 156.88 | 326.26 | 362.0 |
| drop | 1 | avbd | 20 | complete | – | 0.39 | – | – | 0.000 | 0.0000 | 157.36 | 326.26 | 362.2 |
| drop | 1 | avbd | 30 | complete | – | 0.55 | – | – | 0.000 | 0.0000 | 157.48 | 326.26 | 362.3 |
| hulls50 | 50 | nedo_world | 10 | complete | – | 1.30 | 7.3e+00 → 2.1e-01 | 5.2e-02 | 0.000 | 0.2360 | – | – | 308.1 |
| hulls50 | 50 | nedo_world | 20 | complete | – | 2.17 | 6.2e+00 → 6.4e-02 | 1.3e-02 | 2.198 | 0.2181 | – | – | 464.1 |
| hulls50 | 50 | nedo_world | 30 | complete | – | 3.13 | 1.7e+01 → 5.8e-02 | 1.6e-02 | 9.759 | 0.1072 | – | – | 1198.1 |
| hulls50 | 50 | nedo_artic | 10 | complete | – | 1.77 | 2.6e+02 → 1.6e+01 | 1.9e+01 | 15.335 | 142.4621 | – | – | 49365.0 |
| hulls50 | 50 | nedo_artic | 20 | flew away at step 67 | – | 2.08 | 2.4e+02 → 1.0e+01 | 1.1e+01 | 12.574 | 1512.7139 | – | – | 126174.3 |
| hulls50 | 50 | nedo_artic | 30 | complete | – | 3.33 | 1.8e+02 → 3.0e+00 | 2.4e+00 | 8.640 | 27.7489 | – | – | 42397.3 |
| hulls50 | 50 | avbd | 10 | complete | – | 0.65 | – | – | 8.021 | 0.1595 | – | – | 326.8 |
| hulls50 | 50 | avbd | 20 | complete | – | 0.99 | – | – | 17.978 | 0.1205 | – | – | 369.0 |
| hulls50 | 50 | avbd | 30 | complete | – | 0.88 | – | – | 17.710 | 0.0029 | – | – | 654.7 |
| nn_stack5 | 5 | nedo_world | 10 | complete | yes | 1.20 | 1.4e+00 → 1.7e-01 | 1.8e-01 | 0.000 | 0.0129 | 1.45 | 96.70 | 96.7 |
| nn_stack5 | 5 | nedo_world | 20 | complete | yes | 1.81 | 1.4e+00 → 3.1e-02 | 3.4e-02 | 0.000 | 0.0096 | 0.63 | 96.67 | 96.7 |
| nn_stack5 | 5 | nedo_world | 30 | complete | yes | 2.88 | 1.4e+00 → 8.8e-03 | 8.5e-03 | 0.000 | 0.0098 | 0.96 | 96.69 | 96.7 |
| nn_stack5 | 5 | nedo_artic | 10 | exception: RuntimeError: the deployed network of NeDORigid differs from its eager call in IEEE float32 by 0.0572 of its output, more than 0.02. The inputs are not finite, or the compiler or the tf32 precision is at fault | | | | | | | | | |
| nn_stack5 | 5 | nedo_artic | 20 | exception: RuntimeError: the deployed network of NeDORigid differs from its eager call in IEEE float32 by 0.0572 of its output, more than 0.02. The inputs are not finite, or the compiler or the tf32 precision is at fault | | | | | | | | | |
| nn_stack5 | 5 | nedo_artic | 30 | exception: RuntimeError: the deployed network of NeDORigid differs from its eager call in IEEE float32 by 0.0572 of its output, more than 0.02. The inputs are not finite, or the compiler or the tf32 precision is at fault | | | | | | | | | |
| nn_stack5 | 5 | avbd | 10 | complete | NO | 0.48 | – | – | 0.000 | 0.0920 | 13.25 | 96.56 | 97.5 |
| nn_stack5 | 5 | avbd | 20 | complete | NO | 0.56 | – | – | 0.000 | 0.1314 | 12.36 | 96.61 | 97.4 |
| nn_stack5 | 5 | avbd | 30 | complete | NO | 0.76 | – | – | 0.000 | 0.1419 | 19.68 | 96.50 | 98.5 |
| nn_stack5 | 5 | nedo_artic_fp32 | 10 | complete | yes | 1.37 | 1.6e+00 → 3.4e-01 | 3.3e-01 | 0.000 | 0.0176 | 5.18 | 96.67 | 96.8 |
| nn_stack5 | 5 | nedo_artic_fp32 | 20 | complete | yes | 1.81 | 1.4e+00 → 6.6e-02 | 6.5e-02 | 0.000 | 0.0107 | 1.55 | 96.69 | 96.7 |
| nn_stack5 | 5 | nedo_artic_fp32 | 30 | complete | yes | 2.42 | 1.5e+00 → 2.4e-02 | 2.6e-02 | 0.000 | 0.0100 | 1.48 | 96.69 | 96.7 |
| pile50 | 50 | nedo_world | 10 | complete | – | 1.30 | 2.5e+00 → 1.3e-01 | 2.8e-02 | 0.837 | 0.6769 | – | – | 709.9 |
| pile50 | 50 | nedo_world | 20 | complete | – | 2.33 | 2.0e+00 → 2.3e-02 | 1.8e-03 | 21.337 | 0.3261 | – | – | 812.9 |
| pile50 | 50 | nedo_world | 30 | complete | – | 3.20 | 1.8e+00 → 3.4e-03 | 6.4e-04 | 2.424 | 0.3639 | – | – | 925.2 |
| pile50 | 50 | nedo_artic | 10 | complete | – | 1.45 | 2.3e+00 → 1.3e-01 | 2.1e-02 | 10.927 | 4.7340 | – | – | 3181.6 |
| pile50 | 50 | nedo_artic | 20 | complete | – | 2.49 | 1.9e+00 → 1.4e-02 | 3.5e-03 | 17.916 | 1.0137 | – | – | 751.5 |
| pile50 | 50 | nedo_artic | 30 | complete | – | 3.59 | 1.4e+00 → 1.5e-03 | 5.5e-04 | 25.748 | 0.2433 | – | – | 873.8 |
| pile50 | 50 | avbd | 10 | complete | – | 0.63 | – | – | 25.417 | 0.2687 | – | – | 666.2 |
| pile50 | 50 | avbd | 20 | complete | – | 1.11 | – | – | 24.577 | 0.1404 | – | – | 704.6 |
| pile50 | 50 | avbd | 30 | complete | – | 1.10 | – | – | 24.540 | 0.1539 | – | – | 694.8 |
| stack20 | 20 | nedo_world | 10 | complete | NO | 0.95 | 7.6e+00 → 5.8e-01 | 7.3e-02 | 15.438 | 3.6279 | 168.36 | 2005.08 | 6913.5 |
| stack20 | 20 | nedo_world | 20 | complete | NO | 1.92 | 8.7e+00 → 1.3e+00 | 1.4e+00 | 0.000 | 0.2705 | 127.38 | 29.33 | 130.7 |
| stack20 | 20 | nedo_world | 30 | complete | NO | 2.72 | 8.0e+00 → 5.4e-01 | 7.2e-01 | 0.000 | 0.2403 | 67.18 | 27.24 | 72.5 |
| stack20 | 20 | nedo_artic | 10 | complete | NO | 1.43 | 1.1e+01 → 1.4e+00 | 1.2e-01 | 47.044 | 12.3056 | 432.48 | 2005.08 | 17750.0 |
| stack20 | 20 | nedo_artic | 20 | complete | NO | 2.22 | 8.8e+00 → 2.7e-01 | 2.4e-02 | 24.569 | 2.9259 | 1068.45 | 2005.08 | 2574.4 |
| stack20 | 20 | nedo_artic | 30 | complete | NO | 3.06 | 1.0e+01 → 4.1e-01 | 1.0e-02 | 18.137 | 3.0381 | 708.54 | 2005.08 | 3066.3 |
| stack20 | 20 | avbd | 10 | complete | NO | 0.41 | – | – | 46.218 | 6.3183 | 57.33 | 2005.08 | 3264.5 |
| stack20 | 20 | avbd | 20 | complete | NO | 0.52 | – | – | 45.778 | 1.3611 | 354.80 | 2005.08 | 3261.4 |
| stack20 | 20 | avbd | 30 | complete | NO | 0.77 | – | – | 26.651 | 8.9589 | 760.46 | 2005.08 | 5351.7 |
| stack20 | 20 | nedo_world | 60 | complete | yes | 6.06 | 1.3e-01 → 1.9e-02 | 3.0e-01 | 0.000 | 0.1745 | 44.33 | 25.76 | 51.3 |
| stack20_dt300 | 20 | nedo_world | 10 | complete | NO | 1.44 | 5.2e+00 → 2.1e+00 | 4.9e-01 | 0.000 | 4.9756 | 1763.45 | 1280.66 | 2179.4 |
| stack20_dt300 | 20 | nedo_world | 20 | complete | NO | 1.79 | 6.0e+00 → 1.6e+00 | 2.3e+00 | 0.000 | 2.4307 | 987.89 | 272.96 | 1024.9 |
| stack20_dt300 | 20 | nedo_world | 30 | complete | yes | 2.73 | 2.4e-01 → 2.9e-02 | 7.5e-01 | 0.000 | 0.1946 | 40.47 | 26.38 | 48.3 |
| stack20_dt300 | 20 | nedo_artic | 10 | complete | NO | 1.04 | 4.3e+00 → 1.4e+00 | 1.5e-01 | 6.419 | 6.2045 | 1786.71 | 1970.48 | 2659.9 |
| stack20_dt300 | 20 | nedo_artic | 20 | complete | NO | 1.93 | 6.2e+00 → 2.5e+00 | 2.6e+00 | 0.000 | 2.3934 | 857.90 | 290.31 | 905.7 |
| stack20_dt300 | 20 | nedo_artic | 30 | complete | NO | 2.85 | 4.1e-01 → 1.0e-01 | 1.9e+00 | 0.000 | 0.2919 | 59.22 | 26.42 | 64.8 |
| stack20_dt300 | 20 | avbd | 10 | complete | NO | 0.34 | – | – | 2.517 | 6.4243 | 316.78 | 1928.26 | 1954.1 |
| stack20_dt300 | 20 | avbd | 20 | complete | NO | 0.69 | – | – | 13.425 | 5.5868 | 2266.53 | 1958.22 | 2995.3 |
| stack20_dt300 | 20 | avbd | 30 | complete | NO | 0.78 | – | – | 1.915 | 6.2822 | 513.23 | 1979.24 | 2044.7 |
| stack20_dt300 | 20 | nedo_world | 60 | complete | yes | 5.25 | 6.8e-02 → 5.2e-03 | 4.9e-03 | 0.000 | 0.1018 | 16.02 | 28.54 | 32.7 |
| stack20y | 20 | nedo_world | 10 | complete | NO | 1.29 | 9.9e+00 → 9.1e-01 | 3.9e-02 | 15.131 | 1.5770 | 674.78 | 2005.08 | 2572.1 |
| stack20y | 20 | nedo_world | 20 | complete | NO | 2.01 | 6.9e+00 → 1.1e+00 | 5.8e-01 | 0.000 | 0.5230 | 295.15 | 45.27 | 298.6 |
| stack20y | 20 | nedo_world | 30 | complete | yes | 3.00 | 2.8e+00 → 5.3e-01 | 7.9e-01 | 0.000 | 0.1673 | 10.26 | 25.74 | 27.7 |
| stack20y | 20 | nedo_artic | 10 | exception: RuntimeError: the deployed network of NeDORigid differs from its eager call in IEEE float32 by 0.0483 of its output, more than 0.02. The inputs are not finite, or the compiler or the tf32 precision is at fault | | | | | | | | | |
| stack20y | 20 | nedo_artic | 20 | exception: RuntimeError: the deployed network of NeDORigid differs from its eager call in IEEE float32 by 0.0483 of its output, more than 0.02. The inputs are not finite, or the compiler or the tf32 precision is at fault | | | | | | | | | |
| stack20y | 20 | nedo_artic | 30 | exception: RuntimeError: the deployed network of NeDORigid differs from its eager call in IEEE float32 by 0.0483 of its output, more than 0.02. The inputs are not finite, or the compiler or the tf32 precision is at fault | | | | | | | | | |
| stack20y | 20 | avbd | 10 | complete | NO | 0.29 | – | – | 41.323 | 2.6864 | 91.04 | 2005.08 | 4920.5 |
| stack20y | 20 | avbd | 20 | complete | NO | 0.61 | – | – | 19.885 | 7.7111 | 412.36 | 2005.08 | 4350.0 |
| stack20y | 20 | avbd | 30 | complete | NO | 0.69 | – | – | 40.310 | 2.5189 | 495.18 | 2005.08 | 6393.0 |
| stack20y | 20 | nedo_artic_fp32 | 10 | complete | NO | 1.33 | 8.6e+00 → 9.3e-01 | 1.2e-01 | 43.416 | 2.8984 | 3147.94 | 1964.07 | 5674.1 |
| stack20y | 20 | nedo_artic_fp32 | 20 | complete | NO | 2.43 | 8.8e+00 → 3.3e-01 | 1.3e-01 | 47.555 | 2.7980 | 244.78 | 2005.08 | 3719.0 |
| stack20y | 20 | nedo_artic_fp32 | 30 | complete | NO | 3.36 | 7.5e+00 → 2.2e-01 | 7.1e-04 | 24.389 | 2.6654 | 529.77 | 2005.08 | 2556.0 |
| stack5 | 5 | nedo_world | 10 | complete | yes | 1.00 | 9.4e-03 → 5.0e-03 | 1.5e-03 | 0.000 | 0.0023 | 0.52 | 3.73 | 3.8 |
| stack5 | 5 | nedo_world | 20 | complete | yes | 1.84 | 1.7e-03 → 6.0e-04 | 4.2e-04 | 0.000 | 0.0005 | 0.05 | 3.73 | 3.7 |
| stack5 | 5 | nedo_world | 30 | complete | yes | 3.26 | 1.4e-03 → 4.2e-04 | 4.0e-04 | 0.000 | 0.0002 | 0.03 | 3.73 | 3.7 |
| stack5 | 5 | nedo_artic | 10 | complete | yes | 1.07 | 3.0e-02 → 1.9e-02 | 6.8e-03 | 0.000 | 0.0040 | 1.60 | 3.73 | 4.1 |
| stack5 | 5 | nedo_artic | 20 | complete | yes | 1.94 | 1.2e-02 → 5.6e-03 | 2.0e-03 | 0.000 | 0.0028 | 1.71 | 3.73 | 4.1 |
| stack5 | 5 | nedo_artic | 30 | complete | yes | 3.26 | 1.4e-03 → 4.8e-04 | 3.9e-04 | 0.000 | 0.0002 | 0.02 | 3.73 | 3.7 |
| stack5 | 5 | avbd | 10 | complete | NO | 1.09 | – | – | 0.000 | 0.0005 | 0.00 | 4.59 | 4.6 |
| stack5 | 5 | avbd | 20 | complete | yes | 0.59 | – | – | 0.000 | 0.0082 | 0.30 | 3.90 | 3.9 |
| stack5 | 5 | avbd | 30 | complete | NO | 0.77 | – | – | 13.299 | 0.8460 | 18.78 | -23.44 | 30.0 |
| wall | 39 | nedo_world | 10 | complete | yes | 1.04 | 2.9e-03 → 1.9e-03 | 1.6e-03 | 0.000 | 0.0011 | 4.60 | 5.19 | 6.9 |
| wall | 39 | nedo_world | 20 | complete | yes | 2.00 | 2.6e-03 → 1.6e-03 | 1.3e-03 | 0.000 | 0.0011 | 5.67 | 5.19 | 7.7 |
| wall | 39 | nedo_world | 30 | complete | yes | 3.22 | 2.7e-03 → 1.6e-03 | 1.5e-03 | 0.000 | 0.0005 | 5.31 | 5.19 | 7.4 |
| wall | 39 | nedo_artic | 10 | complete | yes | 1.09 | 2.8e-02 → 2.3e-02 | 1.2e-02 | 0.000 | 0.0081 | 2.42 | 5.19 | 6.1 |
| wall | 39 | nedo_artic | 20 | complete | yes | 2.63 | 2.5e-03 → 1.7e-03 | 1.4e-03 | 0.000 | 0.0004 | 4.13 | 5.18 | 6.6 |
| wall | 39 | nedo_artic | 30 | complete | yes | 3.54 | 2.5e-03 → 1.7e-03 | 1.5e-03 | 0.000 | 0.0003 | 5.19 | 5.19 | 7.3 |
| wall | 39 | avbd | 10 | complete | NO | 0.47 | – | – | 33.210 | 0.5205 | 666.47 | 528.08 | 1321.1 |
| wall | 39 | avbd | 20 | complete | NO | 0.92 | – | – | 48.588 | 0.2091 | 245.91 | 529.45 | 1385.9 |
| wall | 39 | avbd | 30 | complete | NO | 0.88 | – | – | 27.605 | 0.9046 | 430.46 | 528.08 | 2116.0 |
| wall_dt300 | 39 | nedo_world | 10 | complete | yes | 1.18 | 2.1e-02 → 1.8e-02 | 1.3e-02 | 0.000 | 0.0015 | 10.08 | 5.21 | 11.3 |
| wall_dt300 | 39 | nedo_world | 20 | complete | yes | 2.19 | 5.7e-03 → 4.3e-03 | 4.2e-03 | 0.000 | 0.0002 | 11.89 | 5.19 | 13.0 |
| wall_dt300 | 39 | nedo_world | 30 | complete | yes | 2.98 | 5.6e-03 → 4.3e-03 | 4.5e-03 | 0.000 | 0.0002 | 11.70 | 5.19 | 12.8 |
| wall_dt300 | 39 | nedo_artic | 10 | complete | yes | 1.22 | 1.1e-02 → 8.1e-03 | 5.3e-03 | 0.000 | 0.0082 | 4.33 | 5.18 | 6.8 |
| wall_dt300 | 39 | nedo_artic | 20 | complete | yes | 2.14 | 5.7e-03 → 4.5e-03 | 3.9e-03 | 0.000 | 0.0006 | 11.65 | 5.19 | 12.8 |
| wall_dt300 | 39 | nedo_artic | 30 | complete | yes | 3.04 | 5.8e-03 → 4.3e-03 | 4.1e-03 | 0.000 | 0.0003 | 11.63 | 5.19 | 12.7 |
| wall_dt300 | 39 | avbd | 10 | complete | yes | 0.69 | – | – | 0.000 | 0.0438 | 15.38 | 5.41 | 44.6 |
| wall_dt300 | 39 | avbd | 20 | complete | yes | 1.04 | – | – | 0.000 | 0.0224 | 14.91 | 5.47 | 15.9 |
| wall_dt300 | 39 | avbd | 30 | complete | yes | 1.39 | – | – | 0.000 | 0.0299 | 12.44 | 5.46 | 13.6 |
