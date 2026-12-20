# The glued wall in RODEO and in Houdini's Bullet solver

41 pieces, 122 glue bonds, ball at 6 m/s, 48 frames at 24 fps. Measured on the pieces as Houdini shows them. Strength: Pa for RODEO, an impulse for Bullet. Hit: broken by frame 6 (0.25 s), before anything lands.

| solver | strength | broken: hit | broken: end | largest overlap mm | overlap at the end mm | below ground mm | ball after the hit m/s | travel median / max m | fastest piece at the end m/s |
|---|---|---|---|---|---|---|---|---|---|
| rodeo | 5000 | 119 | 122 | 6.7 | 4.2 | 7.7 | -2.11 | 0.33 / 1.23 | 2.44 |
| rodeo | 20000 | 59 | 90 | 5.0 | 4.0 | 9.1 | 0.06 | 0.53 / 0.85 | 0.44 |
| rodeo | 40000 | 29 | 29 | 5.0 | 0.0 | 1.8 | 0.08 | 0.56 / 0.85 | 0.42 |
| rodeo | 80000 | 12 | 12 | 5.0 | 0.0 | 1.8 | 0.02 | 0.55 / 0.85 | 0.43 |
| rodeo | 160000 | 0 | 0 | 5.0 | 0.0 | 1.7 | 0.04 | 0.55 / 0.84 | 0.42 |
| rodeo | 320000 | 0 | 0 | 5.0 | 0.0 | 1.7 | 0.04 | 0.55 / 0.84 | 0.42 |
| bullet default | 1 | 122 | 122 | 30.0 | 13.9 | 68.4 | -2.21 | 0.36 / 1.68 | 0.41 |
| bullet default | 3 | 121 | 122 | 25.2 | 21.1 | 68.8 | -2.20 | 0.35 / 1.41 | 0.44 |
| bullet default | 10 | 87 | 122 | 31.2 | 18.7 | 68.5 | -2.27 | 0.41 / 1.18 | 1.26 |
| bullet default | 20 | 81 | 106 | 27.9 | 8.6 | 54.5 | -1.57 | 0.52 / 1.30 | 0.69 |
| bullet default | 30 | 67 | 121 | 27.4 | 11.9 | 59.1 | -0.03 | 0.57 / 1.27 | 0.54 |
| bullet default | 50 | 64 | 122 | 16.9 | 10.1 | 59.9 | -0.04 | 0.57 / 1.45 | 0.36 |
| bullet default | 70 | 27 | 122 | 28.9 | 14.8 | 44.1 | -0.22 | 0.56 / 0.97 | 0.52 |
| bullet default | 100 | 8 | 114 | 27.4 | 13.7 | 18.6 | -0.19 | 0.63 / 1.60 | 0.49 |
| bullet default | 200 | 0 | 82 | 24.4 | 15.2 | 20.6 | -0.19 | 0.54 / 1.60 | 0.49 |
| bullet default | 300 | 0 | 50 | 6.3 | 0.0 | 9.7 | -0.19 | 0.54 / 0.83 | 0.49 |
| bullet default | 1000 | 0 | 0 | 6.3 | 0.0 | 9.7 | -0.19 | 0.54 / 0.83 | 0.49 |
| bullet default | 10000 | 0 | 0 | 6.3 | 0.0 | 9.7 | -0.19 | 0.54 / 0.83 | 0.49 |
| bullet fine | 1 | 122 | 122 | 4.4 | 1.3 | 6.9 | -1.70 | 0.33 / 1.22 | 0.35 |
| bullet fine | 3 | 122 | 122 | 3.5 | 1.8 | 7.8 | -1.62 | 0.35 / 1.23 | 0.39 |
| bullet fine | 10 | 116 | 122 | 4.5 | 1.9 | 7.9 | -1.33 | 0.32 / 1.19 | 0.58 |
| bullet fine | 20 | 76 | 102 | 2.9 | 1.4 | 4.5 | -0.81 | 0.54 / 1.27 | 0.89 |
| bullet fine | 30 | 93 | 108 | 1.6 | 1.2 | 8.1 | 0.34 | 0.59 / 1.42 | 0.28 |
| bullet fine | 50 | 44 | 107 | 1.6 | 1.6 | 3.6 | 0.34 | 0.56 / 1.49 | 0.23 |
| bullet fine | 70 | 8 | 118 | 0.6 | 0.2 | 1.0 | 0.55 | 0.55 / 0.92 | 0.32 |
| bullet fine | 100 | 0 | 112 | 1.2 | 0.2 | 1.9 | 0.55 | 0.56 / 1.11 | 0.32 |
| bullet fine | 200 | 0 | 76 | 1.0 | 0.1 | 1.3 | 0.55 | 0.55 / 1.03 | 0.32 |
| bullet fine | 300 | 0 | 58 | 0.1 | 0.1 | 1.0 | 0.55 | 0.55 / 0.84 | 0.32 |
| bullet fine | 1000 | 0 | 0 | 0.0 | 0.0 | 1.0 | 0.55 | 0.55 / 0.84 | 0.32 |
| bullet fine | 10000 | 0 | 0 | 0.0 | 0.0 | 1.0 | 0.55 | 0.55 / 0.84 | 0.32 |

Nearest Bullet strength by bonds broken in the hit:

| RODEO Pa | bullet default | bullet fine |
|---|---|---|
| 5000 | 3 | 1 |
| 20000 | 50 | 50 |
| 40000 | 70 | 50 |
| 80000 | 100 | 70 |
| 160000 | 200 | 100 |
| 320000 | 200 | 100 |
