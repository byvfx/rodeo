# Three hard contact scenes in RODEO and in Houdini's Bullet solver

## stack

20 pieces, 96 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 87.7 | 4.2 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0020 | stands, top drift 2.3 mm |

## rubble

41 pieces, 72 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 79.5 | 8.6 | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0046 | block ends 47 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo exact | complete | 75.0 | 7.7 | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0068 | block ends 45 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo secant | complete | 103.6 | 10.5 | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0032 | block ends 53 mm up, tilted 1°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo half step | complete | 139.8 | 7.6 | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0116 | block ends 41 mm up, tilted 4°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo half step, exact | complete | 93.9 | 4.9 | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0051 | block ends 42 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo half step, secant | complete | 186.2 | 9.8 | 3 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0048 | block ends 55 mm up, tilted 1°; 0 pieces thrown over 1 m, fastest 1.5 m/s |

## chain

9 pieces, 72 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 82.9 | 9.6 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.7819 | 0 links open, rings at most 94.3 mm apart |
| rodeo exact | complete | 134.8 | 13.0 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.7779 | 0 links open, rings at most 94.3 mm apart |
| rodeo secant | complete | 79.1 | 9.2 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.7818 | 0 links open, rings at most 94.3 mm apart |
