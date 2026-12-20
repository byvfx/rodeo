# Three hard contact scenes in RODEO and in Houdini's Bullet solver

## stack

20 pieces, 96 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 89.8 | 4.2 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0020 | stands, top drift 2.3 mm |

## rubble

41 pieces, 72 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 110.9 | 11.9 | 1 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0109 | block ends 48 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo stiffness 1e6 | complete | 265.5 | 20.3 | 53 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0145 | block ends 50 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo half step | complete | 292.2 | 16.5 | 5 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0897 | block ends 42 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo half step, stiffness 1e6 | complete | 255.7 | 13.7 | 6 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0206 | block ends 40 mm up, tilted 4°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo quarter step | complete | 447.7 | 12.6 | 13 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0033 | block ends 50 mm up, tilted 2°; 0 pieces thrown over 1 m, fastest 1.4 m/s |

## chain

9 pieces, 72 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 78.6 | 9.2 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.7818 | 0 links open, rings at most 94.3 mm apart |
| rodeo secant friction only | complete | 79.3 | 9.2 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.7818 | 0 links open, rings at most 94.3 mm apart |
| rodeo strict merit only | complete | 138.1 | 13.2 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.7779 | 0 links open, rings at most 94.3 mm apart |
