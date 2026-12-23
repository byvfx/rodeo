# Three hard contact scenes in RODEO and in Houdini's Bullet solver

## stack

20 pieces, 96 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 89.4 | 4.3 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0020 | stands, top drift 2.3 mm |
| rodeo cg | complete | 122.1 | 4.5 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0020 | stands, top drift 2.3 mm |

## rubble

41 pieces, 72 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 85.7 | 8.7 | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0032 | block ends 48 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo cg | complete | 108.4 | 8.3 | 2 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0149 | block ends 53 mm up, tilted 1°; 0 pieces thrown over 1 m, fastest 1.7 m/s |

## chain

9 pieces, 72 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 87.1 | 9.6 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.7819 | 0 links open, rings at most 94.3 mm apart |
| rodeo cg | complete | 121.1 | 10.2 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.7774 | 0 links open, rings at most 94.3 mm apart |
