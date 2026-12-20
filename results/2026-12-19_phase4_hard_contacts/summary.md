# Three hard contact scenes in RODEO and in Houdini's Bullet solver

## stack

20 pieces, 96 frames.

| solver | status | solve s | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|
| rodeo | complete | 81.8 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0020 | stands, top drift 2.3 mm |
| bullet default | complete | 0.9 | 14.57 / 1.69 / 6.41 | 19.05 | 0.7310 | FELL, top drift 2228.1 mm |
| bullet fine | complete | 1.8 | 0.06 / 0.01 / 0.01 | 0.01 | 0.0000 | stands, top drift 1.8 mm |
| bullet best | complete | 10.8 | 0.07 / 0.00 / 0.07 | 0.00 | 0.0001 | stands, top drift 0.4 mm |

## rubble

41 pieces, 72 frames.

| solver | status | solve s | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|
| rodeo | complete | 133.0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0978 | block ends 47 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| rodeo half step | complete | 5177.0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0013 | block ends 41 mm up, tilted 3°; 0 pieces thrown over 1 m, fastest 1.5 m/s |
| bullet default | complete | 0.7 | 53.36 / 45.15 / 46.19 | 50.36 | 1.7811 | block ends -0 mm up, tilted 0°; 13 pieces thrown over 1 m, fastest 4.8 m/s |
| bullet fine | complete | 2.1 | 2.84 / 1.36 / 1.19 | 8.40 | 0.7883 | block ends -0 mm up, tilted 6°; 4 pieces thrown over 1 m, fastest 8.6 m/s |
| bullet best | complete | 17.4 | 1.64 / 0.30 / 0.57 | 1.89 | 0.2748 | block ends 36 mm up, tilted 3°; 3 pieces thrown over 1 m, fastest 8.6 m/s |
| bullet 40 steps | complete | 27.0 | 1.07 / 0.25 / 0.61 | 1.71 | 0.4100 | block ends 43 mm up, tilted 1°; 1 pieces thrown over 1 m, fastest 5.9 m/s |
| bullet 80 steps | complete | 50.9 | 1.24 / 0.92 / 0.92 | 2.11 | 25.7712 | block ends 48 mm up, tilted 0°; 9 pieces thrown over 1 m, fastest 29.4 m/s |

## chain

9 pieces, 72 frames.

| solver | status | solve s | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|
| rodeo | complete | 2226.7 | 0.00 / 0.00 / 0.00 | 0.00 | 0.6464 | 0 links open, rings at most 94.7 mm apart |
| bullet default | complete | 0.6 | 11.31 / 0.00 / 0.00 | 0.00 | 0.4968 | 8 links open, rings at most 1829.8 mm apart |
| bullet fine | complete | 1.2 | 10.92 / 6.73 / 6.58 | 0.26 | 0.2792 | 5 links open, rings at most 1121.2 mm apart |
| bullet best | complete | 7.7 | 10.13 / 0.00 / 0.00 | 0.19 | 11.5281 | 8 links open, rings at most 15314.2 mm apart |
| bullet fine segments | complete | 7.2 | 0.92 / 0.72 / 0.74 | 0.00 | 0.8558 | 0 links open, rings at most 96.8 mm apart |
| bullet best segments | complete | 32.6 | 0.50 / 0.32 / 0.49 | 0.00 | 0.7872 | 0 links open, rings at most 96.5 mm apart |
