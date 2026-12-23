# Large piles of convex hulls in RODEO and in Houdini's Bullet solver

## pile200

200 pieces, 48 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo | complete | 199.1 | 23.6 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0791 | fastest piece 2.3 m/s; 0 pieces end over 1 m from where they started |
| rodeo cg | complete | 166.8 | 22.8 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.0789 | fastest piece 2.3 m/s; 0 pieces end over 1 m from where they started |
| bullet default | complete | 2.0 | 0.0 |  | 17.17 / 15.57 / 15.32 | 23.95 | 0.3507 | fastest piece 2.3 m/s; 0 pieces end over 1 m from where they started |
| bullet fine | complete | 7.0 | 0.0 |  | 3.56 / 2.23 / 2.24 | 4.23 | 0.2303 | fastest piece 2.3 m/s; 0 pieces end over 1 m from where they started |
| bullet best | complete | 44.1 | 0.0 |  | 1.36 / 0.65 / 0.49 | 1.94 | 0.8722 | fastest piece 2.2 m/s; 0 pieces end over 1 m from where they started |

## pile1000

1000 pieces, 48 frames.

| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |
|---|---|---|---|---|---|---|---|---|
| rodeo cg | complete | 305.4 | 36.3 | 0 | 0.00 / 0.00 / 0.00 | 0.00 | 0.2699 | fastest piece 3.5 m/s; 0 pieces end over 1 m from where they started |
| bullet default | complete | 5.4 | 0.0 |  | 21.33 / 19.56 / 19.27 | 31.41 | 0.4609 | fastest piece 3.5 m/s; 0 pieces end over 1 m from where they started |
| bullet fine | complete | 34.6 | 0.0 |  | 5.31 / 5.11 / 5.06 | 5.27 | 0.3059 | fastest piece 3.5 m/s; 0 pieces end over 1 m from where they started |
| bullet best | complete | 190.2 | 0.0 |  | 2.46 / 1.66 / 1.90 | 2.05 | 3.7239 | fastest piece 3.8 m/s; 3 pieces end over 1 m from where they started |
