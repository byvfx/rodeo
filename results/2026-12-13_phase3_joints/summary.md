| scene | bodies | tris | constraints | solver | status | ms/step | iters | residual (median) | pen mm | orth max | broken | first break step | max anchor distance mm |
|---|---:|---:|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| cone_hard | 8 | 96 | 0 | newton | complete | 4021.8 | 14.0 | 2.4e-06 | 0.000 | 1.1e-03 | 0 | None | 0.000 |
| cone_soft | 8 | 96 | 0 | newton | complete | 6192.3 | 18.5 | 4.4e-06 | 0.000 | 2.1e-04 | 0 | None | 0.000 |
| cone_motor | 8 | 96 | 0 | newton | complete | 4410.5 | 13.0 | 3.5e-08 | 0.000 | 5.1e-04 | 0 | None | 0.000 |
| sliders | 4 | 48 | 0 | newton | complete | 367.7 | 2.6 | 7.4e-09 | 0.000 | 9.0e-05 | 0 | None | 0.000 |

| scene | joints | solver | position error max mm | angle past limit max deg | at the end deg | swing max deg | twist max deg | offset max m |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| cone_hard | 8 | newton | 0.360 | 0.86 | 0.06 | 20.9 | 5.0 | 0.000 |
| cone_soft | 8 | newton | 0.335 | 47.43 | 18.00 | 67.4 | 5.4 | 0.000 |
| cone_motor | 8 | newton | 0.789 | 0.26 | 0.02 | 60.3 | 0.0 | 0.001 |
| sliders | 4 | newton | 0.035 | 0.13 | 0.00 | 0.1 | 45.1 | 0.600 |
