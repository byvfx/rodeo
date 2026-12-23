| scene | bodies | tris | solver | status | ms/step | iters | residual (median, max) | pen mm | orth max | creep m/s | top drift mm |
|---|---:|---:|---|---|---:|---:|---|---:|---:|---:|---:|
| drop | 1 | 384 | strict_only | complete | 19.6 | 1.2 | 1.6e-07, 2.6e-05 | 0.000 | 2.5e-05 | 0.0000 | 56.78 |
| drop | 1 | 384 | secant | complete | 38.8 | 3.0 | 1.6e-07, 2.6e-05 | 0.000 | 2.5e-05 | 0.0000 | 56.78 |
| drop | 1 | 384 | auto | complete | 20.4 | 1.3 | 1.6e-07, 2.6e-05 | 0.000 | 2.5e-05 | 0.0000 | 56.78 |
| hulls50 | 50 | 2490 | strict_only | complete | 431.3 | 15.8 | 1.3e-07, 8.0e-06 | 0.000 | 2.4e-05 | 0.0018 | – |
| hulls50 | 50 | 2490 | secant | complete | 701.0 | 27.6 | 7.3e-07, 1.1e-05 | 0.000 | 2.4e-05 | 0.0018 | – |
| hulls50 | 50 | 2490 | auto | complete | 446.2 | 17.1 | 6.1e-07, 8.9e-06 | 0.000 | 2.4e-05 | 0.0018 | – |
| pile50 | 50 | 18874 | strict_only | complete | 279.9 | 10.6 | 3.5e-08, 1.7e-05 | 0.000 | 7.8e-05 | 0.0038 | – |
| pile50 | 50 | 18874 | secant | complete | 588.1 | 24.6 | 8.3e-07, 5.3e-05 | 0.000 | 7.8e-05 | 0.0038 | – |
| pile50 | 50 | 18874 | auto | complete | 305.0 | 11.6 | 4.5e-07, 1.8e-05 | 0.000 | 7.8e-05 | 0.0038 | – |
| stack20 | 20 | 7680 | strict_only | complete | 213.0 | 3.9 | 5.8e-07, 3.2e-06 | 0.000 | 1.0e-04 | 0.0008 | 0.58 |
| stack20 | 20 | 7680 | secant | complete | 231.8 | 4.5 | 6.3e-08, 3.4e-06 | 0.000 | 1.0e-04 | 0.0008 | 0.58 |
| stack20 | 20 | 7680 | auto | complete | 257.3 | 5.3 | 6.3e-08, 5.9e-05 | 0.000 | 1.0e-04 | 0.0008 | 0.58 |
