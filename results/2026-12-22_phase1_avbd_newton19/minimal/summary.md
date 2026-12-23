| case | boxes | dt | iters | ke | rests | top drift mm | top drop mm | max rot ° | max speed last 0.5 s, m/s |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| exact_alignment | 20 | 1/300 | 10 | 3e+04 | NO | 0.0 | 28.7 | 0.0 | 0.1132 |
| jitter_0.1mm | 20 | 1/300 | 10 | 3e+04 | NO | 2.0 | 28.7 | 0.1 | 0.1131 |
| yaw_10deg | 20 | 1/300 | 10 | 3e+04 | NO | 1.9 | 28.7 | 0.1 | 0.1131 |
| n5 | 5 | 1/300 | 10 | 3e+04 | yes | 0.0 | 3.7 | 0.0 | 0.0001 |
| n10 | 10 | 1/300 | 10 | 3e+04 | yes | 0.0 | 9.5 | 0.0 | 0.0007 |
| n15 | 15 | 1/300 | 10 | 3e+04 | NO | 1.1 | 17.0 | 0.1 | 0.0272 |
| it30 | 20 | 1/300 | 30 | 3e+04 | NO | 1.8 | 28.6 | 0.1 | 0.0999 |
| it100 | 20 | 1/300 | 100 | 3e+04 | NO | 1.9 | 28.6 | 0.1 | 0.0999 |
| dt600 | 20 | 1/600 | 10 | 3e+04 | NO | 2.1 | 30.0 | 0.1 | 0.1960 |
| dt1200 | 20 | 1/1200 | 10 | 3e+04 | NO | 2.3 | 28.2 | 0.1 | 0.2280 |
| dt2400 | 20 | 1/2400 | 10 | 3e+04 | NO | 3.9 | 26.2 | 0.2 | 0.2083 |
| ke1e5_dt600 | 20 | 1/600 | 10 | 1e+05 | NO | 0.9 | 15.0 | 0.0 | 0.0188 |
| ke1e5_dt2400 | 20 | 1/2400 | 10 | 1e+05 | NO | 0.7 | 14.8 | 0.0 | 0.0452 |
| ke1e6_it30 | 20 | 1/300 | 30 | 1e+06 | NO | 3.1 | 9.9 | 2.4 | 0.1991 |
| cold_contacts | 20 | 1/300 | 10 | 3e+04 | NO | 2.1 | 26.0 | 0.1 | 0.1115 |
| latest_matching | 20 | 1/300 | 10 | 3e+04 | NO | 1.6 | 28.2 | 0.1 | 0.1080 |
| legacy_ramp_beta1e5 | 20 | 1/300 | 10 | 3e+04 | error: TypeError: SolverVBD.__init__() got an unexpected keyword argument 'rigid_contact_hard' | | | | |
| legacy_ramp_beta1e5_alpha0.95 | 20 | 1/300 | 10 | 3e+04 | error: TypeError: SolverVBD.__init__() got an unexpected keyword argument 'rigid_contact_hard' | | | | |
