A: NVIDIA RTX 4000 Ada Generation Laptop GPU (torch 2.14.1+cu126, CUDA 12.6); B: NVIDIA GeForce RTX 4070 Ti SUPER (torch 2.14.1+cu126, CUDA 12.6).

| output | result | largest difference | elements that differ |
|---|---|---|---|
| 20_linear | identical | 0.00e+00 | 0 % |
| 20_matmul_no_bias | identical | 0.00e+00 | 0 % |
| 20_encoder | identical | 0.00e+00 | 0 % |
| 20_layernorm | identical | 0.00e+00 | 0 % |
| 20_direction_head | identical | 0.00e+00 | 0 % |
| 20_silu | identical | 0.00e+00 | 0 % |
| 20_tanh | identical | 0.00e+00 | 0 % |
| 20_linear_cpu | identical | 0.00e+00 | 0 % |
| 50_linear | differs | 4.77e-07 | 59 % |
| 50_matmul_no_bias | identical | 0.00e+00 | 0 % |
| 50_encoder | differs | 2.38e-07 | 79 % |
| 50_layernorm | differs | 1.19e-06 | 81 % |
| 50_direction_head | differs | 3.43e-07 | 81 % |
| 50_silu | identical | 0.00e+00 | 0 % |
| 50_tanh | identical | 0.00e+00 | 0 % |
| 50_linear_cpu | identical | 0.00e+00 | 0 % |
| 61_linear | differs | 4.77e-07 | 58 % |
| 61_matmul_no_bias | identical | 0.00e+00 | 0 % |
| 61_encoder | differs | 2.98e-07 | 79 % |
| 61_layernorm | differs | 1.19e-06 | 79 % |
| 61_direction_head | differs | 5.72e-07 | 75 % |
| 61_silu | identical | 0.00e+00 | 0 % |
| 61_tanh | identical | 0.00e+00 | 0 % |
| 61_linear_cpu | identical | 0.00e+00 | 0 % |
