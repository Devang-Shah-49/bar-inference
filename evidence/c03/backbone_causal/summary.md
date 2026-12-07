# C03 step 2: B04 backbone in vLLM (window disabled)

vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.20.2, Python 3.13.16. Tolerance 0.0001.

| Config | Startup s | Requests | Generate s | Prefix-cache hits / queries | HF conversion max diff |
|---|---:|---:|---:|---|---:|
| random_h8 | 56.89 | 303 | 5.91 | AssertionError: Stat logging disabled | 0.00e+00 |
| trained_h1 | 25.45 | 303 | 2.221 | AssertionError: Stat logging disabled | 0.00e+00 |
| trained_h8 | 16.9 | 303 | 2.087 | AssertionError: Stat logging disabled | 0.00e+00 |

| Config | Case | Seg | Tokens | Evicted tokens | vLLM vs causal | vLLM vs window, before / after eviction | Window effect | Passed |
|---|---|---:|---:|---:|---:|---|---:|---|
| random_h8 | quiet_opening | 0 | 40 | 32 | 4.77e-07 | 4.77e-07 / 8.22e-02 | 8.22e-02 | True |
| random_h8 | construction | 0 | 69 | 61 | 7.15e-07 | 3.58e-07 / 4.57e-01 | 4.57e-01 | True |
| random_h8 | several_orders_one_frame | 0 | 48 | 40 | 5.96e-07 | 4.77e-07 / 3.05e-01 | 3.05e-01 | True |
| random_h8 | combat | 0 | 51 | 39 | 7.15e-07 | 7.15e-07 / 3.12e-01 | 3.12e-01 | True |
| random_h8 | disappearing_target | 0 | 50 | 37 | 7.15e-07 | 4.77e-07 / 2.92e-01 | 2.92e-01 | True |
| random_h8 | game_reset | 0 | 22 | 14 | 7.15e-07 | 4.77e-07 / 1.13e-01 | 1.13e-01 | True |
| random_h8 | game_reset | 1 | 23 | 14 | 7.15e-07 | 4.77e-07 / 1.16e-01 | 1.16e-01 | True |
| trained_h1 | quiet_opening | 0 | 40 | 39 | 4.77e-07 | 2.38e-07 / 1.09e-01 | 1.09e-01 | True |
| trained_h1 | construction | 0 | 69 | 68 | 7.15e-07 | 3.58e-07 / 8.80e-01 | 8.80e-01 | True |
| trained_h1 | several_orders_one_frame | 0 | 48 | 47 | 5.96e-07 | 2.38e-07 / 6.13e-01 | 6.13e-01 | True |
| trained_h1 | combat | 0 | 51 | 48 | 7.15e-07 | 3.58e-07 / 6.46e-01 | 6.46e-01 | True |
| trained_h1 | disappearing_target | 0 | 50 | 49 | 4.77e-07 | 1.19e-07 / 5.61e-01 | 5.61e-01 | True |
| trained_h1 | game_reset | 0 | 22 | 21 | 4.77e-07 | 3.58e-07 / 4.02e-01 | 4.02e-01 | True |
| trained_h1 | game_reset | 1 | 23 | 21 | 4.77e-07 | 3.58e-07 / 4.60e-01 | 4.60e-01 | True |
| trained_h8 | quiet_opening | 0 | 40 | 32 | 4.77e-07 | 3.58e-07 / 5.46e-02 | 5.46e-02 | True |
| trained_h8 | construction | 0 | 69 | 61 | 7.15e-07 | 4.77e-07 / 6.35e-01 | 6.35e-01 | True |
| trained_h8 | several_orders_one_frame | 0 | 48 | 40 | 7.15e-07 | 4.77e-07 / 2.37e-01 | 2.37e-01 | True |
| trained_h8 | combat | 0 | 51 | 39 | 7.15e-07 | 7.15e-07 / 4.87e-01 | 4.87e-01 | True |
| trained_h8 | disappearing_target | 0 | 50 | 37 | 7.15e-07 | 4.77e-07 / 2.70e-01 | 2.70e-01 | True |
| trained_h8 | game_reset | 0 | 22 | 14 | 7.15e-07 | 4.77e-07 / 1.02e-01 | 1.02e-01 | True |
| trained_h8 | game_reset | 1 | 23 | 14 | 4.77e-07 | 4.77e-07 / 1.20e-01 | 1.20e-01 | True |

All passed: **True**
