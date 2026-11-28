# The scaling study: results

## Bits per byte at 4.1 tokens per parameter (lower is better)

| Size | ExeaLM | Qwen3.5-style | Llama | ExeaLM ahead of Qwen3.5-style | ExeaLM ahead of Llama |
|---|---|---|---|---|---|
| 100m | 1.157 (3) | 1.190 (3) | 1.200 (3) | +0.034, 3 of 3 seeds | +0.043, 3 of 3 seeds |
| 250m | 1.014 (3) | 1.026 (3) | 1.041 (3) | +0.011, 3 of 3 seeds | +0.027, 3 of 3 seeds |
| 500m | 0.933 (2) | 0.939 (2) | 0.958 (2) | +0.005, 2 of 2 seeds | +0.024, 2 of 2 seeds |

In brackets: seeds. A positive gap means ExeaLM is better.

Gap to the Qwen3.5-style model from the smallest to the largest size: +0.034 to +0.005 (shrinking).

## Compute multiplier

The compute a baseline would need to reach ExeaLM's score, over ExeaLM's compute, from a power law fitted to the baseline's curve. Above 1, ExeaLM needs less.

| Baseline | Size | In FLOPs | In GPU-hours | |
|---|---|---|---|---|
| Qwen3.5-style | 100m | 1.46x | 2.61x |  |
| Qwen3.5-style | 250m | 1.33x | 2.14x |  |
| Qwen3.5-style | 500m | 1.04x | 1.78x | beyond its largest run |
| Llama | 100m | 1.56x | 0.86x |  |
| Llama | 250m | 1.56x | 0.85x |  |
| Llama | 500m | 1.29x | 0.71x | beyond its largest run |

## Trained to the 9B run's tokens per parameter

At 100m, 111 tokens per parameter: ExeaLM 0.958, Qwen3.5-style 0.963, gap +0.006 (at 4.1: +0.034).
At 500m, 20 tokens per parameter: ExeaLM 0.850, Qwen3.5-style 0.853, gap +0.003 (at 4.1: +0.005).

## Every held-out set

| Size | Model | algebraic_stack | arxiv | code_reasoning | dclm | fineweb2_ja | math_reasoning | megamath | open_web_math | pes2o | pretrain_behaviors | research_python | sft_pretrain | stackexchange | starcoder | txt360_qa | txt360_web | wikipedia_en | wikipedia_ja |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100m | ExeaLM | 1.039 | 1.226 | 0.681 | 1.452 | 1.342 | 0.933 | 1.161 | 1.275 | 1.090 | 1.138 | 0.761 | 1.122 | 1.075 | 1.024 | 1.222 | 1.444 | 1.367 | 1.468 |
| 100m | Qwen3.5-style | 1.069 | 1.255 | 0.707 | 1.479 | 1.389 | 0.967 | 1.190 | 1.303 | 1.118 | 1.169 | 0.796 | 1.163 | 1.108 | 1.062 | 1.250 | 1.476 | 1.399 | 1.526 |
| 100m | Llama | 1.080 | 1.267 | 0.716 | 1.489 | 1.386 | 0.976 | 1.202 | 1.315 | 1.126 | 1.181 | 0.804 | 1.174 | 1.119 | 1.073 | 1.260 | 1.489 | 1.411 | 1.524 |
| 250m | ExeaLM | 0.918 | 1.089 | 0.544 | 1.317 | 1.204 | 0.778 | 1.031 | 1.134 | 0.970 | 0.941 | 0.659 | 0.944 | 0.946 | 0.879 | 1.090 | 1.300 | 1.208 | 1.303 |
| 250m | Qwen3.5-style | 0.926 | 1.098 | 0.554 | 1.324 | 1.222 | 0.793 | 1.040 | 1.143 | 0.980 | 0.951 | 0.671 | 0.960 | 0.957 | 0.890 | 1.097 | 1.309 | 1.216 | 1.327 |
| 250m | Llama | 0.937 | 1.113 | 0.566 | 1.343 | 1.233 | 0.807 | 1.056 | 1.160 | 0.993 | 0.969 | 0.681 | 0.978 | 0.972 | 0.905 | 1.114 | 1.328 | 1.236 | 1.342 |
| 500m | ExeaLM | 0.851 | 1.013 | 0.471 | 1.238 | 1.110 | 0.690 | 0.959 | 1.055 | 0.905 | 0.831 | 0.604 | 0.843 | 0.873 | 0.801 | 1.015 | 1.217 | 1.116 | 1.207 |
| 500m | Qwen3.5-style | 0.854 | 1.016 | 0.475 | 1.241 | 1.122 | 0.700 | 0.963 | 1.058 | 0.910 | 0.837 | 0.611 | 0.851 | 0.880 | 0.805 | 1.018 | 1.220 | 1.120 | 1.219 |
| 500m | Llama | 0.868 | 1.034 | 0.489 | 1.260 | 1.146 | 0.719 | 0.981 | 1.077 | 0.924 | 0.857 | 0.623 | 0.875 | 0.897 | 0.823 | 1.036 | 1.241 | 1.141 | 1.246 |

## Long documents read as a stream: bits per byte by window

| Size | Model | First window | Last window | Last window, read alone |
|---|---|---|---|---|
| 100m (4.1x) | ExeaLM | 1.220 | 1.083 | 1.187 |
| 100m (111x) | ExeaLM | 0.987 | 0.898 | 0.987 |
| 250m (4.1x) | ExeaLM | 1.052 | 0.947 | 1.043 |
| 500m (4.1x) | ExeaLM | 0.959 | 0.867 | 0.961 |
| 500m (20x) | ExeaLM | 0.865 | 0.786 | 0.876 |
| 100m (4.1x) | Llama | 1.268 | 1.586 | 1.230 |
| 250m (4.1x) | Llama | 1.084 | 1.181 | 1.071 |
| 500m (4.1x) | Llama | 0.988 | 1.056 | 0.986 |
| 100m (4.1x) | Qwen3.5-style | 1.257 | 1.144 | 1.221 |
| 100m (111x) | Qwen3.5-style | 0.994 | 0.946 | 0.993 |
| 250m (4.1x) | Qwen3.5-style | 1.065 | 0.992 | 1.056 |
| 500m (4.1x) | Qwen3.5-style | 0.966 | 0.900 | 0.967 |
| 500m (20x) | Qwen3.5-style | 0.868 | 0.812 | 0.879 |

## Benchmarks (accuracy, percent, zero-shot)

| Run | arc_challenge | arc_easy | hellaswag | lambada_openai | piqa | sciq | winogrande |
|---|---|---|---|---|---|---|---|
| `exealm_500m_20x_s0` | 26.5 | 45.0 | 34.1 | 35.4 | 61.1 | 75.2 | 50.4 |
| `exealm_500m_4.1x_s0` | 23.3 | 39.6 | 30.9 | 26.9 | 58.5 | 68.5 | 48.9 |
| `exealm_500m_4.1x_s1` | 23.9 | 40.8 | 30.9 | 28.0 | 58.2 | 71.3 | 50.1 |
| `llama_500m_4.1x_s0` | 23.7 | 39.7 | 29.7 | 24.9 | 57.8 | 64.2 | 51.4 |
| `llama_500m_4.1x_s1` | 22.9 | 39.0 | 29.9 | 26.0 | 59.0 | 65.1 | 50.3 |
| `qwen_500m_20x_s0` | 25.4 | 45.2 | 34.1 | 34.2 | 61.0 | 72.8 | 50.7 |
| `qwen_500m_4.1x_s0` | 23.3 | 40.9 | 30.3 | 24.9 | 59.6 | 67.7 | 48.4 |
| `qwen_500m_4.1x_s1` | 23.5 | 40.6 | 30.5 | 25.9 | 58.6 | 65.6 | 50.1 |

## The 9B run

ExeaLM at 9B on 1T tokens at 228.3 effective TFLOP/s per GPU (the 9B model on 4 node(s)): about 67,725 GPU-hours.

## The lead over the Qwen3.5-style model against training compute

Percent: the Qwen3.5-style model's bits per byte minus ExeaLM's, over its. The line is fitted in log compute to the 4.1-tokens-per-parameter curve (every size); a guide, not a law.

| Size | Tokens per parameter | Training FLOPs | Seeds | Windows alone | Line | Long documents | Line |
|---|---|---|---|---|---|---|---|
| 100m | 4.1 | 2.17e+17 | 3 | 2.84% | 2.72% | 5.28% | 5.26% |
| 250m | 4.1 | 1.51e+18 | 3 | 1.11% | 1.39% | 4.24% | 4.29% |
| 100m | 111 | 5.86e+18 | 2 | 0.58% | 0.46% | 4.68% | 3.60% |
| 500m | 4.1 | 6.16e+18 | 2 | 0.59% | 0.42% | 3.61% | 3.58% |
| 500m | 20 | 3.00e+19 | 1 | 0.35% | -0.67% | 3.16% | 2.78% |

On windows read alone (3 sizes): the line changes the lead by -1.58 points per tenfold compute and reads -2.00% at the 3B pair and -5.84% at the 9B run (5.6e+22 FLOPs); a power law (exponent 0.47) reads +0.11% and +0.01%.

On long documents (3 sizes): the line changes the lead by -1.16 points per tenfold compute and reads +1.80% at the 3B pair and -1.00% at the 9B run (5.6e+22 FLOPs); a power law (exponent 0.11) reads +2.41% and +1.28%.

![Bits per byte against parameters](scaling.png)
