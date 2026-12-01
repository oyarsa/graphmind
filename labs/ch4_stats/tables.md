## SciNova (ORC), 100 papers

Metrics: mean ± SD over runs (n = papers scored per run). p: paired permutation test vs **GraphMind GPT-4o-mini** (run-averaged predictions, 10,000 permutations, two-sided, uncorrected; n_test = papers shared with the reference; † = reference worse). Ablation rows are tested against **GraphMind GPT-4o-mini**, the full model they ablate.

SFT rows: Qwen (Abstract-only, Full-text) and Llama Full-text are the thesis outputs rescored against this gold (11/100 test labels differ; training labels are identical, and a seed-42 retrain with this gold gave identical predictions). Abstract-only Llama (classifier) was trained on this gold.

| Model | Runs | n | Pearson | Spearman | MAE | RMSE | n_test | p Pearson | p Spearman | p MAE | p RMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NovAScore | 1 | 100 | 0.038 | 0.030 | 0.970 | 1.269 | 100 | 0.007 | 0.009 | 0.321 | 0.211 |
| NovAScore (fitted bins) | 1 | 100 | 0.004 | 0.013 | 0.780 | 1.068 | 100 | 0.005 | 0.007 | 0.473† | 0.618† |
| SciMON | 3 | 100 | 0.162 ± 0.037 | 0.139 ± 0.062 | 1.243 ± 0.025 | 1.469 ± 0.016 | 100 | 0.099 | 0.076 | <0.001 | <0.001 |
| SC4ANM | 3 | 100 | 0.059 ± 0.045 | 0.061 ± 0.038 | 1.567 ± 0.042 | 1.770 ± 0.031 | 100 | 0.038 | 0.052 | <0.001 | <0.001 |
| RAG-Novelty | 3 | 100 | -0.007 ± 0.015 | 0.008 ± 0.006 | 1.063 ± 0.025 | 1.261 ± 0.021 | 100 | 0.002 | 0.006 | 0.021 | 0.353 |
| RAG-Novelty (original context) | 3 | 100 | -0.078 ± 0.045 | -0.066 ± 0.042 | 1.367 ± 0.055 | 1.612 ± 0.042 | 100 | <0.001 | 0.001 | <0.001 | <0.001 |
| Abstract-only Llama | 4 | 100 | 0.161 ± 0.029 | 0.170 ± 0.035 | 0.637 ± 0.028 | 0.909 ± 0.029 | 100 | 0.346 | 0.272 | 0.002† | <0.001† |
| Abstract-only Qwen | 5 | 100 | 0.214 ± 0.080 | 0.192 ± 0.082 | 0.604 ± 0.038 | 0.794 ± 0.033 | 100 | 0.359 | 0.134 | 0.002† | <0.001† |
| Abstract-only GPT-4o-mini | 5 | 100 | -0.028 ± 0.084 | -0.027 ± 0.086 | 1.248 ± 0.019 | 1.495 ± 0.022 | 100 | 0.002 | 0.003 | <0.001 | <0.001 |
| Abstract-only Gemini | 5 | 100 | 0.041 ± 0.039 | 0.032 ± 0.030 | 1.092 ± 0.019 | 1.352 ± 0.015 | 100 | 0.012 | 0.013 | 0.025 | 0.032 |
| Full-text Llama | 1 | 100 | -0.124 | -0.152 | 0.760 | 1.058 | 100 | 0.002 | <0.001 | 0.324† | 0.622† |
| Full-text Qwen | 1 | 100 | 0.188 | 0.165 | 0.650 | 0.843 | 100 | 0.159 | 0.103 | 0.021† | 0.005† |
| Full-text GPT-4o-mini | 5 | 100 | -0.010 ± 0.117 | -0.013 ± 0.109 | 1.476 ± 0.017 | 1.672 ± 0.028 | 100 | 0.003 | 0.004 | <0.001 | <0.001 |
| Search GPT-4o | 5 | 100 | 0.144 ± 0.073 | 0.129 ± 0.078 | 0.918 ± 0.061 | 1.164 ± 0.050 | 100 | 0.074 | 0.065 | 0.527 | 0.648† |
| Search Gemini | 5 | 100 | 0.114 ± 0.085 | 0.117 ± 0.074 | 0.792 ± 0.046 | 1.017 ± 0.043 | 100 | 0.084 | 0.060 | 0.467† | 0.112† |
| GraphMind Llama | 5 | 100 | 0.141 ± 0.098 | 0.143 ± 0.089 | 1.546 ± 0.048 | 1.732 ± 0.039 | 100 | 0.165 | 0.144 | <0.001 | <0.001 |
| GraphMind Qwen | 5 | 100 | 0.171 ± 0.062 | 0.175 ± 0.066 | 1.518 ± 0.036 | 1.705 ± 0.023 | 100 | 0.152 | 0.197 | <0.001 | <0.001 |
| **GraphMind GPT-4o-mini** | 5 | 100 | 0.363 ± 0.072 | 0.374 ± 0.072 | 0.872 ± 0.066 | 1.189 ± 0.042 | — | ref | ref | ref | ref |
| GraphMind Gemini | 5 | 100 | 0.355 ± 0.028 | 0.388 ± 0.022 | 0.816 ± 0.017 | 1.016 ± 0.018 | 100 | 0.736 | 0.953 | 0.466† | 0.050† |
| Ablation: Abs. + Related G. | 5 | 100 | 0.107 ± 0.079 | 0.101 ± 0.076 | 0.914 ± 0.036 | 1.153 ± 0.033 | 100 | 0.037 | 0.028 | 0.510 | 0.825† |
| Ablation: Full-text only | 5 | 100 | -0.005 ± 0.036 | 0.024 ± 0.048 | 1.976 ± 0.061 | 2.162 ± 0.044 | 100 | 0.011 | 0.025 | <0.001 | <0.001 |
| Ablation: F.T. + Related G. | 5 | 100 | -0.011 ± 0.107 | -0.018 ± 0.109 | 1.420 ± 0.016 | 1.622 ± 0.013 | 100 | 0.004 | 0.019 | <0.001 | <0.001 |
| Ablation: H.G. only | 5 | 100 | 0.031 ± 0.049 | 0.020 ± 0.043 | 1.176 ± 0.037 | 1.414 ± 0.032 | 100 | 0.005 | 0.003 | <0.001 | 0.005 |
| Ablation: H.G. + Citation | 5 | 100 | 0.268 ± 0.034 | 0.278 ± 0.042 | 1.114 ± 0.057 | 1.393 ± 0.052 | 100 | 0.319 | 0.314 | <0.001 | 0.004 |
| Ablation: H.G. + Semantic | 5 | 100 | 0.065 ± 0.121 | 0.058 ± 0.134 | 1.254 ± 0.034 | 1.464 ± 0.047 | 100 | 0.022 | 0.029 | <0.001 | 0.002 |

## PeerRead, 70 papers (prompting rows use 68)

Metrics: mean ± SD over runs (n = papers scored per run). p: paired permutation test vs **GraphMind Gemini** (run-averaged predictions, 10,000 permutations, two-sided, uncorrected; n_test = papers shared with the reference; † = reference worse). Ablation rows are tested against **GraphMind GPT-4o-mini**, the full model they ablate.

SFT rows: Abstract-only Qwen is the thesis outputs rescored against this gold (66/70 test labels differ; training labels are identical, and a seed-42 retrain with this gold matched 65/70 predictions). Abstract-only Llama is a seed-42 retrain (the thesis outputs are unavailable).

| Model | Runs | n | Pearson | Spearman | MAE | RMSE | n_test | p Pearson | p Spearman | p MAE | p RMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NovAScore | 1 | 70 | 0.000 | 0.085 | 2.157 | 2.351 | 70 | <0.001 | <0.001 | <0.001 | <0.001 |
| NovAScore (fitted bins) | 1 | 70 | 0.201 | 0.211 | 0.700 | 1.049 | 70 | <0.001 | 0.001 | 0.018† | 0.954† |
| SciMON | 4 | 70 | 0.080 ± 0.027 | 0.116 ± 0.035 | 1.054 ± 0.007 | 1.203 ± 0.006 | 70 | <0.001 | <0.001 | 0.266 | 0.049 |
| SC4ANM | 3 | 70 | 0.033 ± 0.080 | 0.068 ± 0.055 | 1.633 ± 0.030 | 1.803 ± 0.041 | 70 | <0.001 | <0.001 | <0.001 | <0.001 |
| RAG-Novelty | 3 | 70 | -0.040 ± 0.093 | -0.055 ± 0.094 | 0.943 ± 0.057 | 1.141 ± 0.075 | 70 | <0.001 | <0.001 | 0.713† | 0.451 |
| RAG-Novelty (original context) | 3 | 70 | 0.096 ± 0.013 | 0.118 ± 0.022 | 1.167 ± 0.022 | 1.350 ± 0.017 | 70 | <0.001 | <0.001 | 0.002 | <0.001 |
| Abstract-only Llama | 1 | 70 | 0.162 | 0.290 | 0.443 | 0.819 | 70 | 0.007 | 0.020 | <0.001† | 0.053† |
| Abstract-only Qwen | 5 | 70 | 0.089 ± 0.102 | 0.100 ± 0.112 | 0.583 ± 0.103 | 0.820 ± 0.051 | 70 | 0.002 | 0.002 | <0.001† | <0.001† |
| Abstract-only GPT-4o-mini | 5 | 68 | 0.087 ± 0.106 | 0.086 ± 0.108 | 1.279 ± 0.039 | 1.466 ± 0.042 | 68 | <0.001 | <0.001 | <0.001 | <0.001 |
| Abstract-only Gemini | 5 | 68 | 0.099 ± 0.090 | 0.100 ± 0.072 | 0.988 ± 0.032 | 1.171 ± 0.021 | 70 | <0.001 | <0.001 | 0.867 | 0.163 |
| Full-text GPT-4o-mini | 5 | 68 | -0.001 ± 0.119 | 0.023 ± 0.114 | 1.606 ± 0.032 | 1.752 ± 0.024 | 68 | <0.001 | <0.001 | <0.001 | <0.001 |
| Search GPT-4o | 5 | 68 | 0.143 ± 0.080 | 0.096 ± 0.081 | 0.994 ± 0.040 | 1.257 ± 0.049 | 70 | <0.001 | <0.001 | 0.968† | 0.118 |
| Search Gemini | 5 | 68 | 0.139 ± 0.113 | 0.131 ± 0.111 | 0.791 ± 0.028 | 0.925 ± 0.036 | 70 | <0.001 | <0.001 | 0.009† | 0.005† |
| GraphMind Llama | 5 | 70 | 0.126 ± 0.074 | 0.131 ± 0.077 | 1.740 ± 0.027 | 1.899 ± 0.036 | 70 | <0.001 | <0.001 | <0.001 | <0.001 |
| GraphMind Qwen | 5 | 70 | 0.129 ± 0.045 | 0.125 ± 0.043 | 0.877 ± 0.044 | 1.045 ± 0.051 | 70 | <0.001 | <0.001 | 0.183† | 0.725† |
| GraphMind GPT-4o-mini | 5 | 68 | 0.463 ± 0.055 | 0.481 ± 0.075 | 1.226 ± 0.046 | 1.370 ± 0.047 | 68 | 0.015 | <0.001 | <0.001 | <0.001 |
| **GraphMind Gemini** | 5 | 68 | 0.725 ± 0.067 | 0.781 ± 0.069 | 0.976 ± 0.034 | 1.073 ± 0.042 | — | ref | ref | ref | ref |
| Ablation: Abs. + Related G. | 5 | 68 | 0.170 ± 0.033 | 0.159 ± 0.031 | 0.994 ± 0.044 | 1.167 ± 0.046 | 68 | 0.042 | 0.016 | 0.001† | 0.003† |
| Ablation: Full-text only | 5 | 68 | 0.062 ± 0.075 | 0.115 ± 0.049 | 2.068 ± 0.022 | 2.217 ± 0.024 | 68 | 0.003 | 0.009 | <0.001 | <0.001 |
| Ablation: F.T. + Related G. | 5 | 68 | 0.004 ± 0.179 | 0.008 ± 0.169 | 1.529 ± 0.063 | 1.690 ± 0.057 | 68 | <0.001 | <0.001 | <0.001 | <0.001 |
| Ablation: H.G. only | 5 | 68 | 0.039 ± 0.108 | 0.058 ± 0.102 | 1.118 ± 0.037 | 1.290 ± 0.034 | 68 | 0.001 | 0.001 | 0.183† | 0.362† |
| Ablation: H.G. + Citation | 5 | 68 | 0.376 ± 0.017 | 0.419 ± 0.022 | 1.632 ± 0.034 | 1.829 ± 0.026 | 68 | 0.217 | 0.257 | <0.001 | <0.001 |
| Ablation: H.G. + Semantic | 5 | 68 | 0.460 ± 0.038 | 0.437 ± 0.037 | 1.003 ± 0.016 | 1.152 ± 0.021 | 68 | 0.897 | 0.405 | <0.001† | <0.001† |
