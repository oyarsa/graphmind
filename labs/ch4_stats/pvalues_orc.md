p-values vs GraphMind GPT-4o-mini (orc, paired permutation test,
10000 permutations, uncorrected;
† = the reference is worse than this row on that metric)

| Model | pearson | spearman | mae | rmse |
|---|---|---|---|---|
| NovAScore | 0.007 | 0.009 | 0.321 | 0.211 |
| NovAScore (fitted bins) | 0.005 | 0.007 | 0.473† | 0.618† |
| SciMON | 0.099 | 0.076 | <0.001 | <0.001 |
| SC4ANM | 0.038 | 0.052 | <0.001 | <0.001 |
| RAG-Novelty | 0.002 | 0.006 | 0.021 | 0.353 |
| RAG-Novelty (original context) | <0.001 | 0.001 | <0.001 | <0.001 |
| Abstract-only Llama | 0.346 | 0.272 | 0.002† | <0.001† |
| Abstract-only Qwen | 0.359 | 0.134 | 0.002† | <0.001† |
| Abstract-only GPT-4o-mini | 0.002 | 0.003 | <0.001 | <0.001 |
| Abstract-only Gemini | 0.012 | 0.013 | 0.025 | 0.032 |
| Full-text Llama | 0.002 | <0.001 | 0.324† | 0.622† |
| Full-text Qwen | 0.159 | 0.103 | 0.021† | 0.005† |
| Full-text GPT-4o-mini | 0.003 | 0.004 | <0.001 | <0.001 |
| Search GPT-4o | 0.074 | 0.065 | 0.527 | 0.648† |
| Search Gemini | 0.084 | 0.060 | 0.467† | 0.112† |
| GraphMind Llama | 0.165 | 0.144 | <0.001 | <0.001 |
| GraphMind Qwen | 0.152 | 0.197 | <0.001 | <0.001 |
| GraphMind Gemini | 0.736 | 0.953 | 0.466† | 0.050† |
| Ablation: Abs. + Related G. | 0.037 | 0.028 | 0.510 | 0.825† |
| Ablation: Full-text only | 0.011 | 0.025 | <0.001 | <0.001 |
| Ablation: F.T. + Related G. | 0.004 | 0.019 | <0.001 | <0.001 |
| Ablation: H.G. only | 0.005 | 0.003 | <0.001 | 0.005 |
| Ablation: H.G. + Citation | 0.319 | 0.314 | <0.001 | 0.004 |
| Ablation: H.G. + Semantic | 0.022 | 0.029 | <0.001 | 0.002 |

\begin{tabular}{lrrrr}
\toprule
Model & Pearson & Spearman & Mae & Rmse \\
\midrule
NovAScore & 0.007 & 0.009 & 0.321 & 0.211 \\
NovAScore (fitted bins) & 0.005 & 0.007 & 0.473$^\dagger$ & 0.618$^\dagger$ \\
SciMON & 0.099 & 0.076 & $<$0.001 & $<$0.001 \\
SC4ANM & 0.038 & 0.052 & $<$0.001 & $<$0.001 \\
RAG-Novelty & 0.002 & 0.006 & 0.021 & 0.353 \\
RAG-Novelty (original context) & $<$0.001 & 0.001 & $<$0.001 & $<$0.001 \\
Abstract-only Llama & 0.346 & 0.272 & 0.002$^\dagger$ & $<$0.001$^\dagger$ \\
Abstract-only Qwen & 0.359 & 0.134 & 0.002$^\dagger$ & $<$0.001$^\dagger$ \\
Abstract-only GPT-4o-mini & 0.002 & 0.003 & $<$0.001 & $<$0.001 \\
Abstract-only Gemini & 0.012 & 0.013 & 0.025 & 0.032 \\
Full-text Llama & 0.002 & $<$0.001 & 0.324$^\dagger$ & 0.622$^\dagger$ \\
Full-text Qwen & 0.159 & 0.103 & 0.021$^\dagger$ & 0.005$^\dagger$ \\
Full-text GPT-4o-mini & 0.003 & 0.004 & $<$0.001 & $<$0.001 \\
Search GPT-4o & 0.074 & 0.065 & 0.527 & 0.648$^\dagger$ \\
Search Gemini & 0.084 & 0.060 & 0.467$^\dagger$ & 0.112$^\dagger$ \\
GraphMind Llama & 0.165 & 0.144 & $<$0.001 & $<$0.001 \\
GraphMind Qwen & 0.152 & 0.197 & $<$0.001 & $<$0.001 \\
GraphMind Gemini & 0.736 & 0.953 & 0.466$^\dagger$ & 0.050$^\dagger$ \\
Ablation: Abs. + Related G. & 0.037 & 0.028 & 0.510 & 0.825$^\dagger$ \\
Ablation: Full-text only & 0.011 & 0.025 & $<$0.001 & $<$0.001 \\
Ablation: F.T. + Related G. & 0.004 & 0.019 & $<$0.001 & $<$0.001 \\
Ablation: H.G. only & 0.005 & 0.003 & $<$0.001 & 0.005 \\
Ablation: H.G. + Citation & 0.319 & 0.314 & $<$0.001 & 0.004 \\
Ablation: H.G. + Semantic & 0.022 & 0.029 & $<$0.001 & 0.002 \\
\bottomrule
\end{tabular}
