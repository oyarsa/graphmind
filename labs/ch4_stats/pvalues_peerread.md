p-values vs GraphMind Gemini (peerread, paired permutation test,
10000 permutations, uncorrected;
† = the reference is worse than this row on that metric)

| Model | pearson | spearman | mae | rmse |
|---|---|---|---|---|
| NovAScore | <0.001 | <0.001 | <0.001 | <0.001 |
| NovAScore (fitted bins) | <0.001 | 0.001 | 0.018† | 0.954† |
| SciMON | <0.001 | <0.001 | 0.266 | 0.049 |
| SC4ANM | <0.001 | <0.001 | <0.001 | <0.001 |
| RAG-Novelty | <0.001 | <0.001 | 0.713† | 0.451 |
| RAG-Novelty (original context) | <0.001 | <0.001 | 0.002 | <0.001 |
| Abstract-only Llama | 0.007 | 0.020 | <0.001† | 0.053† |
| Abstract-only Qwen | 0.002 | 0.002 | <0.001† | <0.001† |
| Abstract-only GPT-4o-mini | <0.001 | <0.001 | <0.001 | <0.001 |
| Abstract-only Gemini | <0.001 | <0.001 | 0.867 | 0.163 |
| Full-text GPT-4o-mini | <0.001 | <0.001 | <0.001 | <0.001 |
| Search GPT-4o | <0.001 | <0.001 | 0.968† | 0.118 |
| Search Gemini | <0.001 | <0.001 | 0.009† | 0.005† |
| GraphMind Llama | <0.001 | <0.001 | <0.001 | <0.001 |
| GraphMind Qwen | <0.001 | <0.001 | 0.183† | 0.725† |
| GraphMind GPT-4o-mini | 0.015 | <0.001 | <0.001 | <0.001 |

\begin{tabular}{lrrrr}
\toprule
Model & Pearson & Spearman & Mae & Rmse \\
\midrule
NovAScore & $<$0.001 & $<$0.001 & $<$0.001 & $<$0.001 \\
NovAScore (fitted bins) & $<$0.001 & 0.001 & 0.018$^\dagger$ & 0.954$^\dagger$ \\
SciMON & $<$0.001 & $<$0.001 & 0.266 & 0.049 \\
SC4ANM & $<$0.001 & $<$0.001 & $<$0.001 & $<$0.001 \\
RAG-Novelty & $<$0.001 & $<$0.001 & 0.713$^\dagger$ & 0.451 \\
RAG-Novelty (original context) & $<$0.001 & $<$0.001 & 0.002 & $<$0.001 \\
Abstract-only Llama & 0.007 & 0.020 & $<$0.001$^\dagger$ & 0.053$^\dagger$ \\
Abstract-only Qwen & 0.002 & 0.002 & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ \\
Abstract-only GPT-4o-mini & $<$0.001 & $<$0.001 & $<$0.001 & $<$0.001 \\
Abstract-only Gemini & $<$0.001 & $<$0.001 & 0.867 & 0.163 \\
Full-text GPT-4o-mini & $<$0.001 & $<$0.001 & $<$0.001 & $<$0.001 \\
Search GPT-4o & $<$0.001 & $<$0.001 & 0.968$^\dagger$ & 0.118 \\
Search Gemini & $<$0.001 & $<$0.001 & 0.009$^\dagger$ & 0.005$^\dagger$ \\
GraphMind Llama & $<$0.001 & $<$0.001 & $<$0.001 & $<$0.001 \\
GraphMind Qwen & $<$0.001 & $<$0.001 & 0.183$^\dagger$ & 0.725$^\dagger$ \\
GraphMind GPT-4o-mini & 0.015 & $<$0.001 & $<$0.001 & $<$0.001 \\
\bottomrule
\end{tabular}

Ablation rows (vs GraphMind GPT-4o-mini, the full model they ablate):

p-values vs GraphMind GPT-4o-mini (peerread, paired permutation test,
10000 permutations, uncorrected;
† = the reference is worse than this row on that metric)

| Model | pearson | spearman | mae | rmse |
|---|---|---|---|---|
| Abstract-only GPT-4o-mini | <0.001 | <0.001 | 0.473 | 0.145 |
| Ablation: Abs. + Related G. | 0.042 | 0.016 | 0.001† | 0.003† |
| Ablation: Full-text only | 0.003 | 0.009 | <0.001 | <0.001 |
| Ablation: F.T. + Related G. | <0.001 | <0.001 | <0.001 | <0.001 |
| Ablation: H.G. only | 0.001 | 0.001 | 0.183† | 0.362† |
| Ablation: H.G. + Citation | 0.217 | 0.257 | <0.001 | <0.001 |
| Ablation: H.G. + Semantic | 0.897 | 0.405 | <0.001† | <0.001† |

\begin{tabular}{lrrrr}
\toprule
Model & Pearson & Spearman & Mae & Rmse \\
\midrule
Abstract-only GPT-4o-mini & $<$0.001 & $<$0.001 & 0.473 & 0.145 \\
Ablation: Abs. + Related G. & 0.042 & 0.016 & 0.001$^\dagger$ & 0.003$^\dagger$ \\
Ablation: Full-text only & 0.003 & 0.009 & $<$0.001 & $<$0.001 \\
Ablation: F.T. + Related G. & $<$0.001 & $<$0.001 & $<$0.001 & $<$0.001 \\
Ablation: H.G. only & 0.001 & 0.001 & 0.183$^\dagger$ & 0.362$^\dagger$ \\
Ablation: H.G. + Citation & 0.217 & 0.257 & $<$0.001 & $<$0.001 \\
Ablation: H.G. + Semantic & 0.897 & 0.405 & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ \\
\bottomrule
\end{tabular}
