p-values vs GraphMind GPT-4o-mini (peerread, paired permutation test,
10000 permutations, uncorrected;
† = the reference is worse than this row on that metric)

| Model | pearson | spearman | mae | rmse |
|---|---|---|---|---|
| NovAScore | 0.002 | 0.004 | <0.001 | <0.001 |
| NovAScore (fitted bins) | 0.082 | 0.087 | <0.001† | 0.013† |
| SciMON | 0.004 | 0.013 | 0.063† | 0.174† |
| SC4ANM | 0.001 | 0.009 | <0.001 | <0.001 |
| RAG-Novelty | <0.001 | <0.001 | 0.003† | 0.013† |
| RAG-Novelty (original context) | 0.002 | 0.004 | 0.727† | 0.951† |
| Abstract-only Llama | 0.081 | 0.211 | <0.001† | <0.001† |
| Abstract-only Qwen | 0.053 | 0.064 | <0.001† | <0.001† |
| Abstract-only GPT-4o-mini | <0.001 | <0.001 | 0.473 | 0.145 |
| Abstract-only Gemini | 0.004 | 0.009 | 0.023† | 0.106† |
| Full-text GPT-4o-mini | <0.001 | <0.001 | <0.001 | <0.001 |
| Search GPT-4o | 0.015 | 0.004 | 0.011† | 0.112† |
| Search Gemini | 0.088 | 0.088 | <0.001† | <0.001† |
| GraphMind Llama | 0.006 | 0.006 | <0.001 | <0.001 |
| GraphMind Qwen | 0.036 | 0.015 | <0.001† | <0.001† |
| GraphMind Gemini | 0.015† | <0.001† | <0.001† | <0.001† |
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
NovAScore & 0.002 & 0.004 & $<$0.001 & $<$0.001 \\
NovAScore (fitted bins) & 0.082 & 0.087 & $<$0.001$^\dagger$ & 0.013$^\dagger$ \\
SciMON & 0.004 & 0.013 & 0.063$^\dagger$ & 0.174$^\dagger$ \\
SC4ANM & 0.001 & 0.009 & $<$0.001 & $<$0.001 \\
RAG-Novelty & $<$0.001 & $<$0.001 & 0.003$^\dagger$ & 0.013$^\dagger$ \\
RAG-Novelty (original context) & 0.002 & 0.004 & 0.727$^\dagger$ & 0.951$^\dagger$ \\
Abstract-only Llama & 0.081 & 0.211 & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ \\
Abstract-only Qwen & 0.053 & 0.064 & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ \\
Abstract-only GPT-4o-mini & $<$0.001 & $<$0.001 & 0.473 & 0.145 \\
Abstract-only Gemini & 0.004 & 0.009 & 0.023$^\dagger$ & 0.106$^\dagger$ \\
Full-text GPT-4o-mini & $<$0.001 & $<$0.001 & $<$0.001 & $<$0.001 \\
Search GPT-4o & 0.015 & 0.004 & 0.011$^\dagger$ & 0.112$^\dagger$ \\
Search Gemini & 0.088 & 0.088 & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ \\
GraphMind Llama & 0.006 & 0.006 & $<$0.001 & $<$0.001 \\
GraphMind Qwen & 0.036 & 0.015 & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ \\
GraphMind Gemini & 0.015$^\dagger$ & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ \\
Ablation: Abs. + Related G. & 0.042 & 0.016 & 0.001$^\dagger$ & 0.003$^\dagger$ \\
Ablation: Full-text only & 0.003 & 0.009 & $<$0.001 & $<$0.001 \\
Ablation: F.T. + Related G. & $<$0.001 & $<$0.001 & $<$0.001 & $<$0.001 \\
Ablation: H.G. only & 0.001 & 0.001 & 0.183$^\dagger$ & 0.362$^\dagger$ \\
Ablation: H.G. + Citation & 0.217 & 0.257 & $<$0.001 & $<$0.001 \\
Ablation: H.G. + Semantic & 0.897 & 0.405 & $<$0.001$^\dagger$ & $<$0.001$^\dagger$ \\
\bottomrule
\end{tabular}
