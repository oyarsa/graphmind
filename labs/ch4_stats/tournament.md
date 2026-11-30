# Chapter 4 rationale tournament: statistics

Ratings: 1500 + 400 log10(Bradley-Terry strength), strengths normalised to mean 1, converged MLE; 95% bootstrap intervals over the 75 papers (1,000 resamples).

| Model | Clarity | Faithfulness | Factuality | Specificity | Contributions |
|---|---|---|---|---|---|
| Human | 1491 [1448, 1529] | 1471 [1424, 1509] | 1427 [1365, 1480] | 1532 [1495, 1565] | 1305 [1203, 1376] |
| Abstract-only | 1461 [1429, 1488] | 1400 [1359, 1437] | 1242 [1192, 1283] | 1193 [1115, 1248] | 1140 [1069, 1189] |
| GraphMind | 1539 [1516, 1560] | 1581 [1557, 1602] | 1630 [1611, 1648] | 1585 [1557, 1607] | 1663 [1649, 1675] |

Head-to-head: win rate of the first player over the 75 papers (both presentation orders); two-sided sign-flip permutation test over papers (10,000 permutations).

| Pair | Clarity | Faithfulness | Factuality | Specificity | Contributions |
|---|---|---|---|---|---|
| GraphMind vs Abstract-only | 0.66 (<0.001) | 0.79 (<0.001) | 0.97 (<0.001) | 0.95 (<0.001) | 0.99 (<0.001) |
| GraphMind vs Human | 0.52 (0.758) | 0.60 (0.029) | 0.70 (<0.001) | 0.53 (0.513) | 0.85 (<0.001) |
| Abstract-only vs Human | 0.51 (1.000) | 0.45 (0.395) | 0.32 (<0.001) | 0.17 (<0.001) | 0.31 (<0.001) |
