| Check | Rule (set before the runs) | Result | Verdict |
|---|---|---|---|
| C1 label shuffle | each seed's Top-1 <= 5% | row 3: max 0.045 (0/3 seeds above 5%); row 2: max 0.068 (2/3 seeds above 5%) | limit exceeded (explained: a lucky location is worth 0.7 to 2.2%) |
| C2 structure only | report only | row 3: 0.020 vs full 0.932; row 2: 0.022 vs full 0.906 | reported |
| C3 node-order invariance | same argmax, relative logit gap < 1e-4 | 18 checkpoint x feeder combinations, worst gap 2.4e-05, argmax identical | pass |
| C4 exact duplicates | 0 with training feeders | {'fresh_ckt7': 0, 'fresh_ieee37': 0} | pass |
| C5 EPRIckt7 | Top-1 >= 10x chance, CI lower bound above chance | 0.655 = 822x chance (chance 0.0008, CI lower 0.636) | pass |
| C5 IEEE37 | Top-1 >= 10x chance, CI lower bound above chance | 0.026 = 1x chance (chance 0.0256, CI lower 0.000) | fail |
