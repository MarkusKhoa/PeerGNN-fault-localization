# PeerGNN backbone ablations

Each cell shows paired ΔTop-1 in percentage points / ΔBBE as a percentage of feeder diameter.
Positive ΔTop-1 and negative ΔBBE favor the first arm. Results use each full clean split.
Confidence intervals, noisy cohorts and the extra A4/A6 rows are in `paired_effects.csv`.

| Study | Contrast | Row 2 | Row 6 | Row 7 | Row 9 |
|---|---|---:|---:|---:|---:|
| A1 | Base 19 − raw 9 | -3.23 / +0.93 | +9.49 / -4.06 | — | +6.26 / -1.81 |
| A1 | Full 43 − base 19 | +3.71 / -1.13 | +42.75 / -13.15 | — | +30.54 / -10.57 |
| A1 | Full 43 − raw 9 | +0.47 / -0.21 | +52.24 / -17.21 | — | +36.80 / -12.39 |
| A2 | Full − no Midrank | +2.46 / -0.43 | +1.42 / -0.44 | — | -1.02 / -0.42 |
| A2 | Full − no Max-scaled | +1.04 / -0.64 | +1.67 / -0.55 | — | +0.21 / -0.16 |
| A2 | Full − no Type-z | +0.82 / -0.70 | +3.83 / -1.23 | — | +0.14 / +0.18 |
| A2 | Within-type z − global z | -1.14 / +0.12 | -1.41 / +0.12 | — | -4.12 / +0.83 |
| A3 | Periodic − Linear | -2.61 / +1.38 | -1.13 / +0.48 | — | +5.19 / -0.92 |
| A4 | Full − no FiLM | +0.92 / -0.51 | +0.30 / -0.44 | — | +2.21 / -0.75 |
| A5 | Both − neither | +0.80 / -0.19 | -0.54 / -0.02 | +0.71 / -0.27 | +2.21 / -0.96 |
| A5 | Both − score only | +0.40 / -0.58 | -0.69 / +0.04 | +0.69 / -0.06 | +2.42 / -0.98 |
| A5 | Both − message only | -1.94 / +0.75 | -0.28 / +0.23 | +7.30 / -2.65 | +0.56 / -0.25 |
| A5 | Score × message interaction | -2.34 / +0.36 | -0.44 / +0.29 | +7.29 / -2.44 | +0.77 / -0.28 |
| A6 | Full − no feeder context | +0.10 / +0.35 | +5.62 / -2.34 | — | +6.31 / -2.53 |
