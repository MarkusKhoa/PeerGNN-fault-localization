# Sensitivity to simulated measurement noise

SNR is defined per electrical channel in the released, normalized feature space. Values are mean ± sample SD across training seeds after averaging the noise draws for each checkpoint. The Top-1 drop is clean accuracy minus noisy accuracy on the same scenarios.

| Feeder | Model | SNR (dB) | Top-1 (%) | Top-1 drop (pp) | BBE (hops) |
| --- | --- | ---: | ---: | ---: | ---: |
| DISCOp21 | Hard rank, clean train | clean | 79.98 ± 12.35 | 0.00 ± 0.00 | 1.65 ± 0.99 |
| DISCOp21 | Hard rank, noise train | clean | 94.78 ± 1.29 | 0.00 ± 0.00 | 0.26 ± 0.08 |
| DISCOp21 | Deadband, clean train | clean | 87.61 ± 0.49 | 0.00 ± 0.00 | 0.91 ± 0.15 |
| DISCOp21 | Deadband, noise train | clean | 92.74 ± 2.36 | 0.00 ± 0.00 | 0.38 ± 0.13 |
| DISCOp21 | Hard rank, clean train | 40 | 28.03 ± 1.54 | 51.94 ± 13.29 | 6.29 ± 0.20 |
| DISCOp21 | Hard rank, noise train | 40 | 59.49 ± 4.47 | 35.29 ± 5.18 | 3.32 ± 0.31 |
| DISCOp21 | Deadband, clean train | 40 | 28.87 ± 4.43 | 58.74 ± 4.02 | 6.12 ± 0.49 |
| DISCOp21 | Deadband, noise train | 40 | 58.61 ± 2.10 | 34.13 ± 3.05 | 3.39 ± 0.24 |
| DISCOp21 | Hard rank, clean train | 30 | 19.55 ± 1.61 | 60.42 ± 12.02 | 6.93 ± 0.23 |
| DISCOp21 | Hard rank, noise train | 30 | 46.32 ± 5.21 | 48.46 ± 6.26 | 4.50 ± 0.45 |
| DISCOp21 | Deadband, clean train | 30 | 15.18 ± 5.81 | 72.43 ± 5.49 | 7.38 ± 0.61 |
| DISCOp21 | Deadband, noise train | 30 | 46.80 ± 3.29 | 45.94 ± 4.80 | 4.53 ± 0.30 |
| DISCOp21 | Hard rank, clean train | 20 | 17.45 ± 1.61 | 62.53 ± 12.07 | 7.22 ± 0.26 |
| DISCOp21 | Hard rank, noise train | 20 | 31.72 ± 3.52 | 63.05 ± 4.73 | 5.92 ± 0.35 |
| DISCOp21 | Deadband, clean train | 20 | 10.91 ± 2.46 | 76.70 ± 2.83 | 7.78 ± 0.26 |
| DISCOp21 | Deadband, noise train | 20 | 30.12 ± 5.67 | 62.62 ± 7.54 | 6.08 ± 0.44 |
| EPRIckt24 | Hard rank, clean train | clean | 77.06 ± 15.38 | 0.00 ± 0.00 | 10.42 ± 8.81 |
| EPRIckt24 | Hard rank, noise train | clean | 74.70 ± 13.97 | 0.00 ± 0.00 | 12.87 ± 8.58 |
| EPRIckt24 | Deadband, clean train | clean | 74.87 ± 15.71 | 0.00 ± 0.00 | 13.29 ± 9.98 |
| EPRIckt24 | Deadband, noise train | clean | 83.21 ± 4.90 | 0.00 ± 0.00 | 7.11 ± 3.31 |
| EPRIckt24 | Hard rank, clean train | 40 | 34.04 ± 1.90 | 43.02 ± 14.89 | 38.07 ± 2.99 |
| EPRIckt24 | Hard rank, noise train | 40 | 53.60 ± 15.96 | 21.10 ± 12.41 | 26.38 ± 11.12 |
| EPRIckt24 | Deadband, clean train | 40 | 31.96 ± 3.59 | 42.91 ± 12.39 | 40.33 ± 4.07 |
| EPRIckt24 | Deadband, noise train | 40 | 52.29 ± 5.94 | 30.92 ± 9.39 | 27.25 ± 3.88 |
| EPRIckt24 | Hard rank, clean train | 30 | 24.48 ± 3.67 | 52.59 ± 14.65 | 41.95 ± 3.04 |
| EPRIckt24 | Hard rank, noise train | 30 | 45.32 ± 13.08 | 29.38 ± 8.58 | 32.24 ± 9.73 |
| EPRIckt24 | Deadband, clean train | 30 | 25.98 ± 3.90 | 48.89 ± 11.86 | 43.06 ± 3.43 |
| EPRIckt24 | Deadband, noise train | 30 | 38.98 ± 4.23 | 44.23 ± 1.53 | 36.25 ± 2.60 |
| EPRIckt24 | Hard rank, clean train | 20 | 12.16 ± 5.99 | 64.90 ± 21.27 | 54.17 ± 5.24 |
| EPRIckt24 | Hard rank, noise train | 20 | 28.44 ± 2.42 | 46.26 ± 11.55 | 43.51 ± 3.83 |
| EPRIckt24 | Deadband, clean train | 20 | 11.51 ± 4.75 | 63.36 ± 13.12 | 55.43 ± 4.35 |
| EPRIckt24 | Deadband, noise train | 20 | 25.86 ± 4.60 | 57.35 ± 1.17 | 46.58 ± 3.01 |
