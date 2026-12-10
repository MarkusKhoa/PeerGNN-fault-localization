# Sensitivity to simulated measurement noise

SNR is defined per electrical channel in the released, normalized feature space. Values are mean ± sample SD across training seeds after averaging the noise draws for each checkpoint. The Top-1 drop is clean accuracy minus noisy accuracy on the same scenarios.

| Feeder | Model | SNR (dB) | Top-1 (%) | Top-1 drop (pp) | BBE (hops) |
| --- | --- | ---: | ---: | ---: | ---: |
| DISCOp21 | PeerGNN no-depth | clean | 88.31 ± 8.65 | 0.00 ± 0.00 | 0.90 ± 0.84 |
| DISCOp21 | PeerGNN no-edge | clean | 75.92 ± 7.59 | 0.00 ± 0.00 | 2.03 ± 0.66 |
| DISCOp21 | GAT raw9 | clean | 45.77 ± 9.20 | 0.00 ± 0.00 | 3.61 ± 0.53 |
| DISCOp21 | GAT f43 | clean | 77.61 ± 14.31 | 0.00 ± 0.00 | 1.73 ± 1.65 |
| DISCOp21 | GraphSAGE f43 | clean | 81.72 ± 12.17 | 0.00 ± 0.00 | 1.13 ± 1.06 |
| DISCOp21 | PeerGNN no-depth | 40 | 25.75 ± 0.28 | 62.56 ± 8.57 | 6.40 ± 0.03 |
| DISCOp21 | PeerGNN no-edge | 40 | 26.33 ± 3.66 | 49.59 ± 10.33 | 6.28 ± 0.36 |
| DISCOp21 | GAT raw9 | 40 | 43.92 ± 8.52 | 1.85 ± 1.93 | 3.85 ± 0.43 |
| DISCOp21 | GAT f43 | 40 | 17.81 ± 0.93 | 59.80 ± 15.00 | 7.02 ± 0.20 |
| DISCOp21 | GraphSAGE f43 | 40 | 14.65 ± 0.75 | 67.06 ± 11.67 | 7.10 ± 0.11 |
| DISCOp21 | PeerGNN no-depth | 30 | 19.34 ± 0.55 | 68.96 ± 9.14 | 6.97 ± 0.12 |
| DISCOp21 | PeerGNN no-edge | 30 | 19.54 ± 1.69 | 56.38 ± 8.55 | 6.78 ± 0.26 |
| DISCOp21 | GAT raw9 | 30 | 38.36 ± 9.44 | 7.41 ± 5.92 | 4.73 ± 0.66 |
| DISCOp21 | GAT f43 | 30 | 9.83 ± 1.05 | 67.78 ± 13.35 | 7.60 ± 0.25 |
| DISCOp21 | GraphSAGE f43 | 30 | 7.36 ± 0.35 | 74.35 ± 11.84 | 7.58 ± 0.08 |
| DISCOp21 | PeerGNN no-depth | 20 | 15.21 ± 0.55 | 73.10 ± 9.05 | 7.44 ± 0.17 |
| DISCOp21 | PeerGNN no-edge | 20 | 16.88 ± 1.91 | 59.04 ± 9.43 | 7.14 ± 0.20 |
| DISCOp21 | GAT raw9 | 20 | 24.68 ± 4.45 | 21.09 ± 7.18 | 6.43 ± 0.35 |
| DISCOp21 | GAT f43 | 20 | 4.64 ± 0.60 | 72.98 ± 13.79 | 7.79 ± 0.12 |
| DISCOp21 | GraphSAGE f43 | 20 | 3.76 ± 0.19 | 77.96 ± 12.09 | 7.85 ± 0.03 |
| EPRIckt24 | PeerGNN no-depth | clean | 86.17 ± 0.67 | 0.00 ± 0.00 | 4.93 ± 0.37 |
| EPRIckt24 | PeerGNN no-edge | clean | 71.96 ± 14.47 | 0.00 ± 0.00 | 14.68 ± 8.64 |
| EPRIckt24 | GAT raw9 | clean | 64.76 ± 9.44 | 0.00 ± 0.00 | 17.47 ± 7.46 |
| EPRIckt24 | GAT f43 | clean | 85.62 ± 2.10 | 0.00 ± 0.00 | 10.08 ± 1.00 |
| EPRIckt24 | GraphSAGE f43 | clean | 85.88 ± 0.98 | 0.00 ± 0.00 | 6.97 ± 2.24 |
| EPRIckt24 | PeerGNN no-depth | 40 | 28.79 ± 5.33 | 57.38 ± 5.26 | 40.50 ± 2.75 |
| EPRIckt24 | PeerGNN no-edge | 40 | 26.92 ± 1.00 | 45.04 ± 13.62 | 43.53 ± 1.26 |
| EPRIckt24 | GAT raw9 | 40 | 64.50 ± 9.38 | 0.25 ± 0.16 | 17.37 ± 7.04 |
| EPRIckt24 | GAT f43 | 40 | 51.39 ± 4.09 | 34.24 ± 5.98 | 29.88 ± 5.02 |
| EPRIckt24 | GraphSAGE f43 | 40 | 52.72 ± 4.93 | 33.16 ± 4.47 | 27.50 ± 0.45 |
| EPRIckt24 | PeerGNN no-depth | 30 | 17.51 ± 5.92 | 68.67 ± 6.57 | 47.01 ± 4.00 |
| EPRIckt24 | PeerGNN no-edge | 30 | 23.29 ± 5.23 | 48.67 ± 14.26 | 45.99 ± 3.48 |
| EPRIckt24 | GAT raw9 | 30 | 60.58 ± 7.04 | 4.18 ± 2.40 | 21.11 ± 4.86 |
| EPRIckt24 | GAT f43 | 30 | 46.83 ± 0.92 | 38.79 ± 2.95 | 33.31 ± 1.95 |
| EPRIckt24 | GraphSAGE f43 | 30 | 47.28 ± 1.03 | 38.60 ± 1.09 | 31.59 ± 2.95 |
| EPRIckt24 | PeerGNN no-depth | 20 | 7.68 ± 1.07 | 78.50 ± 0.57 | 58.19 ± 2.77 |
| EPRIckt24 | PeerGNN no-edge | 20 | 12.33 ± 2.98 | 59.63 ± 15.40 | 56.52 ± 2.10 |
| EPRIckt24 | GAT raw9 | 20 | 1.89 ± 0.94 | 62.87 ± 9.73 | 70.39 ± 0.96 |
| EPRIckt24 | GAT f43 | 20 | 34.85 ± 1.35 | 50.78 ± 1.17 | 41.39 ± 1.12 |
| EPRIckt24 | GraphSAGE f43 | 20 | 35.54 ± 1.73 | 50.34 ± 1.52 | 40.67 ± 1.05 |
