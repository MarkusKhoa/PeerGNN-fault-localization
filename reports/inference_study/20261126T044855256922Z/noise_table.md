# Sensitivity to simulated measurement noise

SNR is defined per electrical channel in the released, normalized feature space. Values are mean ± sample SD across training seeds after averaging the noise draws for each checkpoint. The Top-1 drop is clean accuracy minus noisy accuracy on the same scenarios.

| Feeder | Model | SNR (dB) | Top-1 (%) | Top-1 drop (pp) | BBE (hops) |
| --- | --- | ---: | ---: | ---: | ---: |
| DISCOp21 | PeerGNN no-depth | clean | 100.00 | 0.00 | 0.00 |
| DISCOp21 | PeerGNN no-edge | clean | 100.00 | 0.00 | 0.00 |
| DISCOp21 | GAT raw9 | clean | 75.00 | 0.00 | 0.75 |
| DISCOp21 | GAT f43 | clean | 75.00 | 0.00 | 2.25 |
| DISCOp21 | GraphSAGE f43 | clean | 87.50 | 0.00 | 1.12 |
| DISCOp21 | PeerGNN no-depth | 30 | 25.00 | 75.00 | 5.62 |
| DISCOp21 | PeerGNN no-edge | 30 | 25.00 | 75.00 | 6.62 |
| DISCOp21 | GAT raw9 | 30 | 75.00 | 0.00 | 1.25 |
| DISCOp21 | GAT f43 | 30 | 37.50 | 37.50 | 2.88 |
| DISCOp21 | GraphSAGE f43 | 30 | 37.50 | 50.00 | 2.88 |
| EPRIckt24 | PeerGNN no-depth | clean | 50.00 | 0.00 | 45.25 |
| EPRIckt24 | PeerGNN no-edge | clean | 37.50 | 0.00 | 48.62 |
| EPRIckt24 | GAT raw9 | clean | 75.00 | 0.00 | 0.38 |
| EPRIckt24 | GAT f43 | clean | 62.50 | 0.00 | 36.75 |
| EPRIckt24 | GraphSAGE f43 | clean | 25.00 | 0.00 | 109.38 |
| EPRIckt24 | PeerGNN no-depth | 30 | 25.00 | 25.00 | 42.12 |
| EPRIckt24 | PeerGNN no-edge | 30 | 0.00 | 37.50 | 68.50 |
| EPRIckt24 | GAT raw9 | 30 | 50.00 | 25.00 | 6.75 |
| EPRIckt24 | GAT f43 | 30 | 75.00 | -12.50 | 24.25 |
| EPRIckt24 | GraphSAGE f43 | 30 | 37.50 | -12.50 | 78.75 |
