# PeerGNN vs. f43 backbones on transfers to LL

Three seeds per model. LL was held out of training and checkpoint selection.

Primary endpoint uses clean LL and equal weight per common fault location. EPRIckt24 is the primary feeder. DISCOp21 is reported separately.

## LLG → LL on DISCOp21

| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |
| --- | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | 77.35% ± 5.14 | 89.51% ± 3.11 | 91.94% ± 2.05 | 1.64 ± 0.42 |
| GGNN f43 | 72.87% ± 7.28 | 83.27% ± 5.35 | 85.25% ± 5.26 | 1.78 ± 0.57 |
| GAT f43 | 63.09% ± 9.36 | 80.86% ± 6.30 | 86.48% ± 4.21 | 2.32 ± 0.64 |
| PeerGNN | 45.68% ± 22.48 | 74.26% ± 30.65 | 82.59% ± 22.36 | 4.08 ± 1.68 |

- PeerGNN vs. GraphSAGE f43 -31.67 percentage points (95% location bootstrap -42.66 to -20.58).
- PeerGNN vs. GAT f43 -17.41 percentage points (95% location bootstrap -27.69 to -6.85).
- PeerGNN vs. GGNN f43 -27.19 percentage points (95% location bootstrap -38.52 to -16.20).

## LLG → LL on EPRIckt24

| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |
| --- | ---: | ---: | ---: | ---: |
| GAT f43 | 59.99% ± 2.39 | 67.22% ± 2.71 | 70.59% ± 2.37 | 11.58 ± 0.82 |
| GraphSAGE f43 | 59.57% ± 0.66 | 67.66% ± 0.29 | 70.53% ± 0.33 | 12.44 ± 0.45 |
| PeerGNN | 51.47% ± 1.03 | 58.28% ± 1.17 | 61.62% ± 1.84 | 16.21 ± 1.38 |
| GGNN f43 | 49.89% ± 9.34 | 62.51% ± 4.35 | 66.39% ± 3.02 | 27.51 ± 21.48 |

- PeerGNN vs. GraphSAGE f43 -8.10 percentage points (95% location bootstrap -10.33 to -6.06).
- PeerGNN vs. GAT f43 -8.52 percentage points (95% location bootstrap -10.43 to -6.50).
- PeerGNN vs. GGNN f43 +1.58 percentage points (95% location bootstrap -0.57 to +3.65).

## SLG → LL on DISCOp21

| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |
| --- | ---: | ---: | ---: | ---: |
| GGNN f43 | 89.17% ± 2.34 | 90.43% ± 1.41 | 91.05% ± 1.07 | 0.81 ± 0.20 |
| GraphSAGE f43 | 88.15% ± 5.21 | 92.59% ± 0.93 | 92.69% ± 0.98 | 0.95 ± 0.43 |
| PeerGNN | 85.12% ± 4.94 | 97.22% ± 0.00 | 98.46% ± 1.41 | 0.99 ± 0.40 |
| GAT f43 | 81.85% ± 7.54 | 91.39% ± 1.04 | 91.67% ± 0.93 | 1.30 ± 0.41 |

- PeerGNN vs. GraphSAGE f43 -3.02 percentage points (95% location bootstrap -12.78 to +5.99).
- PeerGNN vs. GAT f43 +3.27 percentage points (95% location bootstrap -6.85 to +13.15).
- PeerGNN vs. GGNN f43 -4.04 percentage points (95% location bootstrap -12.44 to +4.38).

## SLG → LL on EPRIckt24

| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |
| --- | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | 61.84% ± 2.17 | 70.80% ± 0.04 | 72.64% ± 0.28 | 16.98 ± 6.39 |
| GAT f43 | 59.93% ± 0.66 | 68.19% ± 0.67 | 71.11% ± 1.29 | 20.30 ± 3.61 |
| GGNN f43 | 56.08% ± 1.81 | 65.24% ± 2.06 | 68.19% ± 1.77 | 23.34 ± 5.22 |
| PeerGNN | 52.28% ± 2.86 | 62.17% ± 0.76 | 66.98% ± 0.77 | 16.56 ± 0.96 |

- PeerGNN vs. GraphSAGE f43 -9.56 percentage points (95% location bootstrap -11.68 to -7.70).
- PeerGNN vs. GAT f43 -7.64 percentage points (95% location bootstrap -9.59 to -5.57).
- PeerGNN vs. GGNN f43 -3.80 percentage points (95% location bootstrap -5.70 to -1.90).

## Evidence

- [Summary by condition](summary.csv)
- [Results by seed](metrics_by_seed.csv)
- [Paired deltas and intervals](paired_deltas.csv)
- [Same-type to LL gap](transfer_gap_by_seed.csv)
- [Event-level results](per_event.csv)
- [Archived PeerGNN reproduction](archive_reproduction.csv)
- [Locked configuration](manifest.json)
- [Run log](run.log)

The LL cohort was previously scored with PeerGNN. This is a matched follow-up comparison. The release's original min-max scaling is used as provided.
