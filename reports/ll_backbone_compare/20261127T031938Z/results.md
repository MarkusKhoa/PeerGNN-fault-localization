# PeerGNN vs. f43 backbones on transfers to LL

Smoke run.

Primary endpoint uses clean LL and equal weight per common fault location. EPRIckt24 is the primary feeder. DISCOp21 is reported separately.

## LLG → LL on DISCOp21

| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |
| --- | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | 74.19% | 90.32% | 93.55% | 1.81 |
| GAT f43 | 38.71% | 70.97% | 74.19% | 3.39 |
| GGNN f43 | 32.26% | 70.97% | 74.19% | 3.58 |
| PeerGNN | 0.00% | 9.68% | 9.68% | 10.32 |

- PeerGNN vs. GraphSAGE f43 -74.19 percentage points (95% location bootstrap -87.10 to -58.06).
- PeerGNN vs. GAT f43 -38.71 percentage points (95% location bootstrap -54.84 to -19.35).
- PeerGNN vs. GGNN f43 -32.26 percentage points (95% location bootstrap -48.39 to -16.13).

## SLG → LL on DISCOp21

| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |
| --- | ---: | ---: | ---: | ---: |
| PeerGNN | 93.75% | 100.00% | 100.00% | 0.75 |
| GraphSAGE f43 | 62.50% | 81.25% | 87.50% | 3.00 |
| GAT f43 | 37.50% | 50.00% | 56.25% | 3.25 |
| GGNN f43 | 18.75% | 56.25% | 71.88% | 4.88 |

- PeerGNN vs. GraphSAGE f43 +31.25 percentage points (95% location bootstrap +12.50 to +56.25).
- PeerGNN vs. GAT f43 +56.25 percentage points (95% location bootstrap +31.25 to +81.25).
- PeerGNN vs. GGNN f43 +75.00 percentage points (95% location bootstrap +50.00 to +93.75).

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
