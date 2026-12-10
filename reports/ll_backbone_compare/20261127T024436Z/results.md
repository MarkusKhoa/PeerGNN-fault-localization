# PeerGNN vs. f43 backbones on transfers to LL

Smoke run.

Primary endpoint uses clean LL and equal weight per common fault location. EPRIckt24 is the primary feeder. DISCOp21 is reported separately.

## LLG → LL on DISCOp21

| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |
| --- | ---: | ---: | ---: | ---: |
| GAT f43 | 3.23% | 9.68% | 12.90% | 6.84 |
| GGNN f43 | 0.00% | 0.00% | 3.23% | 3.63 |
| GraphSAGE f43 | 0.00% | 0.00% | 3.23% | 10.50 |
| PeerGNN | 0.00% | 0.00% | 3.23% | 9.45 |

- PeerGNN vs. GraphSAGE f43 +0.00 percentage points (95% location bootstrap +0.00 to +0.00).
- PeerGNN vs. GAT f43 -3.23 percentage points (95% location bootstrap -9.68 to +0.00).
- PeerGNN vs. GGNN f43 +0.00 percentage points (95% location bootstrap +0.00 to +0.00).

## SLG → LL on DISCOp21

| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |
| --- | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | 25.00% | 37.50% | 43.75% | 5.81 |
| GAT f43 | 0.00% | 0.00% | 0.00% | 9.84 |
| GGNN f43 | 0.00% | 0.00% | 6.25% | 4.09 |
| PeerGNN | 0.00% | 0.00% | 0.00% | 7.81 |

- PeerGNN vs. GraphSAGE f43 -25.00 percentage points (95% location bootstrap -50.00 to -6.25).
- PeerGNN vs. GAT f43 +0.00 percentage points (95% location bootstrap +0.00 to +0.00).
- PeerGNN vs. GGNN f43 +0.00 percentage points (95% location bootstrap +0.00 to +0.00).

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
