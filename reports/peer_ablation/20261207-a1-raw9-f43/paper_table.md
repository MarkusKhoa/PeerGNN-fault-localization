# Raw versus engineered node features

Both arms share the PeerGNN backbone, device-type pathways, and 17 edge features.
Entries are mean Top-1 across three training seeds. Noisy entries average three Gaussian draws within seed.
The difference F43 minus Raw9 is in percentage points.

| Split | Raw9 clean | F43 clean | Δ clean (pp) | Raw9 20 dB | F43 20 dB | Δ 20 dB (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 93.91% | 94.38% | +0.47 | 25.95% | 21.89% | -4.07 |
| 3 | 88.91% | 94.73% | +5.82 | 22.46% | 24.50% | +2.04 |
| 4/5 | 60.94% | 89.54% | +28.60 | 1.99% | 30.91% | +28.93 |
| 6 | 20.33% | 72.58% | +52.24 | 3.18% | 45.91% | +42.73 |
| 7 | 39.22% | 65.99% | +26.78 | 16.43% | 47.06% | +30.63 |
| 8 | 39.50% | 53.47% | +13.97 | 12.32% | 31.52% | +19.21 |
| 9 | 37.41% | 74.21% | +36.80 | 20.48% | 62.43% | +41.96 |
