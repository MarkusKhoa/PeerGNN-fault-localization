# PeerGNN · LL → LLG và LLL → LLG

Các nhánh dùng cùng split 80/20 theo kịch bản và Gaussian augmentation như checkpoint baseline tương ứng. Tập train LLL loại bản sao chính xác của ca LLG. Bảng clean tính đều theo sự kiện. Khoảng 95% ghép theo vị trí và giữ số ca tại mỗi vị trí làm trọng số.

Kết quả lấy trung bình qua seed 42, 123 và 456. EPRIckt24 có 2.928 ca chính. DISCOp21 có 590 ca để kiểm tra kết quả trên feeder thứ hai.

## LL → LLG

### EPRIckt24

| Nhánh | Top‑1 (%) | Δ Top‑1 [95%] (điểm) | Top‑3 (%) | Top‑5 (%) | BBE (hop) |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 57.06 ± 1.57 | — | 71.98 | 76.32 | 16.04 |
| combined | 57.66 ± 5.24 | +0.60 [-0.25, +1.43] | 72.42 | 76.71 | 15.64 |
| depth | 58.20 ± 1.19 | +1.14 [+0.51, +1.79] | 71.15 | 75.69 | 15.39 |
| joint | 53.75 ± 4.10 | -3.31 [-3.98, -2.68] | 70.39 | 74.83 | 18.15 |
| local_peak | 57.02 ± 0.96 | -0.03 [-0.39, +0.33] | 72.09 | 76.22 | 16.11 |
| mean | 55.58 ± 6.68 | -1.48 [-2.29, -0.68] | 72.06 | 76.68 | 17.22 |
| mean_depth | 57.95 ± 6.22 | +0.89 [-0.02, +1.76] | 72.20 | 76.49 | 15.83 |
| wide | 56.34 ± 0.56 | -0.72 [-1.30, -0.10] | 71.32 | 75.90 | 16.22 |

Tham chiếu lịch sử GraphSAGE f43 đạt **64.65%** Top‑1 trên cùng 2.928 ca. Nhánh mới có Top‑1 cao nhất `depth` chênh **-6.45 điểm** so với tham chiếu.

### DISCOp21

| Nhánh | Top‑1 (%) | Δ Top‑1 [95%] (điểm) | Top‑3 (%) | Top‑5 (%) | BBE (hop) |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 52.49 ± 3.41 | — | 68.64 | 74.18 | 3.60 |
| combined | 59.38 ± 8.83 | +6.89 [+1.05, +13.06] | 74.35 | 81.92 | 3.48 |
| depth | 44.24 ± 1.45 | -8.25 [-13.11, -3.66] | 68.14 | 75.71 | 4.52 |
| joint | 56.89 ± 8.53 | +4.41 [-0.60, +9.64] | 75.20 | 78.70 | 3.17 |
| local_peak | 51.19 ± 3.33 | -1.30 [-3.46, +0.67] | 67.80 | 75.14 | 3.81 |
| mean | 56.95 ± 8.14 | +4.46 [-2.76, +11.67] | 68.70 | 72.94 | 3.15 |
| mean_depth | 56.95 ± 8.51 | +4.46 [-2.38, +11.04] | 73.95 | 80.23 | 3.62 |
| wide | 58.19 ± 10.91 | +5.71 [+2.14, +9.66] | 69.44 | 79.49 | 3.07 |

## LLL → LLG

### EPRIckt24

| Nhánh | Top‑1 (%) | Δ Top‑1 [95%] (điểm) | Top‑3 (%) | Top‑5 (%) | BBE (hop) |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 45.40 ± 2.44 | — | 53.32 | 57.72 | 25.25 |
| combined | 45.22 ± 2.57 | -0.18 [-0.44, +0.07] | 52.97 | 57.40 | 25.48 |
| depth | 45.34 ± 2.33 | -0.06 [-0.62, +0.50] | 53.56 | 57.64 | 25.75 |
| joint | 45.45 ± 2.57 | +0.05 [-0.17, +0.25] | 53.05 | 57.43 | 25.23 |
| local_peak | 45.57 ± 2.58 | +0.17 [-0.01, +0.36] | 53.43 | 57.93 | 25.30 |
| mean | 45.51 ± 2.50 | +0.11 [-0.06, +0.28] | 53.18 | 57.43 | 25.27 |
| mean_depth | 45.42 ± 2.31 | +0.02 [-0.53, +0.58] | 53.72 | 57.78 | 25.71 |
| wide | 45.13 ± 2.23 | -0.27 [-0.60, +0.05] | 53.14 | 57.55 | 25.55 |

Tham chiếu lịch sử GAT f43 đạt **56.17%** Top‑1 trên cùng 2.928 ca. Nhánh mới có Top‑1 cao nhất `local_peak` chênh **-10.60 điểm** so với tham chiếu.

### DISCOp21

| Nhánh | Top‑1 (%) | Δ Top‑1 [95%] (điểm) | Top‑3 (%) | Top‑5 (%) | BBE (hop) |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 19.32 ± 3.11 | — | 34.46 | 38.98 | 6.01 |
| combined | 21.81 ± 1.37 | +2.49 [+0.77, +4.46] | 37.40 | 41.13 | 5.88 |
| depth | 21.81 ± 2.15 | +2.49 [+0.17, +4.89] | 38.31 | 44.12 | 5.86 |
| joint | 21.07 ± 2.47 | +1.75 [+0.49, +3.39] | 36.50 | 40.79 | 5.89 |
| local_peak | 18.19 ± 5.26 | -1.13 [-2.86, +0.11] | 33.79 | 38.87 | 6.09 |
| mean | 18.76 ± 5.38 | -0.56 [-2.42, +0.99] | 35.14 | 39.27 | 6.01 |
| mean_depth | 22.15 ± 3.04 | +2.82 [+0.36, +5.44] | 38.53 | 43.90 | 5.81 |
| wide | 19.94 ± 2.31 | +0.62 [-0.86, +2.28] | 36.10 | 40.79 | 6.39 |

## Dữ liệu kết quả

- [Tổng hợp clean, 40/30 dB](summary.csv) · [Điểm từng seed](metrics_by_seed.csv)
- [Delta từng seed](deltas_by_seed.csv) · [Khoảng bootstrap](paired_deltas.csv)
- [Dự đoán từng sự kiện](per_event.csv) · [Đối chiếu baseline](archive_reproduction.csv) · [Cấu hình](manifest.json)
