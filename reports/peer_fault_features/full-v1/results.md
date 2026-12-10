# PeerGNN và các đặc trưng hỗ trợ định vị bốn loại sự cố

Đầu vào là chín kênh của Chen. Các đặc trưng mới dùng biên độ điện áp trung bình, góc của pha đầu tiên và adjacency. Khoảng 95% lấy bootstrap ghép cặp theo vị trí sau khi trung bình qua seed.

## SLG → LL clean trên EPRIckt24

| Nhánh | Top‑1 (%) | Δ Top‑1 và khoảng 95% (điểm) | Top‑3 (%) | Top‑5 (%) | BBE (hop) |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 52.28 ± 2.86 | — | 62.17 | 66.98 | 16.56 |
| combined | 53.05 ± 2.40 | +0.77 [-0.06, +1.54] | 60.38 | 64.80 | 16.30 |
| depth | 52.65 ± 1.30 | +0.37 [-0.43, +1.15] | 60.67 | 64.97 | 17.01 |
| joint | 52.63 ± 2.12 | +0.35 [-0.38, +0.98] | 60.28 | 64.84 | 16.73 |
| local_peak | 50.80 ± 3.33 | -1.48 [-2.13, -0.87] | 60.62 | 65.06 | 17.44 |
| mean | 52.16 ± 0.75 | -0.12 [-0.96, +0.69] | 60.65 | 64.96 | 16.44 |
| mean_depth | 53.35 ± 1.55 | +1.07 [+0.31, +1.85] | 60.59 | 65.07 | 16.74 |
| wide | 52.24 ± 1.16 | -0.04 [-0.67, +0.57] | 61.31 | 65.92 | 16.34 |

GraphSAGE f43 đã đạt **61.84%** trên cùng cohort. Chênh lệch của `mean_depth` so với GraphSAGE là **-8.49 điểm**.

**Đạt ngưỡng LL:** Chưa có nhánh nào. Điều kiện gồm tăng ít nhất 3 điểm Top‑1, tăng ở ít nhất 2/3 seed, BBE không tăng và Top‑1 SLG clean trên cùng vị trí giảm tối đa 2 điểm.

### Tách tác động của mean và depth

- `mean_depth` so với `mean`: +1.19 [+0.52, +1.91] điểm Top‑1.
- `mean_depth` so với `depth`: +0.70 [+0.27, +1.15] điểm Top‑1.

## Tác động trên loại lỗi tương ứng

Các hàng dùng dữ liệu clean, trả trọng số bằng nhau cho từng vị trí trong mỗi feeder.

| Train → test | Feeder | Nhánh | Top‑1 baseline (%) | Top‑1 mới (%) | Δ Top‑1 và khoảng 95% (điểm) | Δ BBE (hop) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SLG → SLG | EPRIckt24 | local_peak | 79.15 | 67.65 | -11.50 [-11.91, -11.08] | +9.37 |
| SLG → SLG | DISCOp21 | local_peak | 93.77 | 92.88 | -0.89 [-2.32, +0.54] | +0.05 |
| SLG → LL | EPRIckt24 | mean | 52.28 | 52.16 | -0.12 [-1.05, +0.68] | -0.12 |
| SLG → LL | DISCOp21 | mean | 85.12 | 82.04 | -3.09 [-6.91, +0.46] | +0.25 |
| SLG → LLG | EPRIckt24 | joint | 66.89 | 64.41 | -2.48 [-3.13, -1.84] | +1.69 |
| SLG → LLG | DISCOp21 | joint | 96.91 | 97.53 | +0.62 [+0.00, +1.85] | -0.02 |
| LLG → LLL | EPRIckt24 | wide | 79.00 | 78.86 | -0.14 [-0.40, +0.12] | +0.05 |
| LLG → LLL | DISCOp21 | wide | 86.67 | 86.67 | +0.00 [+0.00, +0.00] | +0.00 |

## Dữ liệu kết quả

- [Tổng hợp kể cả 40/30 dB](summary.csv) · [Chỉ số từng seed](metrics_by_seed.csv)
- [Delta từng seed](deltas_by_seed.csv) · [Khoảng bootstrap](paired_deltas.csv) · [Điều kiện đạt ngưỡng](gate.csv)
- [Dự đoán từng sự kiện](per_event.csv) · [Đối chiếu baseline](archive_reproduction.csv) · [Cấu hình](manifest.json)

Đây là phép so sánh tiếp theo trên hai feeder đã dùng trong benchmark trước.
