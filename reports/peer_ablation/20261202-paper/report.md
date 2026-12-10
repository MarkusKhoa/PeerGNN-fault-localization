# Ablation PeerGNN

Đối chứng chính là fusion theo nhiễu ba expert đã lưu checkpoint.
Đã đủ 135 lượt fit. Sai khác tuyệt đối lớn nhất khi phát lại bảng gốc là 1.32e-09.

## So sánh Top‑1 đã khóa

Hiệu ứng tính bằng điểm phần trăm. CI hiệu chỉnh dùng bootstrap vị trí lỗi và Bonferroni.

| Row | Điều kiện | Đối chiếu | Δ Top‑1 | CI hiệu chỉnh | Vị trí |
| --- | --- | --- | ---: | --- | ---: |
| 2 | clean_full | Rank khi đã có Z | +0.07 | [-2.76, +2.76] | 75 |
| 2 | clean_full | Z khi đã có rank | +1.29 | [-4.42, +8.20] | 75 |
| 6 | clean_full | Rank khi đã có Z | -0.58 | [-2.72, +1.55] | 748 |
| 6 | clean_full | Z khi đã có rank | +10.22 | [+8.01, +12.46] | 748 |
| 6 | clean_full | Thuộc tính cạnh điện | -2.29 | [-3.38, -1.23] | 748 |
| 7 | clean_full | Thuộc tính cạnh điện | -1.61 | [-2.82, -0.43] | 748 |
| 9 | 30 | Trọng số theo nhiễu | +0.73 | [-0.21, +1.73] | 661 |
| 9 | 20 | Trọng số theo nhiễu | +5.37 | [+3.81, +6.94] | 661 |
| 2 | clean_full | Rank và Z tại nút của fusion | -0.02 | [-2.67, +2.71] | 75 |
| 2 | clean_full | Cạnh điện trong fusion | +0.12 | [-1.79, +2.28] | 75 |
| 6 | clean_full | Rank và Z tại nút của fusion | +9.13 | [+7.15, +11.12] | 748 |
| 6 | clean_full | Cạnh điện trong fusion | -0.84 | [-1.62, -0.07] | 748 |

Các kết quả mô tả benchmark phát triển `as_released`. Các khoảng tin cậy phản ánh lấy mẫu vị trí với seed và draw cố định.

[Điểm từng seed và draw](scores_by_seed_draw.csv) · [Các đối chiếu ghép cặp](paired_by_seed_draw.csv) · [Nhóm ca margin thấp](edge_low_margin.csv) · [Đối chiếu lịch sử](archive_replay.csv)
