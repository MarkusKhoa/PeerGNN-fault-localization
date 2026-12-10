# Kết quả PeerGNN no-depth + Gaussian

Đã hoàn tất 21 checkpoint với ba seed 42, 123 và 456.

## Zero-shot SLG → LL

Trên 748 vị trí chung của ckt24, SupCon đổi Top-1 LL -1.10 điểm phần trăm. Khoảng bootstrap 95% từ -1.88 đến -0.32 điểm. BBE đổi +1.14 hop. Top-1 SLG đổi -4.26 điểm và 0/3 seed cải thiện LL. **Chưa đạt ngưỡng đã chốt.**

### LL trên các vị trí có cả SLG và LL

| Feeder | Nhánh | Top-1 | Top-5 | BBE (hop) |
| --- | --- | --- | --- | --- |
| DISCOp21 | ce | 85.12% | 98.46% | 0.99 |
| DISCOp21 | supcon | 85.59% | 98.83% | 1.12 |
| EPRIckt24 | ce | 52.28% | 66.98% | 16.56 |
| EPRIckt24 | supcon | 51.18% | 65.27% | 17.70 |

### Huấn luyện SLG + LL, đánh giá LLG

| Feeder | Nhánh | Top-1 | Top-5 | BBE (hop) |
| --- | --- | --- | --- | --- |
| DISCOp21 | ce | 92.88% | 98.14% | 0.62 |
| DISCOp21 | supcon | 91.98% | 98.31% | 0.54 |
| EPRIckt24 | ce | 69.81% | 81.97% | 9.18 |
| EPRIckt24 | supcon | 68.12% | 79.92% | 10.10 |

### LL tại các node không có đồng hồ

| Feeder | Nhánh | Top-1 | Top-5 | BBE (hop) |
| --- | --- | --- | --- | --- |
| DISCOp21 | attention | 2.82% | 10.28% | 9.13 |
| DISCOp21 | hop_attention | 2.26% | 9.94% | 8.91 |
| DISCOp21 | pool | 3.50% | 10.51% | 8.19 |
| EPRIckt24 | attention | 0.02% | 0.32% | 50.00 |
| EPRIckt24 | hop_attention | 0.08% | 0.31% | 59.19 |
| EPRIckt24 | pool | 0.05% | 0.18% | 58.58 |

### SLG tại các node không có đồng hồ

| Feeder | Nhánh | Top-1 | Top-5 | BBE (hop) |
| --- | --- | --- | --- | --- |
| DISCOp21 | attention | 1.75% | 8.02% | 8.14 |
| DISCOp21 | hop_attention | 2.01% | 9.32% | 9.31 |
| DISCOp21 | pool | 2.51% | 9.02% | 7.90 |
| EPRIckt24 | attention | 0.04% | 0.23% | 62.63 |
| EPRIckt24 | hop_attention | 0.04% | 0.26% | 69.09 |
| EPRIckt24 | pool | 0.03% | 0.15% | 74.64 |

## Bảng đầy đủ

- [Trung bình và độ lệch chuẩn theo điều kiện](summary_by_condition.csv)
- [Chênh lệch ghép cặp theo điều kiện](paired_changes_by_condition.csv)
- [Chênh lệch ghép cặp theo seed](paired_changes_by_seed.csv)
- [Điểm từng seed](metrics.csv) và [từng sự kiện](per_event.csv)
- [Thời gian suy luận](latency.csv) và [log huấn luyện](run.log)
- [Đánh giá checkpoint Gaussian đã lưu](../archived-gaussian/metrics.csv)
- [Pilot vật lý IEEE34](../../peer_physics/20261126T235305979317Z/metrics.csv)
