# PeerGNN, GGNN, GraphSAGE và GATv2

Độ trễ FP32, batch size 1 từ snapshot chuẩn hóa có sẵn trên CPU đến chỉ số nút Top-1 trên CPU. Feature f43, khử nhiễu PeerGNN khi được kích hoạt, chuyển tensor và argmax nằm trong phép đo. Nạp checkpoint, chuẩn bị topology, capture CUDA Graph và warm-up thực hiện trước phép đo.

- Intel Xeon Gold 6426Y và NVIDIA RTX 5000 Ada. CPU dùng 2 luồng cho DISCOp21 và 16 luồng cho EPRIckt24. Trong mỗi feeder, cả bốn mô hình dùng cùng số luồng. GPU dùng tiến trình host 2 luồng.
- 64 snapshot cố định mỗi feeder và điều kiện, cùng nhiễu và ba checkpoint seed 42, 123, 456. Mỗi mô hình thực hiện 8 warm-up cho từng seed, thiết bị và điều kiện. Các đường chạy được xáo trộn theo từng snapshot trong mỗi lượt đo.
- Top-1 và BBE tính từ dự đoán của lượt đầu, mỗi ô gồm 192 cặp checkpoint–snapshot trên 64 ca. BBE là khoảng cách BFS trung bình từ nút Top-1 đến nút lỗi thật, theo số cạnh. Latency dùng cả hai lượt với 384 phép đo mỗi ô. Kết quả accuracy mô tả đúng nhóm ca đã đo.
- Eager là đường gọi PyTorch chuẩn của từng mô hình. CUDA Graph áp dụng cho cả bốn mô hình trên topology cố định. GATv2 dựng self-loops một lần trước capture và giữ nguyên cạnh gốc cùng thứ tự self-loops.

CUDA Graph khớp Top-1 với eager ở 12,288/12,288 phép đo cùng snapshot, nên BBE cũng khớp. Logits đạt dung sai FP32 ở 12,259/12,288 phép đo. Cả 29 trường hợp vượt dung sai thuộc GGNN f43 trên EPRIckt24. Số Top-1 và BBE của GGNN dựa trên dự đoán đã được xác nhận khớp. Eager CPU và GPU khớp Top-1 ở 12,288/12,288 phép đo ghép cặp. Số trường hợp thay đổi Top-1 giữa hai lượt đo là 0.

Trên EPRIckt24 ở 20 dB, PeerGNN đạt 75.00% Top-1 và 6.64 hops BBE, so với 47.92% và 33.77 hops của GGNN, baseline có Top-1 cao nhất ở điều kiện này. Với cùng chế độ CUDA Graph, p95 là 11.67 ms cho PeerGNN và 1.39 ms cho GGNN. Ở clean, GATv2 dẫn PeerGNN cả Top-1, BBE và latency. Ở 40 dB, GraphSAGE có 85.42% Top-1 và BBE 4.99 hops, còn PeerGNN đạt 83.85% và 5.10 hops.

## DISCOp21 · 75 nút · GPU · CUDA Graph

| Điều kiện | Mô hình | Top-1 (%) ↑ | BBE (hops) ↓ | p50 (ms) | p95 (ms) ↓ | p99 (ms) ↓ |
|---|---|---:|---:|---:|---:|---:|
| Clean | GGNN f43 | 81.77 | 1.14 | 0.58 | 1.09 | 1.59 |
| Clean | GraphSAGE f43 | 81.77 | 1.15 | 0.49 | 0.88 | 1.19 |
| Clean | GATv2 f43 | 61.98 | 2.31 | 0.47 | 0.81 | 1.72 |
| Clean | PeerGNN fusion | 97.40 | 0.08 | 2.37 | 3.57 | 4.87 |
| 40 dB | GGNN f43 | 15.10 | 6.60 | 0.58 | 1.07 | 1.69 |
| 40 dB | GraphSAGE f43 | 15.10 | 6.71 | 0.49 | 0.96 | 1.42 |
| 40 dB | GATv2 f43 | 19.27 | 6.82 | 0.69 | 1.12 | 1.48 |
| 40 dB | PeerGNN fusion | 60.94 | 2.72 | 3.84 | 5.07 | 5.94 |
| 30 dB | GGNN f43 | 8.85 | 6.74 | 0.56 | 1.03 | 1.75 |
| 30 dB | GraphSAGE f43 | 6.77 | 7.82 | 0.49 | 1.06 | 1.46 |
| 30 dB | GATv2 f43 | 10.42 | 6.77 | 0.70 | 1.18 | 1.42 |
| 30 dB | PeerGNN fusion | 50.52 | 3.69 | 4.08 | 5.97 | 7.10 |
| 20 dB | GGNN f43 | 5.21 | 7.58 | 0.61 | 1.08 | 1.52 |
| 20 dB | GraphSAGE f43 | 3.65 | 7.62 | 0.50 | 0.98 | 1.86 |
| 20 dB | GATv2 f43 | 5.73 | 7.30 | 0.71 | 1.12 | 1.44 |
| 20 dB | PeerGNN fusion | 33.33 | 4.92 | 3.75 | 5.14 | 6.39 |

## EPRIckt24 · 6,058 nút · GPU · CUDA Graph

| Điều kiện | Mô hình | Top-1 (%) ↑ | BBE (hops) ↓ | p50 (ms) | p95 (ms) ↓ | p99 (ms) ↓ |
|---|---|---:|---:|---:|---:|---:|
| Clean | GGNN f43 | 76.56 | 14.81 | 0.61 | 0.93 | 1.23 |
| Clean | GraphSAGE f43 | 81.77 | 9.10 | 0.55 | 0.74 | 1.00 |
| Clean | GATv2 f43 | 89.06 | 3.15 | 0.73 | 1.28 | 1.45 |
| Clean | PeerGNN fusion | 86.46 | 3.73 | 3.98 | 5.04 | 5.83 |
| 40 dB | GGNN f43 | 79.17 | 12.65 | 0.83 | 1.27 | 1.73 |
| 40 dB | GraphSAGE f43 | 85.42 | 4.99 | 0.70 | 0.95 | 1.21 |
| 40 dB | GATv2 f43 | 83.85 | 7.12 | 0.97 | 1.51 | 1.69 |
| 40 dB | PeerGNN fusion | 83.85 | 5.10 | 10.36 | 13.38 | 14.24 |
| 30 dB | GGNN f43 | 77.08 | 12.42 | 0.89 | 1.31 | 1.57 |
| 30 dB | GraphSAGE f43 | 77.60 | 7.96 | 0.76 | 0.99 | 1.17 |
| 30 dB | GATv2 f43 | 72.40 | 9.84 | 1.04 | 1.68 | 2.10 |
| 30 dB | PeerGNN fusion | 79.69 | 6.12 | 10.80 | 12.79 | 13.35 |
| 20 dB | GGNN f43 | 47.92 | 33.77 | 0.79 | 1.39 | 1.94 |
| 20 dB | GraphSAGE f43 | 41.15 | 36.51 | 0.74 | 1.02 | 1.13 |
| 20 dB | GATv2 f43 | 38.54 | 37.20 | 1.10 | 1.64 | 2.06 |
| 20 dB | PeerGNN fusion | 75.00 | 6.64 | 9.96 | 11.67 | 12.39 |

## DISCOp21 · 75 nút · GPU · eager

| Điều kiện | Mô hình | Top-1 (%) ↑ | BBE (hops) ↓ | p50 (ms) | p95 (ms) ↓ | p99 (ms) ↓ |
|---|---|---:|---:|---:|---:|---:|
| Clean | GGNN f43 | 81.77 | 1.14 | 5.49 | 7.41 | 8.25 |
| Clean | GraphSAGE f43 | 81.77 | 1.15 | 4.51 | 5.03 | 5.79 |
| Clean | GATv2 f43 | 61.98 | 2.31 | 7.67 | 9.32 | 9.94 |
| Clean | PeerGNN fusion | 97.40 | 0.08 | 20.95 | 23.12 | 25.54 |
| 40 dB | GGNN f43 | 15.10 | 6.60 | 4.99 | 7.14 | 7.40 |
| 40 dB | GraphSAGE f43 | 15.10 | 6.71 | 3.98 | 4.78 | 5.43 |
| 40 dB | GATv2 f43 | 19.27 | 6.82 | 6.14 | 8.61 | 9.20 |
| 40 dB | PeerGNN fusion | 60.94 | 2.72 | 18.84 | 21.27 | 21.79 |
| 30 dB | GGNN f43 | 8.85 | 6.74 | 4.14 | 7.27 | 7.93 |
| 30 dB | GraphSAGE f43 | 6.77 | 7.82 | 3.44 | 4.76 | 5.36 |
| 30 dB | GATv2 f43 | 10.42 | 6.77 | 5.90 | 7.91 | 8.31 |
| 30 dB | PeerGNN fusion | 50.52 | 3.69 | 16.21 | 22.02 | 22.78 |
| 20 dB | GGNN f43 | 5.21 | 7.58 | 4.96 | 7.24 | 10.75 |
| 20 dB | GraphSAGE f43 | 3.65 | 7.62 | 4.02 | 4.97 | 7.28 |
| 20 dB | GATv2 f43 | 5.73 | 7.30 | 6.28 | 8.64 | 11.94 |
| 20 dB | PeerGNN fusion | 33.33 | 4.92 | 18.82 | 21.29 | 30.51 |

## EPRIckt24 · 6,058 nút · GPU · eager

| Điều kiện | Mô hình | Top-1 (%) ↑ | BBE (hops) ↓ | p50 (ms) | p95 (ms) ↓ | p99 (ms) ↓ |
|---|---|---:|---:|---:|---:|---:|
| Clean | GGNN f43 | 76.56 | 14.81 | 3.94 | 7.20 | 7.51 |
| Clean | GraphSAGE f43 | 81.77 | 9.10 | 3.58 | 4.62 | 5.85 |
| Clean | GATv2 f43 | 89.06 | 3.15 | 4.43 | 6.48 | 8.04 |
| Clean | PeerGNN fusion | 86.46 | 3.73 | 17.33 | 20.09 | 23.43 |
| 40 dB | GGNN f43 | 79.17 | 12.65 | 5.01 | 7.17 | 7.33 |
| 40 dB | GraphSAGE f43 | 85.42 | 4.99 | 4.15 | 4.84 | 5.33 |
| 40 dB | GATv2 f43 | 83.85 | 7.12 | 5.49 | 8.15 | 8.38 |
| 40 dB | PeerGNN fusion | 83.85 | 5.10 | 22.46 | 29.32 | 31.63 |
| 30 dB | GGNN f43 | 77.08 | 12.42 | 5.03 | 7.21 | 7.55 |
| 30 dB | GraphSAGE f43 | 77.60 | 7.96 | 4.31 | 4.85 | 5.64 |
| 30 dB | GATv2 f43 | 72.40 | 9.84 | 5.53 | 8.05 | 8.22 |
| 30 dB | PeerGNN fusion | 79.69 | 6.12 | 23.73 | 28.21 | 30.86 |
| 20 dB | GGNN f43 | 47.92 | 33.77 | 3.96 | 7.24 | 7.60 |
| 20 dB | GraphSAGE f43 | 41.15 | 36.51 | 3.70 | 4.60 | 4.98 |
| 20 dB | GATv2 f43 | 38.54 | 37.20 | 5.51 | 6.61 | 8.13 |
| 20 dB | PeerGNN fusion | 75.00 | 6.64 | 21.07 | 26.66 | 27.58 |

## DISCOp21 · 75 nút · CPU · eager

| Điều kiện | Mô hình | Top-1 (%) ↑ | BBE (hops) ↓ | p50 (ms) | p95 (ms) ↓ | p99 (ms) ↓ |
|---|---|---:|---:|---:|---:|---:|
| Clean | GGNN f43 | 81.77 | 1.14 | 2.40 | 3.76 | 4.73 |
| Clean | GraphSAGE f43 | 81.77 | 1.15 | 1.86 | 2.39 | 3.95 |
| Clean | GATv2 f43 | 61.98 | 2.31 | 3.37 | 4.33 | 5.49 |
| Clean | PeerGNN fusion | 97.40 | 0.08 | 11.98 | 15.24 | 18.17 |
| 40 dB | GGNN f43 | 15.10 | 6.60 | 2.35 | 3.64 | 4.01 |
| 40 dB | GraphSAGE f43 | 15.10 | 6.71 | 1.86 | 2.43 | 2.86 |
| 40 dB | GATv2 f43 | 19.27 | 6.82 | 3.35 | 4.09 | 5.62 |
| 40 dB | PeerGNN fusion | 60.94 | 2.72 | 13.20 | 15.19 | 19.00 |
| 30 dB | GGNN f43 | 8.85 | 6.74 | 2.37 | 3.64 | 4.45 |
| 30 dB | GraphSAGE f43 | 6.77 | 7.82 | 1.88 | 2.25 | 3.32 |
| 30 dB | GATv2 f43 | 10.42 | 6.77 | 3.40 | 4.05 | 5.03 |
| 30 dB | PeerGNN fusion | 50.52 | 3.69 | 13.49 | 16.90 | 18.99 |
| 20 dB | GGNN f43 | 5.21 | 7.58 | 2.35 | 3.72 | 4.70 |
| 20 dB | GraphSAGE f43 | 3.65 | 7.62 | 1.86 | 2.25 | 2.76 |
| 20 dB | GATv2 f43 | 5.73 | 7.30 | 3.38 | 4.12 | 5.78 |
| 20 dB | PeerGNN fusion | 33.33 | 4.92 | 12.94 | 16.92 | 20.35 |

## EPRIckt24 · 6,058 nút · CPU · eager

| Điều kiện | Mô hình | Top-1 (%) ↑ | BBE (hops) ↓ | p50 (ms) | p95 (ms) ↓ | p99 (ms) ↓ |
|---|---|---:|---:|---:|---:|---:|
| Clean | GGNN f43 | 76.56 | 14.81 | 13.29 | 18.61 | 21.12 |
| Clean | GraphSAGE f43 | 81.77 | 9.10 | 9.96 | 13.01 | 15.01 |
| Clean | GATv2 f43 | 89.06 | 3.15 | 13.45 | 18.35 | 20.82 |
| Clean | PeerGNN fusion | 86.46 | 3.73 | 71.58 | 83.70 | 86.88 |
| 40 dB | GGNN f43 | 79.17 | 12.65 | 12.84 | 18.30 | 20.33 |
| 40 dB | GraphSAGE f43 | 85.42 | 4.99 | 10.00 | 12.47 | 14.48 |
| 40 dB | GATv2 f43 | 83.85 | 7.12 | 13.33 | 18.79 | 20.39 |
| 40 dB | PeerGNN fusion | 83.85 | 5.10 | 72.14 | 83.44 | 87.20 |
| 30 dB | GGNN f43 | 77.08 | 12.42 | 12.90 | 18.04 | 21.22 |
| 30 dB | GraphSAGE f43 | 77.60 | 7.96 | 9.80 | 12.59 | 14.01 |
| 30 dB | GATv2 f43 | 72.40 | 9.84 | 13.24 | 18.66 | 21.47 |
| 30 dB | PeerGNN fusion | 79.69 | 6.12 | 72.12 | 82.45 | 86.06 |
| 20 dB | GGNN f43 | 47.92 | 33.77 | 12.70 | 17.73 | 18.87 |
| 20 dB | GraphSAGE f43 | 41.15 | 36.51 | 9.74 | 12.18 | 14.84 |
| 20 dB | GATv2 f43 | 38.54 | 37.20 | 12.90 | 18.89 | 21.08 |
| 20 dB | PeerGNN fusion | 75.00 | 6.64 | 71.83 | 82.52 | 86.64 |

## Dữ liệu và tái lập

- [Bảng CSV](full/summary.csv)
- [Mẫu đo và dự đoán theo ca](full/samples.csv.gz)
- [Checkpoint, hash, snapshot IDs và chi phí setup](full/metadata.json)
- [Script](../../../scripts/benchmark_peer_baselines.py)

Chạy từ thư mục gốc của workspace với thư mục đầu ra mới.

```powershell
python -B scripts/benchmark_peer_baselines.py --out reports/peer_latency/baseline_comparison/replay
```
