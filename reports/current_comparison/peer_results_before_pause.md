# Kết quả hiện có trước khi tạm dừng

Cập nhật 2026-11-30T13:56-05:00, giờ New York.

Bảng đích dùng trung bình ba seed 42/123/456. Clean dùng toàn tập. Gaussian dùng cùng cohort 1.024 ca và draw 2026. Sáu metric là Top‑1/3/5, F1 weighted, BBE norm và WBE norm. Đối chứng mỗi ô là model ngoài họ PeerGNN mạnh nhất có đủ ba seed trên cùng cohort.

Các biến thể fusion được thiết kế sau khi xem lỗi đích. Kết quả này thuộc giai đoạn phát triển. Mỗi hàng giữ nguyên cấu hình trên cả bốn điều kiện. Lượt thiếu seed chưa được tổng hợp.

Số ô dẫn đầu mô tả trung bình ba seed trên cohort đã cố định. Chưa có khoảng tin cậy ghép cặp theo vị trí fault, kiểm định đồng thời cho nhiều metric hoặc kiểm tra biến thiên qua nhiều draw nhiễu trong lượt chấm này. Row 4/5 và 6 cùng test EPRIckt24. F1 được tính lại từ toàn bộ dự đoán của cohort. Ensemble ba expert và augmentation của Peer cũng khác ngân sách các baseline đơn lịch sử, vì vậy các bảng này đo hiệu năng pipeline hiện có.

## Số metric dẫn đầu

| Row | Cấu hình | Clean | 40 dB | 30 dB | 20 dB | Tổng |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Adjusted | 6/6 | 5/6 | 5/6 | 6/6 | 22/24 |
| 2 | Fusion theo nhiễu | 6/6 | 5/6 | 6/6 | 6/6 | 23/24 |
| 2 | Gate đồng thuận | 6/6 | 5/6 | 6/6 | 6/6 | 23/24 |
| 2 | Gate + hop | 6/6 | 5/6 | 6/6 | 6/6 | 23/24 |
| 2 | Fusion · checkpoint SLG dùng chung | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 3 | Adjusted | 3/6 | 6/6 | 6/6 | 6/6 | 21/24 |
| 3 | Fusion theo nhiễu | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 3 | Gate đồng thuận | 4/6 | 6/6 | 6/6 | 6/6 | 22/24 |
| 4/5 | Adjusted | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 4/5 | Fusion · checkpoint SLG dùng chung | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 6 | Adjusted | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 6 | Fusion · checkpoint SLG dùng chung | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 7 | Adjusted | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 7 | Fusion theo nhiễu | 6/6 | 2/6 | 6/6 | 6/6 | 20/24 |
| 8 | Adjusted | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 8 | Fusion theo nhiễu | 4/6 | 6/6 | 6/6 | 6/6 | 22/24 |
| 8 | Gate đồng thuận | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| 9 | Adjusted | 0/6 | 0/6 | 5/6 | 6/6 | 11/24 |
| 9 | Fusion theo nhiễu | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |

## Đủ sáu metric của các lượt đã hoàn tất

Top‑k và F1 dùng %. BBE/WBE chuẩn hóa theo đường kính feeder, chiều thấp tốt hơn.

| Row | Cấu hình | Điều kiện | N | Top‑1 | Top‑3 | Top‑5 | F1 | BBE norm ↓ | WBE norm ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Adjusted | Clean | 1340 | 94.35 | 96.52 | 97.19 | 93.16 | 0.01481 | 0.02101 |
| 2 | Adjusted | 40 dB | 1024 | 50.98 | 67.84 | 74.41 | 48.37 | 0.20132 | 0.20964 |
| 2 | Adjusted | 30 dB | 1024 | 41.73 | 54.95 | 61.46 | 41.21 | 0.24028 | 0.25045 |
| 2 | Adjusted | 20 dB | 1024 | 29.72 | 41.02 | 47.17 | 28.28 | 0.29725 | 0.30316 |
| 2 | Fusion theo nhiễu | Clean | 1340 | 98.08 | 100.00 | 100.00 | 97.47 | 0.00353 | 0.00637 |
| 2 | Fusion theo nhiễu | 40 dB | 1024 | 51.37 | 69.50 | 75.94 | 48.81 | 0.19990 | 0.20820 |
| 2 | Fusion theo nhiễu | 30 dB | 1024 | 44.24 | 58.56 | 64.16 | 43.22 | 0.22847 | 0.24037 |
| 2 | Fusion theo nhiễu | 20 dB | 1024 | 31.28 | 42.22 | 48.76 | 29.78 | 0.29043 | 0.29655 |
| 2 | Gate đồng thuận | Clean | 1340 | 97.34 | 99.50 | 99.50 | 96.70 | 0.00683 | 0.00795 |
| 2 | Gate đồng thuận | 40 dB | 1024 | 52.67 | 69.40 | 75.59 | 50.03 | 0.19352 | 0.20239 |
| 2 | Gate đồng thuận | 30 dB | 1024 | 42.68 | 56.54 | 62.57 | 42.12 | 0.23542 | 0.24534 |
| 2 | Gate đồng thuận | 20 dB | 1024 | 30.44 | 41.70 | 47.56 | 28.87 | 0.29443 | 0.30032 |
| 2 | Gate + hop | Clean | 1340 | 97.34 | 99.50 | 99.50 | 96.70 | 0.00683 | 0.00748 |
| 2 | Gate + hop | 40 dB | 1024 | 52.64 | 69.47 | 75.68 | 49.99 | 0.19403 | 0.19990 |
| 2 | Gate + hop | 30 dB | 1024 | 42.61 | 56.54 | 62.40 | 42.04 | 0.23385 | 0.24218 |
| 2 | Gate + hop | 20 dB | 1024 | 30.47 | 41.63 | 47.66 | 28.86 | 0.29429 | 0.29820 |
| 2 | Fusion · checkpoint SLG dùng chung | Clean | 1340 | 98.76 | 100.00 | 100.00 | 98.22 | 0.00187 | 0.00688 |
| 2 | Fusion · checkpoint SLG dùng chung | 40 dB | 1024 | 53.19 | 70.15 | 76.73 | 50.74 | 0.19183 | 0.20234 |
| 2 | Fusion · checkpoint SLG dùng chung | 30 dB | 1024 | 44.53 | 58.59 | 64.29 | 43.62 | 0.22749 | 0.23971 |
| 2 | Fusion · checkpoint SLG dùng chung | 20 dB | 1024 | 31.28 | 42.29 | 48.73 | 29.81 | 0.29077 | 0.29661 |
| 3 | Adjusted | Clean | 1340 | 93.53 | 98.21 | 99.00 | 92.56 | 0.01905 | 0.02414 |
| 3 | Adjusted | 40 dB | 1024 | 50.33 | 64.58 | 70.61 | 48.76 | 0.20622 | 0.21284 |
| 3 | Adjusted | 30 dB | 1024 | 43.52 | 53.55 | 58.95 | 43.92 | 0.23859 | 0.24695 |
| 3 | Adjusted | 20 dB | 1024 | 30.44 | 42.35 | 47.27 | 28.85 | 0.29207 | 0.29461 |
| 3 | Fusion theo nhiễu | Clean | 1340 | 97.89 | 100.00 | 100.00 | 97.25 | 0.00386 | 0.00636 |
| 3 | Fusion theo nhiễu | 40 dB | 1024 | 53.71 | 70.96 | 76.66 | 51.78 | 0.19305 | 0.20032 |
| 3 | Fusion theo nhiễu | 30 dB | 1024 | 46.00 | 58.37 | 63.90 | 46.08 | 0.23009 | 0.23699 |
| 3 | Fusion theo nhiễu | 20 dB | 1024 | 32.23 | 42.90 | 47.98 | 30.53 | 0.28519 | 0.28875 |
| 3 | Gate đồng thuận | Clean | 1340 | 97.26 | 99.38 | 99.50 | 96.59 | 0.00535 | 0.00847 |
| 3 | Gate đồng thuận | 40 dB | 1024 | 53.16 | 68.16 | 73.70 | 51.33 | 0.19738 | 0.20329 |
| 3 | Gate đồng thuận | 30 dB | 1024 | 44.63 | 55.40 | 60.29 | 45.00 | 0.23786 | 0.24218 |
| 3 | Gate đồng thuận | 20 dB | 1024 | 31.38 | 42.68 | 47.59 | 29.62 | 0.28848 | 0.29149 |
| 4/5 | Adjusted | Clean | 15044 | 89.63 | 92.37 | 93.60 | 88.80 | 0.01778 | 0.02378 |
| 4/5 | Adjusted | 40 dB | 1024 | 86.56 | 89.94 | 91.57 | 85.97 | 0.02644 | 0.03672 |
| 4/5 | Adjusted | 30 dB | 1024 | 72.72 | 82.06 | 84.51 | 71.92 | 0.07721 | 0.09808 |
| 4/5 | Adjusted | 20 dB | 1024 | 42.74 | 54.10 | 57.26 | 41.58 | 0.19753 | 0.20207 |
| 4/5 | Fusion · checkpoint SLG dùng chung | Clean | 15044 | 90.64 | 93.52 | 94.64 | 90.00 | 0.01624 | 0.02067 |
| 4/5 | Fusion · checkpoint SLG dùng chung | 40 dB | 1024 | 67.61 | 79.43 | 83.27 | 66.90 | 0.09566 | 0.10532 |
| 4/5 | Fusion · checkpoint SLG dùng chung | 30 dB | 1024 | 61.88 | 70.67 | 73.86 | 61.06 | 0.12073 | 0.12883 |
| 4/5 | Fusion · checkpoint SLG dùng chung | 20 dB | 1024 | 43.59 | 53.87 | 57.06 | 42.42 | 0.19247 | 0.19776 |
| 6 | Adjusted | Clean | 2928 | 72.56 | 81.36 | 84.13 | 70.86 | 0.04520 | 0.05654 |
| 6 | Adjusted | 40 dB | 1024 | 71.94 | 80.76 | 83.72 | 69.96 | 0.04813 | 0.05968 |
| 6 | Adjusted | 30 dB | 1024 | 68.46 | 79.00 | 82.26 | 66.53 | 0.05901 | 0.06960 |
| 6 | Adjusted | 20 dB | 1024 | 54.92 | 69.66 | 73.93 | 54.59 | 0.10019 | 0.11172 |
| 6 | Fusion · checkpoint SLG dùng chung | Clean | 2928 | 76.15 | 83.22 | 86.66 | 74.88 | 0.03886 | 0.04607 |
| 6 | Fusion · checkpoint SLG dùng chung | 40 dB | 1024 | 70.12 | 79.52 | 83.63 | 68.98 | 0.05472 | 0.06178 |
| 6 | Fusion · checkpoint SLG dùng chung | 30 dB | 1024 | 68.33 | 79.26 | 83.11 | 66.48 | 0.05962 | 0.06735 |
| 6 | Fusion · checkpoint SLG dùng chung | 20 dB | 1024 | 56.97 | 71.55 | 75.20 | 56.25 | 0.09334 | 0.10341 |
| 7 | Adjusted | Clean | 2928 | 65.56 | 77.89 | 80.75 | 64.47 | 0.07446 | 0.08349 |
| 7 | Adjusted | 40 dB | 1024 | 64.65 | 77.54 | 80.79 | 62.68 | 0.07996 | 0.08940 |
| 7 | Adjusted | 30 dB | 1024 | 63.61 | 76.73 | 79.85 | 61.71 | 0.08228 | 0.09073 |
| 7 | Adjusted | 20 dB | 1024 | 56.58 | 70.54 | 75.07 | 55.26 | 0.10298 | 0.11398 |
| 7 | Fusion theo nhiễu | Clean | 2928 | 65.73 | 76.16 | 79.02 | 66.98 | 0.07082 | 0.08204 |
| 7 | Fusion theo nhiễu | 40 dB | 1024 | 58.76 | 76.27 | 80.96 | 58.19 | 0.10054 | 0.11973 |
| 7 | Fusion theo nhiễu | 30 dB | 1024 | 59.90 | 77.70 | 81.41 | 58.76 | 0.09520 | 0.10580 |
| 7 | Fusion theo nhiễu | 20 dB | 1024 | 54.56 | 70.61 | 75.65 | 53.53 | 0.10723 | 0.12034 |
| 8 | Adjusted | Clean | 2928 | 60.55 | 72.50 | 76.46 | 63.08 | 0.09621 | 0.11395 |
| 8 | Adjusted | 40 dB | 1024 | 59.83 | 70.93 | 75.20 | 60.90 | 0.09749 | 0.11953 |
| 8 | Adjusted | 30 dB | 1024 | 52.12 | 64.26 | 68.20 | 54.30 | 0.12910 | 0.14482 |
| 8 | Adjusted | 20 dB | 1024 | 37.37 | 50.20 | 55.47 | 39.93 | 0.18780 | 0.19681 |
| 8 | Fusion theo nhiễu | Clean | 2928 | 58.60 | 72.70 | 76.51 | 61.48 | 0.09715 | 0.16916 |
| 8 | Fusion theo nhiễu | 40 dB | 1024 | 58.66 | 71.78 | 75.85 | 59.29 | 0.09917 | 0.16109 |
| 8 | Fusion theo nhiễu | 30 dB | 1024 | 53.55 | 64.55 | 68.91 | 55.17 | 0.12258 | 0.15360 |
| 8 | Fusion theo nhiễu | 20 dB | 1024 | 38.09 | 50.13 | 55.66 | 40.71 | 0.18492 | 0.19337 |
| 8 | Gate đồng thuận | Clean | 2928 | 62.90 | 73.51 | 77.47 | 65.72 | 0.09139 | 0.11242 |
| 8 | Gate đồng thuận | 40 dB | 1024 | 61.23 | 72.23 | 75.91 | 62.53 | 0.09509 | 0.12018 |
| 8 | Gate đồng thuận | 30 dB | 1024 | 53.52 | 65.01 | 68.62 | 55.69 | 0.12634 | 0.14373 |
| 8 | Gate đồng thuận | 20 dB | 1024 | 37.70 | 50.36 | 55.63 | 40.37 | 0.18676 | 0.19339 |
| 9 | Adjusted | Clean | 1432 | 73.67 | 84.19 | 89.50 | 70.43 | 0.04317 | 0.05002 |
| 9 | Adjusted | 40 dB | 1024 | 73.44 | 83.98 | 88.90 | 70.56 | 0.04344 | 0.04927 |
| 9 | Adjusted | 30 dB | 1024 | 74.06 | 83.72 | 88.31 | 71.30 | 0.04209 | 0.04886 |
| 9 | Adjusted | 20 dB | 1024 | 66.76 | 79.23 | 83.63 | 63.88 | 0.05983 | 0.06521 |
| 9 | Fusion theo nhiễu | Clean | 1432 | 82.98 | 89.11 | 92.71 | 80.46 | 0.02739 | 0.03572 |
| 9 | Fusion theo nhiễu | 40 dB | 1024 | 80.14 | 86.75 | 91.15 | 78.05 | 0.03140 | 0.03806 |
| 9 | Fusion theo nhiễu | 30 dB | 1024 | 76.79 | 85.06 | 89.45 | 75.09 | 0.03670 | 0.04213 |
| 9 | Fusion theo nhiễu | 20 dB | 1024 | 67.22 | 79.17 | 83.89 | 64.65 | 0.05824 | 0.06298 |

## Validation chỉ dùng nguồn

Mỗi pool giữ ngoài lần lượt bốn feeder, fit lại ba expert cho ba seed. Lấy trung bình ngang nhau cho feeder, điều kiện và metric. Các cột cải thiện dưới đây đối chiếu với adjusted.

| Pool | Ca mỗi seed | Cấu hình đứng đầu | Hạng | Fusion hơn adjusted | Gate hơn adjusted | Gate + hop hơn adjusted |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| LL | 3908 | Gate + hop | 2.007 | 20/24 | 24/24 | 24/24 |
| LLL | 1588 | Fusion theo nhiễu | 1.700 | 24/24 | 24/24 | 24/24 |
| LLG | 3908 | Fusion theo nhiễu | 1.920 | 23/24 | 24/24 | 24/24 |

Hai bản gate đều cải thiện 72/72 ô so với adjusted trên ba pool đã hoàn tất. Lựa chọn đứng đầu khác nhau giữa các pool. Các baseline ngoài họ được đối chiếu ở bảng đích.

## Phạm vi kiến trúc và phần còn thiếu

Fusion kết hợp ba expert PeerGNN đã train riêng. Trọng số phụ thuộc nhiễu quan sát, tùy biến thể có thêm đồng thuận hoặc phạt hop. Backbone tiếp tục dùng numeric embedding, FiLM theo loại thiết bị, attention có feature cạnh và context feeder. Attention phát triển từ GATv2, còn baseline f43 cũng dùng cùng 43 feature tương đối. Hiệu năng tăng chưa chứng minh kiến trúc hoàn toàn mới. Ensemble và mixture of experts có tiền lệ nghiên cứu. [Deep Ensembles](https://arxiv.org/abs/1612.01474) · [Sparsely-Gated Mixture of Experts](https://arxiv.org/abs/1701.06538)

Để quy mức tăng cho thiết kế fusion, cần ensemble đối chứng cùng số backbone và ngân sách, phép trộn cố định và ablation nhiễu, đồng thuận, hop.

- Validation nguồn SLG row 2–3 đã dừng theo yêu cầu người dùng. Chọn chung trên đủ năm pool chưa hoàn tất.
- Refit periodic clean SLG dùng chung đã lưu đủ seed 42/123/456, kiểm tra hash và nạp lại thành công. Hai expert Gaussian cũng dùng chung đúng trọng số theo seed.
- Fusion lịch sử dùng periodic clean fit riêng theo row. Các hàng ghi checkpoint SLG dùng chung là lượt chấm mới. Row 2, 4/5 và 6 dùng cùng bộ ba checkpoint theo seed.
- Gate mới có seed 42 trên đích row 7 và 9. Gate + hop mới đủ ba seed trên đích row 2.
- Hiện chưa có tập xác nhận độc lập.

[CSV từng metric và đối chứng](../peer_noise_transfer/expert_fusion/external_comparison.csv) · [CSV lượt dùng chung checkpoint SLG](../peer_noise_transfer/expert_fusion_shared_source/external_comparison.csv) · [Protocol nguồn](../peer_noise_transfer/source_feeder_cv/protocol.md) · [Yêu cầu tạm dừng](../peer_noise_transfer/source_feeder_cv/pause_after_two_milestones.md)
