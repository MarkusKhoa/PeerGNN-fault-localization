# PeerGNN no-depth · Chuyển loại sự cố trên EPRI ckt24

A dùng đủ tín hiệu. B che góc dòng và góc áp ở mọi sự kiện. C che góc ở 30% sự kiện huấn luyện và dùng đủ tín hiệu khi đánh giá. Mỗi biến thể dùng hai lớp đồ thị, hard rank và Gaussian augmentation tắt. Bốn feeder nguồn là IEEE123, IEEE34, EPRIckt5 và DISCOp23. Checkpoint được chọn theo validation trên loại lỗi nguồn. Ba seed là 42, 123 và 456. Các ô có dấu ± biểu thị trung bình và độ lệch chuẩn mẫu giữa các seed. Top-k tính bằng %, chênh lệch Top-k tính bằng điểm phần trăm. BBE là sai số của dự đoán đầu tiên theo số cạnh.

## 1. Kết quả chính

| Train → test | Biến thể | Sự kiện | Top-1 | Top-3 | Top-5 | BBE | Δ Top-1 | Δ BBE | Seed tăng | Top-1 lịch sử |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LL → LLG | A | 2928 | 52.20 ± 4.82 | 68.73 ± 0.46 | 72.76 ± 0.70 | 17.76 ± 3.67 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0/3 | 53.18 |
| LL → LLG | B | 2928 | 17.43 ± 7.59 | 35.75 ± 11.31 | 40.07 ± 9.23 | 36.11 ± 2.64 | -34.77 ± 7.84 | 18.34 ± 3.17 | 0/3 | 53.18 |
| LL → LLG | C | 2928 | 42.44 ± 19.00 | 61.48 ± 12.71 | 65.63 ± 10.74 | 23.18 ± 9.78 | -9.76 ± 15.59 | 5.42 ± 7.37 | 1/3 | 53.18 |
| LLL → LLG | A | 2928 | 47.54 ± 3.75 | 54.92 ± 5.03 | 57.91 ± 4.33 | 23.44 ± 0.83 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0/3 | 44.21 |
| LLL → LLG | B | 2928 | 25.65 ± 3.64 | 45.97 ± 6.80 | 50.47 ± 6.18 | 33.50 ± 3.77 | -21.89 ± 5.52 | 10.06 ± 4.50 | 0/3 | 44.21 |
| LLL → LLG | C | 2928 | 47.38 ± 1.95 | 59.30 ± 2.67 | 63.40 ± 2.77 | 21.86 ± 0.86 | -0.16 ± 3.57 | -1.58 ± 1.10 | 1/3 | 44.21 |

Tiêu chí chọn trên từng hướng gồm Δ Top-1 trung bình ≥ 3 điểm phần trăm, ít nhất 2/3 seed tăng và Δ BBE trung bình ≤ 0 hop. Biến thể phải đạt cả ba điều kiện trên cả hai hướng để được huấn luyện xác nhận trên SLG → LLG và LLG → LLL.

## 2. Đối chứng trên cùng feeder bằng checkpoint lịch sử

| Train → test | Tập đánh giá | Sự kiện | Nút lỗi | Top-1 | BBE | Δ Top-1 so với cùng loại | Δ BBE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LL → LL | all_events | 2928 | 748 | 47.11 ± 6.23 | 19.46 ± 3.45 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| LL → LL | common_nodes_equal_weight | 2928 | 748 | 46.15 ± 6.12 | 19.84 ± 3.07 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| LL → LLG | all_events | 2928 | 748 | 53.18 ± 10.65 | 17.83 ± 5.52 | 6.07 ± 7.91 | -1.63 ± 2.89 |
| LL → LLG | common_nodes_equal_weight | 2928 | 748 | 52.38 ± 10.54 | 18.13 ± 5.42 | 6.24 ± 8.06 | -1.71 ± 3.36 |
| LLL → LLG | all_events | 2928 | 748 | 44.21 ± 1.50 | 27.50 ± 2.53 | -39.94 ± 1.69 | 23.21 ± 3.05 |
| LLL → LLG | common_nodes_equal_weight | 2864 | 716 | 43.96 ± 1.57 | 27.75 ± 2.56 | -40.19 ± 1.75 | 23.46 ± 3.09 |
| LLL → LLL | all_events | 1432 | 716 | 84.15 ± 1.64 | 4.29 ± 0.64 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| LLL → LLL | common_nodes_equal_weight | 1432 | 716 | 84.15 ± 1.64 | 4.29 ± 0.64 | 0.00 ± 0.00 | 0.00 ± 0.00 |

all_events tính trung bình theo sự kiện. common_nodes_equal_weight lấy trung bình từng nút, rồi lấy trung bình đều trên các nút lỗi có mặt ở cả hai tập. Checkpoint lịch sử chọn số lớp theo validation. Các chênh lệch A/B/C ở bảng 1 dùng baseline A huấn luyện cùng điều kiện.

## 3. Kết quả theo seed

| Train → test | Biến thể | Seed | Sự kiện fit | Epoch | Top-1 | Top-3 | Top-5 | BBE | Δ Top-1 | Δ BBE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LL → LLG | A | 123 | 3126 | 20 | 56.90 | 68.20 | 72.06 | 14.45 | 0.00 | 0.00 |
| LL → LLG | A | 42 | 3126 | 18 | 52.42 | 68.89 | 72.75 | 17.12 | 0.00 | 0.00 |
| LL → LLG | A | 456 | 3126 | 19 | 47.27 | 69.09 | 73.46 | 21.71 | 0.00 | 0.00 |
| LL → LLG | B | 123 | 3126 | 18 | 23.91 | 38.80 | 42.14 | 33.22 | -32.99 | 18.77 |
| LL → LLG | B | 42 | 3126 | 20 | 9.08 | 23.22 | 29.99 | 38.41 | -43.34 | 21.28 |
| LL → LLG | B | 456 | 3126 | 17 | 19.30 | 45.22 | 48.09 | 36.69 | -27.97 | 14.98 |
| LL → LLG | C | 123 | 3126 | 20 | 64.21 | 74.11 | 76.98 | 11.89 | 7.31 | -2.56 |
| LL → LLG | C | 42 | 3126 | 19 | 29.17 | 48.70 | 55.64 | 29.09 | -23.26 | 11.97 |
| LL → LLG | C | 456 | 3126 | 20 | 33.95 | 61.61 | 64.28 | 28.56 | -13.32 | 6.85 |
| LLL → LLG | A | 123 | 1270 | 10 | 50.65 | 60.14 | 62.36 | 23.11 | 0.00 | 0.00 |
| LLL → LLG | A | 42 | 1270 | 11 | 43.37 | 50.10 | 53.72 | 24.38 | 0.00 | 0.00 |
| LLL → LLG | A | 456 | 1270 | 11 | 48.60 | 54.51 | 57.65 | 22.82 | 0.00 | 0.00 |
| LLL → LLG | B | 123 | 1270 | 14 | 28.21 | 38.29 | 44.02 | 32.65 | -22.44 | 9.54 |
| LLL → LLG | B | 42 | 1270 | 12 | 27.25 | 51.23 | 56.35 | 30.22 | -16.12 | 5.84 |
| LLL → LLG | B | 456 | 1270 | 20 | 21.48 | 48.39 | 51.02 | 37.62 | -27.12 | 14.79 |
| LLL → LLG | C | 123 | 1270 | 15 | 49.42 | 59.19 | 64.11 | 20.89 | -1.23 | -2.22 |
| LLL → LLG | C | 42 | 1270 | 9 | 47.20 | 62.02 | 65.74 | 22.17 | 3.83 | -2.21 |
| LLL → LLG | C | 456 | 1270 | 16 | 45.53 | 56.69 | 60.35 | 22.52 | -3.07 | -0.30 |

## 4. Percentile rank của nút sự cố thật

| Loại lỗi | Tập đánh giá | Sự kiện | Nút lỗi | Đại lượng | Trung bình | P10 | P50 | P90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LL | all_events | 2928 | 748 | voltage_sag | 90.08 | 83.73 | 92.70 | 94.25 |
| LL | all_events | 2928 | 748 | current_rise | 82.13 | 9.34 | 99.99 | 99.99 |
| LL | all_events | 2928 | 748 | sag_minus_max_neighbor | 77.49 | 8.67 | 93.92 | 98.21 |
| LL | all_events | 2928 | 748 | rise_minus_max_neighbor | 78.85 | 5.12 | 98.51 | 99.45 |
| LL | common_nodes_equal_weight | 2864 | 716 | voltage_sag | 89.86 | 83.62 | 93.38 | 93.62 |
| LL | common_nodes_equal_weight | 2864 | 716 | current_rise | 82.36 | 8.35 | 99.99 | 99.99 |
| LL | common_nodes_equal_weight | 2864 | 716 | sag_minus_max_neighbor | 77.04 | 50.01 | 93.32 | 95.98 |
| LL | common_nodes_equal_weight | 2864 | 716 | rise_minus_max_neighbor | 79.26 | 4.60 | 98.55 | 99.50 |
| LLG | all_events | 2928 | 748 | voltage_sag | 92.02 | 87.48 | 94.00 | 96.00 |
| LLG | all_events | 2928 | 748 | current_rise | 76.51 | 2.84 | 99.98 | 99.99 |
| LLG | all_events | 2928 | 748 | sag_minus_max_neighbor | 79.17 | 6.94 | 94.16 | 96.57 |
| LLG | all_events | 2928 | 748 | rise_minus_max_neighbor | 71.44 | 2.19 | 95.02 | 98.74 |
| LLG | common_nodes_equal_weight | 2864 | 716 | voltage_sag | 91.88 | 87.80 | 94.90 | 95.08 |
| LLG | common_nodes_equal_weight | 2864 | 716 | current_rise | 76.44 | 2.80 | 99.98 | 99.99 |
| LLG | common_nodes_equal_weight | 2864 | 716 | sag_minus_max_neighbor | 78.89 | 49.79 | 93.97 | 95.51 |
| LLG | common_nodes_equal_weight | 2864 | 716 | rise_minus_max_neighbor | 71.48 | 2.12 | 95.04 | 98.76 |
| LLL | all_events | 1432 | 716 | voltage_sag | 90.91 | 87.18 | 93.92 | 94.11 |
| LLL | all_events | 1432 | 716 | current_rise | 76.45 | 2.73 | 99.98 | 99.99 |
| LLL | all_events | 1432 | 716 | sag_minus_max_neighbor | 72.50 | 5.41 | 94.58 | 95.83 |
| LLL | all_events | 1432 | 716 | rise_minus_max_neighbor | 71.48 | 2.11 | 95.14 | 98.74 |
| LLL | common_nodes_equal_weight | 1432 | 716 | voltage_sag | 90.91 | 87.18 | 93.91 | 94.11 |
| LLL | common_nodes_equal_weight | 1432 | 716 | current_rise | 76.45 | 2.74 | 99.98 | 99.99 |
| LLL | common_nodes_equal_weight | 1432 | 716 | sag_minus_max_neighbor | 72.50 | 5.41 | 94.58 | 95.83 |
| LLL | common_nodes_equal_weight | 1432 | 716 | rise_minus_max_neighbor | 71.48 | 2.15 | 95.09 | 98.75 |

Không có biến thể đạt tiêu chí chung trên cả hai hướng. Bảng 4 dùng midrank trong mỗi sự kiện trên đặc trưng đã chuẩn hóa của bộ dữ liệu. Tập nút chung ở bảng này là giao của cả ba loại lỗi. Với tập này, các phân vị được tính trên giá trị trung bình từng nút.

## 5. Tham chiếu nghiên cứu nhiễu SLG → SLG

| Feeder | Rank và huấn luyện | Sự kiện | Clean | 40 dB | 30 dB | 20 dB |
| --- | --- | --- | --- | --- | --- | --- |
| DISCOp21 | Deadband, clean train | 1340 | 87.61 ± 0.49 | 28.87 ± 4.43 | 15.18 ± 5.81 | 10.91 ± 2.46 |
| DISCOp21 | Deadband, noise train | 1340 | 92.74 ± 2.36 | 58.61 ± 2.10 | 46.80 ± 3.29 | 30.12 ± 5.67 |
| DISCOp21 | Hard rank, clean train | 1340 | 79.98 ± 12.35 | 28.03 ± 1.54 | 19.55 ± 1.61 | 17.45 ± 1.61 |
| DISCOp21 | Hard rank, noise train | 1340 | 94.78 ± 1.29 | 59.49 ± 4.47 | 46.32 ± 5.21 | 31.72 ± 3.52 |
| EPRIckt24 | Deadband, clean train | 15044 | 74.87 ± 15.71 | 31.96 ± 3.59 | 25.98 ± 3.90 | 11.51 ± 4.75 |
| EPRIckt24 | Deadband, noise train | 15044 | 83.21 ± 4.90 | 52.29 ± 5.94 | 38.98 ± 4.23 | 25.86 ± 4.60 |
| EPRIckt24 | Hard rank, clean train | 15044 | 77.06 ± 15.38 | 34.04 ± 1.90 | 24.48 ± 3.67 | 12.16 ± 5.99 |
| EPRIckt24 | Hard rank, noise train | 15044 | 74.70 ± 13.97 | 53.60 ± 15.96 | 45.32 ± 13.08 | 28.44 ± 2.42 |

Bảng 5 dùng lại nghiên cứu peergnn-full, với ba seed huấn luyện và ba lần sinh nhiễu ở mỗi SNR. Tất cả bảng CSV, gồm chênh lệch ghép cặp và kết quả theo seed, nằm trong thư mục tables.
