# PeerGNN trong bài toán định vị sự cố trên lưới điện phân phối

## Kiến trúc và kết quả chính

PeerGNN bổ sung cho quá trình truyền thông điệp cục bộ hai nguồn thông tin: đặc trưng cạnh tính từ độ tương phản điện và bản tổng hợp trạng thái ẩn trên toàn xuất tuyến (feeder). Báo cáo đối chiếu mô hình với GraphSAGE-mean, GATv2 và GGNN trên bộ chuẩn mô phỏng của Chen và cộng sự [1, 2]. Trên các tập kiểm thử đầy đủ của EPRIckt24 không thêm nhiễu, PeerGNN no-depth dẫn đầu cả sáu chỉ số khi chuyển SLG → LLG. GraphSAGE dẫn cả sáu khi chuyển LL → LLG. Ở chiều LLL → LLG, GATv2 dẫn năm chỉ số và GraphSAGE có sai số kỳ vọng theo số cạnh thấp nhất.

| Mô hình | Thông tin nút và cấu trúc | Truyền thông điệp | Ngữ cảnh xuất tuyến trong quá trình truyền |
| --- | --- | --- | --- |
| **GraphSAGE-mean f43** | 43 đặc trưng chung và ma trận kề | Lấy trung bình toàn bộ nút kề và chiếu riêng trạng thái nút nhận. Các lớp xếp chồng dùng ReLU và dropout. | Ngữ cảnh đi vào qua các đặc trưng tính trước và các lớp cập nhật láng giềng. |
| **GATv2 f43** | 43 đặc trưng chung và ma trận kề có cạnh tự nối | Attention động trên cặp nút, với đầu ra các đầu attention được ghép lại. Baseline này dùng thông tin ở hai nút đầu mút để tính hệ số attention. | Ngữ cảnh đi vào qua các đặc trưng tính trước và các lớp attention. |
| **GGNN f43** | 43 đặc trưng chung, phép chiếu tuyến tính và ma trận kề | Hai tổng thông điệp đến và đi được ghép lại để cập nhật từng nút qua một ô GRU dùng chung ở mọi bước. Hai tổng trùng nhau trên ma trận kề đối xứng dùng trong nghiên cứu này. | Các bước lặp mở rộng vùng láng giềng được dùng để cập nhật mỗi nút. |
| **PeerGNN no-depth** | 43 đặc trưng chung, mã hóa tuần hoàn học được, embedding loại thiết bị và khối dư điều kiện hóa theo loại nút | Đặc trưng cạnh tham gia vào cả tính điểm attention và nội dung thông điệp. Đầu vào cạnh gồm tám sai khác độ tương phản điện, tám sai khác thứ hạng và một dấu cha–con, được chiếu từ 17 lên 32 chiều. | Mỗi lớp chiếu vector ghép từ trung bình và cực đại của trạng thái ẩn đã chuẩn hóa trên toàn xuất tuyến, rồi cộng kết quả vào từng nút. |

![Bốn kiến trúc nhận cùng 43 đặc trưng và tính điểm cho từng vị trí sự cố ứng viên](figures/fig1_architecture_vi.png)

**Hình 1.** Sơ đồ các phép toán thực tế. Mỗi mô hình sinh một logit trên mỗi nút để xếp hạng vị trí trong từng ca. PeerGNN no-depth tắt embedding khoảng cách tuyệt đối và giữ hướng cạnh tính từ số bậc tìm kiếm theo chiều rộng tính từ nút nguồn. Các baseline f43 và PeerGNN gọi chung hàm tạo đặc trưng tất định. Thứ hạng, chuẩn hóa theo cực đại và chuẩn hóa trong nhóm cùng loại thiết bị đưa thông tin của phép đo trên toàn xuất tuyến vào đầu vào nút. [PDF vector](figures/fig1_architecture_vi.pdf) · [Mã đặc trưng](../../models/baselines/features.py) · [Mã PeerGNN](../../models/proposed/contrast_gnn.py) · [Mã GGNN](../../models/baselines/ggnn.py)

## Kết quả so sánh và độ biến thiên qua seed

![Biến thể dẫn đầu ở mười một kịch bản không thêm nhiễu và sáu chỉ số định vị](figures/fig2_clean_rankings_vi.png)

**Hình 2.** Biến thể có điểm trung bình quan sát tốt nhất trong từng kịch bản và chỉ số. R2 và R3 lần lượt dùng bốn và năm xuất tuyến để huấn luyện. Hình ghi số ca của từng tập kiểm thử. Dấu sao ghi trường hợp đồng hạng Top‑5 ở R3 giữa PeerGNN batch256 epoch60, PeerGNN scale augmentation và `contrast_gnn_bs256`. Mỗi hàng phản ánh tập biến thể đã được đánh giá trong kịch bản đó. [PDF vector](figures/fig2_clean_rankings_vi.pdf) · [Giá trị dẫn đầu và nguồn](clean_metric_leaders.csv) · [Bảng so sánh đầy đủ](../current_comparison/peer_comprehensive.md)

| Chuyển loại sự cố trên EPRIckt24, không thêm nhiễu | Chỉ số | Biến thể PeerGNN, trung bình ± SD | Baseline tốt nhất theo chỉ số, trung bình ± SD | Số seed PeerGNN tốt hơn |
| --- | --- | --- | --- | ---: |
| SLG → LLG | Top‑1 ↑ | No-depth, **70,45 ± 5,43%** | GraphSAGE f43, 61,25 ± 7,11% | 3/3 |
| LL → LLG | Top‑1 ↑ | + Depth, 58,20 ± 1,19% | GraphSAGE f43, **64,65 ± 4,52%** | 0/3 |
| LLL → LLG | Top‑1 ↑ | Fixed2, 47,54 ± 3,75% | GATv2 f43, **56,17 ± 7,84%** | 1/3 |
| LLL → LLG | WBE ↓ | Angle dropout, 23,48 ± 0,64 hop | GraphSAGE f43, **23,25 ± 0,81 hop** | 2/3 |

Mỗi hàng có 2.928 ca kiểm thử trên mỗi seed. Biến thể PeerGNN trong bảng được chọn hồi cứu theo chỉ số ghi ở từng hàng. Số seed so trực tiếp hai biến thể được nêu. Một họ mô hình có thể dẫn nhiều cột trong Hình 2 nhờ nhiều biến thể khác nhau. [Điểm từng seed đã lưu](../current_comparison/all_by_seed.csv) · [Kết quả chuyển loại sự cố bổ sung](../current_comparison/peer_cross_fault_clean_by_seed.csv)

![Điểm ghép theo seed và chênh lệch PeerGNN trừ GraphSAGE trong ba phép so sánh trên EPRIckt24](figures/fig3_paired_seeds_vi.png)

**Hình 3.** Các điểm nối bằng đường thẳng dùng cùng nhãn seed và cùng tập ca. Hình thoi và thanh sai số biểu diễn trung bình và độ lệch chuẩn mẫu qua seed 42, 123 và 456. Hàng dưới biểu diễn PeerGNN trừ GraphSAGE f43. Chênh lệch dương có lợi cho PeerGNN ở Top‑1. Chênh lệch âm có lợi cho PeerGNN ở WBE. Ô B dùng PeerGNN no-depth huấn luyện với nhiễu Gaussian trong nghiên cứu đối chứng chuyển sang LL, được lưu dưới tên `PeerGNN`. Mỗi ô dùng 2.928 ca không thêm nhiễu của loại sự cố tương ứng trên EPRIckt24. Các ô có thang trục riêng. [PDF vector](figures/fig3_paired_seeds_vi.pdf) · [Điểm ghép theo seed và nguồn](paired_seed_values.csv) · [Nghiên cứu đối chứng chuyển sang LL](../ll_backbone_compare/full-20261127T024554Z/results.md)

Chênh lệch Top‑1 trung bình ở ô A và B lần lượt là +9,20 và −9,70 điểm phần trăm. Cả ba cặp seed trong mỗi ô đều cho chênh lệch cùng dấu. Ở ô C, các dải độ lệch chuẩn chồng lấn và chênh lệch theo seed lần lượt là +0,880, −0,002 và −0,177 hop. Seed đầu tiên khiến WBE trung bình của PeerGNN cao hơn trong phép so sánh này. Các dải mô tả biến thiên giữa các lượt huấn luyện trên tập kiểm thử cố định. Muốn suy luận bất định giữa các vị trí sự cố hoặc xuất tuyến, cần lấy mẫu hoặc tái lấy mẫu ở cấp tương ứng.

## Kiểm định triển khai baseline

**GraphSAGE-mean và GATv2 là hai bản triển khai phù hợp cho bài toán định vị nút trên bộ chuẩn này.** Với PyTorch Geometric 2.8.1, GraphSAGE dùng `SAGEConv` để lấy trung bình toàn bộ láng giềng và chiếu riêng nút trung tâm ở mỗi lớp. Phiên bản này lược bỏ bước lấy mẫu láng giềng và chuẩn hóa L2 theo lớp trong phương pháp gốc [3]. Baseline attention khởi tạo `GATv2Conv` với attention động đa đầu, ghép đầu ra và thêm cạnh tự nối. Lớp hoạt động với `edge_dim=None` [4]. Dùng tên **GATv2** trong phần Phương pháp. Nhãn `GAT f43` trong kết quả lưu trữ trỏ đến triển khai này. Bài GAT gốc trình bày nguồn gốc kiến trúc [5]. [Mã GraphSAGE](../../models/baselines/sage.py) · [Mã GATv2](../../models/baselines/gat.py) · [Mã khởi tạo baseline](../../models/baselines/factory.py)

| Hạng mục | Kết quả kiểm định |
| --- | --- |
| Phép toán và cách ghép batch | Tính trực tiếp phép trung bình láng giềng cộng phép chiếu nút trung tâm, và attention GATv2 hai đầu có cạnh tự nối, cho cùng kết quả với phép chấm theo batch trên đồ thị nhỏ. Batch cùng xuất tuyến dịch chỉ số để các bản sao đồ thị của từng ca tách rời. Lớp GATv2 thêm cạnh tự nối sau bước dựng đồ thị vô hướng chung. |
| Dữ liệu và nhãn đích | Các baseline f43 dùng chung phép biến đổi đặc trưng nút phi tham số với PeerGNN và sinh logit theo đúng chỉ số nút trong bộ dữ liệu. Mô hình tối ưu cross-entropy trên các nút ứng viên. Các run chuyển loại đã kiểm tra chọn checkpoint từ tập xác thực trên xuất tuyến nguồn và đánh giá trên xuất tuyến giữ lại. Giao thức train LLL lọc các ca LLL của EPRIckt5 trùng chính xác với ca LLG. |
| Test hồi quy và chấm lại checkpoint | Cả 33 test về đặc trưng, batch, đồ thị và đánh giá đều qua. Hai backbone được chấm lại ở ba seed cho mỗi chiều SLG → LL, LL → LLG và LLL → LLG. Các kiểm tra bao phủ 3.518 ca LL trên EPRIckt24 và DISCOp21, cùng 2.928 ca LLG trên EPRIckt24. Top‑k khớp với kết quả đối chứng hoặc kết quả lưu trữ của các tập đã kiểm tra. |
| Khả năng tái lập điểm | Với GATv2 ở LL → LLG, seed 123, hai logit gần bằng nhau ở ca 533 dẫn đến hai lượt GPU chọn nút 970 và 1290. Cả hai đều sai so với nút đích 1047, cách đích lần lượt 55 và 20 hop. BBE trong bảng tổng hợp là 10,38046 hop, còn khi tổng hợp CSV từng ca là 10,36851 hop. Ở seed 42, một ca đổi nút dự đoán và giữ nguyên sai số hop. Xếp hạng dùng bảng tổng hợp lịch sử. Những sai khác phát hiện được giữ nguyên Top‑k và thứ hạng liên quan. |

Phạm vi kiểm định gồm các phép toán đã triển khai và các cấu hình, checkpoint đã đối chiếu. Tra nguồn từng run để xác định số lớp, chế độ tăng cường dữ liệu và tập dùng để fit. Dữ liệu và cách chấm chung tạo cơ sở cho so sánh trên benchmark. Để quy chênh lệch cho riêng một thành phần kiến trúc, cần kiểm soát cả cấu hình huấn luyện, số tham số và ngân sách tinh chỉnh. [Giao thức dữ liệu và đồ thị](../../configs/protocol.yaml) · [Lớp dữ liệu huấn luyện](../../training/dataset.py) · [Mã đánh giá](../../training/loop.py) · [Bảng tổng hợp seed 123](../step04_train/20261112T042649Z/b3_chen_gat_f43_row7/seed_123/summary.json) · [Bảng từng ca của seed 123](../step04_train/20261112T042649Z/b3_chen_gat_f43_row7/seed_123/tables/per_scenario.csv)

## Phạm vi trích dẫn các nghiên cứu trước

Có thể trích dẫn Hamilton và cộng sự [3] cùng Brody và cộng sự [4] trong phần Phương pháp khi mô tả hai backbone đã điều chỉnh cho bài toán này. Li và cộng sự [6] là nguồn của cơ chế truyền thông điệp có cổng. De Freitas và Coelho [7] là tiền lệ ứng dụng vào định vị sự cố và có đánh giá trên xuất tuyến chưa thấy. Simonovsky và Komodakis [8] cung cấp tiền lệ cho toán tử đồ thị điều kiện hóa theo cạnh. Đóng góp được đánh giá ở đây là cách kết hợp cụ thể giữa đặc trưng, toán tử và ngữ cảnh trên bộ chuẩn này.

| Nghiên cứu | Backbone và đầu vào đo lường | Đích dự đoán và thiết lập đánh giá | Vai trò trích dẫn |
| --- | --- | --- | --- |
| Fan và cộng sự (2024) [9] | VGAE–GraphSAGE dùng đặc trưng điện từ mô phỏng OpenDSS | Đường dây sự cố trên hệ IEEE 123 nút, đánh giá theo mẫu | Công trình liên quan dùng GraphSAGE để định vị đường dây. |
| Wang và cộng sự (2024) [10] | GAT nhạy chi phí trên phép đo điện mô phỏng, với chi phí theo lớp | Các lớp vị trí sự cố trên hệ IEEE 33 nút trong MATLAB/Simulink | Công trình liên quan về graph attention và mất cân bằng lớp. |
| De Freitas và Coelho (2021) [7] | GGNN trên đồ thị xuất tuyến, dùng thông tin điện, phép đo và thiết bị | Vùng sự cố trên các ca mô phỏng từ 10 xuất tuyến dựa trên lưới thực, có xuất tuyến chưa thấy | Công trình liên quan về truyền thông điệp có cổng và chuyển giao giữa xuất tuyến. |
| Karabulut và cộng sự (2026, bản tiền ấn phẩm) [11] | GRU theo thời gian kết hợp GraphSAGE hoặc GATv2, nhận cửa sổ điện áp RMS theo pha ở số ít điểm đo | Các lớp nút sự cố trên IEEE 123 nút và một cấu hình chuyển mạch | Công trình liên quan dùng cả hai backbone trong điều kiện quan sát không đầy đủ. |

Các bài ứng dụng được tìm hoặc đối chiếu qua Consensus. Mỗi bài công bố số đo theo đích dự đoán và tập đánh giá riêng. So sánh trực tiếp các con số đòi hỏi tương thích về đầu vào đo lường, cấp độ nhãn, cấu trúc và split, hàm mục tiêu huấn luyện, cách tinh chỉnh và định nghĩa chỉ số. Chẳng hạn, Chen và cộng sự báo cáo Top‑5 là 81,82% ở LL → LLG và 79,92% ở LLL → LLG. Các điểm GGNN đã công bố này là số tham chiếu bên cạnh phép so sánh checkpoint trong Hình 2. [Bảng 2 của benchmark công bố](https://www.sciencedirect.com/science/article/pii/S2666546826001722/pdf) · [Điểm công bố được lưu trong repo](../current_comparison/paper_reference.csv)

## Khoảng trống nghiên cứu và đối chứng cần bổ sung

| Khoảng trống | Bằng chứng hiện có | Phép kiểm tra cần thực hiện |
| --- | --- | --- |
| **Tách đóng góp của cạnh và ngữ cảnh toàn xuất tuyến** | Đầu vào f43 chung kiểm soát phép biến đổi tất định. Với SLG trên EPRIckt24, PeerGNN no-depth đạt Top‑1 87,06 ± 0,76%, còn đối chứng no-edge đạt 86,90 ± 2,20%. Đối chứng no-edge tắt nhiều phép toán cùng lúc. | Giữ cố định split, seed và ngân sách huấn luyện. Huấn luyện lại các biến thể lần lượt tắt bộ mã hóa theo loại nút, sai khác điện theo cạnh trong attention và thông điệp, dấu hướng và bản tổng hợp toàn xuất tuyến. Ghi số tham số của từng đối chứng. |
| **Chuyển giao qua xuất tuyến và loại sự cố** | Thứ hạng trên tập clean thay đổi theo cặp loại sự cố huấn luyện và kiểm thử. Bản phát hành chuẩn hóa min–max riêng từng kênh điện trên mọi ca và mọi nút của mỗi xuất tuyến. Biên độ được lấy trung bình qua các pha khả dụng và góc lấy từ pha khả dụng đầu tiên. | Ấn định trước xuất tuyến và loại sự cố giữ lại khỏi tinh chỉnh. Đối chiếu giao thức bản phát hành với chuẩn hóa cố định từ tập nguồn hoặc chỉ từ trạng thái trước sự cố trên dữ liệu tách theo pha. Đo độ tương phản theo cạnh và khoảng cách tới nguồn theo nhóm sự cố, xuất tuyến và điện trở trước khi dùng chúng để giải thích hiệu năng. |
| **Quan sát thưa, nhiễu và chi phí tính toán** | GraphSAGE dẫn Top‑1 ở cả 40, 30 và 20 dB trên tập con SLG → LLG của EPRIckt24. Trong thí nghiệm sơ bộ về điểm đo thưa, Top‑1 của các biến thể PeerGNN ở nút LL không có đồng hồ trên EPRIckt24 đạt tối đa 0,05%. Đo CPU một luồng, FP32 và batch một trên EPRIckt24 cho thời gian trung vị 90,69 ms đối với PeerGNN no-depth và 16,06 ms đối với GraphSAGE f43. | So sánh mô hình trên cùng vị trí điểm đo và cùng nhiễu. Báo cáo riêng sự cố ở nút có và thiếu phép đo, cùng Top‑k, sai số hop, thời gian và bộ nhớ trên cùng thiết bị. |

Bộ dữ liệu cung cấp các phép đo trước và trong sự cố dưới giả định quan sát đầy đủ trong mô phỏng [2]. Các đại lượng tương phản đã chuẩn hóa có thể dùng để kiểm tra thực nghiệm mức biến đổi cục bộ và độ trơn theo đồ thị. Để giải thích kết quả qua mất cân bằng pha hoặc thành phần thứ tự không và thứ tự thuận, cần các đại lượng đồng bộ và tách theo pha. Các thí nghiệm đặc trưng hiện có đo ảnh hưởng lên dự đoán của những đại lượng đại diện và cung cấp cơ sở để thiết kế phép đo tiếp theo. [Lược đồ và chuẩn hóa dữ liệu](../../readme.md) · [Nhiễu và các xuất tuyến bổ sung](../current_comparison/peer_comprehensive.md) · [Thí nghiệm đặc trưng](../peer_fault_features/to-llg-full/results.md) · [Thí nghiệm quan sát thưa](../peer_study/full-20261127T000536Z/results.md) · [Số đo thời gian](../current_comparison/latency_by_checkpoint.csv)

## Chỉ số và tái lập kết quả

SLG là sự cố một pha chạm đất, LL là ngắn mạch giữa hai pha, LLG là hai pha chạm đất và LLL là ngắn mạch ba pha. Top‑k là tỷ lệ ca có nút đích nằm trong *k* nút được xếp đầu. F1-weighted lấy trung bình F1 của các lớp nút, với trọng số bằng số ca kiểm thử của mỗi lớp. BBE đo khoảng cách theo số cạnh từ nút có điểm cao nhất đến nút đích. WBE là kỳ vọng của khoảng cách theo phân bố xác suất dự đoán. BBE và WBE chuẩn hóa chia cho đường kính xuất tuyến. Khoảng cách được tính trên ma trận kề vô hướng.

Ma trận clean gán trọng số bằng nhau cho các ca. Nghiên cứu đối chứng chuyển sang LL còn có chỉ số tính với trọng số bằng nhau giữa các vị trí sự cố chung. Tập con có nhiễu và các giao thức xuất tuyến bổ sung có bảng riêng. Ma trận clean tổng hợp hồi cứu những run hiện có. Điểm trung bình dùng độ chính xác đầy đủ, với dung sai 10⁻¹² để xác định đồng hạng do số học. Độ lệch chuẩn dùng mẫu số của phương sai mẫu. Quy tắc tất định đóng góp một kết quả tại các hàng có phép chấm tương ứng.

Từ thư mục gốc của repo, chạy `python -B reports/peer_architecture_review/make_figures.py` để tái tạo hình cho hai ngôn ngữ và CSV nguồn của hình. PNG có độ phân giải 300 dpi, PDF giữ định dạng vector. Chạy lại nhóm test đã dùng bằng lệnh `python -B -m pytest -q -p no:cacheprovider tests/models/test_baseline_features.py tests/training/test_batching.py tests/training/test_graphs_pyg.py tests/eval/test_leakage.py`. [Điểm lưu trữ và mã định danh run](../current_comparison/all_by_seed.csv) · [Điểm bổ sung](../current_comparison/peer_cross_fault_clean_by_seed.csv) · [Kết quả quy tắc tất định đã khóa](../rule_baselines/20261110T222827Z/tables/frozen_rule_metrics.csv)

## Tài liệu tham khảo

1. Chen, Z., Botea, A., Carroll, P., & Ajwani, D. (2026). Large-scale synthetic dataset and machine learning benchmark for fault localization in distribution systems. *Energy and AI, 25*, 100846. [DOI](https://doi.org/10.1016/j.egyai.2026.100846)
2. Chen, Z., Ajwani, D., Carroll, P., & Botea, A. (2026). Large-scale synthetic dataset and machine learning benchmark for fault localization in distribution systems, v1. Zenodo. [Bộ dữ liệu](https://zenodo.org/records/21622987)
3. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *NeurIPS*. [Bài báo](https://proceedings.neurips.cc/paper_files/paper/2017/file/5dd9db5e033da9c6fb5ba83c7a7ebea9-Paper.pdf)
4. Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention networks? *ICLR*. [Bài báo](https://arxiv.org/abs/2105.14491)
5. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. *ICLR*. [Bài báo](https://doi.org/10.17863/cam.48429)
6. Li, Y., Tarlow, D., Brockschmidt, M., & Zemel, R. (2016). Gated graph sequence neural networks. *ICLR*. [Bài báo](https://doi.org/10.48550/arXiv.1511.0549)
7. de Freitas, J. T., & Coelho, F. G. F. (2021). Fault localization method for power distribution systems based on gated graph neural networks. *Electrical Engineering, 103*, 2259–2266. [DOI](https://doi.org/10.1007/s00202-021-01223-7)
8. Simonovsky, M., & Komodakis, N. (2017). Dynamic edge-conditioned filters in convolutional neural networks on graphs. *CVPR*. [Bài báo](https://openaccess.thecvf.com/content_cvpr_2017/html/Simonovsky_Dynamic_Edge-Conditioned_Filters_CVPR_2017_paper.html)
9. Fan, M., Xia, J., Zhang, H., & Zhang, X. (2024). Fault location method of distribution network based on VGAE-GraphSAGE. *Processes, 12*(10), 2179. [DOI](https://doi.org/10.3390/pr12102179)
10. Wang, Z., Huang, B., Zhou, B., Chen, J., & Wang, Y. (2024). An enhanced fault localization technique for distribution networks utilizing cost-sensitive graph neural networks. *Processes, 12*(11), 2312. [DOI](https://doi.org/10.3390/pr12112312)
11. Karabulut, B., Manna, C., & Develder, C. (2026). Robustness of spatio-temporal graph neural networks for fault location in partially observable distribution grids. *arXiv:2604.20403*. [Bản tiền ấn phẩm](https://arxiv.org/abs/2604.20403)
