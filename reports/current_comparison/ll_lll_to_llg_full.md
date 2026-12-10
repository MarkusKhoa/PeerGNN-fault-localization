# LL → LLG và LLL → LLG trên EPRIckt24

[Kết quả hiện có ở toàn bộ row trước khi tạm dừng](peer_results_before_pause.md) ghi đủ sáu metric của các cấu hình đã có ba seed, các ô còn thua và kết quả chọn trên nguồn LL/LLL/LLG.

Đã chấm xong fusion theo nhiễu dùng cùng bộ checkpoint SLG cho row 4/5 và 6. Cả hai row dẫn 24/24 ô metric theo trung bình ba seed so với model ngoài họ PeerGNN, tương ứng 48/48 ô gộp. Xét đối chứng tốt nhất riêng ở từng seed, fusion thắng hoặc hòa 128/144 lượt. Bảng cập nhật ghi đủ điểm và các giới hạn về benchmark phát triển, ngân sách ensemble và thống kê.

Mỗi ô ghi trung bình ± độ lệch chuẩn mẫu qua seed 42, 123 và 456. **In đậm** đánh dấu giá trị dẫn đầu trong từng cột, tính trước khi làm tròn. BBE là số hop từ nút dự đoán đầu tiên đến nút thật. WBE là sai số hop kỳ vọng theo xác suất dự đoán. Các số chuẩn hóa theo đường kính feeder được quy về hop với đường kính 171.

Các bảng 1.024 ca dùng đúng tập con cố định của phép thử nhiễu cho từng hướng. Điểm clean của PathFit và các nhánh feature trên tập con được tính lại từ dự đoán từng ca. Dấu — chỉ metric chưa có trong dữ liệu lưu cho hàng đó. PathFit có số đo ở clean và 30 dB. Các bảng 40 và 20 dB dùng kết quả đã lưu của benchmark nhiễu.

- [PeerGNN adjusted khác gì](#peergnn-adjusted-khác-gì)
- [Kiến trúc và đóng góp nghiên cứu](#kiến-trúc-và-đóng-góp-nghiên-cứu)
- [Chốt cấu hình và phạm vi đánh giá](#chốt-cấu-hình-và-phạm-vi-đánh-giá)
- [LL → LLG](#ll--llg)
- [LLL → LLG](#lll--llg)

## PeerGNN adjusted khác gì

**Đây là bản sửa bộ mã hóa đầu vào và cách suy luận của `PeerGNN no-depth + Gaussian`.** Bản adjusted vẫn dùng backbone PeerGNN no-depth với hai tầng truyền thông điệp, các đặc trưng so sánh trong feeder và theo loại thiết bị, cùng đầu ra xếp hạng nút fault. Hai bản dùng cùng split, bốn feeder nguồn, ba seed 42/123/456 và cách thêm nhiễu khi train: mỗi snapshot có xác suất 50% được cộng nhiễu Gaussian lên tám kênh điện, với SNR lấy đều trong 35–45 dB. Việc đổi embedding cần huấn luyện lại backbone. Hai nhánh hiệu chỉnh khi suy luận dùng chung checkpoint linear đã huấn luyện. Số tham số học được giảm từ **161.905 xuống 156.401** (−3,4%). [Cấu hình periodic](../fault_transfer/gaussian-row7-row8/configs/peergnn_gaussian_row7.yaml) · [Cấu hình linear](../peer_noise_transfer/configs/peer_linear_row7.yaml) · [Augmentation lúc train](../../data/measurement_noise.py)

| Thay đổi | Vấn đề của bản trước và tác dụng của bản adjusted |
| --- | --- |
| **Đổi embedding số từ periodic sang linear + ReLU** | Bản gốc ánh xạ từng feature qua sin/cos với tần số học được, rồi chiếu tuyến tính và dùng ReLU. Khi nhiễu làm đổi giá trị feature, đầu vào sin/cos có thể dao động nhanh theo tần số. Bản linear chiếu trực tiếp từng feature rồi dùng ReLU, bỏ bước ánh xạ tuần hoàn. Trong ablation trên snapshot nhiễu đầu vào gốc, chỉ thay embedding đã tăng Top‑1 ở 20 dB **38,05 điểm %** trên LL → LLG và **14,39 điểm %** trên LLL → LLG. |
| **Hiệu chỉnh tám z-score theo loại thiết bị khi đầu vào có ít dấu hiệu nhiễu** | Sau khi train với Gaussian, tính z-score trực tiếp trên clean có thể làm chênh lệch nhỏ trong một nhóm thiết bị gần đồng nhất trông lớn vì độ phân tán của nhóm thấp. Bản adjusted ước lượng moment bậc một và hai của tám đại lượng tương phản ở mức Gaussian tham chiếu **40 dB**, dùng 32 điểm Sobol đối xứng cố định. Từ đó, model chuẩn hóa theo trung bình và độ phân tán trong nhóm, rồi thay đúng tám z-score. Các feature khác của nhánh này vẫn tính từ snapshot gốc. Cùng checkpoint linear, Top‑1 clean tăng **1,91** và **7,08 điểm %** tương ứng. Trên LLL → LLG, độ lệch chuẩn Top‑1 qua ba seed giảm từ **8,88 xuống 1,30 điểm %**. |
| **Khử nhiễu theo snapshot và theo loại thiết bị khi đầu vào có dấu hiệu nhiễu** | Nhiễu trên số đo điện làm biến động các hiệu trước–sau fault, hạng trong feeder và độ tương phản giữa các nút. Bộ lọc empirical Bayes ước lượng độ lớn nhiễu theo từng kênh từ phần giá trị vượt biên chuẩn hóa, rồi dùng phân bố số đo của các nút cùng loại để hiệu chỉnh kênh đó trước khi tính feature. Cùng checkpoint linear, ở **20 dB** bước này tăng thêm **7,85** và **5,50 điểm %**. Ở **40 dB**, tác động nhỏ hơn: **−0,23** và **+0,59 điểm %** tương ứng. |

Quy tắc chọn nhánh đọc tám kênh điện đã chuẩn hóa của **snapshot hiện tại**. Nếu có ít nhất một kênh với **12 nút trở lên** nằm ngoài `[0,1]` quá `10⁻⁶`, model dùng nhánh khử nhiễu. Các snapshot còn lại dùng nhánh hiệu chỉnh z-score. Quy tắc dựa trên số đo quan sát được và loại thiết bị. Mức **40 dB** trong công thức z-score là tham chiếu cố định của nhánh này. Trên benchmark của hai split, toàn bộ ca clean đi vào nhánh z-score và toàn bộ ca Gaussian 40/30/20 dB đi vào nhánh khử nhiễu. [Bộ mã hóa và feature](../../models/proposed/contrast_gnn.py) · [Quy tắc suy luận và hiệu chỉnh z-score](../../models/proposed/peer_noise_inference.py) · [Bộ lọc empirical Bayes](../../models/proposed/peer_snapshot_denoise.py) · [Kiểm tra nhánh LL → LLG](../peer_noise_transfer/sensor_routes/row7.csv) · [Kiểm tra nhánh LLL → LLG](../peer_noise_transfer/sensor_routes/row8.csv)

### Từng bước đóng góp bao nhiêu

Top‑1 bên dưới là trung bình ba seed. Mỗi dòng so sánh trên đúng cùng tập sự kiện. Clean dùng toàn bộ **2.928 ca** của mỗi split. Mỗi mức nhiễu dùng tập con cố định **1.024 ca** với lần sinh nhiễu 2026. Cột cuối lấy adjusted trừ linear với suy luận gốc, nên thể hiện phần tăng giảm riêng của hiệu chỉnh lúc suy luận.

| Kịch bản | Điều kiện | Periodic + Gaussian gốc | Linear + Gaussian, suy luận gốc | Adjusted | Hiệu chỉnh suy luận (điểm %) |
| --- | --- | ---: | ---: | ---: | ---: |
| LL → LLG | Clean | 57,06% | 63,65% | **65,56%** | +1,91 |
| LL → LLG | 40 dB | 51,24% | **64,88%** | 64,65% | −0,23 |
| LL → LLG | 30 dB | 43,91% | 63,31% | **63,61%** | +0,29 |
| LL → LLG | 20 dB | 10,68% | 48,73% | **56,58%** | +7,85 |
| LLL → LLG | Clean | 45,40% | 53,47% | **60,55%** | +7,08 |
| LLL → LLG | 40 dB | 45,51% | 59,24% | **59,83%** | +0,59 |
| LLL → LLG | 30 dB | 41,67% | 51,01% | **52,12%** | +1,11 |
| LLL → LLG | 20 dB | 17,48% | 31,87% | **37,37%** | +5,50 |

Ở 20 dB, một phép thử trên 256 sự kiện ghép cặp cho thấy khi chỉ khôi phục bốn kênh góc về số đo clean, Top‑1 của bản periodic tăng từ **9,90% lên 39,06%** ở LL → LLG và từ **17,19% lên 42,84%** ở LLL → LLG. Điều này cho thấy bản gốc nhạy với nhiễu trên nhóm góc điện áp và góc dòng điện. Trên một phép thử khác với 256 ca LLL → LLG, giữ checkpoint linear và thay riêng tám z-score clean bằng z-score tính ở 40 dB làm Top‑1 tăng từ **57,16% lên 61,72%**. Thay riêng nhóm rank cho **57,29%**. Phép thử đó chỉ ra nhóm feature cần hiệu chỉnh. Bản adjusted thực hiện hiệu chỉnh từ snapshot quan sát được. [Ablation theo từng metric](../peer_noise_transfer/candidate_comparison.csv) · [Phép thử khôi phục theo nhóm kênh](../peer_noise_transfer/diagnosis.md#khôi-phục-từng-nhóm-kênh-ở-20-db) · [Can thiệp theo nhóm feature](../peer_noise_transfer/diagnosis.md#độ-nhạy-của-chuẩn-hóa-theo-loại-thiết-bị-trên-row-8)

Adjusted dẫn cả **6/6 metric theo trung bình ba seed** ở mỗi điều kiện trên, tức **24/24 trên mỗi split**. So với model đối chiếu mạnh nhất về Top‑1, biên clean là **+0,91 điểm %** trên LL → LLG và **+4,38 điểm %** trên LLL → LLG. Biên lớn nhất ở hai split lần lượt là **+14,94 điểm % tại 20 dB** và **+13,67 điểm % tại 40 dB**. Đây là kết quả hồi cứu trên **EPRIckt24**. Phép xác nhận với các lần sinh nhiễu mới dùng lại cùng tập sự kiện, và điểm dẫn đầu trung bình cho phép từng seed có thứ hạng khác nhau. Các bảng chi tiết bên dưới ghi kết quả của benchmark trước khi bổ sung adjusted. [Đối chiếu baseline theo từng metric](../peer_noise_transfer/fixed_policy_benchmark.csv) · [Điểm từng seed LL → LLG](../peer_noise_transfer/expected_z_certified/row7.csv) · [Điểm từng seed LLL → LLG](../peer_noise_transfer/expected_z_certified/row8.csv)

## Kiến trúc và đóng góp nghiên cứu

### Các thành phần đang dùng

| Thành phần | Cấu hình PeerGNN no-depth + Gaussian |
| --- | --- |
| **Đầu vào và đặc trưng nút** | Tám kênh điện trước và trong fault, gồm độ lớn và góc của dòng điện và điện áp, cộng mã loại thiết bị. Từ đó tính **43 đặc trưng số**, gồm 19 đặc trưng cơ sở (số đo, hiệu có dấu, trị tuyệt đối của hiệu và log-tỉ số), cộng hạng trong snapshot, chuẩn hóa theo cực đại và z-score theo loại thiết bị của tám đại lượng tương phản. |
| **Mã hóa nút theo loại thiết bị** | Mỗi đặc trưng số đi qua embedding periodic ở bản gốc hoặc linear + ReLU ở bản adjusted. Vector sau khi chiếu về 64 chiều được cộng embedding loại thiết bị, rồi qua hai residual MLP có FiLM theo loại thiết bị. FiLM học hệ số nhân và độ dịch riêng cho từng loại. |
| **Đặc trưng cạnh** | Mỗi cạnh có 17 giá trị: tám hiệu đại lượng tương phản giữa hai đầu, tám hiệu hạng và một cờ hướng cha–con theo cây feeder. `no-depth` tắt embedding độ sâu tại nút. Quan hệ cha–con có gốc ở nguồn vẫn tham gia qua cờ trên cạnh. |
| **Truyền thông điệp và ngữ cảnh feeder** | Hai tầng attention kiểu GATv2, bốn head mỗi tầng. Đặc trưng cạnh đi vào **cả điểm attention lẫn nội dung message**. Sau mỗi tầng, model gộp mean và max của trạng thái nút rồi truyền ngữ cảnh chung trở lại các nút. Đây là cơ chế cấu hình gọi là `virtual_node`. |
| **Đầu ra và cách train** | MLP cho một logit trên mỗi nút để xếp hạng vị trí fault. Train bằng cross-entropy theo nút thật, với Gaussian augmentation 35–45 dB. |
| **Phần riêng của adjusted khi suy luận** | Dùng cùng backbone linear cho cả hai nhánh: hiệu chỉnh z-score theo moment Gaussian hoặc khử nhiễu theo snapshot và loại thiết bị. Quy tắc chọn nhánh nằm ở mục trên. |

[Định nghĩa backbone và đặc trưng](../../models/proposed/contrast_gnn.py) · [Cấu hình checkpoint adjusted](../peer_noise_transfer/configs/peer_linear_row7.yaml) · [Cách train](../../training/loop.py)

### So với ba baseline trong benchmark

Cả ba baseline **f43** dùng chung công thức 43 đặc trưng nút với PeerGNN, gồm cả hạng và z-score theo loại thiết bị. Vì vậy, điểm khác biệt của PeerGNN ở cấp kiến trúc là **mã hóa và điều biến trạng thái theo loại thiết bị, dùng tín hiệu điện trên cạnh để truyền thông điệp, và đưa ngữ cảnh toàn feeder vào từng nút**. Bản adjusted bổ sung xử lý nhiễu lúc suy luận. [Cách baseline tính f43](../../models/baselines/features.py)

| Baseline | Cơ chế trong benchmark | Khác biệt chính của PeerGNN |
| --- | --- | --- |
| **GATv2 f43** | Attention động giữa các nút nối cạnh qua `GATv2Conv`. | Gần nhất về toán tử. PeerGNN đưa chênh lệch điện, chênh lệch hạng và hướng cạnh vào trọng số attention **và** message, bên cạnh điều biến theo loại nút và ngữ cảnh feeder. |
| **GGNN f43** | Cộng trạng thái láng giềng theo hai hướng và cập nhật bằng GRU dùng chung qua nhiều bước. | PeerGNN học trọng số theo từng cạnh và head, với hai tầng attention, residual và ngữ cảnh toàn feeder. |
| **GraphSAGE f43** | Gộp trung bình trạng thái láng giềng rồi kết hợp với trạng thái nút trung tâm. | PeerGNN dùng trọng số phụ thuộc snapshot và thuộc tính từng cạnh, cùng ngữ cảnh mean/max toàn feeder. |

[GATv2 trong repo](../../models/baselines/gat.py) · [GGNN trong repo](../../models/baselines/ggnn.py) · [GraphSAGE trong repo](../../models/baselines/sage.py) · [GATv2 gốc](https://arxiv.org/abs/2105.14491) · [GGNN gốc](https://arxiv.org/abs/1511.05493) · [GraphSAGE gốc](https://arxiv.org/abs/1706.02216)

### Claim nghiên cứu phù hợp với bằng chứng

**Đóng góp có thể bảo vệ là cách kết hợp bằng chứng tương đối theo loại thiết bị, theo cạnh và toàn feeder với hiệu chỉnh lúc suy luận để định vị fault khi loại fault và feeder đích đều thay đổi, kể cả dưới nhiễu đo.** Trên hai chiều LL → LLG và LLL → LLG ở EPRIckt24, một recipe chung dẫn đủ sáu metric theo trung bình ba seed ở clean và ba mức Gaussian. Ablation đã đo riêng tác dụng của embedding tuyến tính, hiệu chỉnh z-score và khử nhiễu. Kết quả này chứng minh hiệu quả của pipeline trên hai split đã thử. Mức đóng góp riêng của attention có feature cạnh, FiLM hoặc ngữ cảnh feeder cần đối chứng từng block trên cùng recipe adjusted. Để quy lợi thế so với baseline cho kiến trúc, phép thử trực tiếp là dùng cùng augmentation khi train và cùng bước hiệu chỉnh đầu vào tương ứng cho các baseline f43. [Bảng benchmark](../peer_noise_transfer/fixed_policy_benchmark.csv) · [Ablation theo từng metric](../peer_noise_transfer/candidate_comparison.csv)

Cross-fault transfer và feeder chưa thấy đã có trong benchmark công bố. Nghiên cứu trước cũng đã dùng GNN với Gaussian augmentation và kết hợp thuộc tính nút–cạnh cho định vị fault. Vì vậy, phần mới nên mô tả ở mức **cách xây dựng và hiệu chỉnh các tín hiệu tương đối trong điều kiện chuyển loại fault có nhiễu**, kèm bằng chứng thực nghiệm. Dữ liệu gốc là mô phỏng với quan sát đầy đủ. Phạm vi kết luận hiện tại là hai split trên EPRIckt24 và nhiễu Gaussian mô phỏng. [Dữ liệu và phạm vi benchmark](https://zenodo.org/records/21622987) · [Benchmark công bố](https://www.sciencedirect.com/science/article/pii/S2666546826001722) · [Chen và cộng sự về độ bền với nhiễu](https://arxiv.org/abs/1812.09464) · [Sun và cộng sự về thuộc tính nút–cạnh](https://www.merl.com/publications/docs/TR2021-130.pdf)

## Chốt cấu hình và phạm vi đánh giá

**Có thể chốt adjusted làm cấu hình cho kết quả trên row 7–8 ngay.** Nếu bài báo dùng một cấu hình PeerGNN đại diện cho toàn Table 2, nên khóa recipe hiện tại rồi chấm các split còn thiếu với cùng ba seed, toàn tập clean và tập con Gaussian 40/30/20 dB. Khóa recipe nghĩa là cố định cách train, embedding, ngưỡng chọn nhánh và các tham số hiệu chỉnh. Checkpoint vẫn được train theo tập nguồn quy định của từng split. Công bố cả các ô tăng và giảm để thấy recipe nào chuyển được sang điều kiện khác.

| Thứ tự đánh giá nếu mở rộng | Câu hỏi cần trả lời |
| --- | --- |
| **Row 2–3 · SLG → SLG trên DISCOp21** | Đã chấm cùng recipe trên hai tập train nguồn. Bản adjusted dẫn 4/48 phép so sánh metric và hụt Top‑1 ở cả tám điều kiện. |
| **Row 4/5 · SLG → SLG trên EPRIckt24** | Adjusted dẫn 24/24 phép so sánh trên split size-transfer dùng chung cho cặp row 4/5. |
| **Row 6 · SLG → LLG trên EPRIckt24** | Adjusted dẫn 22/24 phép so sánh, gồm cả sáu metric ở mỗi mức nhiễu. |
| **Row 9 · LLG → LLL trên EPRIckt24** | Đã có điểm ba seed cho recipe hiện tại. Giữ kết quả này trong đánh giá toàn bảng nếu dùng phạm vi đó: **0/6** metric dẫn trên clean và 40 dB, **3/6** ở 30 dB, **6/6** ở 20 dB. |

[Định nghĩa các split](../../configs/protocol.yaml) · [Trạng thái và kết quả của recipe cố định](../peer_noise_transfer/fixed_policy_benchmark.csv)

### Vì sao adjusted hụt ở row 9 clean?

Nếu dùng **một recipe adjusted cố định** và so với họ ngoài PeerGNN, adjusted dẫn nghiêm ngặt **150/168 ô metric (89,3%)**, dẫn đủ sáu metric ở **22/28 điều kiện**. Mẫu số gồm bảy split khác nhau của row 2–9 (row 4/5 dùng chung split), bốn điều kiện và sáu metric. Khi so với đối chứng tốt nhất ở chính từng seed, adjusted thắng hoặc hòa **403/504** lượt. Trong 18 ô hụt theo trung bình ba seed, 13 ô ở row 9, hai ô ở row 2 và ba ô ở row 3. Đây là thống kê mô tả các kết quả benchmark đã lưu. [Điểm và đối chứng theo từng ô](../peer_noise_transfer/expert_fusion/external_comparison.csv)

Trên **toàn bộ 28 điều kiện**, kể cả những điều kiện adjusted thua, trung vị chênh lệch so với đối chứng ngoài họ tốt nhất là **+6,58 điểm phần trăm Top‑1**, +6,17 Top‑3, +5,34 Top‑5 và +5,92 F1 weighted. Trung vị mức giảm BBE norm là 0,0394 và WBE norm là 0,0367. Trong 168 ô, **113 ô** thắng hoặc hòa đối chứng tốt nhất ở **cả ba seed riêng lẻ**. Mỗi điều kiện có trọng số bằng nhau trong thống kê này.

Trên 1.432 ca LLG → LLL, toàn bộ snapshot đi vào nhánh hiệu chỉnh z-score. Bảng dưới dùng trung bình ba seed trên toàn tập. BBE và WBE tính bằng hop, quy đổi từ số chuẩn hóa với đường kính 171. Hàng đối chứng ngoài họ lấy model tốt nhất **từng cột** trong bảng đối chiếu.

| Cấu hình | Top‑1 ↑ | Top‑3 ↑ | Top‑5 ↑ | F1 weighted ↑ | BBE ↓ | WBE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Adjusted cố định | 73,67% | 84,19% | 89,50% | 70,43% | 7,38 | 8,55 |
| Ngoài họ PeerGNN (GAT f43, riêng Top‑5 là GraphSAGE f43) | 80,68% | 87,52% | 90,04% | 77,92% | 5,34 | 6,78 |
| PeerGNN no-depth periodic train clean | 82,45% | 89,62% | 92,83% | 79,78% | 4,76 | 5,93 |
| PeerGNN chọn checkpoint theo Top‑1 validation nguồn từng seed | 83,01% | 90,18% | 93,09% | 80,57% | 4,53 | 5,37 |

**Phần hụt lớn nhất xuất hiện khi đổi embedding.** Đi lần lượt từ periodic clean → periodic Gaussian → linear Gaussian → linear Gaussian với z-score hiệu chỉnh, Top‑1 là 82,45% → 80,14% → 72,70% → 73,67%. Đổi embedding và train lại với cùng recipe Gaussian làm giảm 7,45 điểm. Hiệu chỉnh z-score trên cùng checkpoint lấy lại 0,98 điểm. Đây là ablation theo chuỗi. Còn thiếu linear train clean để tách tương tác giữa embedding và augmentation. [Điểm từng recipe](../peer_noise_transfer/source_selection_clean.csv) · [Ablation và đối chứng ngoài họ](../peer_noise_transfer/candidate_comparison.csv) · [Số ca theo nhánh](../peer_noise_transfer/sensor_routes/row9.csv)

Periodic clean chọn số tầng graph trong tập {1, 2, 3, 4} qua validation nguồn, còn hai expert Gaussian cố định hai tầng. Chênh 2,31 điểm giữa periodic clean và periodic Gaussian gộp cả khác biệt trong recipe train và chọn số tầng. Ở row 9, expert clean chọn lần lượt 4/1/4 tầng cho seed 42/123/456. Tổng số tham số của ba expert vì thế là 571.987/434.323/571.987. [Grid của periodic clean](../../configs/experiments/contrast_gnn_nodepth_row9.yaml)

**Nút thật thường đã có mặt trong shortlist.** Adjusted xếp nó hạng 2–5 ở 15,83% lượt sự kiện–seed, so với 10,38% của periodic clean. Khi Top‑1 sai, khoảng cách trung bình gộp là 28,04 hop ở adjusted và 27,10 hop ở periodic clean (BBE chia tỷ lệ sai). Phần tăng BBE chủ yếu đến từ số lần chọn sai. Trong 539 ca có cả sag và current rise của nút thật ở hoặc dưới P99, periodic Gaussian hơn linear Gaussian 7,92 điểm Top‑1. Trong 891 ca có rise trên P99 và sag ở hoặc dưới P99, chênh lệch vẫn là 7,18 điểm. Lợi thế periodic trải trên cả hai nhóm. Nguyên nhân vật lý ở mức từng feature còn cần ablation. [Phân nhóm theo tín hiệu](../peer_noise_transfer/row9_gaussian_signal_gaps.csv)

**Thử nghiệm ưu tiên.** Dùng periodic clean làm ứng viên cho snapshot sạch và giữ adjusted làm ứng viên cho snapshot nhiễu. Kiểm tra cách chọn expert trên từng feeder nguồn giữ lại, gồm cả chuyển loại fault nếu giao thức cho phép. Chọn periodic cho mọi ca sạch sẽ gặp bất lợi ở row 7–8. Đối chứng rẻ nhất là chọn một checkpoint theo validation nguồn như hàng cuối bảng. Nếu cần chọn từng ca, thử dùng margin Top‑1/Top‑2 và độ đồng thuận giữa các expert để rerank hợp Top‑5. Ensemble embedding hiện có đã hơn baseline ngoài họ ở Top‑3/5 nhưng Top‑1 chỉ đạt 79,86%. Trên ba seed, ít nhất một trong ba expert periodic clean, periodic Gaussian và linear Gaussian đúng ở 87,48% lượt. Đây là trần hồi cứu khi chỉ được chọn một trong ba dự đoán Top‑1. [Overlap theo seed](../peer_noise_transfer/row9_clean_specialist_overlap.csv) · [Kết quả ensemble](../peer_noise_transfer/candidate_comparison.csv)

So sánh từng thay đổi với periodic clean và adjusted cố định, khóa recipe ở nguồn rồi báo cáo sáu metric theo seed. Ước lượng khoảng tin cậy của chênh lệch ghép cặp bằng bootstrap theo vị trí fault, giữ cùng sự kiện và seed giữa hai model. Dùng thêm feeder hoặc split chưa tham gia chọn ý tưởng để kiểm tra khả năng chuyển miền của kết quả row 9.

### Kết quả thử kết hợp ba expert trên row 9

**Phân tích thăm dò sau khi xem test.** Nhóm đã xem lỗi và overlap trên EPRIckt24 trước khi thiết kế fusion. Sau khi xem các ô giảm của fusion, nhóm thử thêm gate đồng thuận rồi thử phạt khoảng cách hop. Trình tự này khiến các row đã xem thuộc dữ liệu phát triển đối với những quyết định đó. Cột 24/24 bên dưới mô tả kết quả quan sát của fusion trên riêng row 9. Việc chọn cấu hình cuối và xác nhận khả năng chuyển miền còn mở.

| Biến thể theo thứ tự thử | Row đủ ba seed | Row mới có một phần | Kết quả giảm hoặc còn hụt |
| --- | --- | --- | --- |
| Fusion theo nhiễu | 2, 3, 7, 8, 9 | Row 6 có 42 và 123 | Row 7 ở 40 dB dẫn 2/6, row 8 clean dẫn 4/6, row 2 ở 40 dB dẫn 5/6 |
| Thêm gate đồng thuận | 2, 3, 8 | Row 7 và 9 đều mới có 42 | Row 2 ở 40 dB và row 3 clean đều dẫn 5/6 |
| Thêm phạt khoảng cách hop lên gate | 2 | — | Row 2 ở 40 dB vẫn dẫn 5/6 |

Tất cả file theo seed được giữ lại, kể cả lượt dở dang mới có một hoặc hai seed. Bảng so sánh tính trung bình khi có đủ 42/123/456 trên cùng cohort. Baseline là model ngoài họ PeerGNN có đủ seed và metric đó, lấy model mạnh nhất từng cột. [Kết quả các biến thể đã đủ seed](../peer_noise_transfer/expert_fusion/external_comparison.csv)

Nếu phải dùng nguyên một cấu hình cho từng ô, có thể đối chiếu trực tiếp adjusted và fusion theo nhiễu trên **120 ô đã có đủ ba seed cho cả hai**, gồm row 2, 3, 7, 8 và 9. Fusion dẫn ngoài họ ở **113/120**, adjusted ở **102/120**. Trong cùng 120 ô, cả hai cùng dẫn ở 96 ô, chỉ fusion dẫn ở 17 ô, chỉ adjusted dẫn ở 6 ô, và cả hai cùng hụt ở một ô. Sáu ô mất lợi thế của fusion nằm ở row 7 (40 dB, bốn metric) và row 8 (clean, hai metric). Còn 48 ô ở row 4/5 và 6 thiếu bộ ba seed đầy đủ cho fusion. Để vượt mức 150/168 ô của adjusted, fusion cần dẫn thêm ít nhất 38 trong 48 ô đó. Phạm vi 120 ô phản ánh các lượt chạy đã hoàn tất trong giai đoạn thăm dò.

Kiểm tra manifest của ba expert × ba seed trên mỗi split cho thấy feeder đích nằm ngoài danh sách feeder train được lưu. Trong hàm chấm, inference nhận snapshot và cạnh graph. Nhãn fault được đọc sau khi đã có logit để tính điểm. RMS trên cohort đích được benchmark dùng để tạo nhiễu ở SNR quy định. Fusion ước lượng nhiễu từ riêng snapshot quan sát được. Kiểm tra này bao phủ đường chấm và manifest, chưa xác minh độc lập toàn bộ preprocessing của dataset phát hành. [Đường chấm](../../scripts/run_paper_noise.py) · [Inference](../../models/proposed/peer_expert_fusion.py)

Để xác nhận cấu hình cuối, chọn kiến trúc, gate và hyperparameter trên feeder nguồn giữ lại cho validation, dùng cùng quy tắc và ngân sách đối chiếu đã ghi trước. Khóa mã, checkpoint hoặc quy trình fit, danh sách baseline, seed, cohort, draw và sáu metric trước khi mở tập xác nhận độc lập. Báo cáo toàn bộ bảng cùng các run thiếu và lý do. Đổi seed nhiễu trên cùng các sự kiện chỉ kiểm tra độ nhạy với nhiễu.

Đã bắt đầu phép chọn trên nguồn bằng cách fit lại ba expert trong từng fold giữ lại cả feeder. Quy tắc tổng hợp tính đủ bốn điều kiện, sáu metric và ba seed. Người dùng xác nhận hiện chưa có tập riêng cho lần chấm cuối. [Protocol đã ghi trước](../peer_noise_transfer/source_feeder_cv/protocol.md) · [SHA-256 của mã và cấu hình](../peer_noise_transfer/source_feeder_cv/first_run_sha256.json) · [Chương trình chọn trên nguồn](../../scripts/select_peer_source_recipe.py)

Để phát lại fusion thăm dò, trình chấm nạp đúng ba checkpoint đã dùng theo mỗi split và seed, rồi kiểm tra SHA-256 của từng bộ trọng số. Danh mục được lập sau các lượt thăm dò, có 21 bộ ba và chỉ chứa thông tin artifact. Trong khi refit trên nguồn, SHA-256 của 22 file feature và adjacency thuộc các pool nguồn cũng được lưu để đối chiếu phiên bản dữ liệu. [Danh mục checkpoint thăm dò](../peer_noise_transfer/expert_fusion/checkpoint_manifest.csv) · [Danh mục tensor nguồn](../peer_noise_transfer/source_feeder_cv/source_input_sha256.csv)

Cả 21 cấu hình train của mỗi expert khớp các trường huấn luyện sau khi áp dụng giá trị mặc định. Tuy vậy, các run lịch sử ở row 2, 4/5 và 6 có cùng pool nguồn SLG bốn feeder nhưng dùng những lần fit periodic clean riêng. So sánh trực tiếp state dict cho thấy trọng số khác nhau ở cả ba cặp row cho mỗi seed. Chẳng hạn seed 123 chọn số tầng 1/2/3 cho row 2/4/6. Hai expert Gaussian dùng lại đúng checkpoint theo seed trong cả ba row. Vì vậy các lượt thăm dò này chứng minh cách dùng chung công thức fusion nhưng chỉ áp dụng chung hai trong ba bộ trọng số. Đối với một lần đánh giá triển khai sau khi khóa cấu hình, fit mỗi expert đúng một lần cho mỗi cặp pool nguồn và seed rồi áp dụng cùng cả bộ cho mọi đích của pool đó.

Đã bắt đầu refit periodic clean dùng chung trên pool SLG bốn feeder cho seed 42/123/456. Grid số tầng và early stopping dùng validation trong nguồn. Lượt chấm cuối của chính script refit cũng chỉ dùng validation nguồn. Hai expert Gaussian dùng bộ trọng số đã lưu chung. Chế độ `--shared-source` của trình chấm dùng cùng ba expert cho ba row, kiểm tra SHA-256 và ghi vào thư mục riêng. Các số thăm dò bên dưới là kết quả của các checkpoint lịch sử. [Refit trên nguồn](../../scripts/fit_peer_shared_clean.py) · [Trình chấm](../../scripts/score_peer_expert_fusion.py)

Mỗi lần train dùng ba checkpoint cùng seed và cùng split nguồn gồm linear Gaussian adjusted, periodic clean và periodic Gaussian. Khi suy luận, periodic nhận cùng snapshot đã khử nhiễu với linear ở nhánh noisy. Ở nhánh clean, linear giữ hiệu chỉnh z-score. Trọng số logit trước khi chuẩn hóa là 1 cho linear, `1/(1+(r/0.01)²)` cho periodic clean và `1/(1+(r/0.032)²)` cho periodic Gaussian. Đại lượng `r` là trung vị tỷ số giữa ước lượng nhiễu từ đuôi ngoài [0,1] và RMS của kênh, tính ngay trên snapshot. Một công thức dùng cho mọi row, seed và SNR. Chi phí gồm ba lượt backbone. [Mã inference](../../models/proposed/peer_expert_fusion.py) · [Lệnh chấm](../../scripts/score_peer_expert_fusion.py)

**Lựa chọn từ nguồn LLG của row 9 đã hoàn tất.** Trên 3.908 ca nguồn, giữ ngoài lần lượt bốn feeder, fit lại từng expert với ba seed và chấm cả bốn điều kiện. Fusion theo nhiễu đạt hạng trung bình **1,920** trong bốn ứng viên (hạng thấp tốt hơn), tiếp theo là gate đồng thuận có phạt hop 2,181, gate đồng thuận 2,467 và adjusted 3,432. Khi lấy trung bình với trọng số ngang nhau cho các feeder, fusion hơn adjusted ở **23/24** ô. Top‑1 tăng **12,52 / 3,47 / 2,42 / 0,23** điểm phần trăm theo thứ tự clean / 40 / 30 / 20 dB. Ô giảm là WBE norm ở 40 dB, cao hơn 0,00128. Xét riêng từng feeder, fusion đứng đầu EPRIckt5 và IEEE123. Phép chọn này đánh giá chuyển feeder trong cùng loại fault LLG và chỉ so sánh bốn cấu hình PeerGNN. Bảng đích LLG → LLL ngay dưới là kết quả thăm dò đã có trước phép chọn. [Lựa chọn đã khóa từ nguồn](../peer_noise_transfer/source_feeder_cv/row9/selection.json) · [Toàn bộ sáu metric trên nguồn](../peer_noise_transfer/source_feeder_cv/row9/source_comparison.csv) · [Hạng theo feeder](../peer_noise_transfer/source_feeder_cv/row9/rank_by_feeder.csv)

| Row 9 | Top‑1 | Top‑3 | Top‑5 | F1 weighted | BBE norm ↓ | WBE norm ↓ | Dẫn ngoài họ theo trung bình | Thắng hoặc hòa theo từng seed–metric |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean, 1.432 ca | 82,98% | 89,11% | 92,71% | 80,46% | 0,0274 | 0,0357 | 6/6 | 18/18 |
| 40 dB, 1.024 ca | 80,14% | 86,75% | 91,15% | 78,05% | 0,0314 | 0,0381 | 6/6 | 12/18 |
| 30 dB, 1.024 ca | 76,79% | 85,06% | 89,45% | 75,09% | 0,0367 | 0,0421 | 6/6 | 17/18 |
| 20 dB, 1.024 ca | 67,22% | 79,17% | 83,89% | 64,65% | 0,0582 | 0,0630 | 6/6 | 18/18 |

Kết quả dùng seed train 42/123/456 và draw nhiễu 2026. Đối chứng ở mỗi cột là họ ngoài PeerGNN có điểm tốt nhất trên cùng cohort. Ở 40 dB, Top‑3 chỉ hơn 0,52 điểm phần trăm trên trung bình và thắng ở một trong ba seed. Cấu hình được thiết kế sau khi phân tích row 9 nên các số đo ở đây là kết quả phát triển trên benchmark. [Đối chiếu từng metric](../peer_noise_transfer/expert_fusion/external_comparison.csv)

### Hai pool nguồn LL và LLG chọn cấu hình khác nhau

Pool LL của row 7 đã hoàn tất bốn fold giữ ngoài feeder, ba seed và bốn điều kiện. Theo quy tắc xếp hạng đã khóa, gate đồng thuận có phạt hop đứng đầu với hạng 2,007, sau đó là fusion theo nhiễu 2,153, gate đồng thuận 2,536 và adjusted 3,304. Pool LLG của row 9 chọn fusion theo nhiễu. Vì vậy, hai pool đã hoàn tất không có cùng lựa chọn đứng đầu. Việc lấy model đứng đầu riêng từng row sẽ tạo thành hai cấu hình.

| Cấu hình giữ cố định | Số ô tốt hơn adjusted trên nguồn LL (row 7) | Số ô tốt hơn adjusted trên nguồn LLG (row 9) |
| --- | ---: | ---: |
| Fusion theo nhiễu | 20/24 | 23/24 |
| Gate đồng thuận | 24/24 | 24/24 |
| Gate đồng thuận + phạt hop | 24/24 | 24/24 |

Mỗi ô so sánh cùng metric và điều kiện sau khi lấy trung bình ngang nhau cho seed và feeder. Bốn ô fusion theo nhiễu hụt trên nguồn LL đều là BBE hoặc WBE ở clean và 40 dB. Hai cấu hình dùng đồng thuận cải thiện đủ sáu metric so với adjusted trên cả hai pool đã chấm. Đây là thống kê mô tả bổ sung với đối chứng adjusted trong họ PeerGNN. Xếp hạng chính thức của từng pool vẫn tính giữa cả bốn ứng viên. [Toàn bộ điểm nguồn LL](../peer_noise_transfer/source_feeder_cv/row7/source_comparison.csv) · [Hạng theo feeder LL](../peer_noise_transfer/source_feeder_cv/row7/rank_by_feeder.csv) · [Toàn bộ điểm nguồn LLG](../peer_noise_transfer/source_feeder_cv/row9/source_comparison.csv)

### Kết quả adjusted trên DISCOp21

Row 2 train từ bốn feeder nguồn. Row 3 thêm IEEElv. Hai row dùng cùng 1.340 ca clean và cùng tập con 1.024 ca ở mỗi mức nhiễu. Số liệu là trung bình ba seed 42, 123, 456, với recipe adjusted khóa từ row 7–8.

| Row | Điều kiện | Top‑1 adjusted | Top‑1 cao nhất của model đối chiếu | Chênh lệch (điểm %) | Metrics adjusted dẫn |
| --- | --- | ---: | --- | ---: | ---: |
| 2 | Clean | 94,35% | 94,78% · PeerGNN Gaussian | −0,42 | 0/6 |
| 2 | 40 dB | 50,98% | 58,95% · PeerGNN no-depth + Gaussian | −7,98 | 0/6 |
| 2 | 30 dB | 41,73% | 46,35% · PeerGNN no-depth + Gaussian | −4,62 | 0/6 |
| 2 | 20 dB | 29,72% | 31,22% · PeerGNN no-depth + Gaussian | −1,50 | 0/6 |
| 3 | Clean | 93,53% | 93,78% · RF 16:1 | −0,25 | 3/6 |
| 3 | 40 dB | 50,33% | 60,45% · PeerGNN no-depth + Gaussian | −10,12 | 0/6 |
| 3 | 30 dB | 43,52% | 47,53% · PeerGNN no-depth + Gaussian | −4,00 | 0/6 |
| 3 | 20 dB | 30,44% | 31,05% · PeerGNN no-depth + Gaussian | −0,62 | 1/6 |

Adjusted dẫn F1-weighted, BBE và WBE trên row 3 clean, cùng WBE ở 20 dB của row 3. Trên clean, cùng các checkpoint linear đạt Top‑1 **95,65% ở row 2** và **94,73% ở row 3** trước khi hiệu chỉnh z-score. Bước hiệu chỉnh làm giảm tương ứng **1,29** và **1,19 điểm %**, tính từ điểm chưa làm tròn. Trên DISCOp21, kết quả này ủng hộ giữ các kết quả row 7–8 như bằng chứng theo split và đánh giá riêng tác dụng của hiệu chỉnh trước khi chọn cấu hình chung. [Điểm theo metric và đối thủ](../peer_noise_transfer/fixed_policy_benchmark.csv) · [Run row 2](../peer_noise_transfer/training/20261129T182212Z/peer_linear_row2/summary.json) · [Run row 3](../peer_noise_transfer/training/20261129T184154Z/peer_linear_row3/summary.json)

### Kết quả adjusted trên row 4/5 và 6

Hai split có cùng tập train SLG trên bốn feeder nguồn và cùng cấu hình chia validation với row 2, nên dùng lại ba checkpoint row 2 tương ứng với seed 42, 123, 456. Cả hai được chấm trực tiếp trên EPRIckt24 bằng cùng quy tắc suy luận adjusted. Tập clean gồm 15.044 ca SLG cho row 4/5 và 2.928 ca LLG cho row 6. Mỗi mức nhiễu dùng 1.024 ca cố định của split đó.

| Row | Điều kiện | Top‑1 adjusted | Top‑1 cao nhất của model đối chiếu | Chênh lệch (điểm %) | Metrics adjusted dẫn |
| --- | --- | ---: | --- | ---: | ---: |
| 4/5 | Clean | 89,63% | 87,06% · PeerGNN no-depth | +2,56 | 6/6 |
| 4/5 | 40 dB | 86,56% | 64,16% · GAT raw9 | +22,40 | 6/6 |
| 4/5 | 30 dB | 72,72% | 60,22% · GAT raw9 | +12,50 | 6/6 |
| 4/5 | 20 dB | 42,74% | 33,63% · GraphSAGE f43 | +9,11 | 6/6 |
| 6 | Clean | 72,56% | 70,45% · PeerGNN no-depth | +2,12 | 4/6 |
| 6 | 40 dB | 71,94% | 65,79% · GraphSAGE f43 | +6,15 | 6/6 |
| 6 | 30 dB | 68,46% | 62,14% · GraphSAGE f43 | +6,32 | 6/6 |
| 6 | 20 dB | 54,92% | 44,17% · GraphSAGE f43 | +10,74 | 6/6 |

Trên row 6 clean, PeerGNN no-depth dẫn **Top‑5 (84,39% so với 84,13%)** và **F1-weighted (71,74% so với 70,86%)**. Gộp toàn benchmark theo bảy split phân biệt, adjusted dẫn **107/168 phép so sánh metric** trên 28 điều kiện. Riêng EPRIckt24 ở row 4/5, 6, 7 và 8, cấu hình này dẫn **72/72 phép so sánh dưới nhiễu Gaussian**. [Điểm theo metric và đối thủ](../peer_noise_transfer/fixed_policy_benchmark.csv) · [Run checkpoint dùng chung](../peer_noise_transfer/training/20261129T182212Z/peer_linear_row2/summary.json)

## LL → LLG

### Clean · toàn bộ 2.928 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | **64,65 ± 4,52** | **76,14 ± 1,12** | **78,15 ± 0,95** | **63,26 ± 3,74** | **14,33 ± 3,69** | **15,73 ± 4,21** |
| GATv2 f43 | 59,73 ± 8,02 | 72,10 ± 1,98 | 75,38 ± 2,15 | 59,56 ± 6,37 | 16,67 ± 8,60 | 19,85 ± 6,32 |
| PathFit fixed | 59,57 ± 4,55 | 72,78 ± 1,03 | 77,46 ± 1,03 | 59,93 ± 3,69 | 14,42 ± 2,86 | 18,35 ± 1,74 |
| PathFit raw_gate | 58,72 ± 5,07 | 72,72 ± 1,89 | 77,17 ± 2,08 | 59,74 ± 4,96 | 14,93 ± 2,55 | 19,21 ± 0,04 |
| PeerGNN + depth | 58,20 ± 1,19 | 71,15 ± 3,03 | 75,69 ± 2,77 | 59,14 ± 1,54 | 15,39 ± 1,15 | 20,84 ± 5,30 |
| PeerGNN + mean_depth | 57,95 ± 6,22 | 72,20 ± 1,80 | 76,49 ± 1,09 | 59,24 ± 5,59 | 15,83 ± 3,03 | 18,12 ± 1,52 |
| PeerGNN + combined | 57,66 ± 5,24 | 72,42 ± 1,49 | 76,71 ± 0,96 | 59,08 ± 4,59 | 15,64 ± 2,55 | 18,23 ± 0,25 |
| PathFit gate | 57,49 ± 4,73 | 72,23 ± 1,00 | 76,79 ± 1,50 | 58,50 ± 4,01 | 15,63 ± 3,24 | 19,65 ± 1,34 |
| GGNN f43 | 57,40 ± 11,40 | 70,75 ± 3,41 | 74,11 ± 2,08 | 57,77 ± 10,12 | 25,87 ± 18,80 | 29,23 ± 16,13 |
| PathFit gate · hoán vị điện áp | 57,40 ± 4,74 | 72,22 ± 1,05 | 76,81 ± 1,53 | 58,40 ± 4,03 | 15,61 ± 3,24 | 19,76 ± 1,26 |
| PeerGNN no-depth + Gaussian | 57,06 ± 1,57 | 71,98 ± 2,57 | 76,32 ± 2,41 | 57,89 ± 1,00 | 16,04 ± 1,23 | 21,09 ± 5,83 |
| PeerGNN + local_peak | 57,02 ± 0,96 | 72,09 ± 2,67 | 76,22 ± 2,34 | 58,08 ± 0,85 | 16,11 ± 0,75 | 20,67 ± 5,08 |
| PeerGNN + wide | 56,34 ± 0,56 | 71,32 ± 2,45 | 75,90 ± 2,58 | 57,59 ± 0,94 | 16,22 ± 1,01 | 20,09 ± 5,30 |
| PeerGNN + mean | 55,58 ± 6,68 | 72,06 ± 1,77 | 76,68 ± 0,79 | 57,45 ± 5,77 | 17,22 ± 3,01 | 19,58 ± 1,20 |
| PeerGNN scale augmentation | 54,69 ± 3,48 | 70,59 ± 2,99 | 73,85 ± 2,68 | 56,23 ± 4,34 | 18,09 ± 2,53 | 19,20 ± 2,83 |
| PeerRerank | 54,14 ± 9,90 | 65,40 ± 4,01 | 69,42 ± 4,37 | 55,85 ± 10,81 | 17,61 ± 6,62 | 18,71 ± 6,65 |
| PeerGNN + joint | 53,75 ± 4,10 | 70,39 ± 3,19 | 74,83 ± 2,54 | 55,90 ± 2,76 | 18,15 ± 1,91 | 22,23 ± 4,61 |
| PeerGNN no-depth | 53,18 ± 10,65 | 63,79 ± 9,40 | 67,70 ± 9,48 | 54,82 ± 10,03 | 17,83 ± 5,52 | 19,06 ± 6,01 |
| contrast_gnn_row7_angle | 52,44 ± 5,09 | 70,84 ± 2,51 | 74,51 ± 1,96 | 53,28 ± 5,07 | 18,72 ± 4,55 | 19,72 ± 4,20 |
| PeerGNN fixed2 | 52,20 ± 4,82 | 68,73 ± 0,46 | 72,76 ± 0,70 | 53,69 ± 5,90 | 17,76 ± 3,67 | 19,14 ± 4,00 |
| contrast_gnn_row7_align | 42,90 ± 9,12 | 53,61 ± 11,23 | 56,56 ± 11,59 | 44,77 ± 10,19 | 24,53 ± 7,51 | 25,76 ± 7,76 |
| PeerGNN angle dropout | 42,44 ± 19,00 | 61,48 ± 12,71 | 65,63 ± 10,74 | 42,71 ± 20,25 | 23,18 ± 9,78 | 23,83 ± 9,87 |
| PeerGNN | 41,55 ± 11,43 | 59,19 ± 9,64 | 64,25 ± 8,08 | 42,89 ± 13,32 | 26,40 ± 8,48 | 27,23 ± 8,27 |
| PeerGNN no-edge | 35,68 ± 5,35 | 51,66 ± 11,45 | 56,42 ± 11,34 | 36,83 ± 2,34 | 24,64 ± 1,03 | 26,92 ± 0,83 |
| PeerRerank no-edge | 34,93 ± 9,39 | 47,27 ± 6,14 | 53,14 ± 3,80 | 36,26 ± 12,11 | 29,36 ± 3,42 | 32,84 ± 1,82 |
| PeerGNN masked angles | 17,43 ± 7,59 | 35,75 ± 11,31 | 40,07 ± 9,23 | 16,40 ± 5,98 | 36,11 ± 2,64 | 38,84 ± 3,52 |
| Edge cut · cộng đủ bốn nhóm | 6,66 ± 3,82 | 8,83 ± 5,08 | 11,89 ± 4,02 | 7,53 ± 4,59 | 57,71 ± 1,98 | 56,25 ± 2,11 |
| Edge cut · bỏ nhóm mạnh nhất | 2,38 ± 0,79 | 5,43 ± 1,63 | 7,01 ± 2,12 | 2,64 ± 0,94 | 65,29 ± 5,27 | 58,22 ± 3,08 |
| PathFit fit_only | 0,14 ± 0,00 | 0,20 ± 0,00 | 0,27 ± 0,00 | 0,14 ± 0,00 | 44,76 ± 0,50 | 69,21 ± 0,02 |

### Clean · tập con cố định 1.024 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | **65,01 ± 4,04** | **75,72 ± 1,16** | 77,44 ± 1,10 | **63,55 ± 3,64** | 14,40 ± 3,35 | **15,84 ± 4,17** |
| PathFit fixed | 61,07 ± 5,45 | 74,32 ± 0,70 | **78,87 ± 0,60** | 60,25 ± 5,38 | **14,18 ± 3,20** | 18,15 ± 1,70 |
| GATv2 f43 | 60,16 ± 8,25 | 72,27 ± 2,20 | 75,10 ± 2,16 | 59,30 ± 7,39 | 16,78 ± 9,08 | 19,95 ± 6,90 |
| PathFit raw_gate | 59,83 ± 5,81 | 74,71 ± 2,11 | 78,26 ± 1,87 | 59,42 ± 5,77 | 15,00 ± 2,89 | 19,17 ± 0,28 |
| PeerGNN + depth | 59,34 ± 0,73 | 72,69 ± 2,95 | 77,12 ± 2,34 | 58,90 ± 0,40 | 15,05 ± 0,79 | — |
| PeerGNN + mean_depth | 58,95 ± 6,16 | 73,93 ± 1,72 | 77,99 ± 1,51 | 58,58 ± 6,12 | 15,79 ± 3,47 | — |
| PeerGNN + combined | 58,79 ± 5,44 | 74,19 ± 0,91 | 78,78 ± 0,39 | 58,59 ± 5,25 | 15,54 ± 3,22 | — |
| PathFit gate | 58,76 ± 5,47 | 74,28 ± 0,84 | 77,96 ± 1,35 | 58,29 ± 5,31 | 15,41 ± 3,74 | 19,59 ± 1,74 |
| PathFit gate · hoán vị điện áp | 58,66 ± 5,49 | 74,22 ± 0,80 | 77,90 ± 1,40 | 58,23 ± 5,35 | 15,48 ± 3,80 | 19,72 ± 1,66 |
| PeerGNN + local_peak | 58,40 ± 1,29 | 73,96 ± 2,06 | 77,25 ± 1,71 | 57,89 ± 1,53 | 15,73 ± 0,79 | — |
| PeerGNN no-depth + Gaussian | 58,24 ± 2,05 | 73,80 ± 2,18 | 77,54 ± 1,88 | 57,58 ± 1,96 | 15,72 ± 1,20 | 21,13 ± 5,89 |
| GGNN f43 | 57,78 ± 12,44 | 71,09 ± 3,72 | 74,38 ± 2,55 | 57,02 ± 11,76 | 26,02 ± 19,74 | 29,18 ± 16,68 |
| PeerGNN + wide | 57,49 ± 0,65 | 73,08 ± 1,83 | 77,25 ± 1,78 | 57,08 ± 1,22 | 15,92 ± 0,64 | — |
| PeerGNN + mean | 57,00 ± 6,84 | 73,89 ± 1,62 | 78,29 ± 1,05 | 57,08 ± 6,25 | 17,10 ± 3,47 | — |
| PeerRerank | 55,08 ± 9,96 | 66,05 ± 3,40 | 69,99 ± 4,29 | 55,15 ± 10,44 | 17,25 ± 6,72 | 18,23 ± 6,73 |
| PeerGNN + joint | 54,69 ± 3,90 | 72,36 ± 2,70 | 76,07 ± 2,05 | 54,81 ± 3,06 | 18,22 ± 2,31 | — |
| PeerGNN no-depth | 53,84 ± 10,31 | 64,58 ± 8,83 | 68,88 ± 9,48 | 53,84 ± 9,78 | 17,34 ± 5,08 | 18,60 ± 5,78 |
| Edge cut · cộng đủ bốn nhóm | 7,06 ± 4,96 | 8,95 ± 6,14 | 12,34 ± 4,37 | 7,42 ± 5,59 | 58,86 ± 2,47 | 57,38 ± 2,15 |
| Edge cut · bỏ nhóm mạnh nhất | 2,54 ± 0,43 | 5,66 ± 1,27 | 7,29 ± 1,84 | 2,50 ± 0,38 | 66,18 ± 4,77 | 59,05 ± 3,02 |
| PathFit fit_only | 0,29 ± 0,00 | 0,39 ± 0,00 | 0,39 ± 0,00 | 0,29 ± 0,00 | 44,15 ± 0,49 | 68,78 ± 0,02 |

### Gaussian 40 dB · 1.024 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GATv2 f43 | **60,97 ± 3,29** | 70,57 ± 3,85 | 73,27 ± 3,41 | **59,72 ± 2,52** | **15,06 ± 2,71** | 20,22 ± 2,51 |
| GGNN f43 | **60,97 ± 3,25** | 71,09 ± 1,90 | 74,15 ± 0,59 | 59,41 ± 2,66 | 20,46 ± 8,82 | 22,42 ± 7,88 |
| GraphSAGE f43 | 60,35 ± 1,88 | **74,87 ± 1,90** | **76,73 ± 1,68** | 57,96 ± 1,86 | 16,82 ± 1,49 | **17,54 ± 1,59** |
| PeerGNN no-depth + Gaussian | 51,24 ± 3,01 | 69,01 ± 2,51 | 74,19 ± 2,10 | 51,29 ± 3,71 | 20,14 ± 1,56 | 23,38 ± 1,59 |
| PeerRerank | 21,29 ± 8,27 | 28,06 ± 6,84 | 32,81 ± 7,86 | 22,33 ± 9,51 | 34,44 ± 4,32 | 34,91 ± 3,98 |
| PeerGNN no-depth | 19,21 ± 8,56 | 24,97 ± 10,11 | 29,23 ± 11,32 | 20,07 ± 8,76 | 36,57 ± 4,47 | 37,17 ± 4,60 |
| Edge cut · cộng đủ bốn nhóm | 10,12 ± 1,67 | 14,45 ± 2,25 | 17,71 ± 1,62 | 10,16 ± 1,73 | 53,93 ± 2,24 | 56,98 ± 2,16 |
| Edge cut · bỏ nhóm mạnh nhất | 2,67 ± 0,59 | 5,40 ± 1,04 | 7,06 ± 1,49 | 2,38 ± 0,60 | 60,28 ± 3,79 | 57,52 ± 2,29 |

### Gaussian 30 dB · 1.024 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | **58,50 ± 1,86** | **73,21 ± 2,55** | **74,97 ± 2,61** | **56,90 ± 1,80** | 17,77 ± 1,42 | **18,40 ± 1,49** |
| GGNN f43 | 57,68 ± 2,70 | 69,99 ± 1,27 | 73,05 ± 1,06 | 56,09 ± 2,38 | 18,19 ± 2,61 | 19,78 ± 2,68 |
| GATv2 f43 | 57,39 ± 3,02 | 69,60 ± 3,26 | 72,95 ± 2,71 | 56,50 ± 1,95 | **17,00 ± 2,16** | 20,07 ± 1,66 |
| PathFit fixed | 45,87 ± 2,20 | 61,69 ± 1,04 | 68,16 ± 1,28 | 46,46 ± 3,52 | 22,50 ± 1,87 | 24,70 ± 0,92 |
| PeerGNN no-depth + Gaussian | 43,91 ± 3,21 | 61,36 ± 2,14 | 67,87 ± 1,86 | 44,24 ± 4,01 | 23,71 ± 1,60 | 25,78 ± 0,73 |
| PathFit raw_gate | 43,59 ± 6,69 | 59,99 ± 3,25 | 67,19 ± 2,25 | 44,03 ± 6,67 | 24,03 ± 4,01 | 26,45 ± 3,06 |
| PathFit gate | 41,70 ± 5,97 | 58,79 ± 2,98 | 66,02 ± 1,99 | 42,38 ± 6,35 | 24,96 ± 3,53 | 26,84 ± 3,23 |
| PathFit gate · hoán vị điện áp | 41,67 ± 5,92 | 58,92 ± 3,01 | 66,05 ± 1,94 | 42,33 ± 6,36 | 25,00 ± 3,59 | 26,85 ± 3,24 |
| Edge cut · cộng đủ bốn nhóm | 9,70 ± 3,10 | 14,19 ± 3,23 | 17,35 ± 3,71 | 9,56 ± 2,81 | 59,99 ± 14,34 | 58,30 ± 3,40 |
| PeerRerank | 8,63 ± 4,92 | 15,07 ± 8,82 | 18,26 ± 10,62 | 8,68 ± 5,36 | 40,07 ± 2,84 | 40,51 ± 2,68 |
| PeerGNN no-depth | 5,34 ± 4,16 | 9,41 ± 7,44 | 12,66 ± 9,67 | 5,16 ± 4,15 | 43,31 ± 2,63 | 43,65 ± 3,12 |
| Edge cut · bỏ nhóm mạnh nhất | 1,92 ± 1,16 | 4,75 ± 2,51 | 6,09 ± 2,97 | 1,57 ± 1,09 | 65,60 ± 16,89 | 59,10 ± 4,03 |
| PathFit fit_only | 0,10 ± 0,00 | 0,20 ± 0,00 | 0,20 ± 0,00 | 0,13 ± 0,00 | 57,26 ± 0,21 | 71,53 ± 0,01 |

### Gaussian 20 dB · 1.024 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GGNN f43 | **41,63 ± 6,11** | **55,83 ± 4,11** | **60,97 ± 2,21** | **41,82 ± 5,68** | **28,48 ± 5,85** | **33,93 ± 7,04** |
| GraphSAGE f43 | 37,89 ± 4,75 | 49,74 ± 4,72 | 53,94 ± 5,02 | 38,23 ± 4,50 | 38,68 ± 5,02 | 39,10 ± 4,42 |
| GATv2 f43 | 28,58 ± 5,58 | 39,29 ± 7,22 | 44,53 ± 7,42 | 29,70 ± 5,42 | 44,80 ± 3,56 | 45,99 ± 3,44 |
| PeerGNN no-depth + Gaussian | 10,68 ± 2,42 | 19,11 ± 3,26 | 24,87 ± 3,62 | 10,97 ± 2,34 | 45,38 ± 1,16 | 45,81 ± 1,40 |
| Edge cut · cộng đủ bốn nhóm | 8,72 ± 1,49 | 12,70 ± 1,89 | 14,94 ± 1,86 | 7,85 ± 1,12 | 57,27 ± 8,44 | 58,33 ± 2,36 |
| PeerRerank | 2,31 ± 2,22 | 3,87 ± 2,97 | 5,31 ± 4,28 | 2,58 ± 2,52 | 48,99 ± 2,40 | 48,80 ± 2,34 |
| Edge cut · bỏ nhóm mạnh nhất | 1,30 ± 0,34 | 3,68 ± 0,71 | 4,98 ± 1,15 | 0,91 ± 0,11 | 67,65 ± 12,16 | 62,11 ± 4,62 |
| PeerGNN no-depth | 0,65 ± 0,63 | 1,20 ± 1,24 | 1,73 ± 1,98 | 0,67 ± 0,78 | 54,68 ± 2,61 | 55,04 ± 3,21 |


## LLL → LLG

### Clean · toàn bộ 2.928 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GATv2 f43 | **56,17 ± 7,84** | **63,39 ± 9,29** | **66,34 ± 10,37** | **62,03 ± 5,90** | **20,03 ± 5,92** | 24,33 ± 3,60 |
| GGNN f43 | 52,08 ± 3,79 | 60,52 ± 2,91 | 63,23 ± 2,32 | 56,62 ± 4,40 | 30,77 ± 10,07 | 31,37 ± 9,05 |
| GraphSAGE f43 | 51,83 ± 4,11 | 58,17 ± 4,74 | 60,93 ± 5,30 | 59,66 ± 3,14 | 20,67 ± 2,09 | **23,25 ± 0,81** |
| PeerGNN fixed2 | 47,54 ± 3,75 | 54,92 ± 5,03 | 57,91 ± 4,33 | 54,85 ± 4,40 | 23,44 ± 0,83 | 26,72 ± 1,37 |
| PeerGNN angle dropout | 47,38 ± 1,95 | 59,30 ± 2,67 | 63,40 ± 2,77 | 51,83 ± 2,92 | 21,86 ± 0,86 | 23,48 ± 0,64 |
| PathFit raw_gate | 46,15 ± 2,32 | 53,71 ± 4,69 | 57,60 ± 4,79 | 53,08 ± 1,35 | 25,97 ± 4,64 | 28,82 ± 3,88 |
| PathFit fixed | 46,12 ± 3,00 | 53,65 ± 5,35 | 58,01 ± 5,52 | 52,95 ± 0,66 | 25,44 ± 4,56 | 28,53 ± 3,79 |
| PathFit gate · hoán vị điện áp | 46,10 ± 2,12 | 53,49 ± 4,37 | 57,22 ± 4,75 | 53,07 ± 1,50 | 26,23 ± 4,31 | 28,72 ± 3,97 |
| PathFit gate | 46,08 ± 2,15 | 53,54 ± 4,42 | 57,24 ± 4,74 | 53,03 ± 1,43 | 26,19 ± 4,31 | 28,69 ± 3,96 |
| PeerGNN | 45,58 ± 4,72 | 53,01 ± 6,78 | 57,24 ± 7,63 | 54,21 ± 3,07 | 26,88 ± 6,00 | 27,79 ± 4,05 |
| PeerGNN + local_peak | 45,57 ± 2,58 | 53,43 ± 4,22 | 57,93 ± 3,35 | 51,93 ± 0,88 | 25,30 ± 4,29 | 28,44 ± 4,61 |
| PeerGNN + mean | 45,51 ± 2,50 | 53,18 ± 4,00 | 57,43 ± 3,00 | 51,91 ± 0,88 | 25,27 ± 4,28 | 28,42 ± 4,53 |
| PeerGNN + joint | 45,45 ± 2,57 | 53,05 ± 4,08 | 57,43 ± 2,87 | 51,84 ± 0,82 | 25,23 ± 4,45 | 28,43 ± 4,73 |
| PeerGNN + mean_depth | 45,42 ± 2,31 | 53,72 ± 4,36 | 57,78 ± 3,72 | 52,35 ± 1,33 | 25,71 ± 5,68 | 28,53 ± 4,80 |
| PeerGNN no-depth + Gaussian | 45,40 ± 2,44 | 53,32 ± 4,09 | 57,72 ± 2,96 | 51,70 ± 1,21 | 25,25 ± 4,26 | 28,43 ± 4,54 |
| PeerGNN + depth | 45,34 ± 2,33 | 53,56 ± 4,10 | 57,64 ± 3,56 | 52,16 ± 1,02 | 25,75 ± 5,65 | 28,43 ± 4,87 |
| PeerGNN + combined | 45,22 ± 2,57 | 52,97 ± 4,14 | 57,40 ± 3,01 | 51,62 ± 1,14 | 25,48 ± 4,34 | 28,58 ± 4,51 |
| PeerGNN + wide | 45,13 ± 2,23 | 53,14 ± 3,97 | 57,55 ± 2,78 | 51,75 ± 1,28 | 25,55 ± 4,12 | 28,68 ± 4,39 |
| PeerGNN no-depth | 44,21 ± 1,50 | 47,69 ± 1,89 | 50,23 ± 2,27 | 54,76 ± 1,28 | 27,50 ± 2,53 | 31,69 ± 2,94 |
| Edge cut · cộng đủ bốn nhóm | 37,53 ± 2,04 | 44,57 ± 2,66 | 46,57 ± 1,83 | 47,62 ± 2,72 | 36,18 ± 1,22 | 46,15 ± 1,69 |
| PeerGNN masked angles | 25,65 ± 3,64 | 45,97 ± 6,80 | 50,47 ± 6,18 | 23,45 ± 3,26 | 33,50 ± 3,77 | 37,39 ± 4,44 |
| Edge cut · bỏ nhóm mạnh nhất | 6,61 ± 2,62 | 10,79 ± 4,58 | 13,08 ± 4,61 | 7,76 ± 3,30 | 71,77 ± 10,49 | 70,75 ± 8,28 |
| PathFit fit_only | 0,14 ± 0,00 | 0,20 ± 0,00 | 0,27 ± 0,00 | 0,14 ± 0,00 | 45,19 ± 0,00 | 69,37 ± 0,05 |

### Clean · tập con cố định 1.024 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GATv2 f43 | **56,54 ± 7,55** | **64,58 ± 9,58** | **67,35 ± 10,46** | **59,00 ± 6,65** | **19,67 ± 6,32** | 23,90 ± 4,09 |
| GGNN f43 | 53,35 ± 4,69 | 61,85 ± 3,42 | 64,91 ± 2,85 | 55,32 ± 5,00 | 29,93 ± 9,65 | 30,61 ± 8,52 |
| GraphSAGE f43 | 52,90 ± 4,56 | 59,64 ± 5,58 | 61,75 ± 5,86 | 56,86 ± 3,90 | 20,18 ± 2,71 | **22,68 ± 1,34** |
| PathFit fixed | 47,10 ± 2,78 | 53,35 ± 4,93 | 57,71 ± 5,42 | 49,71 ± 0,44 | 25,50 ± 4,61 | 28,46 ± 3,66 |
| PathFit gate | 47,07 ± 2,09 | 53,45 ± 4,25 | 57,06 ± 4,40 | 49,76 ± 1,03 | 26,32 ± 4,37 | 28,63 ± 3,82 |
| PathFit gate · hoán vị điện áp | 47,07 ± 1,99 | 53,35 ± 4,11 | 56,97 ± 4,45 | 49,78 ± 1,11 | 26,42 ± 4,37 | 28,66 ± 3,83 |
| PathFit raw_gate | 46,91 ± 2,25 | 53,68 ± 4,22 | 57,23 ± 4,32 | 49,68 ± 0,52 | 26,01 ± 4,67 | 28,76 ± 3,73 |
| PeerGNN + mean_depth | 46,00 ± 2,37 | 53,84 ± 4,03 | 57,58 ± 3,64 | 48,65 ± 0,44 | 26,00 ± 5,71 | — |
| PeerGNN + depth | 45,96 ± 2,35 | 53,55 ± 3,67 | 57,52 ± 3,25 | 48,52 ± 0,34 | 25,97 ± 5,66 | — |
| PeerGNN + local_peak | 45,90 ± 2,63 | 53,84 ± 4,03 | 58,30 ± 3,23 | 48,29 ± 0,28 | 25,55 ± 4,37 | — |
| PeerGNN + joint | 45,87 ± 2,81 | 53,61 ± 4,23 | 57,75 ± 2,89 | 48,17 ± 0,33 | 25,50 ± 4,73 | — |
| PeerGNN + mean | 45,83 ± 2,59 | 53,65 ± 4,01 | 57,91 ± 3,01 | 48,14 ± 0,14 | 25,50 ± 4,44 | — |
| PeerGNN no-depth + Gaussian | 45,77 ± 2,52 | 53,74 ± 3,94 | 58,17 ± 2,78 | 48,12 ± 0,48 | 25,54 ± 4,41 | 28,39 ± 4,30 |
| PeerGNN + combined | 45,57 ± 2,60 | 53,35 ± 3,93 | 57,81 ± 3,09 | 47,94 ± 0,41 | 25,86 ± 4,48 | — |
| PeerGNN + wide | 45,31 ± 2,09 | 53,22 ± 3,48 | 58,14 ± 2,67 | 47,84 ± 0,31 | 25,86 ± 4,24 | — |
| PeerGNN no-depth | 44,99 ± 1,89 | 48,60 ± 2,20 | 50,88 ± 2,30 | 50,64 ± 1,45 | 27,35 ± 2,61 | 31,28 ± 2,80 |
| Edge cut · cộng đủ bốn nhóm | 37,66 ± 1,97 | 44,34 ± 2,70 | 46,09 ± 1,82 | 43,34 ± 2,24 | 37,38 ± 1,20 | 46,94 ± 1,74 |
| Edge cut · bỏ nhóm mạnh nhất | 5,66 ± 2,11 | 9,77 ± 4,42 | 11,91 ± 4,57 | 6,22 ± 2,40 | 73,16 ± 10,59 | 71,89 ± 7,95 |
| PathFit fit_only | 0,29 ± 0,00 | 0,39 ± 0,00 | 0,39 ± 0,00 | 0,29 ± 0,00 | 44,56 ± 0,00 | 68,97 ± 0,05 |

### Gaussian 40 dB · 1.024 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GATv2 f43 | **46,16 ± 1,33** | 52,38 ± 1,31 | 54,98 ± 1,53 | **51,11 ± 0,53** | 27,34 ± 0,58 | 31,12 ± 1,41 |
| PeerGNN no-depth + Gaussian | 45,51 ± 2,31 | **53,42 ± 4,88** | **57,71 ± 5,36** | 47,72 ± 0,36 | 25,89 ± 4,75 | **28,43 ± 3,56** |
| GraphSAGE f43 | 45,48 ± 0,49 | 51,14 ± 0,71 | 53,52 ± 0,43 | 50,62 ± 0,28 | 26,66 ± 1,67 | 28,44 ± 2,86 |
| PeerGNN no-depth | 42,81 ± 0,54 | 47,33 ± 1,00 | 49,80 ± 1,44 | 47,77 ± 1,52 | **25,22 ± 0,20** | 30,07 ± 3,86 |
| Edge cut · cộng đủ bốn nhóm | 39,23 ± 1,94 | 45,67 ± 2,09 | 48,01 ± 1,94 | 44,75 ± 2,17 | 35,10 ± 2,39 | 45,04 ± 1,80 |
| GGNN f43 | 36,00 ± 7,74 | 44,04 ± 8,14 | 46,84 ± 7,65 | 40,16 ± 7,99 | 45,80 ± 2,77 | 46,56 ± 2,03 |
| Edge cut · bỏ nhóm mạnh nhất | 12,30 ± 8,27 | 17,97 ± 11,24 | 21,26 ± 11,31 | 13,73 ± 9,56 | 64,52 ± 7,27 | 68,79 ± 6,75 |

### Gaussian 30 dB · 1.024 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | **43,13 ± 0,96** | 49,38 ± 1,13 | 51,63 ± 1,29 | **48,28 ± 0,48** | 30,16 ± 2,42 | 31,88 ± 3,02 |
| GATv2 f43 | 42,87 ± 1,25 | **49,93 ± 1,35** | 52,15 ± 1,13 | 48,00 ± 0,61 | 30,93 ± 1,59 | 34,67 ± 1,54 |
| PathFit gate · hoán vị điện áp | 42,64 ± 2,67 | 49,74 ± 4,02 | **52,86 ± 4,60** | 45,17 ± 1,21 | 28,69 ± 4,29 | 29,53 ± 2,98 |
| PathFit gate | 42,61 ± 2,68 | 49,71 ± 3,96 | **52,86 ± 4,60** | 45,13 ± 1,23 | 28,70 ± 4,27 | 29,52 ± 2,97 |
| PathFit raw_gate | 42,58 ± 2,84 | 49,77 ± 4,17 | 52,83 ± 4,86 | 44,98 ± 1,17 | 28,75 ± 4,38 | 29,61 ± 2,95 |
| PathFit fixed | 42,45 ± 3,22 | 49,87 ± 4,33 | 52,80 ± 4,55 | 44,80 ± 1,59 | **28,17 ± 4,43** | **29,47 ± 2,71** |
| PeerGNN no-depth + Gaussian | 41,67 ± 3,06 | 48,96 ± 3,49 | 52,77 ± 4,08 | 43,79 ± 1,48 | 28,21 ± 4,18 | 29,47 ± 2,94 |
| PeerGNN no-depth | 39,58 ± 0,72 | 45,70 ± 0,61 | 48,18 ± 1,37 | 43,94 ± 0,99 | 28,65 ± 0,15 | 31,63 ± 2,89 |
| Edge cut · cộng đủ bốn nhóm | 36,46 ± 1,47 | 43,16 ± 2,05 | 45,48 ± 1,81 | 41,35 ± 1,44 | 33,04 ± 2,43 | 46,17 ± 2,20 |
| GGNN f43 | 30,44 ± 8,39 | 38,83 ± 6,89 | 41,89 ± 6,59 | 34,18 ± 9,55 | 45,76 ± 2,29 | 46,62 ± 3,14 |
| Edge cut · bỏ nhóm mạnh nhất | 11,10 ± 7,49 | 16,73 ± 10,36 | 19,73 ± 11,58 | 12,31 ± 8,70 | 68,17 ± 2,53 | 69,78 ± 4,13 |
| PathFit fit_only | 0,10 ± 0,00 | 0,20 ± 0,00 | 0,20 ± 0,00 | 0,13 ± 0,00 | 55,98 ± 0,15 | 71,41 ± 0,04 |

### Gaussian 20 dB · 1.024 ca

| Mô hình | Top‑1 (%) ↑ | Top‑3 (%) ↑ | Top‑5 (%) ↑ | F1-weighted (%) ↑ | BBE (hop) ↓ | WBE (hop) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GraphSAGE f43 | **30,53 ± 2,74** | **37,04 ± 2,26** | **40,72 ± 2,31** | **33,60 ± 2,66** | 39,61 ± 2,48 | 40,69 ± 2,74 |
| GATv2 f43 | 28,16 ± 1,33 | 36,00 ± 0,56 | 38,93 ± 0,74 | 30,81 ± 1,23 | 39,89 ± 0,45 | 43,34 ± 1,09 |
| PeerGNN no-depth | 21,35 ± 1,42 | 29,36 ± 1,94 | 33,82 ± 2,40 | 23,34 ± 1,32 | **38,09 ± 1,24** | **38,63 ± 1,21** |
| GGNN f43 | 20,31 ± 8,32 | 28,19 ± 7,60 | 31,32 ± 8,00 | 22,20 ± 8,69 | 47,34 ± 6,29 | 48,20 ± 6,49 |
| PeerGNN no-depth + Gaussian | 17,48 ± 7,04 | 25,91 ± 7,02 | 30,34 ± 6,47 | 18,81 ± 7,99 | 42,12 ± 5,38 | 43,05 ± 5,62 |
| Edge cut · cộng đủ bốn nhóm | 11,88 ± 0,91 | 17,94 ± 1,61 | 20,51 ± 1,37 | 13,12 ± 0,98 | 48,01 ± 2,58 | 51,32 ± 1,78 |
| Edge cut · bỏ nhóm mạnh nhất | 3,39 ± 1,53 | 6,58 ± 3,02 | 8,92 ± 3,69 | 3,48 ± 1,98 | 72,26 ± 1,70 | 70,08 ± 3,32 |

## Nguồn số liệu

- [Điểm clean theo mô hình](fault_transfer_ranking.csv) · [Điểm clean của các nhánh feature theo seed](peer_cross_fault_clean_by_seed.csv)
- [PathFit theo mô hình](../peer_path_fit/20261128T043940265096Z/interim/summary.csv) · [Dự đoán PathFit từng ca](../peer_path_fit/20261128T043940265096Z/scoring/)
- [Benchmark nhiễu theo seed](../paper_noise/results/by_seed.csv) · [Tập con LL → LLG](../paper_noise/results/cohort_row7.json) · [Tập con LLL → LLG](../paper_noise/results/cohort_row8.json)
- Thử feature dùng phép chấm nhiễu riêng. [Báo cáo EPRIckt24 và DISCOp21](../peer_fault_features/to-llg-full/results.md) · [Điểm thử feature ở clean, 40 và 30 dB](../peer_fault_features/to-llg-full/summary.csv)
