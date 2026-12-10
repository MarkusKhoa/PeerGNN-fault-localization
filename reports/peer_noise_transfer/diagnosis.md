# Chẩn đoán PeerGNN no-depth + Gaussian trên EPRIckt24

Sai khác bên dưới là Top‑1 của PeerGNN trừ baseline, theo điểm phần trăm. Chẩn đoán dùng nhãn của các ca đã chấm để phân tích lỗi hồi cứu. Nhãn và phần trăm thứ hạng tại nút thật chỉ phục vụ phân tích.

| Split clean | Nhóm ca | Số ca mỗi seed | Baseline | Chênh Top‑1 trung bình 3 seed |
|---|---|---:|---|---:|
| SLG → SLG (row 4/5) | Độ sâu 0–51 hop | 3.798 | GraphSAGE f43 | +3,9 |
| SLG → SLG (row 4/5) | Độ sâu trên 110 hop | 3.756 | GraphSAGE f43 | −23,9 |
| LL → LLG | Mức tăng dòng tại nút thật trên phân vị 99 của feeder | 1.819 | GraphSAGE f43 | −19,4 |
| LLL → LLG | Cùng nhóm tăng dòng | 1.819 | GATv2 f43 | −17,3 |

Trên row 7, ở 20 dB, khoảng cách với GGNN là −46,3 điểm trong nhóm tăng dòng mạnh và −5,3 điểm ở các ca còn lại. Ở 40 dB hai giá trị là −21,9 và +10,6 điểm. Nhóm được xác định từ snapshot clean của cùng sự kiện. Lượt phát lại ba model trên row 7 khớp Top‑1 với bảng benchmark đã lưu ở cả 27 tổ hợp model, seed và dB.

Trong dữ liệu phát hành, kênh 0 và 4 là độ lớn dòng lúc fault và trước fault. Vector 43 chiều có hiệu dòng mang dấu. Phần tạo hạng và đặc trưng cạnh dùng trị tuyệt đối của hiệu dòng, trong khi độ sụt áp có hạng mang dấu. Kết quả phân nhóm gợi ý thử bổ sung hạng của hiệu dòng mang dấu vào cạnh. Dữ liệu hiện có cho thấy tương quan với lỗi. Việc quy nguyên nhân cho cách biểu diễn cần đối chứng với cùng cấu hình train.

Lượt thử đầu mở dải augmentation từ 35–45 sang 18–45 dB với xác suất thêm nhiễu giữ ở 50%. Trên tập con cố định row 7, seed 42, Top‑1 tại 20 dB tăng từ 9,28% lên 16,41%. Clean giảm từ 60,25% xuống 52,05%. Cần kết quả các seed còn lại để đánh giá mức đánh đổi.

[Ca clean theo nhóm và seed](paired_clean.csv) · [Ca nhiễu row 7 theo nhóm và seed](row7_noise_current.csv) · [Điểm checkpoint đầu tiên](training/20261129T155156Z/noise/row7_42.csv)

## Kết quả ba seed trên LL → LLG

Giữ kiến trúc no-depth, dải augmentation 35–45 dB và cấu hình train của row 7. Đổi bộ mã hóa từng giá trị số từ sin/cos có tần số học được sang phép chiếu tuyến tính và ReLU. So sánh dùng trung bình seed 42, 123, 456. Các baseline là checkpoint local trong benchmark.

| Tập chấm | Top‑1 linear | Top‑1 bản periodic cũ | Top‑1 baseline cao nhất | Số metric linear dẫn so với baseline |
|---|---:|---:|---:|---:|
| Clean toàn bộ 2.928 ca | 63,65% | 57,06% | 64,65% | 3/6 |
| 40 dB, 1.024 ca | 64,88% | 51,24% | 60,97% | 6/6 |
| 30 dB, 1.024 ca | 63,31% | 43,91% | 58,50% | 6/6 |
| 20 dB, 1.024 ca | 48,73% | 10,68% | 41,63% | 6/6 |

Ở 20 dB cả ba seed đều vượt GGNN f43 trên cả sáu metric. Chẳng hạn BBE giảm từ 28,48 xuống 21,13 hop. Trên toàn tập clean, linear dẫn Top‑3, Top‑5 và BBE. Top‑1 còn cách GraphSAGE 1,00 điểm. Xếp hạng chính dùng lần rút nhiễu 2026. Phép xác nhận trên cùng cohort với hai lần rút mới 2027 và 2028 đang chấm.

Mở rộng dải nhiễu với bộ mã hóa periodic chỉ đưa Top‑1 ở 20 dB lên 15,01% qua ba seed. Bổ sung thứ hạng dòng có dấu vào bộ mã hóa periodic cho 14,7%. Hai kết quả này cho thấy thay bộ mã hóa tạo ra cải thiện lớn hơn trong phép thử này. Hạng theo từng kênh và tỉ số điện áp là các đầu vào biến động khi thêm nhiễu. Bảng độ dịch chuyển embedding đo trên 96 sự kiện ghép cặp. Phân rã năng lượng ở đầu vào mạng chưa xác định đóng góp nhân quả của từng kênh đến quyết định cuối.

Trên row 4/5 ở 40 dB, so với GAT raw9, linear chưa được tính trong phân tích lỗi của checkpoint cũ. Với checkpoint periodic cũ, khoảng cách Top‑1 lớn nhất ở nhóm độ sâu trên 51 đến 88 hop (−31,2 điểm) và trên 88 đến 110 hop (−30,4 điểm). Nhóm trên 110 hop đạt +1,1 điểm. Phân bố lỗi theo độ sâu phụ thuộc vào mức nhiễu và baseline. Khi phát lại GAT raw9 seed 123 có chênh một ca Top‑1 ở một số điều kiện. Bảng xếp hạng chính sử dụng số benchmark lưu gốc.

Đã thử hiệu chỉnh logit của checkpoint linear bằng một head tuyến tính dùng tín hiệu tăng dòng, sụt áp, chênh với láng giềng và hạng cực trị. Chọn head theo Top‑1 trên các feeder nguồn lần lượt giữ lại khi fit head. Chênh trung bình là −0,46 điểm nên giữ nguyên linear trong phép thử này.

[So sánh từng metric và số seed](candidate_comparison.csv) · [Sai số theo nhóm dưới nhiễu](paired_noise.csv) · [Sai khác phát lại](noise_replay_audit.csv) · [Dịch chuyển embedding theo feature](embedding_drift.csv)

## Kiểm chứng trên row 7

Trên cùng 1.024 ca với hai lần sinh nhiễu 2027 và 2028, linear vượt GAT, GGNN và GraphSAGE ở cả 36 tổ hợp lần sinh, SNR và metric. Tại 20 dB, biên Top‑1 so với GGNN lần lượt đạt +8,07 và +8,40 điểm. Trên lần sinh 2026, bootstrap ghép cặp theo 611 vị trí cho biên +7,10 điểm, khoảng 95% từ +5,24 đến +8,85.

Với bộ lọc empirical Bayes ước lượng từ snapshot và loại thiết bị ở từng nút, linear đạt Top‑1 56,58% tại 20 dB trên lần sinh 2026, so với 48,73% khi dùng đầu vào nhiễu trực tiếp và 41,63% của GGNN. Hai cấu hình linear đều đứng đầu 6/6 metric tại từng mức 40, 30 và 20 dB. Bộ lọc không cần nhãn fault hay tín hiệu clean lúc suy luận.

[Hai lần rút mới với linear](row7_confirmation.csv) · [Bootstrap theo vị trí](row7_linear_paired_top1.csv) · [Điểm linear có lọc](linear_denoised/)

## Khôi phục từng nhóm kênh ở 20 dB

Chọn 256 ca từ cohort nhiễu của từng row, cố định cùng seed lấy mẫu và cùng 3 seed huấn luyện cho mọi nhóm kênh. Mỗi lần khôi phục thay một nhóm kênh bằng số đo clean của chính sự kiện rồi suy luận lại. Các nhóm có số kênh khác nhau. Bảng dùng Top‑1 theo phần trăm.

| Row, backbone | Nhiễu | Khôi phục độ lớn dòng | Khôi phục độ lớn áp | Khôi phục bốn góc pha | Toàn bộ clean |
|---|---:|---:|---:|---:|---:|
| 4/5, periodic | 26,69 | 28,39 | 36,33 | 43,62 | 77,73 |
| 7, periodic | 9,90 | 10,94 | 19,40 | 39,06 | 60,42 |
| 7, linear | 48,96 | 52,99 | 48,05 | 60,94 | 63,15 |
| 8, periodic | 17,19 | 16,80 | 19,92 | 42,84 | 47,01 |

[Dự đoán theo sự kiện và nhóm kênh](sensor_restoration/)

## Vai trò của sụt áp và tăng dòng trên row 4/5

Trên 1.024 ca SLG của EPRIckt24, phân nhóm theo thứ hạng sụt áp và tăng dòng tại nút fault trong snapshot clean. “Cực trị” nghĩa là vượt phân vị 99 của các nút trong cùng sự kiện. So sánh ghép cặp qua 3 seed với baseline đứng đầu Top‑1 tại từng SNR.

| Nhóm nút Load | Số ca | Top‑1 periodic trừ GAT raw9 ở 40 dB | 30 dB |
|---|---:|---:|---:|
| Sụt áp cực trị, dòng tăng dưới hoặc bằng P99 | 337 | −74,09 điểm | −80,91 điểm |
| Dòng tăng cực trị, sụt áp dưới hoặc bằng P99 | 208 | +46,96 điểm | +43,27 điểm |
| Cả hai cực trị | 23 | +18,84 điểm | +28,99 điểm |

Ở 40 dB nhóm Load 337 ca gồm 330 vị trí riêng biệt. Chênh lệch trong nhóm tương đương khoảng 250 dự đoán đúng ít hơn GAT mỗi seed. Hiệu ứng phụ thuộc đối thủ và SNR. Tại 20 dB, GraphSAGE đứng đầu Top‑1 và chênh của PeerGNN ở cùng nhóm là +1,19 điểm.

[Theo từng tín hiệu](row4_signal_errors.csv) · [Theo loại nút và tổ hợp tín hiệu](row4_joint_errors.csv) · [Điểm trên cohort đủ ba seed](three_seed_cohort_scores.csv)

## Cùng cấu hình linear và khử nhiễu trên hai chiều chuyển sang LLG

Lần sinh nhiễu 2026, mỗi split dùng 1.024 sự kiện EPRIckt24 và ba checkpoint seed 42, 123, 456. Cùng cấu hình linear và khử nhiễu theo snapshot đạt điểm trung bình tốt nhất so với từng baseline ngoài họ Peer trên cả sáu metric ở từng mức SNR của cả hai split.

| SNR | LL → LLG Top‑1 | Baseline | LLL → LLG Top‑1 | Baseline |
|---|---:|---:|---:|---:|
| 40 dB | 64,65% | 60,97% | 59,83% | 46,16% |
| 30 dB | 63,61% | 58,50% | 52,12% | 43,13% |
| 20 dB | 56,58% | 41,63% | 37,37% | 30,53% |

Hai hàng chuyển fault dùng cùng tập đích LLG, với loại fault khi huấn luyện lần lượt là LL và LLL. Trên row 8, bộ lọc góc pha với embedding periodic đạt 25,16% ở 20 dB. Khoảng 12,21 điểm giữa hai cấu hình bao gồm cả thay embedding và thay bộ lọc.

[Bảng đủ sáu metric](candidate_comparison.csv) · [Kiểm chứng row 7 sau lọc với hai lần rút mới](row7_denoised_confirmation.csv)

## Độ nhạy của chuẩn hóa theo loại thiết bị trên row 8

Thử can thiệp từng nhóm feature trên cùng 256 ca LLG, dùng đúng mẫu nhiễu 40 dB của từng ca và giữ cố định checkpoint linear. Thay riêng các z-score tính trong nhóm thiết bị bằng giá trị tính từ snapshot 40 dB đưa Top‑1 trung bình từ 57,16% lên 61,72%. Thay riêng nhóm rank cho 57,29%. Khi các feature còn lại mang nhiễu, giữ z-score ở giá trị clean cho 52,60%, còn dùng toàn bộ feature 40 dB cho 60,68%. Riêng nhánh chỉ thay z-score có hiệu ứng khác dấu theo seed: +7,03, −7,03 và +13,67 điểm.

Trên cả 2.928 ca clean, bỏ phiếu ngang nhau giữa ba checkpoint linear cho Top‑1 kỳ vọng 51,88%, so với 53,47% trung bình các checkpoint đơn. GAT f43 đạt 60,97% với cùng cách bỏ phiếu. Khi ba checkpoint đoán ba nút khác nhau, tính kỳ vọng phá hòa đồng xác suất.

[Dự đoán theo can thiệp và seed](feature_intervention/) · [So sánh bỏ phiếu cùng số checkpoint](clean_seed_disagreement.csv)

## Nhầm Load thành Transformer trên row 8 clean

Ghép dự đoán của linear và GAT f43 trên toàn bộ 2.928 ca theo cùng sự kiện và seed. Trên 1.012 ca Load, Top‑1 của linear là 62,12%, GAT đạt 75,46%. Trên 854 ca Transformer, linear dẫn 67,68% so với 61,87%. Trên 1.042 ca Bus, hai model đạt lần lượt 33,30% và 33,33%.

Trong nhóm Load có 511 cặp sự kiện–seed mà GAT đúng và linear sai. 502 lần linear chọn nhầm Transformer, 412 lần nút đúng vẫn nằm trong Top‑3 và cả 511 lần nút dự đoán cách nút thật trên 10 hop. Cùng nhóm này có 106 cặp mà linear đúng và GAT sai. Seed 42 đóng góp 396/511 lượt thua. Các số đếm này tính trên ba lần huấn luyện với cùng tập ca.

Đã fit bộ phân loại loại thiết bị từ dòng điện, sụt áp và góc pha tổng hợp theo từng loại nút trên các feeder nguồn. Khi giữ lại từng feeder LLL để kiểm tra, độ chính xác loại thiết bị gộp là 55,04%, so với 27,77% của quy tắc dựa vào tần suất loại fault ở các feeder huấn luyện. Phép thử kết hợp dùng trung bình xác suất của hai phân bố loại thiết bị và giữ nguyên thứ tự các nút trong từng loại.

[Phân tích sai khác ghép cặp](linear_clean_strata.csv) · [Loại nút đích và loại nút dự đoán](linear_clean_loss_types.csv) · [Kiểm tra loại thiết bị trên feeder nguồn](device_evidence/source_row8.csv)

Trên tập clean đích, bộ phân loại phụ dùng tín hiệu vật lý đạt 63,29% về loại thiết bị, so với 67,96% của loại nút do backbone linear chọn (trung bình ba seed). Độ nhạy theo loại là 79,94% trên Bus, 30,24% trên Load và 82,44% trên Transformer. Trong 1.012 ca Load, bộ phân loại phụ gọi đúng 306 ca, còn 574 ca bị gọi thành Transformer và 132 ca thành Bus. Khi backbone linear chọn đúng loại Load, cả 1.886/1.886 lượt sự kiện–seed đều đúng cả nút. Số liệu điều kiện này chỉ tính các lượt mà backbone đã chọn một nút Load.

Thử nghiệm huấn luyện tiếp theo giữ nguyên backbone và cộng vào loss định vị thành phần âm log tổng xác suất các nút cùng loại với nút fault. Cấu hình có trọng số 1 và đối chứng trọng số 0 chạy với cùng recipe CPU. Loại nút lúc fault chỉ dùng làm nhãn nguồn trong huấn luyện. Lúc suy luận vẫn dùng điểm từng nút của PeerGNN.

[Đối chiếu loại thiết bị trên ca clean đích](device_evidence/clean_row8_predictions.csv)

## Chọn checkpoint từ validation nguồn

So sánh ba recipe no-depth có cùng tập train, seed và cách tách validation nguồn: periodic huấn luyện clean, periodic với Gaussian và linear với Gaussian. Với từng seed, chọn Top‑1 validation cao nhất trước khi tổng hợp điểm clean đích. Quy tắc chọn periodic clean cho cả ba seed ở row 7 và row 8, cho Top‑1 đích lần lượt 53,18% và 44,21%, thấp hơn linear Gaussian cố định (63,65% và 53,47%).

Ở row 9 quy tắc chọn periodic clean cho seed 42, 123 và periodic Gaussian cho seed 456. Trên 1.432 ca clean, trung bình Top‑1 đạt 83,01%, Top‑3 90,18%, Top‑5 93,09%, F1 weighted 80,57%, BBE chuẩn hóa 0,02651 và WBE chuẩn hóa 0,03139. Cả sáu metric đều dẫn baseline ngoài họ Peer. Riêng một recipe periodic clean cố định cũng dẫn 6/6, Top‑1 82,45%. Kết quả clean này khác với kết quả dùng cùng một recipe Gaussian cố định cho toàn bộ SNR.

[Validation và điểm đích theo seed](source_selection_clean.csv) · [Sáu metric của checkpoint được chọn từ nguồn](source_selected_clean_means.csv)

## Độ phủ vị trí Load trong dữ liệu nguồn LL và LLL

Hai split dùng cùng bốn feeder nguồn và cùng 2.928 ca LLG đích. Với đúng các index dùng để fit từng seed, nguồn LL có 3.126 ca, còn nguồn LLL có 1.270 ca sau các bước lọc và tách validation của protocol. Tính riêng Load, trung bình mỗi seed có 1.130 ca tại 234 vị trí với LL, so với 423 ca tại khoảng 54 vị trí với LLL. Trên DISCOp23, LL bao phủ trung bình 178 vị trí Load, LLL chỉ bao phủ một.

Trên các vị trí Load xuất hiện trong cả hai tập fit, lấy trung bình các sự kiện ở từng vị trí, sau đó cho mỗi vị trí trọng số bằng nhau trong từng seed. Phân vị trong feeder của độ lớn thay đổi góc điện áp tại nút fault là 67,31 với LL và 94,10 với LLL. Phân vị tăng dòng là 46,99 và 48,20, sụt áp là 78,73 và 77,35. Có 53–54 vị trí ghép cặp mỗi seed, trong đó 51 vị trí thuộc IEEE123 và IEEE34. So sánh quan sát cho thấy cả độ phủ vị trí lẫn dấu hiệu góc pha đều thay đổi theo nguồn.

Trên 1.012 ca Load đích, linear đúng trung bình 811,0 ca khi train LL và 628,7 ca khi train LLL. Mức chênh 182,3 ca chiếm khoảng 61,2% chênh 298 ca đúng trên toàn tập clean. Kết quả này dùng cùng kiến trúc và sự kiện đích; kích thước và phân bố tập nguồn khác nhau.

[Độ phủ theo feeder và seed](fit_fault_device_support.csv) · [Dấu hiệu vật lý tại các vị trí ghép cặp](source_load_matched_signatures.csv) · [Dự đoán ghép cặp trên LLG](target_paired_ll_lll.csv)

## Row 8 đạt 24/24 với cùng quy tắc suy luận

Với checkpoint linear, xét từng snapshot từ tám kênh điện đã chuẩn hóa. Nếu một kênh có ít nhất 12 nút vượt khoảng [0,1] quá 10⁻⁶, khử nhiễu empirical Bayes rồi chấm bằng backbone. Với các snapshot còn lại, ước lượng moment của feature trong từng loại thiết bị dưới nhiễu Gaussian ở 40 dB, rồi dùng z-score đã hiệu chỉnh. Dùng 32 điểm tích phân cố định và một lượt suy luận backbone. Quyết định nhánh chỉ đọc đầu vào hiện tại.

Ở row 8, kiểm tra toàn bộ 2.928 ca clean cho thấy tất cả đi vào nhánh hiệu chỉnh z-score. Cả 1.024 ca ở từng mức 20, 30 và 40 dB của lần sinh 2026 đi vào nhánh khử nhiễu. Điểm của chính sách được khôi phục từ đúng các lượt chấm nhánh theo seed. Đã kiểm tra đường suy luận trên batch trộn hai nhánh. Trên clean, Top‑1 tăng từ 53,47% lên 60,55%, so với 56,17% của GAT. Cả sáu metric dẫn baseline trên trung bình ba seed ở clean và ở từng mức nhiễu. Với 18 tổ hợp seed–metric tại mỗi mức nhiễu, row 8 cũng đạt 18/18 ở cả ba mức khi so với baseline mạnh nhất ngay tại từng seed. Trên clean, thứ hạng theo seed có biến động.

[Bằng chứng chọn nhánh từng điều kiện](sensor_routes/row8.csv) · [Điểm chính sách theo seed](expected_z_certified/row8.csv) · [Đối chiếu từng seed dưới nhiễu](denoised_same_seed_leaders.csv)

Khi mở rộng tập so sánh đến tất cả model có đủ ba seed trong bảng benchmark gốc, gồm các phiên bản PeerGNN trước đây, kết quả row 8 vẫn là 24/24. Clean có 11 model đối chứng, từng mức nhiễu có 7 model. Khi chỉ đổi embedding sang linear, Top‑1 tại 20 dB là 31,87%; thêm khử nhiễu cho 37,37%. Trên cùng tập clean, chênh lệch giữa trước và sau hiệu chỉnh z-score theo các seed 42, 123, 456 lần lượt là +10,76, −3,86 và +14,34 điểm. Độ lệch chuẩn mẫu giữa ba seed giảm từ 8,88 còn 1,30 điểm.

Ở row 4/5, hiệu chỉnh logit bằng đặc trưng điện áp và dòng trên checkpoint periodic (fit từ feeder nguồn) cải thiện Top‑1 trên cohort 1.024 ca từ 74,02% lên 77,28% ở clean, từ 53,16% lên 55,27% ở 40 dB và từ 44,17% lên 45,44% ở 30 dB. Tại 20 dB điểm giảm từ 27,99% còn 27,60%. Cấu hình này còn dưới baseline Top‑1 ở cả bốn điều kiện.

Quy tắc suy luận có trong `models/proposed/peer_noise_inference.py`. `PeerNoiseInference(backbone).encode(features, edge_index)` trả logit cho một snapshot hoặc một batch cùng feeder. Bảng tổng hợp dùng cùng quy tắc ở cả bảy split và đánh dấu các điều kiện đang chờ đủ ba seed.

[Bảng kiểm tra cùng cấu hình](fixed_policy_benchmark.csv) · [Kết quả hiệu chỉnh row 4/5](voltage_calibration/)

## Góc điện áp và lỗi Load trên đích LLG

Trên 508 ca Load EPRIckt24 mà độ lớn thay đổi góc điện áp tại nút thật ở hoặc dưới P90, linear train LL đạt 68,70% Top‑1 còn linear train LLL đạt 34,97%. Trên 496 ca vượt P99, hai giá trị lần lượt khoảng 91,7% và 89,5%. Có 8 ca nằm giữa hai nhóm.

Giữ 248 vị trí Load có cả hai nhóm sự kiện và cho mỗi vị trí trọng số bằng nhau, lợi thế Top‑1 của train LL so với train LLL là 34,41 điểm ở nhóm góc yếu và 2,15 điểm ở nhóm trên P99. Hiệu giữa hai khoảng cách là 32,26 điểm. Bootstrap 5.000 lượt theo vị trí, sau khi lấy trung bình ba seed theo sự kiện, cho khoảng 95% từ 27,82 đến 36,63 điểm. Đây là phân nhóm quan sát theo tín hiệu clean của nút thật.

[Kết quả theo phân vị góc và dòng](load_angle_target_strata.csv) · [So sánh trong cùng vị trí](load_angle_within_location.csv)

## Độ phủ nhóm Load dễ sai ở SLG → SLG

Với checkpoint periodic gốc trên row 4/5, Load có sụt áp trên P99 và dòng tăng ở hoặc dưới P99 chiếm 61,70% ca Load dùng để fit, trung bình 3.691 ca mỗi seed. Trong số đó 94,75% đến từ EPRIckt5. Trên cohort SLG đích, nhóm này chiếm 337/608 ca Load (55,43%). Tần suất xuất hiện toàn tập nguồn không giải thích được mức thua GAT khoảng 74 điểm ở 40 dB. Độ tập trung theo feeder nguồn là một yếu tố cần xét khi đánh giá chuyển miền.

[Độ phủ phân theo feeder nguồn và seed](row4_source_load_signatures.csv)
