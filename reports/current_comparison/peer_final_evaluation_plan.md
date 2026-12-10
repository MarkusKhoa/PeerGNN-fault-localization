# Kế hoạch chốt đánh giá PeerGNN fusion

## Phạm vi và trạng thái hiện tại

Bảng chính dùng bảy split khác nhau của Chen Table 2, gồm row 2, 3, 4/5, 6, 7, 8 và 9. Row 4 và 5 cùng một split. Mỗi split có clean toàn tập và ba mức Gaussian 40/30/20 dB trên cohort cố định 1.024 ca, với sáu metric Top‑1, Top‑3, Top‑5, F1 weighted, BBE norm và WBE norm. Tổng cộng 168 ô. Giữ seed huấn luyện 42, 123 và 456. [Protocol benchmark](../../configs/protocol.yaml) · [Cohort và baseline Gaussian](../paper_noise/results/report.md)

Fusion theo nhiễu đã có đủ 168 điểm trung bình, với 162 ô thắng nghiêm ngặt và sáu ô hụt trước tập đối chứng lịch sử hiện có. Row 2, 4/5 và 6 dùng cùng bộ ba checkpoint SLG theo seed. Row 3, 7, 8 và 9 dùng đúng pool nguồn của từng giao thức. Toàn bộ bảy split dùng cùng công thức fusion. Các lượt test này đã góp phần vào lịch sử phát triển phương pháp. Bảng số đã lưu vẫn dùng được để mô tả hiệu năng trên benchmark gốc. [Bảng test đã cập nhật](peer_results_before_pause.md) · [So sánh checkpoint SLG dùng chung](../peer_noise_transfer/expert_fusion_shared_source/external_comparison.csv) · [So sánh các lượt lịch sử](../peer_noise_transfer/expert_fusion/external_comparison.csv)

| Row | Dẫn trên clean | 40 dB | 30 dB | 20 dB | Tổng | Ô còn hụt |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 | — |
| 3 | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 | — |
| 4/5 | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 | — |
| 6 | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 | — |
| 7 | 6/6 | 2/6 | 6/6 | 6/6 | 20/24 | GAT f43 dẫn Top‑1, F1, BBE. GraphSAGE f43 dẫn WBE |
| 8 | 4/6 | 6/6 | 6/6 | 6/6 | 22/24 | GAT f43 dẫn F1. GraphSAGE f43 dẫn WBE |
| 9 | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 | — |

## Đối chứng ngoài họ PeerGNN

| Họ | Phạm vi cần chấm | Lý do |
| --- | --- | --- |
| GATv2, GraphSAGE, GGNN | Cả bảy split với f43. Giữ raw9 ở mọi split đã có checkpoint và đưa cả hai cách biểu diễn vào các đối chứng ngang ngân sách | Ba họ chung đã có f43 trên mọi split. GAT và GraphSAGE là đối thủ ở cả sáu ô còn hụt. GGNN là đối chứng gốc và dẫn một số ô ở các điều kiện khác |
| RF 16:1 | Giữ row 2 và 3. Tái sử dụng đúng checkpoint bốn feeder cho row 4/5 và 6, chấm đủ bốn điều kiện | RF là đối chứng clean mạnh nhất ngoài họ theo Top‑1 ở row 2–3. Ba row 2, 4/5 và 6 có cùng nguồn SLG |
| Deep GCN | Hoàn tất raw9 và f43 ở row 3, 4/5. Kiểm tra checkpoint f43 của row 4/5 có đúng nguồn SLG bốn feeder trước khi dùng lại trên row 2 và 6 | Đã có checkpoint nguồn phù hợp với các split SLG tương ứng và f43 từng dẫn một số ô |
| SweepGNN và Edge cut | Hoàn tất các biến thể SweepGNN đã có ở row 2, 3, 4/5. Giữ cả hai biến thể Edge cut đã có đủ trên row 7–8 | SweepGNN và Edge cut có kiến trúc riêng. Edge cut chia sẻ một số hàm tạo feature với PeerGNN |
| Rule cố định từ tín hiệu điện | Chấm các rule trong `RULE_NAMES` trên đủ bảy split và bốn điều kiện. Lưu cùng quy tắc xử lý đồng điểm. Báo riêng cột biến thiên theo draw vì rule không train | Đối chứng chi phí thấp để kiểm tra lượng thông tin đã có từ số đo và topology |

PeerRerank dùng ContrastGnn ở bước shortlist. Đưa PeerRerank, PeerRerank no-edge và PathFit có nhánh Peer vào bảng đối chứng nội bộ. Giữ cả kết quả đã công bố trong bảng lịch sử để người đọc đối chiếu. Bảng ablation cũng giữ adjusted, từng expert, trung bình logits đều của cùng ba expert, fusion theo nhiễu, gate đồng thuận và gate có phạt hop. Bảng chính nêu rõ họ nào được chấm ở từng split. Một claim trên cả bảy split với RF, Deep GCN, SweepGNN hay Edge cut đòi hỏi fit và chấm thêm các pool còn thiếu của chính họ đó. Kết quả prototype phụ thuộc giao thức riêng đi vào phụ lục theo đúng dữ liệu đã chấm. [Danh mục kết quả đã có](all_by_seed.csv) · [PeerRerank](../../models/proposed/peer_rerank.py:164) · [Edge cut](../../models/proposed/edge_cut.py) · [Danh mục rule cố định](../../models/baselines/rules.py)

## Thứ tự thực hiện

### 1. Khóa danh sách và chấm bù từ checkpoint có sẵn

Lập manifest trước khi chấm, với row đích, pool nguồn, model, biến thể, seed, checkpoint, hash trọng số, config, cách chuẩn hóa đầu vào, cohort và draw. Với mỗi cặp row–model đã có cả clean lẫn Gaussian trên đúng cohort, dùng lại số đo sau khi kiểm tra đủ ba seed, provenance và sáu metric. Với checkpoint dùng lại qua row, kiểm tra cả tập feeder lẫn loại fault nguồn. Dùng output directory riêng cho lượt chấm cuối và lưu cả lượt thắng lẫn lượt thua.

Khoảng trống dưới đây được đối chiếu trực tiếp từ `all_by_seed.csv` và `paper_noise/results/by_seed.csv`. Mỗi cặp row–model có đủ ba seed ở phía đã đo. Bảng là danh sách lượt cần chấm bù trước khi mở rộng sang RF và Deep GCN dùng lại checkpoint ở các đích SLG cùng nguồn.

| Row | Có clean, thiếu 40/30/20 dB | Có Gaussian, thiếu clean toàn tập |
| --- | --- | --- |
| 2 | GraphSAGE raw9, SweepGNN bốn feeder | — |
| 3 | Deep GCN raw9, GraphSAGE raw9, GraphSAGE f43 batch256, GAT f43 batch256, SweepGNN gốc/direct/long | — |
| 4/5 | Deep GCN raw9, SweepGNN size, PeerRerank no-edge | GAT raw9 |
| 6 | — | GAT raw9, GGNN raw9 |
| 7 | PeerRerank no-edge | — |
| 8, 9 | — | — |

Có 13 cặp cần chấm Gaussian, tương ứng 39 lượt nạp checkpoint theo seed. Trong đó 11 cặp thuộc họ ngoài PeerGNN và hai cặp là PeerRerank no-edge. Ba cặp thiếu clean cần thêm chín lượt. Lấy danh sách đầy đủ từ catalog và noise manifest, vì `checkpoint_sources` hiện lọc theo danh sách tên cố định. Dùng cùng hàm `score` và cohort đã lưu cho các lượt bổ sung. Giữ danh sách model và lý do cho mọi trường hợp thiếu, lỗi hoặc không áp dụng. [Runner Gaussian](../../scripts/run_paper_noise.py:67) · [Catalog clean](all_by_seed.csv) · [Điểm Gaussian theo seed](../paper_noise/results/by_seed.csv)

### 2. Chốt một công thức bằng validation nguồn

Hoàn tất hai pool SLG còn thiếu của row 2 và 3 trong protocol chọn chung. Giữ kết quả đã hoàn tất của ba pool LL, LLL và LLG. Tính hạng cho cả bốn ứng viên theo đúng protocol năm pool. Row 2, 4/5 và 6 dùng cùng nguồn SLG bốn feeder nên nguồn đó có một phiếu. Lưu kết quả từng fold và cấu hình thắng. Sau khi chọn, khóa một recipe cho cả bảy split, với cùng công thức suy luận và đúng một bộ checkpoint cho mỗi pool và seed. Row 3 có thêm IEEElv nên có bộ trọng số riêng. Nếu recipe được chọn khác fusion hiện tại, chấm lại recipe đã chọn trên toàn bộ bảng. Báo cả kết quả fusion hiện tại theo lịch sử đã lưu. [Protocol nguồn](../peer_noise_transfer/source_feeder_cv/protocol.md) · [Quy tắc chọn chung](../peer_noise_transfer/source_feeder_cv/common_selection_protocol.md)

### 3. Đối chứng ngang ngân sách và chấm độ bền của kết luận

Phần raw9 đã chấm đủ 168 ô cho GATv2, GraphSAGE và GGNN. Khi thêm ba baseline này, fusion dẫn 148/168 ô theo trung bình ba seed trên benchmark chính. [Bảng raw9](../raw9_completion/paper_table.md) · [Đối chiếu code và giao thức](raw9_baselines_audit.md) · [Biên thắng sau khi bổ sung raw9](../raw9_completion/fusion_comparison.csv)

1. **Cùng đầu vào và train.** Với GATv2, GraphSAGE và GGNN, hoàn tất raw9/f43 và đối chứng đơn có Gaussian augmentation 35–45 dB trên cả năm pool. Dùng cùng phân hoạch fit/validation, cùng seed và ngân sách thử tương đương, với grid phù hợp cho từng kiến trúc và được công bố trước. Tính tham số augmentation từ phần fit. Đánh giá cùng bộ khử nhiễu theo snapshot cho các model tương thích. Tách ablation chuẩn hóa đặc trưng theo loại thiết bị nếu triển khai được biến đổi tương ứng cho f43. Factory hiện chỉ hỗ trợ augmentation tích hợp cho PeerGNN và Edge cut. Bổ sung wrapper cho baseline và kiểm tra biến đổi chỉ hoạt động ở train trước khi chạy toàn bộ. [Điều kiện augmentation trong harness](../../training/experiment.py:117) · [Bộ khử nhiễu](../../models/proposed/peer_snapshot_denoise.py)
2. **Cùng ngân sách ensemble.** Chạy ensemble ba thành viên cho cả ba họ GNN trên năm pool. Cố định lịch train của các thành viên và cách gộp logits trên nguồn. Cùng số checkpoint huấn luyện và số lượt forward khi suy luận. Báo tham số, chi phí train, FLOPs và p50/p95 latency trên cùng phần cứng, batch và dtype để người đọc thấy mức tương đương thực tế. Dùng trung bình đều ba expert PeerGNN để đo riêng phần tăng do trọng số theo nhiễu.
3. **Cùng ca và draw.** Giữ draw 2026 để tái lập bảng cũ, rồi chấm bổ sung 2027/2028 trên mọi split cho toàn bộ roster đã khóa. Ghép đúng ca và draw giữa các model. Hai draw thêm đã từng dùng cho một số đối chứng ở row 7–8 nên kết quả đo độ nhạy với nhiễu trên cùng dữ liệu đích. Lưu một bản clean toàn tập và một bản clean trên cohort Gaussian để tính độ giảm do nhiễu. Giữ nguyên định nghĩa WBE lịch sử và ghi rõ cách đổi điểm nút thành xác suất, đặc biệt với RF. Nếu đối chiếu thêm WBE có hiệu chuẩn, dùng tham số hiệu chuẩn từ validation nguồn và báo riêng. [Seed Gaussian đã dùng](../../eval/inference_study.py:29) · [Quy ước điểm RF](../../training/run.py:427)
4. **Đo biên thắng.** Đối chiếu mọi metric của proposed với từng baseline đủ điều kiện. Lưu kết quả theo seed, draw và ca, gồm mã feeder, vị trí lỗi thật, nút dự đoán, hạng thật, BBE và WBE. Tính mean, độ lệch chuẩn theo seed và chênh lệch theo từng ô. Dùng bootstrap ghép cặp theo vị trí lỗi, giữ nhóm ca và dự đoán của các model cùng nhau. Tính lại F1 từ dự đoán trong mỗi mẫu. Với tuyên bố đồng thời trên cả bảng, dùng khoảng tin cậy đồng thời hoặc hiệu chỉnh Holm trên tập so sánh đã khóa. Báo riêng số ô dẫn, hòa và hụt, cùng biên thắng nhỏ nhất. [Bootstrap vị trí hiện có](../../eval/leakage.py:54)

### 4. Hoàn tất kịch bản bổ sung

| Kịch bản | Lượt còn cần | Cách báo |
| --- | --- | --- |
| SLG → LL và LLG → LL trên EPRIckt24 và DISCOp21 | Chấm recipe đã khóa và GATv2/GraphSAGE/GGNN trên cả bốn cặp nguồn–đích. Xác minh pool nguồn và dùng checkpoint đúng loại fault. Giữ clean và mức 40/30 dB theo giao thức LL đã có, thêm 20 dB nếu dùng protocol Gaussian chung cho toàn bảng phụ. Bổ sung F1/WBE nơi báo cáo LL hiện chỉ có Top‑k và BBE | Bảng chuyển sang LL, tách khỏi 168 ô Table 2 |
| EPRIckt7 và IEEE37 | Chấm SLG zero-shot với bộ nguồn bốn và năm feeder, cùng GATv2/GraphSAGE/GGNN/RF và các rule cố định. Giữ các cách gán node type IEEE37 đã ghi trong protocol để kiểm tra độ nhạy, công bố kết quả của cả hai | Bảng feeder bổ sung. Hai feeder đã xuất hiện trong báo cáo clean trước đó |
| Row 1 Freitas–Coelho | Giữ kết quả checkpoint GGNN công khai. Phép so sánh đối đầu cần một protocol đầu vào bốn kênh và các model được fit cho đúng giao thức đó | Tham chiếu riêng vì dự án hiện dùng tám kênh điện và một kênh loại thiết bị |
| Sparse meters, train hỗn hợp và các nhánh feature | Giữ ablation đã có. Nếu đưa robustness với sparse meters vào claim chính, khóa tỷ lệ quan sát, mask và seed rồi chấm các baseline trên cùng mặt nạ | Phụ lục theo đúng giao thức từng thí nghiệm |
| Test xác nhận độc lập | Khóa công thức, checkpoint, roster và phân tích, sau đó chấm trên feeder hoặc mô phỏng mới có lịch sử sử dụng rõ ràng. Cần dữ liệu có đủ kênh và nhãn nút fault | Bằng chứng chuyển sang dữ liệu mới. Hiện chưa có tập riêng được xác nhận |

[Bảng chuyển sang LL](../ll_backbone_compare/full-20261127T024554Z/summary.csv) · [Feeder bổ sung](fresh_feeders.csv) · [Kết quả Freitas](../paper_noise/freitas_row1.csv) · [Ablation sparse meters](../peer_study/full-20261127T000536Z/results.md)

## Tiêu chí chốt báo cáo

- **Hoàn tất đối chiếu** khi manifest giải thích mọi cặp row–model, đủ seed và điều kiện theo từng giao thức đã khóa, bảng test khớp cohort và trọng số, và báo đủ thắng–hòa–thua.
- **Dẫn toàn bộ benchmark chính** khi đúng một recipe có biên dương ở đủ 168 ô trước mọi đối chứng đủ điều kiện trong roster đã chốt. Báo riêng nếu chỉ đồng hạng hoặc còn ô thua. Kết quả lịch sử đang là 162/168, vì vậy ưu tiên xem row 7 ở 40 dB và row 8 clean trong lần kiểm tra đầu tiên. Việc chọn và sửa recipe tiếp tục dựa trên validation nguồn.
- **Ưu thế của thiết kế** dựa vào đối chứng ngang ngân sách và ablation. **Ưu thế ổn định** dựa vào biên thắng và độ bất định. **Khả năng tổng quát hóa** dựa vào test xác nhận độc lập. Công bố từng kết luận theo phạm vi bằng chứng tương ứng.
