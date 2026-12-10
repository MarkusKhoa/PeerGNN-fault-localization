"""Write all complete target triplets and source pool summaries without choosing test winners."""
from datetime import datetime

import json
import pandas as pd

from run_paper_noise import METRICS, REPORTS


def main():
    study = REPORTS / "peer_noise_transfer"
    scores = pd.read_csv(study / "expert_fusion/external_comparison.csv", dtype={"condition": str})
    names = dict(adjusted="Adjusted", fusion="Fusion theo nhiễu",
                 agreement="Gate đồng thuận", agreement_hop="Gate + hop")
    row2_shared = False
    shared_comparison = study / "expert_fusion_shared_source/external_comparison.csv"
    if shared_comparison.exists():
        shared = pd.read_csv(shared_comparison, dtype={"condition": str})
        shared = shared[(shared.candidate == "fusion") & shared.row.isin([2, 4, 6])]
        row2_shared = len(shared[shared.row == 2]) == 24
        scores = pd.concat([scores, shared.assign(candidate="fusion_shared")], ignore_index=True)
        names["fusion_shared"] = "Fusion · checkpoint SLG dùng chung"
    conditions = ("clean_full", "40", "30", "20")
    lines = [
        "# Kết quả hiện có trước khi tạm dừng", "",
        f"Cập nhật {datetime.now().astimezone().isoformat(timespec='minutes')}, giờ New York.", "",
        "Bảng đích dùng trung bình ba seed 42/123/456. Clean dùng toàn tập. Gaussian dùng cùng cohort "
        "1.024 ca và draw 2026. Sáu metric là Top‑1/3/5, F1 weighted, BBE norm và WBE norm. "
        "Đối chứng mỗi ô là model ngoài họ PeerGNN mạnh nhất có đủ ba seed trên cùng cohort.", "",
        "Các biến thể fusion được thiết kế sau khi xem lỗi đích. Kết quả này thuộc giai đoạn phát triển. "
        "Mỗi hàng giữ nguyên cấu hình trên cả bốn điều kiện. Lượt thiếu seed chưa được tổng hợp.", "",
        "Số ô dẫn đầu mô tả trung bình ba seed trên cohort đã cố định. Chưa có khoảng tin cậy ghép cặp "
        "theo vị trí fault, kiểm định đồng thời cho nhiều metric hoặc kiểm tra biến thiên qua nhiều draw "
        "nhiễu trong lượt chấm này. Row 4/5 và 6 cùng test EPRIckt24. F1 được tính lại từ toàn bộ "
        "dự đoán của cohort. Ensemble ba expert và augmentation của Peer cũng khác ngân sách các baseline "
        "đơn lịch sử, vì vậy các bảng này đo hiệu năng pipeline hiện có.", "",
        "## Số metric dẫn đầu", "",
        "| Row | Cấu hình | Clean | 40 dB | 30 dB | 20 dB | Tổng |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    complete = []
    for row in (2, 3, 4, 6, 7, 8, 9):
        for arm, name in names.items():
            part = scores[(scores.row == row) & (scores.candidate == arm)]
            if len(part) != 24:
                continue
            complete.append((row, arm, part))
            counts = [int(part[part.condition == c].margin.gt(0).sum()) for c in conditions]
            cells = ["4/5" if row == 4 else str(row), name, *[f"{n}/6" for n in counts], f"{sum(counts)}/24"]
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Đủ sáu metric của các lượt đã hoàn tất", "",
              "Top‑k và F1 dùng %. BBE/WBE chuẩn hóa theo đường kính feeder, chiều thấp tốt hơn.",
              "", "| Row | Cấu hình | Điều kiện | N | Top‑1 | Top‑3 | Top‑5 | F1 | BBE norm ↓ | WBE norm ↓ |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row, arm, part in complete:
        for c in conditions:
            group = part[part.condition == c].set_index("metric")
            values = [f'{group.at[m, "mean"]:.5f}' if m.endswith("norm")
                      else f'{100 * group.at[m, "mean"]:.2f}' for m in METRICS]
            cells = ["4/5" if row == 4 else str(row), names[arm],
                     "Clean" if c == "clean_full" else c + " dB", str(int(group.n_test.iloc[0])), *values]
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Validation chỉ dùng nguồn", "",
              "Mỗi pool giữ ngoài lần lượt bốn feeder, fit lại ba expert cho ba seed. "
              "Lấy trung bình ngang nhau cho feeder, điều kiện và metric. "
              "Các cột cải thiện dưới đây đối chiếu với adjusted.", "",
              "| Pool | Ca mỗi seed | Cấu hình đứng đầu | Hạng | Fusion hơn adjusted | Gate hơn adjusted | Gate + hop hơn adjusted |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    cohorts = pd.read_csv(study / "source_feeder_cv/source_fold_cohorts.csv")
    for row in (7, 8, 9):
        folder = study / "source_feeder_cv" / f"row{row}"
        choice = json.loads((folder / "selection.json").read_text())
        source = pd.read_csv(folder / "source_comparison.csv").set_index(["arm", "condition"])[list(METRICS)]
        wins = []
        for arm in ("fusion", "agreement", "agreement_hop"):
            delta = (source.loc[arm] - source.loc["adjusted"]).mul([1, 1, 1, 1, -1, -1], axis=1)
            wins.append(f"{int(delta.gt(0).sum().sum())}/24")
        n = int(cohorts[cohorts.row == row].eligible_events.sum())
        cells = [choice["source_fault"], str(n), names[choice["selected"]],
                 f'{choice["mean_rank"][choice["selected"]]:.3f}', *wins]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Hai bản gate đều cải thiện 72/72 ô so với adjusted trên ba pool đã hoàn tất. "
              "Lựa chọn đứng đầu khác nhau giữa các pool. Các baseline ngoài họ được đối chiếu ở bảng đích.", "",
              "## Phạm vi kiến trúc và phần còn thiếu", "",
              "Fusion kết hợp ba expert PeerGNN đã train riêng. Trọng số phụ thuộc nhiễu quan sát, "
              "tùy biến thể có thêm đồng thuận hoặc phạt hop. Backbone tiếp tục dùng numeric embedding, "
              "FiLM theo loại thiết bị, attention có feature cạnh và context feeder. Attention phát triển "
              "từ GATv2, còn baseline f43 cũng dùng cùng 43 feature tương đối. Hiệu năng tăng chưa chứng minh "
              "kiến trúc hoàn toàn mới. Ensemble và mixture of experts có tiền lệ nghiên cứu. "
              "[Deep Ensembles](https://arxiv.org/abs/1612.01474) · "
              "[Sparsely-Gated Mixture of Experts](https://arxiv.org/abs/1701.06538)", "",
              "Để quy mức tăng cho thiết kế fusion, cần ensemble đối chứng cùng số backbone và ngân sách, "
              "phép trộn cố định và ablation nhiễu, đồng thuận, hop.", "",
              "- Validation nguồn SLG row 2–3 đã dừng theo yêu cầu người dùng. Chọn chung trên đủ năm pool chưa hoàn tất.",
              "- Refit periodic clean SLG dùng chung đã lưu đủ seed 42/123/456, kiểm tra hash và nạp lại thành công. Hai expert Gaussian cũng dùng chung đúng trọng số theo seed.",
              "- Fusion lịch sử dùng periodic clean fit riêng theo row. Các hàng ghi checkpoint SLG dùng chung là lượt chấm mới."
              + (" Row 2, 4/5 và 6 dùng cùng bộ ba checkpoint theo seed." if row2_shared
                 else " Row 2 chưa chấm lại bằng bộ dùng chung này."),
              "- Gate mới có seed 42 trên đích row 7 và 9. Gate + hop mới đủ ba seed trên đích row 2.",
              "- Hiện chưa có tập xác nhận độc lập.", "",
              "[CSV từng metric và đối chứng](../peer_noise_transfer/expert_fusion/external_comparison.csv) · "
              "[CSV lượt dùng chung checkpoint SLG](../peer_noise_transfer/expert_fusion_shared_source/external_comparison.csv) · "
              "[Protocol nguồn](../peer_noise_transfer/source_feeder_cv/protocol.md) · "
              "[Yêu cầu tạm dừng](../peer_noise_transfer/source_feeder_cv/pause_after_two_milestones.md)", ""]
    dest = REPORTS / "current_comparison/peer_results_before_pause.md"
    dest.write_text("\n".join(lines), encoding="utf8")
    print(dest)


if __name__ == "__main__":
    main()
