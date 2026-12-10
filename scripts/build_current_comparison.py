"""Assemble completed experiments and score missing clean metrics for robustness checkpoints."""

from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.rescore import load_test_dataset, load_trained_model
from eval.contrast_report import paper_reference
from scripts.run_rows_compare import RUNS
from training.batching import AdaptiveBatcher
from training.loop import evaluate

OUT = ROOT / "reports/current_comparison"
METRICS = ["top1", "top3", "top5", "f1_weighted", "bbe_hops", "wbe_hops", "bbe_norm", "wbe_norm"]
TRANSFER_METRICS = ("top1", "top3", "top5", "f1_weighted", "bbe_norm", "wbe_norm")
TRANSFER_MODELS = {
    "edge_cut_trim": "Edge cut · bỏ nhóm mạnh nhất",
    "edge_cut_sum": "Edge cut · cộng đủ bốn nhóm",
    "peergnn_gaussian": "PeerGNN no-depth + Gaussian",
}
SPLITS = {
    "unseen_feeder": 2, "unseen_feeder_ggnn": 3, "size_transfer": 4,
    "fault_slg_to_llg": 6, "fault_ll_to_llg": 7,
    "fault_lll_to_llg": 8, "fault_llg_to_lll": 9,
}
NAMES = {2: "DISCOp21 SLG · 4 feeder train", 3: "DISCOp21 SLG · 5 feeder train",
         4: "EPRIckt24 SLG", 6: "SLG → LLG", 7: "LL → LLG", 8: "LLL → LLG", 9: "LLG → LLL"}
ALIASES = {ref.location.split("/")[-1]: ref.variant for ref in RUNS}
ROBUST = {"contrast_gnn_robust_hard_clean": "PeerGNN hard clean",
          "contrast_gnn_robust_hard_aug": "PeerGNN Gaussian",
          "contrast_gnn_robust_deadband_clean": "PeerGNN deadband",
          "contrast_gnn_robust_deadband_aug": "PeerGNN Gaussian + deadband"}
EXTRAS = {
    "b0_rf_epri16_row2": "RF 16:1", "b0_rf_epri16_row3": "RF 16:1",
    "b4_chen_sage_f43_bs256": "GraphSAGE f43 batch256",
    "b4_chen_sage_f43_bs256_seeds123_456": "GraphSAGE f43 batch256",
    "contrast_gnn_bs256_ep60_a": "PeerGNN batch256 epoch60",
    "contrast_gnn_bs256_ep60_b": "PeerGNN batch256 epoch60",
    "contrast_gnn_row7_aug": "PeerGNN scale augmentation",
    "contrast_gnn_size_aug": "PeerGNN scale augmentation",
    "contrast_gnn_aug": "PeerGNN scale augmentation",
}


def family(stem):
    if stem.startswith("edge_cut_"):
        return "Edge cut"
    if stem.startswith("peergnn_gaussian"):
        return "PeerGNN"
    if stem.startswith("contrast_gnn"):
        return "PeerGNN"
    if stem.startswith("peer_rerank"):
        return "PeerRerank"
    for prefix, label in [("b0_", "RF"), ("b1_", "GGNN"), ("b3_", "GAT"), ("b4_", "GraphSAGE"),
                          ("b7_", "Deep GCN"), ("sweep_", "SweepGNN")]:
        if stem.startswith(prefix):
            return label
    return stem


def record(path, label=None, row=None):
    summary = json.loads(path.read_text(encoding="utf-8"))
    stem = summary["yaml_stem"]
    if label is None:
        label = TRANSFER_MODELS.get(stem.rsplit("_row", 1)[0])
    scores = summary["metrics"]
    result = {metric: scores.get(metric, np.nan) for metric in METRICS}
    result.update(row=row or SPLITS[summary["split"]], model=label or EXTRAS.get(stem, ALIASES.get(stem, stem)),
                  family=family(stem), seed=summary["seed"], source=str(path.relative_to(ROOT)),
                  n_eval=summary["n_eval"], n_fit=summary["n_train"], epochs=summary["epochs"],
                  n_params=summary["n_params"])
    for radius, value in scores.get("coverage_at_r", {}).items():
        result[f"cov_{radius}"] = value
    return result


def robust_metrics():
    run = ROOT / "reports/robustness_ablation/peergnn-full/training"
    cache_path = OUT / "robust_ckt24_by_seed.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path).to_dict("records")
    dataset, _ = load_test_dataset(ROOT, "size_transfer")
    scores = []
    for stem, label in ROBUST.items():
        for seed in (42, 123, 456):
            model = load_trained_model(run, stem, seed, run / "configs")
            scorer = model.scorer.to("cuda").eval()
            batcher = AdaptiveBatcher(max_batch=32, node_slot_budget=160000, message_steps=2, eval_multiplier=2)
            print(f"Scoring clean ckt24 {label} seed {seed}", flush=True)
            values = evaluate(scorer, dataset, dataset.hops_by_feeder(), dataset.diameter_by_feeder(),
                              torch.device("cuda"), batcher=batcher)
            row = record(run / stem / f"seed_{seed}/summary.json", label=label, row=4)
            row.update({key: value for key, value in asdict(values).items() if key in METRICS})
            row.update({f"cov_{radius}": value for radius, value in values.coverage_at_r.items()})
            row["n_eval"] = len(dataset)
            row["source"] += " + clean ckt24 evaluation"
            scores.append(row)
            del scorer, model
    pd.DataFrame(scores).to_csv(cache_path, index=False)
    return scores


def tables(frame, groups):
    metrics = METRICS + [c for c in frame if c.startswith("cov_")]
    grouped = frame.groupby(groups, dropna=False)
    result = grouped[metrics].agg(["mean", "std"])
    result.columns = ["_".join(pair) for pair in result.columns]
    result["n_seeds"] = grouped.seed.nunique()
    result["n_eval"] = grouped.n_eval.first()
    return result.reset_index()


def fmt(row, metric, std=True):
    mean = row.get(metric + "_mean", np.nan)
    deviation = row.get(metric + "_std", np.nan)
    if pd.isna(mean):
        return "—"
    factor = 100 if metric in {"top1", "top3", "top5", "f1_weighted"} else 1
    digits = 2 if factor == 100 or metric.endswith("hops") else 3
    value = f"{factor * mean:.{digits}f}"
    if std and pd.notna(deviation):
        value += f" ± {factor * deviation:.{digits}f}"
    return value


def transfer_ranking(seeds):
    """One vote per best unrounded metric, with joint winners receiving a full vote."""
    data = seeds[seeds.row.isin([7, 8])]
    if not np.isfinite(data[list(TRANSFER_METRICS)].to_numpy()).all() or not data.n_eval.eq(2928).all():
        raise ValueError("Transfer comparison requires all six metrics on the complete EPRIckt24 LLG cohort")
    groups = data.groupby(["row", "model"])
    if not groups.seed.apply(lambda s: sorted(s) == [42, 123, 456]).all():
        raise ValueError("Transfer comparison requires seeds 42, 123 and 456 for every model")
    result = groups[list(TRANSFER_METRICS)].agg(["mean", "std"])
    result.columns = ["_".join(pair) for pair in result.columns]
    result = result.reset_index()
    result["votes"] = 0
    for metric in TRANSFER_METRICS:
        ranks = result.groupby("row")[metric + "_mean"].rank(
            ascending=metric.endswith("_norm"), method="min")
        result[metric + "_rank"] = ranks.astype(int)
        result["votes"] += ranks.eq(1).astype(int)
    return result.sort_values(["row", "votes", "model"], ascending=[True, False, True])


def main():
    OUT.mkdir(exist_ok=True)
    records = []
    for path in sorted((ROOT / "reports/step04_train").glob("*/*/seed_*/summary.json")):
        stem = path.parents[1].name
        if stem.startswith("smoke_") or any(s in stem for s in ("shuffle", "structonly")):
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("split") in SPLITS and "top1" in summary.get("metrics", {}):
            records.append(record(path))
    for path in sorted((ROOT / "reports/fault_transfer/angle-study/training").glob("*/*/summary.json")):
        variant = path.parents[1].name.split("_")[1]
        records.append(record(path, label={"A": "PeerGNN fixed2", "B": "PeerGNN masked angles",
                                          "C": "PeerGNN angle dropout"}[variant]))
        records[-1]["family"] = "PeerGNN"
    for path in sorted((ROOT / "reports/fault_transfer/gaussian-row7-row8").glob("*/*/seed_*/summary.json")):
        records.append(record(path))
    for path in sorted((ROOT / "reports/robustness_ablation/peergnn-full/training").glob("*/*/summary.json")):
        records.append(record(path, label=ROBUST[path.parents[1].name], row=2))
    records.extend(robust_metrics())
    seeds = pd.DataFrame(records)
    if seeds.duplicated(["row", "model", "seed"]).any():
        raise ValueError("Repeated model seed in comparison")
    ranking = transfer_ranking(seeds)
    for row in (7, 8):
        missing = set(TRANSFER_MODELS.values()) - set(ranking.loc[ranking.row == row, "model"])
        if missing:
            raise ValueError(f"Row {row} requires completed runs for {sorted(missing)} before ranking")
    ranking.to_csv(OUT / "fault_transfer_ranking.csv", index=False)
    seeds.to_csv(OUT / "all_by_seed.csv", index=False)
    summary = tables(seeds, ["row", "family", "model"])
    summary.to_csv(OUT / "all_variants.csv", index=False)
    complete = summary[summary.n_seeds == 3]
    best = complete.sort_values(["top1_mean", "model"], ascending=[False, True]).groupby(["row", "family"], sort=True).head(1)
    best = best.sort_values(["row", "top1_mean"], ascending=[True, False])
    best.to_csv(OUT / "best_by_family.csv", index=False)
    winners = []
    for (row, fam), subset in complete.groupby(["row", "family"]):
        for metric in METRICS:
            index = subset[metric + "_mean"].idxmin() if metric.startswith(("bbe", "wbe")) else subset[metric + "_mean"].idxmax()
            entry = subset.loc[index]
            winners.append(dict(row=row, family=fam, metric=metric, model=entry.model,
                                mean=entry[metric+"_mean"], std=entry[metric+"_std"]))
    pd.DataFrame(winners).to_csv(OUT / "best_per_metric.csv", index=False)
    lines = [
        "# PeerGNN và các mô hình đã chạy",
        "",
        "Kết quả được tổng hợp từ checkpoint và báo cáo đã hoàn tất. Các bảng chọn theo họ mô hình lấy biến thể có Top-1 trung bình cao nhất trong các lượt đủ ba seed, sau đó dùng cùng biến thể cho mọi metric trên dòng đó. "
        "Đây là tổng kết hồi cứu dựa trên kết quả test. Khả năng lặp lại trên một tập test mới cần được kiểm tra riêng. "
        "Dấu ± là độ lệch chuẩn mẫu giữa ba seed. Top-k và F1 tính bằng %. BBE là khoảng cách từ dự đoán đầu tiên đến nút thật. WBE là khoảng cách kỳ vọng có trọng số xác suất. Hai cột norm chia khoảng cách cho đường kính feeder.",
        "",
        "Các thử nghiệm có ngân sách và tập fit khác nhau. RF 16:1 dùng đủ tập train và lấy mẫu âm 16:1. Các mạng thường dùng 80% fit và 20% validation. "
        "Một số biến thể dùng batch256 hoặc epoch60. Gaussian augmentation dùng nhiễu 35–45 dB trong không gian tín hiệu đã chuẩn hóa của bộ dữ liệu. "
        "Giá trị lỗi theo metric nhỏ hơn là tốt hơn, accuracy và F1 lớn hơn là tốt hơn.",
    ]

    def table(headers, rows):
        lines.extend(["", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)

    headers = ["Họ", "Biến thể chọn", "N test", "Top-1", "Top-3", "Top-5", "F1", "BBE hop", "WBE hop", "BBE norm", "WBE norm"]
    for row, label in NAMES.items():
        lines.extend(["", f"## {label}", ""])
        if row in (7, 8):
            part = ranking[ranking.row == row]
            lines.append("Cùng 2.928 ca LLG sạch trên EPRIckt24. Trung bình ± độ lệch chuẩn mẫu qua seed 42, 123 và 456. In đậm giá trị đứng đầu.")
            rows = []
            for _, r in part.iterrows():
                cells = []
                for metric in TRANSFER_METRICS:
                    factor, digits = (1, 4) if metric.endswith("_norm") else (100, 2)
                    cell = f"{factor*r[metric+'_mean']:.{digits}f} ± {factor*r[metric+'_std']:.{digits}f}"
                    cells.append(f"**{cell}**" if r[metric+"_rank"] == 1 else cell)
                rows.append([r.model, *cells, r.votes])
            table(["Mô hình", "Top-1 (%)", "Top-3 (%)", "Top-5 (%)", "F1-weighted (%)", "BBE chuẩn hóa", "WBE chuẩn hóa", "Phiếu"], rows)
            continue
        part = best[best.row == row]
        table(headers, ([r.family, r.model, r.n_eval, *(fmt(r, metric) for metric in METRICS)] for _, r in part.iterrows()))
    leaders = ranking[ranking.votes == ranking.groupby("row").votes.transform("max")]
    candidate = TRANSFER_MODELS["edge_cut_trim"]
    promoted = set(leaders.row) == {7, 8} and leaders.model.eq(candidate).all()
    lines.extend(["", "## Quyết định chọn chuẩn cho hai hướng sang LLG", "",
                  "Mỗi metric đóng góp một phiếu theo trung bình trước khi làm tròn. Các mô hình đồng hạng nhất cùng nhận phiếu. Chọn phiên bản mới khi dẫn điểm duy nhất trên từng hướng.",
                  "", "Chọn toán tử bỏ nhóm mạnh nhất làm chuẩn." if promoted else "Giữ chuẩn hiện tại.",
                  "", "[Thứ hạng từng metric và số phiếu](fault_transfer_ranking.csv) · [Kết quả từng seed](all_by_seed.csv)", ""])
    for row, part in leaders.groupby("row"):
        lines.append(f"- {NAMES[row]} · {', '.join(part.model)} ({part.votes.iloc[0]}/6 phiếu).")
    lines.extend(["", "### Đối chứng cho toán tử chấm điểm theo cạnh", "",
                  "Hai bản học bốn hàm phản đối xứng trên cạnh bằng cross-entropy. Đầu vào mỗi phía gồm số đo trước và trong sự cố ở đầu cạnh cùng trung bình thứ hạng của độ thay đổi tuyệt đối trong phía đó. Cả hai dùng Gaussian 35–45 dB khi huấn luyện và dữ liệu sạch khi đánh giá.",
                  "", "Bảng dưới lấy trung bình của bản bỏ nhóm mạnh nhất trừ bản cộng đủ bốn nhóm, ghép theo seed. Top-k và F1 tính theo điểm phần trăm. BBE và WBE tính theo đường kính feeder."])
    deltas = []
    for row, part in ranking.groupby("row"):
        values = part.set_index("model")
        means = [m + "_mean" for m in TRANSFER_METRICS]
        delta = values.loc[candidate, means] - values.loc[TRANSFER_MODELS["edge_cut_sum"], means]
        deltas.append([NAMES[row], *[f"{100*v:+.2f}" for v in delta.iloc[:4]], *[f"{v:+.4f}" for v in delta.iloc[4:]]])
    table(["Train → test", "Δ Top-1", "Δ Top-3", "Δ Top-5", "Δ F1-weighted", "Δ BBE chuẩn hóa", "Δ WBE chuẩn hóa"], deltas)
    fresh = []
    for path in (ROOT / "reports/fresh_feeders/20261106T072742Z").glob("*/*/seed_*/tables/metrics.csv"):
        f = pd.read_csv(path)
        if len(f) != 1:
            raise ValueError(path)
        fresh.append(f)
    fresh = pd.concat(fresh, ignore_index=True)
    fresh_summary = tables(fresh, ["source", "train_set", "split"])
    fresh_summary.to_csv(OUT / "fresh_feeders.csv", index=False)
    lines.extend(["", "## Feeder bổ sung", "", "contrastgnn là PeerGNN bản có depth. Các lượt này dùng checkpoint lịch sử của row2 và row3. fresh_ieee37_lltypes thay vector loại nút bằng vector trong file LL để đo độ nhạy."])
    table(["Mô hình", "Tập train", "Tập test", "N test", "Seeds", *METRICS],
          ([r.source, r.train_set, r.split, r.n_eval, r.n_seeds, *(fmt(r, m) for m in METRICS)] for _, r in fresh_summary.iterrows()))
    noise_parts, latency_parts, flop_parts = [], [], []
    for study in ["reports/inference_study/20261126T045016486403Z", "reports/robustness_ablation/peergnn-full/evaluation"]:
        directory = ROOT / study
        for name, parts in [("noise_summary", noise_parts), ("latency_by_checkpoint", latency_parts), ("profiled_flops", flop_parts)]:
            parts.append(pd.read_csv(directory / f"{name}.csv").assign(study=study))
    noise = pd.concat(noise_parts, ignore_index=True)
    noise.to_csv(OUT / "noise_comparison.csv", index=False)
    for feeder, part in noise.groupby("feeder", sort=False):
        lines.extend(["", f"## Nhiễu Gaussian · {feeder}", "", "Mỗi ô là Top-1 (%) / BBE (hop). Top-1 có độ lệch chuẩn theo seed huấn luyện sau khi trung bình ba noise seed. Tất cả checkpoint phần này train SLG trên bốn feeder."])
        data = []
        for (study, model), group in part.groupby(["study", "model"], sort=False):
            group = group.set_index("condition")
            data.append([model, *[f"{100*group.loc[c,'top1_mean']:.2f} ± {100*group.loc[c,'top1_std']:.2f} / {group.loc[c,'bbe_hops_mean']:.2f}" for c in ["clean","40","30","20"]]])
        table(["Mô hình", "Clean", "40 dB", "30 dB", "20 dB"], data)
    latency = pd.concat(latency_parts, ignore_index=True)
    latency.to_csv(OUT / "latency_by_checkpoint.csv", index=False)
    flops = pd.concat(flop_parts, ignore_index=True)
    flops.to_csv(OUT / "profiled_flops.csv", index=False)
    lines.extend(["", "## Thời gian suy luận và FLOPs", "", "CPU Xeon Gold 6426Y, FP32 một luồng, batch1. Thời gian gồm tạo feature và lấy Top-5, tính từ tensor và topology trong RAM. "
                  "p50/p95 là trung vị của các phân vị đo riêng từng checkpoint. FLOPs do PyTorch profiler đếm ở seed42, các phép sort/search/scatter còn đóng góp vào thời gian thực tế."])
    for feeder, part in latency.groupby("feeder", sort=False):
        lines.extend(["", f"### {feeder}", ""])
        stats = part.groupby(["study","model"], sort=False)[["p50_ms","p95_ms"]].median().reset_index()
        stats = stats.merge(flops[flops.feeder==feeder][["study","model","parameters","profiled_flops"]], on=["study","model"], validate="one_to_one")
        table(["Mô hình", "p50 ms", "p95 ms", "Tham số seed42", "MFLOPs seed42"],
              ([r.model, f"{r.p50_ms:.2f}", f"{r.p95_ms:.2f}", r.parameters, f"{r.profiled_flops/1e6:.2f}"] for r in stats.itertuples()))
    paper = paper_reference()
    paper.to_csv(OUT / "paper_reference.csv", index=False)
    lines.extend(["", "## Kết quả công bố được lưu trong repo", "", "Các giá trị bên dưới lấy từ bảng Chen đã được ghi trong eval/contrast_report.py. Row5 là cùng bài toán ckt24 SLG với GGNN dùng feature bổ sung. Các metric hop chưa có trong bảng công bố đã lưu."])
    table(["Row", "Mô hình", "Top-1", "Top-3", "Top-5", "F1", "BBE norm", "WBE norm"],
          ([row, label, *(fmt(dict((m+"_"+stat, group.set_index("metric").loc[m,stat]) for m in ["top1","top3","top5","f1_weighted","bbe_norm","wbe_norm"] for stat in ["mean","std"]), m)
                         for m in ["top1","top3","top5","f1_weighted","bbe_norm","wbe_norm"])]
           for (row,label), group in paper.groupby(["row","model"])))
    lines.extend(["", "## Mọi biến thể đã chạy", "", "Bảng sau gồm mọi lượt đã lưu theo seed, ngoại trừ smoke và đối chứng xóa tín hiệu hoặc trộn nhãn. Các dòng một hoặc hai seed được hiển thị với số seed tương ứng."])
    for row, part in summary.groupby("row"):
        if row in (7, 8):
            continue  # The full six-metric tables above already include every variant.
        lines.extend(["", f"### {NAMES[row]}", ""])
        table(["Biến thể", "Seeds", "N test", *METRICS],
              ([r.model, r.n_seeds, r.n_eval, *(fmt(r,m) for m in METRICS)] for _,r in part.sort_values("top1_mean",ascending=False).iterrows()))
    (OUT / "comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(best[["row","family","model","top1_mean","top3_mean","top5_mean","f1_weighted_mean","bbe_hops_mean","wbe_hops_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
