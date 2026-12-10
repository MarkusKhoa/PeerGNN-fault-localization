"""Paired fault-transfer results, same-location controls and conditional rank diagnostics."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import torch
import yaml

from models.proposed.contrast_gnn import neighbour_max, scenario_rank
from training.dataset import ScenarioGraphDataset


PERFORMANCE = ["top1_pct", "top3_pct", "top5_pct", "bbe_hops"]
DELTA = ["delta_top1_pp", "delta_top3_pp", "delta_top5_pp", "delta_bbe_hops"]
KEYS = ["row", "train_fault", "test_fault", "feeder", "variant", "angle_mode", "rank", "gaussian", "n_eval"]


def write(out, name, frame):
    frame.to_csv(out / "tables" / f"{name}.csv", index=False)


def seed_metrics(out, rows):
    results = []
    for path in sorted((out / "training").glob("row*_*/seed_*/summary.json")):
        summary = json.loads(path.read_text())
        row_id, variant = summary["yaml_stem"].split("_")
        row = int(row_id[3:])
        if row not in rows:
            continue
        _, train, _, test = summary["split"].split("_")
        scores = summary["metrics"]
        config = yaml.safe_load((out / "configs" / f"{summary['yaml_stem']}.yaml").read_text())
        results.append({
            "row": row, "variant": variant, "seed": summary["seed"],
            "train_fault": train.upper(), "test_fault": test.upper(), "feeder": summary["test_feeders"][0],
            "angle_mode": config["angle_mode"], "rank": config["rank_mode"], "gaussian": config["noise_augment"],
            "n_fit": summary["n_train"], "n_eval": summary["n_eval"],
            "epochs": summary["epochs"], "n_params": summary["n_params"],
            "top1_pct": 100 * scores["top1"], "top3_pct": 100 * scores["top3"],
            "top5_pct": 100 * scores["top5"], "bbe_hops": scores["bbe_hops"],
        })
    frame = pd.DataFrame(results)
    base = frame[frame.variant == "A"].set_index(["row", "seed"])[PERFORMANCE]
    paired = frame.join(base.add_suffix("_base"), on=["row", "seed"], validate="many_to_one")
    for metric, delta in zip(PERFORMANCE, DELTA):
        paired[delta] = paired[metric] - paired[metric + "_base"]
    return paired.drop(columns=base.add_suffix("_base").columns)


def aggregate(frame, groups, metrics):
    grouped = frame.groupby(groups, sort=True)
    result = grouped[metrics].agg(["mean", "std"])
    result.columns = ["_".join(pair) for pair in result.columns]
    result["n_seeds"] = grouped.seed.nunique()
    return result.reset_index()


def compare(frame):
    summary = aggregate(frame, KEYS, PERFORMANCE + DELTA)
    wins = frame.assign(positive=frame.delta_top1_pp > 0).groupby(["row", "variant"]).positive.sum()
    summary = summary.join(wins.rename("seeds_improved"), on=["row", "variant"])
    summary["meets_row_gate"] = ((summary.delta_top1_pp_mean >= 3) & (summary.seeds_improved >= 2)
                                 & (summary.delta_bbe_hops_mean <= 0))
    return summary


def winner_of(summary):
    qualified = []
    for variant, part in summary.groupby("variant"):
        if set(part.row) == {7, 8} and part.meets_row_gate.all():
            qualified.append((part.delta_top1_pp_mean.min(), variant))
    return max(qualified)[1] if qualified else None


def control_tables(out):
    controls = []
    for path in sorted((out / "controls").glob("row*_*.csv")):
        data = pd.read_csv(path)
        targets = [set(group.target) for _, group in data.groupby("fault_type")]
        if len(targets) != 2:
            raise ValueError(f"Missing a fault type in {path}")
        shared = set.intersection(*targets)
        for fault, part in data.groupby("fault_type"):
            for population in ("all_events", "common_nodes_equal_weight"):
                samples = part if population == "all_events" else part[part.target.isin(shared)]
                scores = samples[["top1", "hop_error"]]
                if population == "common_nodes_equal_weight":
                    scores = scores.groupby(samples.target).mean()
                first = samples.iloc[0]
                controls.append(dict(row=first.row, seed=first.seed, train_fault=first.train_fault, test_fault=fault,
                    feeder=first.feeder, archive=first.archive, population=population, n_eval=len(samples),
                    n_fault_nodes=samples.target.nunique(), top1_pct=100*scores.top1.mean(), bbe_hops=scores.hop_error.mean()))
    frame = pd.DataFrame(controls)
    pair_keys = ["row", "seed", "population"]
    same = frame[frame.train_fault == frame.test_fault].set_index(pair_keys)[["top1_pct", "bbe_hops"]]
    paired = frame.join(same.add_suffix("_same"), on=pair_keys, validate="many_to_one")
    for metric, delta in [("top1_pct", "delta_vs_same_pp"), ("bbe_hops", "delta_vs_same_hops")]:
        frame[delta] = paired[metric] - paired[metric + "_same"]
    frame = frame.assign(rank="hard", gaussian=False, angle_mode="full")
    write(out, "02_controls_by_seed", frame)
    groups = ["row", "train_fault", "test_fault", "feeder", "population", "n_eval", "n_fault_nodes", "archive",
              "rank", "gaussian", "angle_mode"]
    summary = aggregate(frame, groups, ["top1_pct", "bbe_hops", "delta_vs_same_pp", "delta_vs_same_hops"])
    write(out, "02_controls", summary)
    return summary


def main_tables(out):
    controls = control_tables(out)
    frame = seed_metrics(out, (7, 8))
    if len(frame) != 18 or not (frame.groupby(["row","variant"]).seed.nunique() == 3).all():
        raise ValueError("The primary ablation needs all 18 independent fits")
    write(out, "03_by_seed", frame)
    summary = compare(frame)
    historical = controls[(controls.population == "all_events") & (controls.test_fault == "LLG")]
    summary = summary.join(historical.set_index("row").top1_pct_mean.rename("archive_top1_pct"), on="row")
    write(out, "01_transfer", summary)
    return winner_of(summary)


def rank_diagnostics(out, data_root, splits):
    """Midrank among feeder nodes at the true location, for signed contrasts in released units."""
    frames = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fault in ("LL", "LLL", "LLG"):
        spec = replace(splits[7], test_fault_types=(fault,))
        dataset = ScenarioGraphDataset(data_root, spec, role="test")
        (key, local), = dataset.grouped_local_indices().items()
        cache = dataset.feeder_cache(*key)
        src, dst = cache.edge_index.to(device)
        for start in range(0, len(local), 32):
            ids = local[start:start+32]
            x = torch.as_tensor(cache.batch.features[ids], dtype=torch.float32, device=device)
            values = torch.stack((x[...,6] - x[...,2], x[...,0] - x[...,4]), dim=-1)
            quantities = torch.cat((values, values - neighbour_max(values, src, dst)), dim=-1)
            y = cache.batch.targets[ids].reshape(-1)
            ranks = scenario_rank(quantities)[torch.arange(len(ids), device=device), torch.as_tensor(y, device=device)].cpu().numpy()
            frame = pd.DataFrame(100*ranks, columns=["voltage_sag", "current_rise", "sag_minus_max_neighbor", "rise_minus_max_neighbor"])
            frames.append(frame.assign(test_fault=fault, local_index=ids, target=y))
    raw = pd.concat(frames, ignore_index=True)
    write(out, "04_rank_events", raw)
    shared = set.intersection(*(set(part.target) for _, part in raw.groupby("test_fault")))
    results = []
    for fault, part in raw.groupby("test_fault"):
        for label in ["all_events", "common_nodes_equal_weight"]:
            sample = part if label == "all_events" else part[part.target.isin(shared)]
            values = sample.iloc[:,:4]
            if label == "common_nodes_equal_weight":
                values = values.groupby(sample.target).mean()
            for name, column in values.items():
                results.append(dict(feeder="EPRIckt24", test_fault=fault, population=label, n_eval=len(sample),
                    n_fault_nodes=sample.target.nunique(), signal=name, mean_pct_rank=column.mean(),
                    median_pct_rank=column.median(), p10_pct_rank=column.quantile(.1), p90_pct_rank=column.quantile(.9)))
    return pd.DataFrame(results)


def finish_report(out, root, winner, data_root, splits):
    if winner:
        confirm = seed_metrics(out, (6, 9))
        write(out, "04_confirmation_by_seed", confirm)
        write(out, "04_confirmation", compare(confirm))
    else:
        write(out, "04_rank_diagnostics", rank_diagnostics(out, data_root, splits))
    source = root / "reports/robustness_ablation/peergnn-full/evaluation"
    noise = pd.read_csv(source / "noise_summary.csv")
    runs = pd.read_csv(source / "noise_runs.csv")
    counts = runs.groupby(["feeder", "model", "condition"]).agg(n_eval=("n_scenarios", "first"),
        n_seeds=("training_seed", "nunique"), n_noise_seeds=("noise_seed","nunique"))
    noise = noise.join(counts, on=["feeder", "model", "condition"]).assign(train_fault="SLG", test_fault="SLG",
        rank=np.where(noise.model.str.startswith("Deadband"), "deadband", "hard"),
        gaussian=noise.model.str.contains("noise train"), source=str((source / "noise_summary.csv").relative_to(root)))
    write(out, "05_noise_reference", noise)
    write_markdown(out, winner)


def write_markdown(out, winner):
    def read(name):
        return pd.read_csv(out / "tables" / f"{name}.csv")

    def stat(row, field):
        return f"{row[field + '_mean']:.2f} ± {row[field + '_std']:.2f}"

    lines = [
        "# PeerGNN no-depth · Chuyển loại sự cố trên EPRI ckt24",
        "",
        "A dùng đủ tín hiệu. B che góc dòng và góc áp ở mọi sự kiện. C che góc ở 30% sự kiện huấn luyện và dùng đủ tín hiệu khi đánh giá. "
        "Mỗi biến thể dùng hai lớp đồ thị, hard rank và Gaussian augmentation tắt. Bốn feeder nguồn là IEEE123, IEEE34, EPRIckt5 và DISCOp23. "
        "Checkpoint được chọn theo validation trên loại lỗi nguồn. Ba seed là 42, 123 và 456. "
        "Các ô có dấu ± biểu thị trung bình và độ lệch chuẩn mẫu giữa các seed. Top-k tính bằng %, chênh lệch Top-k tính bằng điểm phần trăm. BBE là sai số của dự đoán đầu tiên theo số cạnh.",
    ]

    def table(title, headings, rows):
        lines.extend(["", f"## {title}", "", "| " + " | ".join(headings) + " |",
                      "| " + " | ".join(["---"] * len(headings)) + " |"])
        lines.extend("| " + " | ".join(map(str, cells)) + " |" for cells in rows)

    def transfer(title, frame):
        rows = []
        for _, r in frame.iterrows():
            rows.append([f"{r.train_fault} → {r.test_fault}", r.variant, r.n_eval,
                         *(stat(r, key) for key in PERFORMANCE), stat(r, "delta_top1_pp"),
                         stat(r, "delta_bbe_hops"), f"{r.seeds_improved}/3",
                         f"{r.archive_top1_pct:.2f}" if "archive_top1_pct" in r else "—"])
        table(title, ["Train → test", "Biến thể", "Sự kiện", "Top-1", "Top-3", "Top-5", "BBE",
                      "Δ Top-1", "Δ BBE", "Seed tăng", "Top-1 lịch sử"], rows)

    transfer("1. Kết quả chính", read("01_transfer"))
    lines.extend(["", "Tiêu chí chọn trên từng hướng gồm Δ Top-1 trung bình ≥ 3 điểm phần trăm, ít nhất 2/3 seed tăng và Δ BBE trung bình ≤ 0 hop. "
                  "Biến thể phải đạt cả ba điều kiện trên cả hai hướng để được huấn luyện xác nhận trên SLG → LLG và LLG → LLL."])
    controls = read("02_controls")
    table("2. Đối chứng trên cùng feeder bằng checkpoint lịch sử",
          ["Train → test", "Tập đánh giá", "Sự kiện", "Nút lỗi", "Top-1", "BBE", "Δ Top-1 so với cùng loại", "Δ BBE"],
          ([f"{r.train_fault} → {r.test_fault}", r.population, r.n_eval, r.n_fault_nodes,
            stat(r,"top1_pct"), stat(r,"bbe_hops"), stat(r,"delta_vs_same_pp"), stat(r,"delta_vs_same_hops")]
           for _, r in controls.iterrows()))
    lines.extend(["", "all_events tính trung bình theo sự kiện. common_nodes_equal_weight lấy trung bình từng nút, rồi lấy trung bình đều trên các nút lỗi có mặt ở cả hai tập. "
                  "Checkpoint lịch sử chọn số lớp theo validation. Các chênh lệch A/B/C ở bảng 1 dùng baseline A huấn luyện cùng điều kiện."])
    seeds = read("03_by_seed")
    table("3. Kết quả theo seed", ["Train → test", "Biến thể", "Seed", "Sự kiện fit", "Epoch", "Top-1", "Top-3", "Top-5", "BBE", "Δ Top-1", "Δ BBE"],
          ([f"{r.train_fault} → {r.test_fault}", r.variant, r.seed, r.n_fit, r.epochs,
            *(f"{r[key]:.2f}" for key in PERFORMANCE + ["delta_top1_pp", "delta_bbe_hops"])] for _, r in seeds.iterrows()))
    if winner:
        transfer(f"4. Xác nhận biến thể {winner}", read("04_confirmation"))
    else:
        diag = read("04_rank_diagnostics")
        table("4. Percentile rank của nút sự cố thật", ["Loại lỗi", "Tập đánh giá", "Sự kiện", "Nút lỗi", "Đại lượng", "Trung bình", "P10", "P50", "P90"],
              ([r.test_fault, r.population, r.n_eval, r.n_fault_nodes, r.signal, f"{r.mean_pct_rank:.2f}",
                f"{r.p10_pct_rank:.2f}", f"{r.median_pct_rank:.2f}", f"{r.p90_pct_rank:.2f}"] for r in diag.itertuples()))
        lines.extend(["", "Không có biến thể đạt tiêu chí chung trên cả hai hướng. Bảng 4 dùng midrank trong mỗi sự kiện trên đặc trưng đã chuẩn hóa của bộ dữ liệu. "
                      "Tập nút chung ở bảng này là giao của cả ba loại lỗi. Với tập này, các phân vị được tính trên giá trị trung bình từng nút."])
    noise = read("05_noise_reference")
    rows = []
    for (feeder, model), group in noise.groupby(["feeder", "model"]):
        group = group.set_index("condition")
        rows.append([feeder, model, group.n_eval.iloc[0], *(f"{100*group.loc[c,'top1_mean']:.2f} ± {100*group.loc[c,'top1_std']:.2f}"
                                                            for c in ["clean","40","30","20"])])
    table("5. Tham chiếu nghiên cứu nhiễu SLG → SLG", ["Feeder", "Rank và huấn luyện", "Sự kiện", "Clean", "40 dB", "30 dB", "20 dB"], rows)
    lines.extend(["", "Bảng 5 dùng lại nghiên cứu peergnn-full, với ba seed huấn luyện và ba lần sinh nhiễu ở mỗi SNR. "
                  "Tất cả bảng CSV, gồm chênh lệch ghép cặp và kết quả theo seed, nằm trong thư mục tables."])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
