"""Evaluate Table 2 checkpoints on common Gaussian measurement perturbations."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.measurement_noise import add_measurement_noise, gaussian_noise
from data.splits import split_spec_by_name
from eval.inference_study import NOISE_LEVELS, NOISE_SEEDS, TRAIN_SEEDS
from eval.rescore import load_test_dataset, load_trained_model
from metrics.localization import score_batch, weighted_f1

REPORTS = ROOT / "reports"
CONFIGS = ROOT / "configs/experiments"
PEER = "PeerGNN no-depth + Gaussian"
METRICS = ("top1", "top3", "top5", "f1_weighted", "bbe_norm", "wbe_norm")
SPLITS = {
    2: "unseen_feeder", 3: "unseen_feeder_ggnn", 4: "size_transfer",
    6: "fault_slg_to_llg", 7: "fault_ll_to_llg", 8: "fault_lll_to_llg", 9: "fault_llg_to_lll",
}
OTHER_MODELS = {
    "PeerGNN no-depth", "GGNN raw9", "GGNN f43", "GAT f43", "GraphSAGE f43",
    "Deep GCN f43", "PeerRerank", "Edge cut · cộng đủ bốn nhóm", "Edge cut · bỏ nhóm mạnh nhất",
}


@dataclass(frozen=True)
class Source:
    model: str
    seed: int
    summary: Path
    configs: Path

    def load(self, device):
        if self.model.startswith("RF "):
            rf = joblib.load(self.summary.parent / "artifacts/random_forest.joblib")
            rf.n_jobs = 1
            positive = list(rf.classes_).index(1)

            def encode(features, _edges):
                nodes = features.cpu().numpy()
                scores = rf.predict_proba(nodes.reshape(-1, nodes.shape[-1]))[:, positive]
                return scores.reshape(nodes.shape[:2])

            return encode
        stem = self.summary.parents[1].name
        scorer = load_trained_model(self.summary.parents[2], stem, self.seed, self.configs).scorer.to(device).eval()
        return lambda features, edges: scorer.encode(features, edges).cpu().numpy()

    @property
    def training_noise(self):
        return self.model == PEER or self.model.startswith("Edge cut")


def checkpoint_sources(row, training_run):
    catalog = pd.read_csv(REPORTS / "current_comparison/all_by_seed.csv")
    labels = OTHER_MODELS | ({"GAT raw9", "RF 16:1"} if row in (2, 3) else set())
    selected = catalog[(catalog.row == row) & catalog.model.isin(labels)]
    sources = [Source(r.model, r.seed, ROOT / r.source, CONFIGS) for r in selected.itertuples()]
    if row == 3:
        for index, source in enumerate(sources):
            if source.summary.parents[1].name == "b1_chen_ggnn_f43_seed456":
                sources[index] = Source(source.model, source.seed, source.summary, REPORTS / "paper_noise/configs")
    if row in (4, 6):
        reused_gat = catalog[(catalog.row == 2) & (catalog.model == "GAT raw9")]
        sources.extend(Source(r.model, r.seed, ROOT / r.source, CONFIGS) for r in reused_gat.itertuples())
    if row == 6:
        reused_ggnn = catalog[(catalog.row == 4) & (catalog.model == "GGNN raw9")]
        sources.extend(Source(r.model, r.seed, ROOT / r.source, CONFIGS) for r in reused_ggnn.itertuples())
    if row in (2, 4, 6):
        root = REPORTS / "robustness_ablation/peergnn-full/training"
        stem = "contrast_gnn_robust_hard_aug"
        configs = root / "configs"
        sources.extend(Source("PeerGNN hard rank, clean train", seed,
                              root / "contrast_gnn_robust_hard_clean" / f"seed_{seed}/summary.json", configs)
                       for seed in TRAIN_SEEDS)
    elif row in (7, 8):
        root = REPORTS / "fault_transfer/gaussian-row7-row8/20261127T030038Z"
        stem = f"peergnn_gaussian_row{row}"
        configs = root.parent / "configs"
    else:
        root = training_run.resolve()
        stem = f"peergnn_gaussian_row{row}"
        configs = REPORTS / "paper_noise/configs"
    sources.extend(Source(PEER, seed, root / stem / f"seed_{seed}/summary.json", configs) for seed in TRAIN_SEEDS)
    for model in {s.model for s in sources}:
        if sorted(s.seed for s in sources if s.model == model) != sorted(TRAIN_SEEDS):
            raise ValueError(f"Row {row} has missing or repeated training seeds for {model}")
    return sources


def check_source(source, row, spec):
    saved = json.loads(source.summary.read_text(encoding="utf-8"))
    if set(saved["train_feeders"]) != set(spec.train_feeders):
        raise ValueError(f"Wrong training feeder cohort in {source.summary}")
    if saved["split"] == SPLITS[row]:
        return saved
    if row in (4, 6) and saved["split"] in {"unseen_feeder", "size_transfer"}:
        # The four SLG training feeders are shared across rows 2, 4 and 6.
        return None
    raise ValueError(f"Wrong split for row {row}: {source.summary}")


def noise_rms(cache, indices, device):
    batch = cache.batch
    rms = np.zeros(8, dtype=np.float64)
    for chunk in np.array_split(indices, (len(indices) + 63) // 64):
        electrical = batch.features[chunk, :, :8]
        rms += np.einsum("bni,bni->i", electrical, electrical, dtype=np.float64)
    return torch.tensor(np.sqrt(rms / (len(indices) * batch.n_nodes)), dtype=torch.float32, device=device)


@torch.inference_mode()
def score(source, cache, indices, device, noise_seeds, rms):
    batch = cache.batch
    encode = source.load(device)
    edges = cache.edge_index.to(device)
    width = min(128, max(1, 360_000 // batch.n_nodes))
    for level, noise_seed in [(None, None), *((n, s) for n in NOISE_LEVELS for s in noise_seeds)]:
        sums = np.zeros(len(METRICS), dtype=float)
        predicted = []
        offset = 0
        while offset < len(indices):
            chunk = indices[offset:offset + width]
            clean = features = None
            try:
                clean = torch.as_tensor(batch.features[chunk], device=device, dtype=torch.float32)
                features = clean
                if level is not None:
                    if len(chunk) == 1 or np.all(np.diff(chunk) == 1):
                        draws = gaussian_noise(
                            (*clean.shape[:2], 8), seed=noise_seed, feeder_index=int(batch.feeder_index[0]),
                            start=int(chunk[0]),
                        )
                    else:
                        draws = np.concatenate([
                            gaussian_noise((1, batch.n_nodes, 8), seed=noise_seed,
                                           feeder_index=int(batch.feeder_index[0]), start=int(case))
                            for case in chunk
                        ])
                    features = add_measurement_noise(clean, torch.from_numpy(draws).to(device), rms * 10 ** (-level / 20))
                logits = encode(features, edges)
            except torch.cuda.OutOfMemoryError:
                if width == 1:
                    raise
                clean = features = None
                width = max(1, width // 2)
                torch.cuda.empty_cache()
                continue
            if not np.isfinite(logits).all():
                raise ValueError(f"Invalid scores in {source.summary} at {level} dB")
            values = score_batch(logits, batch.targets[chunk], cache.graph.hops, cache.graph.diameter, coverage_radii=())
            sums += [len(chunk) * getattr(values, m) for m in METRICS]
            predicted.append(logits.argmax(axis=-1))
            offset += len(chunk)
        values = dict(zip(METRICS, sums / len(indices)))
        # Weighted F1 must use the joint confusion counts over the entire cohort.
        values["f1_weighted"] = weighted_f1(batch.targets[indices], np.concatenate(predicted))
        yield {"condition": "clean" if level is None else str(level), "noise_seed": noise_seed, **values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--training-run", required=True, type=Path)
    parser.add_argument("--rows", type=int, nargs="+", choices=list(SPLITS), default=list(SPLITS))
    parser.add_argument("--noise-seeds", type=int, nargs="+", default=NOISE_SEEDS)
    parser.add_argument("--max-events", type=int, help="Cap larger cohorts with a fixed uniform sample (seed 2026).")
    parser.add_argument("--model", action="append", help="Score only the named checkpoint groups. May be repeated.")
    parser.add_argument("--seed", type=int, nargs="+", choices=TRAIN_SEEDS, default=TRAIN_SEEDS)
    parser.add_argument("--summarize", action="store_true", help="Check completeness and publish results from the saved scores.")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.out, args.training_run)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    protocol = yaml.safe_load((ROOT / "configs/protocol.yaml").read_text(encoding="utf-8"))
    previous_test = None
    dataset = None
    for row in args.rows:
        sources = [source for source in checkpoint_sources(row, args.training_run) if source.seed in args.seed]
        if args.model:
            sources = [source for source in sources if source.model in args.model]
            if not sources:
                raise ValueError(f"No requested models for row {row}")
        spec = split_spec_by_name(protocol, SPLITS[row])
        test = (spec.test_feeders, spec.fault_types_for("test"))
        if test != previous_test:
            dataset, _ = load_test_dataset(ROOT, SPLITS[row])
            previous_test = test
        (feeder, fault), indices = next(iter(dataset.grouped_local_indices().items()))
        cache = dataset.feeder_cache(feeder, fault)
        if args.max_events and len(indices) > args.max_events:
            indices = np.sort(np.random.default_rng(2026).choice(indices, args.max_events, replace=False))
        cohort_path = args.out / f"cohort_row{row}.json"
        cohort = {"split": SPLITS[row], "feeder": feeder, "fault": fault, "n_full": len(dataset),
                  "indices": indices.tolist(), "noise_seeds": list(args.noise_seeds), "snr_db": list(NOISE_LEVELS)}
        if cohort_path.exists() and json.loads(cohort_path.read_text(encoding="utf-8")) != cohort:
            raise ValueError(f"Incompatible run settings for {cohort_path}")
        cohort_path.write_text(json.dumps(cohort) + "\n", encoding="utf-8")
        rms = noise_rms(cache, indices, device)
        for source in sources:
            saved = check_source(source, row, spec)
            name = source.model.replace(" ", "_").replace("+", "plus").replace(":", "-").replace(",", "")
            path = args.out / f"row{row}_{name}_{source.seed}.csv"
            if path.exists():
                continue
            scores = []
            for result in score(source, cache, indices, device, args.noise_seeds, rms):
                if saved and len(dataset) == len(indices) and result["condition"] == "clean":
                    delta = float(result["top1"]) - saved["metrics"]["top1"]
                    if abs(delta) > 0.005:
                        raise ValueError(f"Clean Top-1 changed by {delta:.4f} for {source.summary}")
                scores.append({
                    "row": row, "model": source.model, "seed": source.seed, "n_test": len(indices),
                    "feeder": feeder, "test_fault": fault, "checkpoint": str(source.summary.relative_to(ROOT)),
                    "training_noise": source.training_noise, **result,
                })
            staging = path.with_suffix(".tmp")
            pd.DataFrame(scores).to_csv(staging, index=False)
            staging.replace(path)
            stem = source.summary.parents[1].name
            print(f"Row {row} | {stem} | seed {source.seed} | {len(indices)} events", flush=True)
        del cache


def summarize(out, training_run):
    """Publish per-seed data and six-metric rankings after all cohorts are complete."""
    frames = []
    for row in SPLITS:
        cohort = json.loads((out / f"cohort_row{row}.json").read_text(encoding="utf-8"))
        runs = pd.concat([pd.read_csv(p, dtype={"condition": str}) for p in out.glob(f"row{row}_*.csv")])
        sources = {(s.model, s.seed, str(s.summary.relative_to(ROOT))) for s in checkpoint_sources(row, training_run)}
        if set(zip(runs.model, runs.seed, runs.checkpoint)) != sources or not runs.n_test.eq(len(cohort["indices"])).all():
            raise ValueError(f"Wrong source roster or test cohort for row {row}")
        expected = {("clean", 0), *((str(level), s) for level in cohort["snr_db"] for s in cohort["noise_seeds"])}
        for (model, seed), group in runs.groupby(["model", "seed"]):
            actual = set(zip(group.condition, group.noise_seed.fillna(0).astype(int)))
            if actual != expected or len(group) != len(expected) or not np.isfinite(group[list(METRICS)]).all().all():
                raise ValueError(f"Incomplete or invalid evaluation for row {row}, {model}, seed {seed}")
        frames.append(runs)
    raw = pd.concat(frames, ignore_index=True)
    group_keys = ["row", "feeder", "test_fault", "n_test", "condition", "model"]
    per_seed = raw.groupby(group_keys + ["seed"], as_index=False)[list(METRICS)].mean()
    pair_keys = ["row", "model", "seed"]
    clean = per_seed.loc[per_seed.condition == "clean", pair_keys + ["top1"]]
    per_seed = per_seed.merge(clean.rename(columns={"top1": "clean_top1"}), on=pair_keys, validate="many_to_one")
    per_seed["top1_drop_pp"] = 100 * (per_seed.clean_top1 - per_seed.top1)
    summary = per_seed.groupby(group_keys)[[*METRICS, "top1_drop_pp"]].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary = summary.reset_index()
    summary["votes"] = 0
    for metric in METRICS:
        rank = summary.groupby(["row", "condition"])[metric + "_mean"].rank(
            method="min", ascending=metric.endswith("norm")
        )
        summary[metric + "_rank"] = rank.astype(int)
        summary["votes"] += rank.eq(1).astype(int)
    raw.to_csv(out / "noise_draws.csv", index=False)
    per_seed.to_csv(out / "by_seed.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    names = {2: "SLG → SLG · DISCOp21 · bốn feeder train", 3: "SLG → SLG · DISCOp21 · năm feeder train",
             4: "SLG → SLG · EPRIckt24", 6: "SLG → LLG · EPRIckt24",
             7: "LL → LLG · EPRIckt24", 8: "LLL → LLG · EPRIckt24", 9: "LLG → LLL · EPRIckt24"}
    report = [
        "# Độ bền với nhiễu Gaussian trên Table 2",
        "",
        "Các mô hình của cùng hàng nhận cùng ca test và cùng mẫu nhiễu Gaussian độc lập trên tám cột điện đã chuẩn hóa. "
        "Biên độ nhiễu lấy theo RMS từng cột trên tập test của hàng đó. Nhiễu được cộng trước khi tính đặc trưng. "
        "Cùng một lần rút nhiễu được nhân hệ số tương ứng ở 40, 30 và 20 dB. "
        "Các ca được lấy mẫu đều, không hoàn lại, với seed 2026. Các JSON cohort lưu danh sách ca và seed nhiễu.",
        "",
        "Top-k và F1-weighted tính bằng %. BBE và WBE chia cho đường kính theo số cạnh của feeder. "
        "Mỗi điểm là trung bình ± độ lệch chuẩn mẫu qua ba seed huấn luyện 42, 123 và 456. "
        "Mỗi cột đứng đầu nhận một phiếu, tính trước khi làm tròn. Các checkpoint PeerGNN mang nhãn Gaussian được huấn luyện với augmentation 35–45 dB. "
        "Hai bản edge cut cũng được huấn luyện với Gaussian. Các đối chứng khác dùng cấu hình huấn luyện đã lưu. "
        "Xếp hạng phản ánh các checkpoint này dưới cùng nhiễu lúc test.",
        "",
        "Row 5 dùng cùng split với Row 4. GGNN f43 là đối chứng đặc trưng mở rộng của repo. Hai đặc trưng của bài báo cần trung bình độ thay đổi theo từng nút. "
        "Đối với nút EPRIckt24, các thống kê riêng theo nút đó không có trong tập train. "
        "[Chen và cộng sự, §4.2 và Table 2](https://doi.org/10.1016/j.egyai.2026.100846)",
        "",
        "Row 9 dùng hướng LLG → LLL in trong Table 2 và trong protocol của repo.",
        "",
        "[Bảng đầy đủ](summary.csv) · [Điểm từng seed](by_seed.csv) · [Nguồn checkpoint và điểm từng lần thêm nhiễu](noise_draws.csv)",
    ]
    report.extend(["", "## PeerGNN no-depth + Gaussian", "",
                   "| Row | Top-1 sạch (%) | 40 dB (%) | 30 dB (%) | 20 dB (%) | Phiếu tại 40 / 30 / 20 dB |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for row, part in summary[summary.model == PEER].groupby("row"):
        by_condition = part.set_index("condition")
        scores = [f"{100 * by_condition.loc[c, 'top1_mean']:.2f}" for c in ("clean", "40", "30", "20")]
        votes = " / ".join(str(by_condition.loc[c, "votes"]) for c in ("40", "30", "20"))
        label = "4 và 5" if row == 4 else str(row)
        report.append("| " + " | ".join([label, *scores, votes]) + " |")
    freitas = out.parent / "freitas_row1.csv"
    if freitas.exists():
        report.extend(["", "## Row 1 · Freitas–Coelho", "",
                       "Chấm checkpoint công khai trên 113 ca của feeder held-out. Nhiễu áp dụng lên dòng lỗi và sụt áp tại các vị trí có số đo. "
                       "Bộ dữ liệu có bốn cột đầu vào và không cung cấp tám kênh trước/sau lỗi mà PeerGNN sử dụng. "
                       "Các số dưới đây là kiểm tra riêng của một checkpoint GGNN gốc. "
                       "[Checkpoint và bộ dữ liệu Freitas–Coelho](https://github.com/tfjonas/ggnn_fault_loc)",
                       "", "[Điểm từng mức và seed nhiễu](../freitas_row1.csv)"])
        f = pd.read_csv(freitas, dtype={"condition": str})
        report.extend(["", "| SNR | Top-1 | Top-3 | Top-5 | F1-weighted | BBE chuẩn hóa | WBE chuẩn hóa |",
                       "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for condition in ("clean", "40", "30", "20"):
            entry = f.loc[f.condition == condition, list(METRICS)].mean()
            cells = [f"{100*entry[m]:.2f}" if not m.endswith("norm") else f"{entry[m]:.4f}" for m in METRICS]
            report.append("| " + " | ".join([condition, *cells]) + " |")
    header = "| Mô hình | Top-1 | Top-3 | Top-5 | F1-weighted | BBE chuẩn hóa | WBE chuẩn hóa | Phiếu |"
    for row, part in summary.groupby("row"):
        label = "Rows 4 và 5" if row == 4 else f"Row {row}"
        report.extend(["", f"## {label} · {names[row]}", "",
                       f"{part.n_test.iloc[0]} ca test ghép cặp."])
        for condition in ("clean", "40", "30", "20"):
            report.extend(["", "### Sạch" if condition == "clean" else f"### {condition} dB", "", header,
                           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
            ranked = part[part.condition == condition].sort_values(["votes", "top1_mean"], ascending=False)
            for _, entry in ranked.iterrows():
                cells = []
                for metric in METRICS:
                    factor, digits = (1, 4) if metric.endswith("norm") else (100, 2)
                    cell = f"{factor*entry[metric+'_mean']:.{digits}f} ± {factor*entry[metric+'_std']:.{digits}f}"
                    cells.append(f"**{cell}**" if entry[metric + "_rank"] == 1 else cell)
                report.append("| " + " | ".join([entry.model, *cells, str(entry.votes)]) + " |")
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
