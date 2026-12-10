"""Matched metrics and decision criteria for the PeerGNN fault-feature study."""

from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ["top1", "top3", "top5", "bbe"]
GROUP = ["train_fault", "test_fault", "feeder", "noise_db", "arm", "seed"]
COMPARISONS = [column for column in GROUP if column not in ("arm", "seed")] + ["scope"]
PRIMARY = dict(train_fault="SLG", test_fault="LL", feeder="EPRIckt24", noise_db="clean", scope="ll_common_locations")
GUARD = {**PRIMARY, "test_fault": "SLG"}


def select(frame, conditions):
    return frame.loc[np.logical_and.reduce([frame[key].eq(value).to_numpy() for key, value in conditions.items()])]


def paired_changes(locations):
    rows = []
    rng = np.random.default_rng(2026)
    for values, cohort in locations.groupby(COMPARISONS, observed=True, sort=True):
        condition = dict(zip(COMPARISONS, values))
        pivot = cohort.pivot(index=["target", "seed"], columns="arm", values=METRICS)
        if pivot.isna().to_numpy().any():
            raise ValueError(f"Incomplete paired locations in {condition}")
        arms = sorted(set(cohort.arm))
        pairs = [(arm, "baseline") for arm in arms if arm != "baseline"]
        if condition == PRIMARY:
            pairs += [("mean_depth", "mean"), ("mean_depth", "depth")]
        by_location = pivot.groupby(level="target").mean()
        count = len(by_location)
        draws = rng.integers(count, size=(2000, count), dtype=np.int32)
        weights = None
        if condition["scope"] == "all_events":
            event_counts = cohort.groupby("target").n_events.agg(["first", "nunique"])
            if not event_counts["nunique"].eq(1).all():
                raise ValueError(f"Inconsistent event counts per location in {condition}")
            weights = event_counts["first"].reindex(by_location.index).to_numpy()
        for arm, reference in pairs:
            change = by_location.xs(arm, axis=1, level="arm") - by_location.xs(reference, axis=1, level="arm")
            delta = change.to_numpy()
            batches = np.array_split(draws, 40)
            if weights is None:
                samples = np.concatenate([delta[batch].mean(axis=1) for batch in batches])
            else:
                estimates = []
                for batch in batches:
                    sampled_weights = weights[batch, None]
                    estimates.append((delta[batch] * sampled_weights).sum(axis=1) / sampled_weights.sum(axis=1))
                samples = np.concatenate(estimates)
            bounds = np.quantile(samples, (0.025, 0.975), axis=0)
            for i, (metric, value) in enumerate(zip(METRICS, np.average(delta, weights=weights, axis=0))):
                rows.append(dict(**condition, arm=arm, reference=reference, metric=metric,
                                 delta=value, ci95_low=bounds[0, i], ci95_high=bounds[1, i], locations=count))
    return pd.DataFrame(rows)


def decision_table(summary, by_seed):
    primary = select(summary, PRIMARY).set_index("arm")
    guard = select(summary, GUARD).set_index("arm")
    seed_scores = select(by_seed, PRIMARY).pivot(index="seed", columns="arm", values="top1")
    decisions = []
    for arm in primary.index.difference(["baseline"]):
        top1 = primary.at[arm, "top1_mean"] - primary.at["baseline", "top1_mean"]
        bbe = primary.at[arm, "bbe_mean"] - primary.at["baseline", "bbe_mean"]
        slg = guard.at[arm, "top1_mean"] - guard.at["baseline", "top1_mean"]
        seeds_up = int((seed_scores[arm] > seed_scores["baseline"]).sum())
        decisions.append(dict(arm=arm, ll_top1_delta=top1, ll_bbe_delta=bbe, slg_top1_delta=slg,
                              seeds_up=seeds_up, passes=top1 >= .03 and seeds_up >= 2 and bbe <= 0 and slg >= -.02))
    return pd.DataFrame(decisions)


def write_report(summary, paired, decisions, out, smoke, backbone_summary):
    def by_arm(condition):
        return select(summary, condition).set_index("arm")

    def interval(row):
        return f"{100 * row.delta:+.2f} [{100 * row.ci95_low:+.2f}, {100 * row.ci95_high:+.2f}]"

    primary = by_arm(PRIMARY)
    primary_delta = select(paired, {**PRIMARY, "reference": "baseline", "metric": "top1"}).set_index("arm")
    lines = [
        "# PeerGNN và các đặc trưng hỗ trợ định vị bốn loại sự cố", "",
        "Đầu vào là chín kênh của Chen. Các đặc trưng mới dùng biên độ điện áp trung bình, góc của pha đầu tiên "
        "và adjacency. Khoảng 95% lấy bootstrap ghép cặp theo vị trí sau khi trung bình qua seed.", "",
    ]
    if smoke:
        lines += ["**Smoke test.** Một seed, một epoch mỗi nhánh và tối đa 32 sự kiện mỗi feeder/loại lỗi.", ""]
    if not primary.empty:
        lines += [
            "## SLG → LL clean trên EPRIckt24", "",
            "| Nhánh | Top‑1 (%) | Δ Top‑1 và khoảng 95% (điểm) | Top‑3 (%) | Top‑5 (%) | BBE (hop) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for arm, row in primary.iterrows():
            change = "—" if arm == "baseline" else interval(primary_delta.loc[arm])
            spread = f" ± {100 * row.top1_std:.2f}" if not smoke else ""
            lines.append(f"| {arm} | {100 * row.top1_mean:.2f}{spread} | {change} | "
                         f"{100 * row.top3_mean:.2f} | {100 * row.top5_mean:.2f} | {row.bbe_mean:.2f} |")
    if not smoke:
        archived = pd.read_csv(backbone_summary, dtype={"noise_db": str})
        sage, = select(archived, {**PRIMARY, "scope": "common_locations", "model": "GraphSAGE f43"}).top1_mean
        strongest = primary.top1_mean.idxmax()
        gap = 100 * (primary.at[strongest, "top1_mean"] - sage)
        passes = ", ".join(decisions.loc[decisions.passes, "arm"]) or "Chưa có nhánh nào"
        lines += ["", f"GraphSAGE f43 đã đạt **{100 * sage:.2f}%** trên cùng cohort. "
                  f"Chênh lệch của `{strongest}` so với GraphSAGE là **{gap:+.2f} điểm**.", "",
                  f"**Đạt ngưỡng LL:** {passes}. Điều kiện gồm tăng ít nhất 3 điểm Top‑1, tăng ở ít nhất 2/3 seed, "
                  "BBE không tăng và Top‑1 SLG clean trên cùng vị trí giảm tối đa 2 điểm.", "",
                  "### Tách tác động của mean và depth", ""]
        for row in select(paired, {**PRIMARY, "arm": "mean_depth", "metric": "top1"}).itertuples():
            if row.reference != "baseline":
                lines.append(f"- `mean_depth` so với `{row.reference}`: {interval(row)} điểm Top‑1.")

    lines += ["", "## Tác động trên loại lỗi tương ứng", "",
              "Các hàng dùng dữ liệu clean, trả trọng số bằng nhau cho từng vị trí trong mỗi feeder.", "",
              "| Train → test | Feeder | Nhánh | Top‑1 baseline (%) | Top‑1 mới (%) | Δ Top‑1 và khoảng 95% (điểm) | Δ BBE (hop) |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    probes = (("SLG", "SLG", "local_peak"), ("SLG", "LL", "mean"), ("SLG", "LLG", "joint"), ("LLG", "LLL", "wide"))
    for train, test, arm in probes:
        for feeder in ("EPRIckt24", "DISCOp21"):
            condition = dict(train_fault=train, test_fault=test, feeder=feeder, noise_db="clean", scope="all_locations")
            arms = by_arm(condition)
            base, variant = arms.loc["baseline"], arms.loc[arm]
            change, = select(paired, {**condition, "arm": arm, "reference": "baseline", "metric": "top1"}).itertuples()
            lines.append(f"| {train} → {test} | {feeder} | {arm} | {100 * base.top1_mean:.2f} | "
                         f"{100 * variant.top1_mean:.2f} | {interval(change)} | {variant.bbe_mean - base.bbe_mean:+.2f} |")
    lines += ["", "## Dữ liệu kết quả", "",
              "- [Tổng hợp kể cả 40/30 dB](summary.csv) · [Chỉ số từng seed](metrics_by_seed.csv)",
              "- [Delta từng seed](deltas_by_seed.csv) · [Khoảng bootstrap](paired_deltas.csv) · [Điều kiện đạt ngưỡng](gate.csv)",
              "- [Dự đoán từng sự kiện](per_event.csv) · [Đối chiếu baseline](archive_reproduction.csv) · [Cấu hình](manifest.json)",
              "", "Đây là phép so sánh tiếp theo trên hai feeder đã dùng trong benchmark trước.", ""]
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")


def write_transfer_report(summary, paired, out, smoke, backbone_summary):
    lines = [
        "# PeerGNN · LL → LLG và LLL → LLG", "",
        "Các nhánh dùng cùng split 80/20 theo kịch bản và Gaussian augmentation như checkpoint baseline tương ứng. "
        "Tập train LLL loại bản sao chính xác của ca LLG. Bảng clean tính đều theo sự kiện. "
        "Khoảng 95% ghép theo vị trí và giữ số ca tại mỗi vị trí làm trọng số.", "",
    ]
    if smoke:
        lines += ["**Smoke test.** Một seed, các nhánh mới train một epoch trên tập con.", ""]
    else:
        lines += ["Kết quả lấy trung bình qua seed 42, 123 và 456. EPRIckt24 có 2.928 ca chính. "
                  "DISCOp21 có 590 ca để kiểm tra kết quả trên feeder thứ hai.", ""]
    historical = pd.read_csv(backbone_summary) if not smoke else None
    for fault, old_row, comparator in (("LL", 7, "GraphSAGE f43"), ("LLL", 8, "GAT f43")):
        lines += [f"## {fault} → LLG", ""]
        for feeder in ("EPRIckt24", "DISCOp21"):
            condition = dict(train_fault=fault, test_fault="LLG", feeder=feeder, noise_db="clean", scope="all_events")
            scores = select(summary, condition).set_index("arm")
            deltas = select(paired, {**condition, "reference": "baseline", "metric": "top1"}).set_index("arm")
            lines += [f"### {feeder}", "",
                      "| Nhánh | Top‑1 (%) | Δ Top‑1 [95%] (điểm) | Top‑3 (%) | Top‑5 (%) | BBE (hop) |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for arm, row in scores.iterrows():
                delta = "—"
                if arm != "baseline":
                    change = deltas.loc[arm]
                    delta = f"{100 * change.delta:+.2f} [{100 * change.ci95_low:+.2f}, {100 * change.ci95_high:+.2f}]"
                spread = f" ± {100 * row.top1_std:.2f}" if not smoke else ""
                lines.append(f"| {arm} | {100 * row.top1_mean:.2f}{spread} | {delta} | "
                             f"{100 * row.top3_mean:.2f} | {100 * row.top5_mean:.2f} | {row.bbe_mean:.2f} |")
            if not smoke and feeder == "EPRIckt24":
                reference = select(historical, {"row": old_row, "model": comparator})
                if len(reference) != 3 or not reference.n_eval.eq(2928).all():
                    raise ValueError(f"Historical row {old_row} reference changed")
                strongest = scores.drop(index="baseline").top1_mean.idxmax()
                old_top1 = reference.top1.mean()
                gap = 100 * (scores.at[strongest, "top1_mean"] - old_top1)
                lines += ["", f"Tham chiếu lịch sử {comparator} đạt **{100 * old_top1:.2f}%** Top‑1 trên cùng 2.928 ca. "
                          f"Nhánh mới có Top‑1 cao nhất `{strongest}` chênh **{gap:+.2f} điểm** so với tham chiếu."]
            lines.append("")
    lines += ["## Dữ liệu kết quả", "",
              "- [Tổng hợp clean, 40/30 dB](summary.csv) · [Điểm từng seed](metrics_by_seed.csv)",
              "- [Delta từng seed](deltas_by_seed.csv) · [Khoảng bootstrap](paired_deltas.csv)",
              "- [Dự đoán từng sự kiện](per_event.csv) · [Đối chiếu baseline](archive_reproduction.csv) · [Cấu hình](manifest.json)", ""]
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")


def summarize(events: pd.DataFrame, common: dict | None, out: Path, *, smoke: bool, backbone_summary: Path):
    per_event = events.groupby(GROUP, observed=True)[METRICS].mean().reset_index().assign(scope="all_events")
    grouped = events.groupby(GROUP + ["target"], observed=True)
    nodes = grouped[METRICS].mean().reset_index()
    locations = nodes.assign(scope="all_locations")
    if common is not None:
        eligible = nodes.test_fault.astype(str).eq(nodes.train_fault.astype(str)) | nodes.test_fault.eq("LL")
        shared = pd.concat([nodes[eligible & nodes.feeder.eq(feeder) & nodes.target.isin(targets)]
                            for feeder, targets in common.items()], ignore_index=True)
        locations = pd.concat([locations, shared.assign(scope="ll_common_locations")], ignore_index=True)
    by_location = locations.groupby(GROUP + ["scope"], observed=True)[METRICS].mean().reset_index()
    by_seed = pd.concat([per_event, by_location], ignore_index=True)
    by_seed.to_csv(out / "metrics_by_seed.csv", index=False)
    summary = by_seed.groupby(COMPARISONS + ["arm"], observed=True)[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / "summary.csv", index=False)

    keys = COMPARISONS + ["seed"]
    base = by_seed[by_seed.arm.eq("baseline")][keys + METRICS]
    deltas = by_seed[~by_seed.arm.eq("baseline")].merge(base, on=keys, validate="many_to_one", suffixes=("", "_baseline"))
    for metric in METRICS:
        deltas[metric] -= deltas[f"{metric}_baseline"]
    deltas[keys + ["arm", *METRICS]].to_csv(out / "deltas_by_seed.csv", index=False)

    if common is None:
        weighted = nodes.assign(scope="all_events", n_events=grouped.size().to_numpy())
        locations = pd.concat([locations, weighted], ignore_index=True)
    paired = paired_changes(locations)
    paired.to_csv(out / "paired_deltas.csv", index=False)
    if common is None:
        write_transfer_report(summary, paired, out, smoke, backbone_summary)
    else:
        decisions = decision_table(summary, by_seed) if not smoke else pd.DataFrame([{"status": "smoke"}])
        decisions.to_csv(out / "gate.csv", index=False)
        write_report(summary, paired, decisions, out, smoke, backbone_summary)
