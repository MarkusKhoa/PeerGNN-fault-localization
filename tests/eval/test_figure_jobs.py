"""Tests for eval/figure_jobs.py file-writing behaviour, using synthetic inputs in tmp_path."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("matplotlib")

from matplotlib.figure import Figure  # noqa: E402

from eval import figure_jobs  # noqa: E402


def _caption() -> figure_jobs.Caption:
    return figure_jobs.Caption(
        title="T", what="what", how_to_read="how", takeaway="take", caveat="cave"
    )


def test_save_figure_writes_png_svg_and_caption(tmp_path) -> None:
    fig = Figure(figsize=(2, 2))
    fig.subplots().plot([0, 1], [0, 1])
    out = tmp_path / "figures"
    rec = figure_jobs.save_figure(fig, out, "f99_demo", _caption(), [tmp_path / "in.csv"])
    assert (out / "f99_demo.png").stat().st_size > 500
    assert (out / "f99_demo.svg").read_text(encoding="utf-8").lstrip().startswith("<?xml")
    text = (out / "captions" / "f99_demo.md").read_text(encoding="utf-8")
    for fragment in ("What you are looking at", "How to read it", "Takeaway", "Caveat", "../f99_demo.png"):
        assert fragment in text
    assert rec.stem == "f99_demo"
    assert rec.inputs == [str(tmp_path / "in.csv")]


def test_write_index_and_manifest_list_every_record(tmp_path) -> None:
    records = [
        figure_jobs.FigureRecord("f1", "One", ["f1.png"], []),
        figure_jobs.FigureRecord("f2", "Two", ["f2.png"], ["a.csv"]),
    ]
    figure_jobs.write_index(tmp_path, records, "Heading")
    index = (tmp_path / "index.md").read_text(encoding="utf-8")
    assert "f1.png" in index and "f2.png" in index and "Heading" in index
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [m["stem"] for m in manifest] == ["f1", "f2"]


def test_beginner_figures_build_from_a_literature_yaml(tmp_path) -> None:
    lit = tmp_path / "papers-related"
    lit.mkdir()
    (lit / "literature_map.yaml").write_text(
        "topics:\n"
        "  - name: A\n    role: r\n    papers:\n      - {label: p1, year: 2020}\n"
        "  - name: B\n    role: r\n    papers:\n      - {label: p2, year: null}\n",
        encoding="utf-8",
    )
    out = tmp_path / "out" / "figures"
    records = figure_jobs.build_beginner_figures(tmp_path, out)
    assert [r.stem for r in records] == ["f00_glossary", "f01_message_passing", "f14_literature_map"]
    for rec in records:
        assert (out / f"{rec.stem}.png").exists()
        assert (out / "captions" / f"{rec.stem}.md").exists()


def test_run_id_matches_the_report_folder_format() -> None:
    rid = figure_jobs.run_id_now()
    assert len(rid) == 16 and rid[8] == "T" and rid.endswith("Z")
