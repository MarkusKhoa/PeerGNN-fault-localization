"""Architecture diagrams: built from the model object, boxes add up to its parameters, text stays in its box,
and every proposed model id has a diagram."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("matplotlib")
torch = pytest.importorskip("torch")

from eval import arch_diagram as arch  # noqa: E402
from models.proposed.sweep_gnn import SweepGnn  # noqa: E402
from training.experiment import KNOWN_MODEL_IDS  # noqa: E402

VARIANTS = {
    "base": {},
    "direct": {"direct": True},
    "untyped_mean": {"typed": False, "pool": "mean"},
    "up_only": {"sweeps": "up"},
    "down_direct": {"sweeps": "down", "direct": True},
}
CONTRAST_VARIANTS = {
    "default": {},
    "no_graph": {"graph_layers": 0, "use_depth": False},
    "linear_untyped_no_context": {"numeric_embedding": "linear", "typed": False, "virtual_node": False},
    "deep": {"graph_layers": 4, "mlp_blocks": 0},
}


@pytest.mark.parametrize("name", list(CONTRAST_VARIANTS))
def test_contrast_gnn_diagram_matches_model(name: str, tmp_path) -> None:
    from models.proposed.contrast_gnn import ContrastGnn

    model = ContrastGnn(**CONTRAST_VARIANTS[name])
    spec = arch.contrast_gnn_spec(model, "Fig. T.")
    assert spec.block_params() == spec.total_params == sum(p.numel() for p in model.parameters())
    fig = arch.plot_architecture(spec)
    assert arch.text_overflows(fig) == []
    fig.savefig(tmp_path / "c.png", dpi=40)
    assert (tmp_path / "c.png").stat().st_size > 1000


@pytest.mark.parametrize("kwargs", [{}, {"graph_layers": 0, "use_depth": False, "candidates": 8, "rerank_layers": 1}])
def test_peer_rerank_diagram_matches_model(kwargs: dict, tmp_path) -> None:
    from models.proposed.peer_rerank import PeerRerank

    model = PeerRerank(**kwargs)
    spec = arch.peer_rerank_spec(model, "Fig. T.")
    assert spec.block_params() == spec.total_params == sum(p.numel() for p in model.parameters())
    fig = arch.plot_architecture(spec)
    assert arch.text_overflows(fig) == []
    fig.savefig(tmp_path / "r.png", dpi=40)
    assert (tmp_path / "r.png").stat().st_size > 1000


def _proposed_ids() -> list[str]:
    """Model ids that are not one of the numbered baselines (b0 to b6)."""

    return [model_id for model_id in KNOWN_MODEL_IDS if not re.match(r"^b\d_", model_id)]


@pytest.mark.parametrize("name", list(VARIANTS))
def test_sweep_gnn_diagram_matches_model(name: str, tmp_path) -> None:
    model = SweepGnn(**VARIANTS[name])
    spec = arch.sweep_gnn_spec(model, "Fig. T.")
    assert spec.block_params() == spec.total_params == sum(p.numel() for p in model.parameters())
    fig = arch.plot_architecture(spec)
    assert arch.text_overflows(fig) == []
    fig.savefig(tmp_path / "a.png", dpi=40)
    assert (tmp_path / "a.png").stat().st_size > 1000


def test_parameter_counts_of_the_two_designs() -> None:
    assert arch.sweep_gnn_spec(SweepGnn()).total_params == 11061
    assert arch.sweep_gnn_spec(SweepGnn(direct=True)).total_params == 12045


def test_layout_follows_the_switches() -> None:
    base = arch.sweep_gnn_spec(SweepGnn())
    assert base.bypass is None and [s.title for s in base.stages][1:] == [
        "Backward sweep: leaves to substation", "Forward sweep: substation to leaves"]
    direct = arch.sweep_gnn_spec(SweepGnn(direct=True))
    assert direct.bypass is not None and direct.bypass.params == 504
    up = arch.sweep_gnn_spec(SweepGnn(sweeps="up"))
    assert not any(s.title.startswith("Forward") for s in up.stages)
    assert any("allocated" in b.text for s in up.stages for row in s.rows for b in row)


def test_mismatched_parameter_count_is_rejected() -> None:
    spec = arch.sweep_gnn_spec(SweepGnn())
    broken = arch.DiagramSpec(**{**spec.__dict__, "total_params": spec.total_params + 1})
    with pytest.raises(ValueError, match="boxes add up"):
        arch.plot_architecture(broken)


def test_overflow_check_catches_text_that_does_not_fit() -> None:
    spec = arch.sweep_gnn_spec(SweepGnn())
    wide = arch.Stage("T", arch.ENCODER, ((arch.Block("W" * 80),),))
    broken = arch.DiagramSpec(**{**spec.__dict__, "stages": (wide,), "total_params": 0, "bypass": None,
                                  "head": arch.Stage("H", arch.HEAD, ((arch.Block("x"),),))})
    assert arch.text_overflows(arch.layout(broken)) != []


def test_every_proposed_model_has_a_diagram() -> None:
    missing = [model_id for model_id in _proposed_ids() if model_id not in arch.ARCH_SPECS]
    assert not missing, f"proposed models without an architecture diagram: {missing}"
    assert "sweep_gnn" in _proposed_ids()
