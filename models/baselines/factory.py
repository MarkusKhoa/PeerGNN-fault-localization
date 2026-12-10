"""Build a NodeScorer from an ExperimentSpec."""

from __future__ import annotations

from typing import Any

from models.baselines.deep_gcn import DeepGcn
from models.baselines.gat import GatControl
from models.baselines.gcn import HomogeneousGcn
from models.baselines.ggnn import ChenGgnn
from models.baselines.hierarchical_gat import HierarchicalGatControl
from models.baselines.random_forest import RandomForestScorer
from models.baselines.sage import GraphSageControl
from models.baselines.type_gnn import TypeConditionedGnn
from training.experiment import ExperimentSpec


def build_scorer(
    spec: ExperimentSpec,
    *,
    seed: int,
    overrides: dict[str, Any] | None = None,
) -> Any:
    """Instantiate B0–B6. Unknown ids are rejected by ExperimentSpec."""

    overrides = overrides or {}
    common = dict(in_channels=spec.in_channels, hidden_dim=spec.hidden_dim, dropout=spec.dropout)
    if spec.model_id == "b0_random_forest":
        return RandomForestScorer(
            n_estimators=int(overrides.get("n_estimators", spec.n_estimators)),
            n_jobs=spec.n_jobs,
            random_state=seed,
            negative_ratio=spec.negative_ratio,
            class_weight=_optional_str(overrides.get("class_weight", spec.class_weight)),
            max_depth=_optional_int(overrides.get("max_depth", spec.max_depth)),
        )
    if spec.model_id == "b1_ggnn":
        message_steps = int(overrides.get("T", overrides.get("message_steps", spec.message_steps)))
        return ChenGgnn(message_steps=message_steps, feature_set=spec.feature_set, **common)
    if spec.model_id == "sweep_gnn":
        from models.proposed.sweep_gnn import SweepGnn

        return SweepGnn(
            rank=spec.rank,
            typed=spec.typed,
            pool=spec.pool,
            sweeps=spec.sweeps,
            shuffle_types=spec.shuffle_types,
            shuffle_seed=seed,
            direct=spec.direct,
            **common,
        )
    if spec.model_id in {"edge_cut_trim", "edge_cut_sum"}:
        from models.proposed.edge_cut import EdgeCutScorer

        return EdgeCutScorer(
            hidden_dim=spec.hidden_dim, trim=spec.model_id == "edge_cut_trim",
            noise_rms=overrides["noise_rms"] if spec.noise_augment else None,
            noise_seed=10_000 + seed,
        )
    if spec.model_id == "contrast_gnn":
        from models.proposed.contrast_gnn import ContrastGnn

        rank_deadband = overrides.get("rank_deadband") if spec.rank_mode == "deadband" else None
        if spec.rank_mode == "deadband" and rank_deadband is None:
            raise ValueError("Missing fitted rank_deadband in checkpoint or training metadata")
        noise_rms = overrides.get("noise_rms") if spec.noise_augment else None
        if spec.noise_augment and not noise_rms:
            raise ValueError("Missing fit-only noise_rms in checkpoint or training metadata")
        return ContrastGnn(
            graph_layers=int(overrides.get("graph_layers", spec.graph_layers)),
            mlp_blocks=int(overrides.get("mlp_blocks", spec.mlp_blocks)),
            heads=spec.heads,
            numeric_embedding=spec.numeric_embedding,
            virtual_node=spec.virtual_node,
            use_depth=spec.use_depth,
            typed=spec.typed,
            angle_block=spec.angle_block,
            signed_current_rank=spec.signed_current_rank,
            device_loss_weight=spec.device_loss_weight,
            scale_augment=spec.scale_augment,
            align_weight=spec.align_weight,
            rank_deadband=rank_deadband,
            noise_augment=spec.noise_augment,
            noise_min_db=spec.noise_min_db,
            noise_rms=noise_rms,
            noise_seed=10_000 + seed,
            angle_mode=spec.angle_mode,
            angle_seed=20_000 + seed,
            **common,
        )
    if spec.model_id == "peer_rerank":
        from models.proposed.peer_rerank import PeerRerank

        return PeerRerank(
            candidates=int(overrides.get("candidates", spec.candidates)),
            rerank_layers=int(overrides.get("rerank_layers", spec.rerank_layers)),
            rerank_heads=spec.heads,
            shortlist_weight=float(overrides.get("shortlist_weight", spec.shortlist_weight)),
            graph_layers=int(overrides.get("graph_layers", spec.graph_layers)),
            mlp_blocks=int(overrides.get("mlp_blocks", spec.mlp_blocks)),
            heads=spec.heads,
            numeric_embedding=spec.numeric_embedding,
            virtual_node=spec.virtual_node,
            use_depth=spec.use_depth,
            typed=spec.typed,
            scale_augment=spec.scale_augment,
            **common,
        )
    if spec.model_id == "b2_gcn":
        return HomogeneousGcn(**common)
    if spec.model_id == "b3_gat":
        return GatControl(
            graph_layers=int(overrides.get("graph_layers", spec.graph_layers)),
            heads=spec.heads,
            feature_set=spec.feature_set,
            **common,
        )
    if spec.model_id == "b4_sage":
        return GraphSageControl(
            graph_layers=int(overrides.get("graph_layers", spec.graph_layers)), feature_set=spec.feature_set, **common
        )
    if spec.model_id == "b7_deep_gcn":
        return DeepGcn(
            graph_layers=int(overrides.get("graph_layers", spec.graph_layers)), feature_set=spec.feature_set, **common
        )
    if spec.model_id == "b5_type_gnn":
        return TypeConditionedGnn(**common)
    if spec.model_id == "b6_hierarchical_gat":
        return HierarchicalGatControl(**common)
    raise ValueError(f"unknown model_id {spec.model_id!r}")


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)
