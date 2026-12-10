"""Typed experiment YAML for B0–B6. Shared schema; train flag selects the run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

KNOWN_MODEL_IDS = (
    "b0_random_forest",
    "b1_ggnn",
    "b2_gcn",
    "b3_gat",
    "b4_sage",
    "b5_type_gnn",
    "b6_hierarchical_gat",
    "b7_deep_gcn",
    "sweep_gnn",
    "contrast_gnn",
    "peer_rerank",
    "edge_cut_sum",
    "edge_cut_trim",
)
KNOWN_POOLS = ("maxmean", "mean")
KNOWN_NUMERIC_EMBEDDINGS = ("periodic", "linear")
KNOWN_SWEEPS = ("both", "up", "down")
KNOWN_KEYS = frozenset(
    {
        "model_id", "split", "train", "epochs", "lr", "learning_rate", "hidden_dim", "message_steps", "T",
        "n_estimators", "negative_ratio", "n_jobs", "in_channels", "dropout", "seeds", "val_fraction",
        "retrain_full", "class_weight", "max_depth", "patience", "grid_epochs", "protocol", "grid",
        "rank", "typed", "pool", "sweeps", "shuffle_types", "direct",
        "graph_layers", "mlp_blocks", "heads", "numeric_embedding", "virtual_node", "use_depth",
        "shuffle_labels", "structure_only", "feature_set", "val_split", "val_feeders", "angle_block", "scale_augment", "align_weight",
        "candidates", "rerank_layers", "shortlist_weight",
        "rank_mode", "noise_augment", "angle_mode", "noise_min_db", "signed_current_rank", "device_loss_weight",
    }
)
KNOWN_VAL_SPLITS = ("scenario", "location", "feeder")
KNOWN_FEATURE_SETS = ("raw9", "relative43")
KNOWN_SPLITS = (
    "unseen_feeder", "unseen_feeder_ggnn", "size_transfer",
    "fault_slg_to_llg", "fault_ll_to_llg", "fault_lll_to_llg", "fault_llg_to_lll",  # Chen rows 6 to 9
)
KNOWN_CLASS_WEIGHTS = (None, "balanced", "balanced_subsample")


@dataclass(frozen=True)
class ExperimentSpec:
    """One baseline experiment. `train=False` means skip until a later step."""

    model_id: str
    split: str
    train: bool
    epochs: int
    learning_rate: float
    hidden_dim: int
    message_steps: int
    n_estimators: int
    negative_ratio: int | None
    n_jobs: int
    in_channels: int
    dropout: float
    source_path: Path
    seeds: tuple[int, ...]
    val_fraction: float
    retrain_full: bool
    class_weight: str | None
    max_depth: int | None
    patience: int
    grid_epochs: int
    protocol: str
    grid: dict[str, tuple[Any, ...]] | None
    rank: int = 2
    typed: bool = True
    pool: str = "maxmean"
    sweeps: str = "both"
    shuffle_types: bool = False
    direct: bool = False
    graph_layers: int = 2
    mlp_blocks: int = 2
    heads: int = 4
    numeric_embedding: str = "periodic"
    virtual_node: bool = True
    use_depth: bool = True
    shuffle_labels: bool = False  # negative control: permute training labels among scenarios (test labels stay real)
    structure_only: bool = False  # negative control: zero the 8 electrical channels in train and test
    feature_set: str = "raw9"  # node input of the baseline GNNs: the nine released channels, or the 43 relative features
    val_split: str = "scenario"  # how val is cut from the train feeders: scenario | location (held-out fault nodes) | feeder
    val_feeders: tuple[str, ...] = ()  # for val_split=feeder: training feeders held out as val
    angle_block: bool = False  # contrast_gnn only: append the 8 voltage-angle features (models/proposed/contrast_gnn.py)
    scale_augment: float = 0.0  # contrast_gnn only: per-scenario magnitude rescaling exp(U(-r, r)) while training
    align_weight: float = 0.0  # contrast_gnn only: weight of the type-conditional cross-feeder moment alignment loss
    candidates: int = 16  # peer_rerank only: shortlist size K (top-K of the stage-1 logits)
    rerank_layers: int = 2  # peer_rerank only: pair-attention layers over the shortlist
    shortlist_weight: float = 1.0  # peer_rerank only: weight of the stage-1 cross-entropy in the training loss
    rank_mode: str = "hard"
    noise_augment: bool = False
    signed_current_rank: bool = False
    device_loss_weight: float = 0.0
    noise_min_db: float = 35.0
    angle_mode: str = "full"

    def __post_init__(self) -> None:
        if not 0 <= self.device_loss_weight < float("inf") or (self.device_loss_weight and self.model_id != "contrast_gnn"):
            raise ValueError("device_loss_weight requires a finite nonnegative weight and contrast_gnn")
        if not 0 < self.noise_min_db <= 45:
            raise ValueError("noise_min_db must be in (0, 45]")
        if self.angle_mode not in {"full", "masked", "dropout30"}:
            raise ValueError("angle_mode must be full, masked or dropout30")
        if self.angle_mode != "full" and self.model_id != "contrast_gnn":
            raise ValueError("angle masking requires contrast_gnn")
        if self.rank_mode not in {"hard", "deadband"}:
            raise ValueError("rank_mode must be hard or deadband")
        if self.rank_mode == "deadband" or self.noise_augment:
            if self.rank_mode == "deadband" and self.model_id != "contrast_gnn":
                raise ValueError("rank_mode=deadband requires contrast_gnn")
            if self.noise_augment and self.model_id not in {"contrast_gnn", "edge_cut_trim", "edge_cut_sum"}:
                raise ValueError("noise_augment requires a model with measurement augmentation")
            if self.grid or self.retrain_full or not self.val_fraction:
                raise ValueError("Robustness variants require a fixed configuration and a fit/validation split")
        if self.candidates < 2 or self.rerank_layers < 1 or self.shortlist_weight < 0.0:
            raise ValueError("candidates must be >= 2, rerank_layers >= 1, shortlist_weight >= 0")
        if self.val_split not in KNOWN_VAL_SPLITS:
            raise ValueError(f"unknown val_split {self.val_split!r}; expected one of {KNOWN_VAL_SPLITS}")
        if self.val_split == "feeder" and not self.val_feeders:
            raise ValueError("val_split feeder requires val_feeders")
        if self.val_split != "feeder" and self.val_feeders:
            raise ValueError("val_feeders is only used with val_split feeder")
        if self.model_id not in KNOWN_MODEL_IDS:
            raise ValueError(f"unknown model_id {self.model_id!r}")
        if self.feature_set not in KNOWN_FEATURE_SETS:
            raise ValueError(f"unknown feature_set {self.feature_set!r}; expected one of {KNOWN_FEATURE_SETS}")
        if self.numeric_embedding not in KNOWN_NUMERIC_EMBEDDINGS:
            raise ValueError(f"unknown numeric_embedding {self.numeric_embedding!r}")
        if self.graph_layers < 0 or self.mlp_blocks < 0 or self.heads < 1:
            raise ValueError("graph_layers and mlp_blocks must be >= 0, heads >= 1")
        if self.rank < 1:
            raise ValueError("rank must be >= 1")
        if self.pool not in KNOWN_POOLS:
            raise ValueError(f"unknown pool {self.pool!r}")
        if self.sweeps not in KNOWN_SWEEPS:
            raise ValueError(f"unknown sweeps {self.sweeps!r}")
        if self.split not in KNOWN_SPLITS:
            raise ValueError(f"unknown split {self.split!r}")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if self.message_steps < 1:
            raise ValueError("message_steps must be >= 1")
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        if self.negative_ratio is not None and self.negative_ratio < 1:
            raise ValueError("negative_ratio must be >= 1 or null (all nodes)")
        if self.in_channels < 1:
            raise ValueError("in_channels must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not self.seeds:
            raise ValueError("seeds must not be empty")
        if any(seed < 0 for seed in self.seeds):
            raise ValueError("seeds must be >= 0")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError("val_fraction must be in [0, 1)")
        if self.class_weight not in KNOWN_CLASS_WEIGHTS:
            raise ValueError(f"unknown class_weight {self.class_weight!r}")
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError("max_depth must be >= 1 or null")
        if self.patience < 0:
            raise ValueError("patience must be >= 0")
        if self.grid_epochs < 1:
            raise ValueError("grid_epochs must be >= 1")


def load_experiment(path: Path) -> ExperimentSpec:
    """Parse one configs/experiments/*.yaml file."""

    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise OSError(f"Failed to read experiment {path}") from exc
    if not isinstance(payload, Mapping):
        raise TypeError(f"{path} must contain a mapping")
    return experiment_from_mapping(payload, source_path=path)


def experiment_from_mapping(payload: Mapping[str, Any], *, source_path: Path) -> ExperimentSpec:
    """Build ExperimentSpec from a mapping. Unknown keys are an error, never silently ignored."""

    unknown = sorted(set(map(str, payload)) - KNOWN_KEYS)
    if unknown:
        raise ValueError(f"unknown experiment keys {unknown} in {source_path}")
    raw_ratio = payload.get("negative_ratio", 16)
    if raw_ratio in (None, "all"):
        negative_ratio: int | None = None
    else:
        negative_ratio = int(raw_ratio)
    raw_seeds = payload.get("seeds")
    if raw_seeds is None:
        seeds = (0,)
    else:
        seeds = tuple(int(item) for item in raw_seeds)
    raw_weight = payload.get("class_weight")
    if raw_weight in (None, "null", ""):
        class_weight: str | None = None
    else:
        class_weight = str(raw_weight)
    raw_depth = payload.get("max_depth")
    max_depth = None if raw_depth in (None, "null") else int(raw_depth)
    return ExperimentSpec(
        model_id=str(payload["model_id"]),
        split=str(payload["split"]),
        train=bool(payload.get("train", False)),
        epochs=int(payload.get("epochs", 1)),
        learning_rate=float(payload.get("lr", payload.get("learning_rate", 1e-3))),
        hidden_dim=int(payload.get("hidden_dim", 32)),
        message_steps=int(payload.get("message_steps", payload.get("T", 8))),
        n_estimators=int(payload.get("n_estimators", 100)),
        negative_ratio=negative_ratio,
        n_jobs=int(payload.get("n_jobs", -1)),
        in_channels=int(payload.get("in_channels", 9)),
        dropout=float(payload.get("dropout", 0.0)),
        source_path=source_path,
        seeds=seeds,
        val_fraction=float(payload.get("val_fraction", 0.0)),
        retrain_full=bool(payload.get("retrain_full", True)),
        class_weight=class_weight,
        max_depth=max_depth,
        patience=int(payload.get("patience", 0)),
        grid_epochs=int(payload.get("grid_epochs", 1)),
        protocol=str(payload.get("protocol", "")),
        grid=_parse_grid(payload.get("grid")),
        rank=int(payload.get("rank", 2)),
        typed=bool(payload.get("typed", True)),
        pool=str(payload.get("pool", "maxmean")),
        sweeps=str(payload.get("sweeps", "both")),
        shuffle_types=bool(payload.get("shuffle_types", False)),
        direct=bool(payload.get("direct", False)),
        graph_layers=int(payload.get("graph_layers", 2)),
        mlp_blocks=int(payload.get("mlp_blocks", 2)),
        heads=int(payload.get("heads", 4)),
        numeric_embedding=str(payload.get("numeric_embedding", "periodic")),
        virtual_node=bool(payload.get("virtual_node", True)),
        use_depth=bool(payload.get("use_depth", True)),
        shuffle_labels=bool(payload.get("shuffle_labels", False)),
        structure_only=bool(payload.get("structure_only", False)),
        feature_set=str(payload.get("feature_set", "raw9")),
        val_split=str(payload.get("val_split", "scenario")),
        val_feeders=tuple(str(item) for item in payload.get("val_feeders", None) or ()),
        signed_current_rank=bool(payload.get("signed_current_rank", False)),
        angle_block=bool(payload.get("angle_block", False)),
        scale_augment=float(payload.get("scale_augment", 0.0)),
        align_weight=float(payload.get("align_weight", 0.0)),
        candidates=int(payload.get("candidates", 16)),
        rerank_layers=int(payload.get("rerank_layers", 2)),
        shortlist_weight=float(payload.get("shortlist_weight", 1.0)),
        rank_mode=str(payload.get("rank_mode", "hard")),
        noise_min_db=float(payload.get("noise_min_db", 35.0)),
        device_loss_weight=float(payload.get("device_loss_weight", 0.0)),
        noise_augment=bool(payload.get("noise_augment", False)),
        angle_mode=str(payload.get("angle_mode", "full")),
    )


def _parse_grid(raw: Any) -> dict[str, tuple[Any, ...]] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("grid must be a mapping of name to list")
    parsed: dict[str, tuple[Any, ...]] = {}
    for key, values in raw.items():
        if not isinstance(values, list) or not values:
            raise TypeError(f"grid.{key} must be a non-empty list")
        parsed[str(key)] = tuple(None if item in ("null",) else item for item in values)
    return parsed


def load_experiments_dir(folder: Path) -> list[ExperimentSpec]:
    """Load every YAML in a directory, sorted by filename."""

    if not folder.is_dir():
        raise FileNotFoundError(f"experiments directory not found: {folder}")
    specs = [load_experiment(path) for path in sorted(folder.glob("*.yaml"))]
    if not specs:
        raise ValueError(f"no experiment YAML files in {folder}")
    return specs


def select_runnable_experiments(
    specs: list[ExperimentSpec],
    *,
    include_disabled: bool = False,
) -> list[ExperimentSpec]:
    """Skip YAML with train: false unless the CLI passes --include-disabled."""

    if not specs:
        raise ValueError("no experiments loaded")
    chosen = specs if include_disabled else [spec for spec in specs if spec.train]
    if not chosen:
        raise ValueError("no experiments with train: true (pass --include-disabled to force)")
    return chosen
