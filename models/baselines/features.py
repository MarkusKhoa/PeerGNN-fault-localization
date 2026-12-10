"""The 43 scenario-relative node features as an optional input for the baseline GNNs.

The features are computed without parameters by ``models.proposed.contrast_gnn.node_features`` (raw channels,
fault-minus-prefault differences, log ratios, and for eight quantities their within-scenario rank, max-normalised value
and within-node-type z-score). The baselines can read them instead of the nine released channels, which separates the
effect of the input features from the effect of the network.
"""

from __future__ import annotations

import torch

RAW_FEATURES = "raw9"
RELATIVE_FEATURES = "relative43"
FEATURE_SETS = (RAW_FEATURES, RELATIVE_FEATURES)
N_RELATIVE_FEATURES = 43
N_NODE_TYPES = 11


def check_feature_set(feature_set: str) -> str:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature_set {feature_set!r}; expected one of {FEATURE_SETS}")
    return feature_set


def relative_features(x: torch.Tensor, n_types: int = N_NODE_TYPES) -> torch.Tensor:
    """[batch, nodes, 9] released channels -> [batch, nodes, 43] relative features.

    All scenarios in a batch come from one feeder, so node types are read from the first scenario (as ContrastGnn does).
    """

    from models.proposed.contrast_gnn import TYPE_CHANNEL, node_features

    if x.dim() != 3 or x.shape[-1] != 9:
        raise ValueError(f"expected [batch, nodes, 9], got {tuple(x.shape)}")
    node_type = x[0, :, TYPE_CHANNEL].round().long().clamp(0, n_types - 1)
    features, _, _ = node_features(x, node_type, n_types)
    return features
