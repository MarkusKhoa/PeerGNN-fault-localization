"""Fuse matching-seed PeerGNN experts using noise observed in the snapshot."""
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from torch import nn

from models.proposed.contrast_gnn import TYPE_CHANNEL, ContrastGnn
from models.proposed.peer_noise_inference import PeerNoiseInference
from models.proposed.peer_snapshot_denoise import _tail_median, denoise_snapshot, has_estimable_tail


def relative_noise(event, *, tail_medians=None):
    estimates = []
    for channel, values in enumerate(event[:, :8].T):
        median = _tail_median(values) if tail_medians is None else tail_medians[channel]
        if median is not None:
            rms = np.sqrt(np.mean(values ** 2))
            estimates.append(median / (.67449 * max(rms, 1e-6)))
    return float(np.median(estimates)) if estimates else 0.


class PeerExpertFusion(nn.Module):
    """Combine the adjusted linear expert and clean/Gaussian periodic experts."""
    def __init__(self, linear, periodic_clean, periodic_gaussian, *, agreement_gate=False, hop_penalty=False):
        super().__init__()
        self.adjusted = PeerNoiseInference(linear)
        self.periodic_clean = periodic_clean
        self.periodic_gaussian = periodic_gaussian
        self.agreement_gate = agreement_gate
        self.hop_penalty = hop_penalty
        self.register_buffer("_edges", None, persistent=False)
        self.register_buffer("_distances", None, persistent=False)
        self.eval()

    def _expected_distance(self, scores, edges):
        n = scores.size(1)
        if self._distances is None or len(self._distances) != n or not torch.equal(edges, self._edges):
            src, dst = edges.detach().cpu().numpy()
            graph = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
            hops = shortest_path(graph, directed=False, unweighted=True)
            if not np.isfinite(hops).all():
                raise ValueError("Expected a connected feeder graph")
            self._distances = scores.new_tensor(hops / max(hops.max(), 1.))
            self._edges = edges.detach().clone()
        return scores.softmax(dim=1) @ self._distances

    def _can_share_node_inputs(self, raw):
        linear = self.adjusted.backbone
        for expert in (linear, self.periodic_clean, self.periodic_gaussian):
            if (
                type(expert) is not ContrastGnn or expert.training or expert.angle_mode != "full"
                or expert.rank_deadband is not None or expert.angle_block or expert.signed_current_rank
                or expert.typed != linear.typed or expert.n_types != linear.n_types
            ):
                return False
        return len(raw) == 1 or bool((raw[..., TYPE_CHANNEL] == raw[0, :, TYPE_CHANNEL]).all())

    def _encode_linear(self, restored, edges, noisy, prepared=None):
        backbone = self.adjusted.backbone

        def encode(x, node_inputs, use_sobol):
            if node_inputs is None:
                return self.adjusted.encode_clean(x, edges) if use_sobol else backbone.encode(x, edges)
            type_z = self.adjusted._expected_type_z(x) if use_sobol else None
            return backbone._encode_prepared(x, edges, node_inputs, type_z=type_z)

        if noisy.all():
            return encode(restored, prepared, False)
        if not noisy.any():
            return encode(restored, prepared, True)

        linear = restored.new_empty(restored.shape[:2])
        for mask, use_sobol in ((noisy, False), (~noisy, True)):
            idx = torch.as_tensor(np.flatnonzero(mask), device=restored.device)
            node_inputs = prepared.select(idx) if prepared is not None else None
            linear[idx] = encode(restored[idx], node_inputs, use_sobol)
        return linear

    def prepare_inference(self, edge_index, node_types, *, device=None, cuda_graph=False, packed=None):
        """Prepare a frozen batch-size-one runner for CPU snapshots on one feeder.

        CUDA Graph uses packed attention by default. Set packed=False to replay
        the individual projections.
        """
        from models.proposed.peer_fusion_runtime import PeerFusionRuntime

        return PeerFusionRuntime(self, edge_index, node_types, device=device, cuda_graph=cuda_graph,
                                 packed=cuda_graph if packed is None else packed)

    @torch.inference_mode()
    def encode(self, features, edges):
        single = features.ndim == 2
        x = features.unsqueeze(0) if single else features
        raw = x.cpu().numpy()
        noisy = has_estimable_tail(raw)
        restored = x
        if noisy.any():
            restored = torch.from_numpy(np.stack([
                denoise_snapshot(event) if use else event for event, use in zip(raw, noisy)
            ])).to(x)
        linear, clean, gaussian = self._expert_scores(restored, edges, noisy, raw)
        noise = x.new_tensor([relative_noise(event) for event in raw])[:, None]
        scores = self._combine_scores(linear, clean, gaussian, noise, edges)
        return scores.squeeze(0) if single else scores

    def _expert_scores(self, snapshots, edges, noisy, raw):
        """Score a prepared batch with one shared decision about Sobol routing."""
        if self._can_share_node_inputs(raw):
            prepared = self.adjusted.backbone._prepare_node_inputs(snapshots)
            linear = self._encode_linear(snapshots, edges, noisy, prepared)
            clean = self.periodic_clean._encode_prepared(snapshots, edges, prepared)
            gaussian = self.periodic_gaussian._encode_prepared(snapshots, edges, prepared)
        else:
            linear = self._encode_linear(snapshots, edges, noisy)
            clean = self.periodic_clean.encode(snapshots, edges)
            gaussian = self.periodic_gaussian.encode(snapshots, edges)
        return linear, clean, gaussian

    def _combine_scores(self, linear, clean, gaussian, noise, edges):
        # At the midpoint of the augmentation range, retain half the clean expert weight.
        clean_weight = 1 / (1 + (noise / .01).square())
        gaussian_weight = 1 / (1 + (noise / .032).square())
        if self.agreement_gate:
            # Reciprocal rank of each periodic expert's winner under the other expert.
            clean_rank = 1 + (clean > clean.gather(1, gaussian.argmax(1, keepdim=True))).sum(1, keepdim=True)
            gaussian_rank = 1 + (gaussian > gaussian.gather(1, clean.argmax(1, keepdim=True))).sum(1, keepdim=True)
            agreement = (clean_rank.float() * gaussian_rank.float()).rsqrt()
            clean_weight = clean_weight * agreement
            gaussian_weight = gaussian_weight * agreement
        scores = (linear + clean_weight * clean + gaussian_weight * gaussian) / (
            1 + clean_weight + gaussian_weight)
        if self.hop_penalty:
            scores = scores - self._expected_distance(scores, edges)
        return scores

    def forward(self, graph):
        return self.encode(graph.x, graph.edge_index)
