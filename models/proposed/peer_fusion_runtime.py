"""Prepared single-snapshot inference for a fixed feeder and frozen fusion checkpoint."""

from copy import deepcopy
from threading import Lock

import numpy as np
import torch

from models.proposed.contrast_gnn import TYPE_CHANNEL, _raw_edge_inputs
from models.proposed.peer_expert_fusion import relative_noise
from models.proposed.peer_snapshot_denoise import _tail_median, denoise_snapshot, has_estimable_tail


class PeerFusionRuntime:
    """Receive CPU snapshots and keep the feeder and inference weights on the target device.

    Rebuild the runner when checkpoint weights, topology or device change. The source
    model can continue to use its original encode and training interfaces.
    """

    @torch.inference_mode()
    def __init__(self, model, edge_index, node_types, *, device, packed, cuda_graph):
        parameter = next(model.parameters())
        self.device = torch.device(parameter.device if device is None else device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if cuda_graph and (self.device.type != "cuda" or model.hop_penalty):
            raise ValueError("CUDA Graph requires a CUDA device and a fusion configuration without hop penalty")
        self.dtype = parameter.dtype
        self._model = deepcopy(model).to(self.device).eval()
        self._experts = (self._model.adjusted.backbone, self._model.periodic_clean, self._model.periodic_gaussian)
        types = torch.as_tensor(node_types, device="cpu", dtype=self.dtype).clone()
        if types.ndim != 1 or not len(types):
            raise ValueError("Expected one node type per node in the prepared feeder")
        sample = torch.full((1, len(types), 9), 0.5, dtype=self.dtype)
        sample[0, :, TYPE_CHANNEL] = types
        if not self._model._can_share_node_inputs(sample.numpy()):
            raise ValueError("Prepared inference requires compatible feature configurations")
        self._node_types = types.numpy()
        self._edges = edge_index.to(self.device).clone()
        device_sample = sample.to(self.device)
        self._clean_noise = device_sample.new_zeros((1, 1))
        if self._model.hop_penalty:
            self._model._expected_distance(device_sample.new_zeros((1, len(types))), self._edges)
        for expert in self._experts:
            expert._graphs.clear()
        self._info = self._experts[0]._graph_info(device_sample, self._edges)
        self._packed = tuple(
            tuple(layer._pack_attention() for layer in expert.layers) if packed else None
            for expert in self._experts
        )
        self._graphs = {}
        self._lock = Lock()
        if self.device.type == "cuda":
            self._setup_stream = torch.cuda.current_stream(self.device)
        if cuda_graph:
            with torch.cuda.device(self.device):
                self._capture(device_sample)
        if self.device.type == "cuda":
            self._ready = torch.cuda.Event()
            self._ready.record(self._setup_stream)

    def _compute(self, snapshot, noise, clean):
        prepared = self._experts[0]._prepare_node_inputs(snapshot)
        edge_inputs = _raw_edge_inputs(prepared.contrast, prepared.rank, self._info)
        scores = []
        for i, (expert, packed) in enumerate(zip(self._experts, self._packed, strict=True)):
            type_z = self._model.adjusted._expected_type_z(snapshot) if i == 0 and clean else None
            hidden, _ = expert._hidden(
                snapshot, self._edges, info=self._info, type_z=type_z, prepared=prepared,
                raw_edge_inputs=edge_inputs, packed_layers=packed,
            )
            scores.append(expert.readout(hidden).squeeze(-1))
        return self._model._combine_scores(*scores, noise, self._edges).squeeze(0)

    def _capture(self, sample):
        self._capture_precision = torch.get_float32_matmul_precision()
        warmup = torch.cuda.Stream(device=self.device)
        warmup.wait_stream(self._setup_stream)
        for clean in (True, False):
            with torch.cuda.stream(warmup):
                x = sample.clone()
                noise = self._clean_noise if clean else sample.new_full((1, 1), 0.02)
                for _ in range(3):
                    self._compute(x, noise, clean)
            self._setup_stream.wait_stream(warmup)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=warmup):
                scores = self._compute(x, noise, clean)
            self._graphs[clean] = (graph, x, noise, scores)

    @torch.inference_mode()
    def encode(self, snapshot):
        """Return logits for a CPU tensor of shape [prepared node count, 9]."""
        if snapshot.device.type != "cpu" or snapshot.dtype != self.dtype:
            raise ValueError("Expected a CPU snapshot with the prepared floating-point dtype")
        if snapshot.shape != (len(self._node_types), 9):
            raise ValueError("Snapshot shape does not match the prepared feeder")
        raw = snapshot.numpy()
        if not np.array_equal(raw[:, TYPE_CHANNEL], self._node_types):
            raise ValueError("Snapshot node types do not match the prepared feeder")
        clean = not bool(has_estimable_tail(raw))
        if clean:
            restored, noise = snapshot, self._clean_noise
        else:
            medians = tuple(_tail_median(values) for values in raw[:, :8].T)
            restored = torch.from_numpy(denoise_snapshot(raw, tail_medians=medians))
            noise = snapshot.new_tensor([[relative_noise(raw, tail_medians=medians)]])
        x = restored.unsqueeze(0)
        capture = self._graphs.get(clean)
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            if stream != self._setup_stream:
                stream.wait_event(self._ready)
                capture = None
        if capture is None or torch.get_float32_matmul_precision() != self._capture_precision:
            return self._compute(x.to(self.device), noise.to(self.device), clean)
        graph, graph_input, graph_noise, scores = capture
        with self._lock:
            graph_input.copy_(x)
            if not clean:
                graph_noise.copy_(noise)
            graph.replay()
            return scores.clone()
