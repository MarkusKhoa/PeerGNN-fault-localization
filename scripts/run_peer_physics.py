"""Validate an open-circuit voltage-signature model and test a PeerGNN auxiliary loss."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.physics_pilot import METER_SIGMA_PU, RESISTANCES, VoltageSignatures, open_circuit, simulated_events
from models.proposed.contrast_gnn import ContrastGnn, SOURCE_TYPE
from models.proposed.peer_study import meter_layout
from training.device import resolve_device
from training.seeds import seed_everything


PHYSICS_WEIGHT = 0.1


class PhasePeerGnn(ContrastGnn):
    """PeerGNN on complex per-unit voltage at the fixed meters."""

    def __init__(self):
        super().__init__(use_depth=False, sparse_observations=True)
        self.phase_projection = nn.Linear(12, self.hidden_dim, bias=False)

    def phase_logits(self, volts, edges, node_types, observed, phases, candidate):
        present = phases & observed[:, None]
        volts = volts.masked_fill(~present[None, :, None, :], 0)
        count = present.sum(-1).clamp_min(1)
        mean_magnitude = volts.abs().sum(-1) / count[None, :, None]
        first = present.long().argmax(-1).view(1, -1, 1, 1).expand(len(volts), -1, 2, -1)
        angle = volts.gather(-1, first).squeeze(-1).angle() / torch.pi
        x = volts.real.new_zeros((*volts.shape[:2], 9))
        x[..., 2], x[..., 3] = mean_magnitude[..., 1], angle[..., 1]
        x[..., 6], x[..., 7] = mean_magnitude[..., 0], angle[..., 0]
        x[..., 8] = node_types
        phase_features = torch.view_as_real(volts).flatten(2)
        h, _ = self._hidden(x, edges, observed=observed, extra_embedding=self.phase_projection(phase_features))
        return self.readout(h).squeeze(-1).masked_fill(~candidate[None], -torch.inf)


def partition(buses, records, seed):
    """Hold out physical buses across fault types and preserve multiphase test locations."""
    rng = np.random.default_rng(seed)
    ll_buses = {record["target"] for record in records if record["fault"] == "LL"}
    locations = set(buses)
    validation = set()
    test = set()
    for group in (locations & ll_buses, locations - ll_buses):
        ordered = rng.permutation(sorted(group))
        held = int(round(len(ordered) * 0.1))
        validation.update(ordered[:held])
        test.update(ordered[held : held * 2])
    fit = locations - validation - test
    filters = ((fit, "SLG"), (validation, "SLG"), (test, "LL"))
    output = [
        np.asarray([i for i, row in enumerate(records) if row["target"] in group and row["fault"] == fault])
        for group, fault in filters
    ]
    if any(not size.size for size in output):
        raise ValueError("IEEE34 pilot must have SLG fit/validation events and held-location LL events")
    return output


def noisy_views(clean, present, rng, *, sigma, selected=None):
    if selected is None:
        selected = rng.random(len(clean)) < 0.5
    noise = rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)
    return (clean + noise * sigma * present[None, :, None] * selected[:, None, None, None]).astype(np.complex64)


def train(volts, targets, residuals, graph, fit, validation, *, device, seed, epochs, weight):
    seed_everything(seed)
    model = PhasePeerGnn().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = np.random.default_rng(seed)
    best_loss, best_state, stale = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(fit)
        for start in range(0, len(order), 32):
            positions = order[start : start + 32]
            logits = model.phase_logits(volts[positions], *graph)
            loss = F.cross_entropy(logits, targets[positions])
            if weight:
                r = residuals[positions].masked_fill(~graph[-1][None], 0).log1p()
                loss = loss + weight * (logits.softmax(1) * r).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_logits = model.phase_logits(volts[validation], *graph)
            validation_ce = F.cross_entropy(validation_logits, targets[validation]).item()
        if validation_ce < best_loss:
            best_loss = validation_ce
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale == 3:
                break
    if best_state is None:
        raise RuntimeError("Physics pilot did not produce a finite validation loss")
    model.load_state_dict(best_state)
    return model


def per_event(logits, positions, records, meters, hops, *, cutoffs=None):
    ranked = np.argsort(-logits, axis=1, kind="stable")[:, :5]
    for position, score, order in zip(positions, logits, ranked, strict=True):
        row = records[int(position)]
        target = row["target"]
        in_region = score >= score[order[-1]] - 1e-6 if cutoffs is None else score >= score[order[0]] - cutoffs
        yield dict(
            event=int(position), **row, top1=int(order[0] == target), top5=int(target in order),
            bbe=int(hops[order[0], target]), unmetered=target not in meters,
            region_size=int(in_region.sum()), region_hit=int(in_region[target]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, required=True, help="Path to IEEE34's ieee34Mod1.dss and its redirects")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.master.is_file():
        parser.error(f"OpenDSS master does not exist: {args.master}")
    out = (args.out or (
        ROOT / "reports" / "peer_physics" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )).resolve()
    out.mkdir(parents=True, exist_ok=True)
    master = args.master.resolve()
    circuit = open_circuit(master)
    types = np.zeros(len(circuit.buses), dtype=np.int64)
    types[circuit.source] = SOURCE_TYPE
    meters, _ = meter_layout(types, circuit.edges)
    signatures = VoltageSignatures(circuit, meters)
    raw, records, validation_error = simulated_events(circuit, signatures, repeats=2 if args.smoke else 8, seed=2026)
    if validation_error > 1e-5:
        raise ValueError(f"Voltage signatures disagree with nominal OpenDSS solutions: {validation_error:g} pu")
    phases = circuit.phase_indices >= 0
    nominal_bases = circuit.voltage_base[circuit.phase_indices.clip(min=0)]
    phasors = (raw / nominal_bases[:, None]).astype(np.complex64)
    observed = np.isin(np.arange(len(circuit.buses)), meters)
    present = phases & observed[:, None]
    np.savez_compressed(
        out / "phasors.npz", voltage_si=raw, voltage_base_si=circuit.voltage_base, phase_indices=circuit.phase_indices,
        system_y=circuit.y, prefault_nominal_si=circuit.prefault,
        norton_injection_nominal=circuit.y @ circuit.prefault,
        y_node_order=np.asarray(circuit.node_order), buses=np.asarray(circuit.buses), edges=circuit.edges, meters=meters,
    )
    pd.DataFrame(records).to_csv(out / "events.csv", index_label="event")
    device = resolve_device(args.device)
    graph = tuple(torch.as_tensor(value, device=device) for value in (
        circuit.edges, types, observed, phases, circuit.candidate_mask,
    ))
    targets = torch.as_tensor([row["target"] for row in records], device=device)
    clean_voltage = torch.as_tensor(phasors, device=device)
    clean_residuals = signatures.residuals(phasors)
    rows = []
    gates = []
    latencies = []
    candidate_count = len(signatures.candidates)
    for seed in ((42,) if args.smoke else (42, 123, 456)):
        fit, validation, test = partition(signatures.candidates, records, seed)
        # Fit the noise amplitude only from the visible, available phases of fit events.
        rng = np.random.default_rng(seed)
        augmented = phasors.copy()
        observable_fit = np.abs(phasors[fit].transpose(0, 2, 1, 3)[:, :, present])
        rms = float(np.sqrt(np.mean(observable_fit**2)))
        sigma = rms * 10 ** (-rng.uniform(35, 45, size=(len(fit), 1, 1, 1)) / 20) / np.sqrt(2)
        augmented[fit] = noisy_views(phasors[fit], present, rng, sigma=sigma)
        val_rows = list(per_event(-clean_residuals[validation], validation, records, meters, circuit.hops))
        val_top1 = float(np.mean([row["top1"] for row in val_rows]))
        val_top5 = float(np.mean([row["top5"] for row in val_rows]))
        gate = val_top1 > 1 / candidate_count and val_top5 > min(5, candidate_count) / candidate_count
        gates.append(dict(seed=seed, validation_top1=val_top1, validation_top5=val_top5, physics_aux_enabled=gate))
        augmented_tensor = torch.as_tensor(augmented, device=device)
        augmented_residuals = clean_residuals.copy()
        augmented_residuals[fit] = signatures.residuals(augmented[fit])
        residual_tensor = torch.as_tensor(augmented_residuals, device=device)
        models = {}
        for arm, weight in (("ce", 0.0), ("physics_aux", PHYSICS_WEIGHT)):
            if weight and not gate:
                continue
            model = train(
                augmented_tensor, targets, residual_tensor, graph, fit, validation, device=device, seed=seed,
                epochs=2 if args.smoke else 20, weight=weight,
            )
            torch.save(model.state_dict(), out / f"{arm}_{seed}.pt")
            models[arm] = model

        noisy = noisy_views(
            phasors[test], present, np.random.default_rng(2027),
            sigma=METER_SIGMA_PU, selected=np.ones(len(test), dtype=bool),
        )
        for noise, evaluation in [("clean", phasors[test]), ("1e-3_pu", noisy)]:
            started = perf_counter()
            residuals = signatures.residuals(evaluation)
            timings = {"physics_only": (perf_counter() - started) * 1e3 / len(test)}
            scores = {"physics_only": -residuals}
            batch = clean_voltage[test] if noise == "clean" else torch.as_tensor(evaluation, device=device)
            for arm, model in models.items():
                with torch.inference_mode():
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    started = perf_counter()
                    scores[arm] = model.phase_logits(batch, *graph).cpu().numpy()
                    timings[arm] = (perf_counter() - started) * 1e3 / len(test)
            for arm, logits in scores.items():
                rows.extend(
                    {**row, "arm": arm, "seed": seed, "noise": noise}
                    for row in per_event(logits, test, records, meters, circuit.hops,
                                         cutoffs=1.0 if arm == "physics_only" else None)
                )
                latencies.append(dict(arm=arm, seed=seed, noise=noise, inference_ms_per_event=timings[arm]))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_event.csv", index=False)
    group = ["arm", "seed", "noise", "condition"]
    metrics = ["top1", "top5", "bbe", "region_size", "region_hit"]
    pd.concat([
        frame.groupby(group)[metrics].mean().assign(scope="all_events"),
        frame[frame.unmetered].groupby(group)[metrics].mean().assign(scope="unmetered"),
    ]).reset_index().to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(latencies).to_csv(out / "latency.csv", index=False)
    evidence = dict(
        master=str(master), engine=circuit.engine.Version(), max_nominal_voltage_error_pu=validation_error,
        meters=[circuit.buses[i] for i in meters], circuit_elements=circuit.elements,
        candidate_count=candidate_count, meter_sigma_pu=METER_SIGMA_PU, resistance_grid_ohms=RESISTANCES.tolist(),
        gates=gates, smoke=args.smoke,
    )
    (out / "manifest.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"Completed IEEE34 pilot in {out}. Max nominal voltage mismatch: {validation_error:.3g} pu.")


if __name__ == "__main__":
    main()
