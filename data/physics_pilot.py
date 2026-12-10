"""Generate a phase-resolved IEEE34 fault pilot and build voltage signatures."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from data.graphs import all_pairs_hops

RESISTANCES = np.geomspace(0.001, 10.0, 161)
METER_SIGMA_PU = 0.001


@dataclass(frozen=True)
class Fault:
    bus: int
    phase_a: int
    phase_b: int

    @property
    def kind(self) -> str:
        return "LL" if self.phase_b else "SLG"


@dataclass
class Circuit:
    engine: object
    node_order: tuple[str, ...]
    y: np.ndarray
    prefault: np.ndarray
    voltage_base: np.ndarray
    buses: tuple[str, ...]
    phase_indices: np.ndarray
    source: int
    edges: np.ndarray
    hops: np.ndarray
    faults: tuple[Fault, ...]
    elements: dict

    @property
    def candidate_mask(self) -> np.ndarray:
        return np.any(self.phase_indices >= 0, axis=1) & (np.arange(len(self.buses)) != self.source)


def _complex(array) -> np.ndarray:
    raw = np.asarray(array)
    return raw if np.iscomplexobj(raw) else np.ascontiguousarray(raw, dtype=np.float64).view(np.complex128)


def _solve(engine) -> None:
    engine.Solution.Solve()
    if not engine.Solution.Converged():
        raise RuntimeError("OpenDSS load flow did not converge")


def _read_voltage(circuit: Circuit) -> np.ndarray:
    order = tuple(circuit.engine.Circuit.YNodeOrder())
    voltage = _complex(circuit.engine.Circuit.YNodeVArray())
    if order == circuit.node_order:
        return voltage
    by_name = dict(zip(order, voltage, strict=True))
    if set(order) != set(circuit.node_order):
        raise ValueError("Circuit node set changed during fault generation")
    return np.asarray([by_name[node] for node in circuit.node_order])


def open_circuit(master: Path) -> Circuit:
    try:
        from opendssdirect import dss
    except ImportError as exc:
        raise RuntimeError("Install the project's physics extra to run the OpenDSS pilot") from exc
    engine = dss.NewContext()
    engine.Command(f'compile "{master.resolve().as_posix()}"')
    engine.Command("set controlmode=off loadmodel=admittance loadmult=1")
    _solve(engine)
    order = tuple(engine.Circuit.YNodeOrder())
    y = _complex(engine.Circuit.SystemY()).reshape(len(order), len(order))
    voltage = _complex(engine.Circuit.YNodeVArray())
    buses = tuple(name.lower() for name in engine.Circuit.AllBusNames())
    bus_index = {name: i for i, name in enumerate(buses)}
    phases = np.full((len(buses), 3), -1, dtype=np.int64)
    for index, node in enumerate(order):
        bus, phase = node.lower().rsplit(".", 1)
        if phase in {"1", "2", "3"}:
            phases[bus_index[bus], int(phase) - 1] = index
    base = np.empty(len(order))
    for index, node in enumerate(order):
        engine.Circuit.SetActiveBus(node.rsplit(".", 1)[0])
        base[index] = 1000 * engine.Bus.kVBase()
    if (base <= 0).any():
        raise ValueError("The IEEE34 master must calculate all bus voltage bases")

    sources = engine.Vsources.AllNames()
    if len(sources) != 1:
        raise ValueError("The pilot requires an IEEE34 master with one voltage source")
    engine.Circuit.SetActiveElement(f"Vsource.{sources[0]}")
    source = bus_index[engine.CktElement.BusNames()[0].lower().split(".")[0]]
    adjacency = np.zeros((len(buses), len(buses)), dtype=np.uint8)
    states = {}
    for element in engine.Circuit.AllElementNames():
        engine.Circuit.SetActiveElement(element)
        endpoints = engine.CktElement.BusNames()
        enabled = bool(engine.CktElement.Enabled())
        conductors = int(engine.CktElement.NumConductors())
        open_by_terminal = [
            [bool(engine.CktElement.IsOpen(terminal, phase)) for phase in range(1, conductors + 1)]
            for terminal in range(1, len(endpoints) + 1)
        ]
        kind, name = element.split(".", 1)
        state = dict(buses=endpoints, enabled=enabled, open_conductors=open_by_terminal)
        if kind.lower() == "transformer":
            engine.Transformers.Name(name)
            taps = []
            for winding in range(1, engine.Transformers.NumWindings() + 1):
                engine.Transformers.Wdg(winding)
                taps.append(engine.Transformers.Tap())
            state["taps"] = taps
        if kind.lower() == "load":
            engine.Loads.Name(name)
            state.update(kw=engine.Loads.kW(), kvar=engine.Loads.kvar(), model=engine.Loads.Model())
        states[element] = state
        if enabled and kind.lower() in {"line", "transformer", "reactor"}:
            connected = [bus_index[b.lower().split(".")[0]] for b, opened in zip(endpoints, open_by_terminal)
                         if not all(opened) and b.lower().split(".")[0] in bus_index]
            for a, b in combinations(set(connected), 2):
                adjacency[a, b] = adjacency[b, a] = 1

    edges = np.vstack(np.nonzero(adjacency))
    hops = all_pairs_hops(adjacency)
    if (hops < 0).any():
        raise ValueError("The pilot topology has disconnected buses")
    faults = []
    for bus, entries in enumerate(phases):
        if bus == source:
            continue
        available = (1 + np.flatnonzero(entries >= 0)).tolist()
        faults.extend(Fault(bus, phase, 0) for phase in available)
        faults.extend(Fault(bus, a, b) for a, b in combinations(available, 2))
    return Circuit(engine, order, y, voltage, base, buses, phases, source, edges, hops, tuple(faults), states)


class VoltageSignatures:
    """Evaluate voltage sag for every candidate bus, phase connection, and fault resistance."""

    def __init__(self, circuit: Circuit, meters: np.ndarray) -> None:
        self.candidates = np.flatnonzero(circuit.candidate_mask)
        self.width = len(circuit.buses)
        self.meters = meters
        self.channels = circuit.phase_indices[meters]
        self.present = self.channels >= 0
        self.channels = self.channels[self.present]
        self.targets = np.asarray([fault.bus for fault in circuit.faults])
        n_nodes = len(circuit.node_order)
        incidence = np.zeros((n_nodes, len(circuit.faults)))
        for col, fault in enumerate(circuit.faults):
            incidence[circuit.phase_indices[fault.bus, fault.phase_a - 1], col] = 1
            if fault.phase_b:
                incidence[circuit.phase_indices[fault.bus, fault.phase_b - 1], col] = -1
        transfer = np.linalg.solve(circuit.y, incidence)
        self.numerator = -(incidence.T @ circuit.prefault)[:, None] * transfer.T
        self.impedance = (incidence * transfer).sum(0)
        self.voltage_base = circuit.voltage_base
        meter_numerator = self.numerator[:, self.channels] / self.voltage_base[self.channels]
        templates = meter_numerator[:, None, :] / (RESISTANCES[None, :, None] + self.impedance[:, None, None])
        self.templates = templates.reshape(-1, len(self.channels))
        self.template_norm = (np.abs(self.templates) ** 2).sum(1)

    def delta(self, fault: int, resistance: float) -> np.ndarray:
        return self.numerator[fault] / (resistance + self.impedance[fault])

    def residuals(self, phasors_pu: np.ndarray) -> np.ndarray:
        meters = phasors_pu[:, self.meters]
        observed = (meters[:, :, 1] - meters[:, :, 0])[:, self.present]
        residuals = np.empty((len(observed), self.width), dtype=np.float32)
        for start in range(0, len(observed), 32):
            data = observed[start : start + 32]
            error = (np.abs(data) ** 2).sum(1, keepdims=True) + self.template_norm[None, :]
            error -= 2 * (data @ self.templates.conjugate().T).real
            error = error.clip(min=0).reshape(len(data), len(self.targets), len(RESISTANCES)).min(2)
            scores = np.full((len(data), self.width), np.inf)
            for col, bus in enumerate(self.targets):
                scores[:, bus] = np.minimum(scores[:, bus], error[:, col])
            scores[:, self.candidates] /= 4 * METER_SIGMA_PU**2 * len(self.channels)
            residuals[start : start + len(data)] = scores
        return residuals


def simulated_events(circuit: Circuit, signatures: VoltageSignatures, *, repeats: int, seed: int):
    """Use OpenDSS snapshot solves as truth, including a separately varied load condition."""
    engine = circuit.engine
    rng = np.random.default_rng(seed)
    records = []
    voltages = []
    phase_indices = circuit.phase_indices.clip(min=0)
    phase_mask = circuit.phase_indices >= 0
    max_error = 0.0
    fault_exists = False
    for index, fault in enumerate(circuit.faults):
        for repeat in range(repeats):
            resistance = float(np.exp(rng.uniform(np.log(RESISTANCES[0]), np.log(RESISTANCES[-1]))))
            load = 1.0 if repeat % 2 == 0 else float(rng.uniform(0.9, 1.1))
            if fault_exists:
                engine.Command("edit fault.PeerPilot enabled=no")
            engine.Solution.LoadMult(load)
            _solve(engine)
            pre = _read_voltage(circuit)
            bus = circuit.buses[fault.bus]
            verb = "edit" if fault_exists else "new"
            engine.Command(
                f"{verb} fault.PeerPilot phases=1 bus1={bus}.{fault.phase_a} "
                f"bus2={bus}.{fault.phase_b} r={resistance:.12g} enabled=yes"
            )
            fault_exists = True
            _solve(engine)
            post = _read_voltage(circuit)
            if load == 1.0:
                delta = signatures.delta(index, resistance)
                error = np.max(np.abs(post - pre - delta) / circuit.voltage_base)
                max_error = max(max_error, float(error))
            phasors = np.stack([pre, post])[:, phase_indices].transpose(1, 0, 2)
            voltages.append(np.where(phase_mask[:, None], phasors, 0))
            records.append(dict(
                target=fault.bus, bus=bus, fault=fault.kind, phase_a=fault.phase_a, phase_b=fault.phase_b,
                resistance_ohm=resistance, load_multiplier=load, condition="nominal" if load == 1.0 else "shifted",
            ))
    return np.asarray(voltages), records, max_error
