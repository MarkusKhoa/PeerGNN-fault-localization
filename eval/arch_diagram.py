"""Block diagrams of the proposed models, all drawn in one house style.

The style follows the architecture figure of HBGNN (an outer grey Input frame with blue pills, a large container
holding one white box per stage, a dashed head, a side path that joins the head, a dark output pill, and a
"Fig." caption in serif type). Every proposed model registers a function in ``ARCH_SPECS`` that reads a *built
model object* and returns a ``DiagramSpec``; the diagram therefore cannot drift from the code, and the parameter
counts printed in the boxes are summed against ``model.parameters()``.

Pure functions only: nothing here trains, reads data or touches pyplot state. torch is not imported; the spec
builders only call ``named_parameters`` on the object they are given.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from matplotlib import font_manager
from matplotlib.colors import to_hex, to_rgb
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.textpath import text_to_path

# ---------------------------------------------------------------------------
# Style tokens (Okabe-Ito derived; every stage is also told apart by its title, not by colour alone)
# ---------------------------------------------------------------------------

INK = "#222222"
MUTED = "#5F5F5F"
FRAME_EDGE, FRAME_FILL = "#8A8A8A", "#F3F3F3"
PILL_EDGE, PILL_FILL = "#0072B2", "#DCEBF7"
ENCODER, ENCODER_FILL = "#6A4C93", "#F5F1FA"
BACKWARD, FORWARD, DIRECT, HEAD, OUTPUT = "#009E73", "#0072B2", "#D55E00", "#E69F00", "#0B4F8A"
TINT = {BACKWARD: "#E6F4EF", FORWARD: "#E3EFF8", ENCODER: "#EFE9F7", HEAD: "#FDF3DC", DIRECT: "#FBEBDD"}
SERIF_FAMILIES = ("Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif")

WIDTH = 6.4  # inches; the figure height follows from the content
MAIN_WIDTH = 4.75
LANE_WIDTH = 1.0
SIZE_TITLE, SIZE_BLOCK, SIZE_NOTE, SIZE_CAPTION = 9.5, 8.0, 7.0, 8.0
LINE = 1.25  # line height as a multiple of the font size
PAD, GAP_STAGE, GAP_ROW, GAP_BLOCK = 0.1, 0.3, 0.2, 0.22
ARROW = "→"


def serif_family() -> str:
    """First serif family of ``SERIF_FAMILIES`` installed on this machine."""

    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for name in SERIF_FAMILIES:
        if name in installed:
            return name
    return "serif"


# ---------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    """One box inside a stage. ``params`` is printed as "N parameters"; ``note`` is used when it is None or 0.

    ``glyph`` names a small drawing (see ``GLYPHS``) shown above the text; ``glyph_opts`` are passed to it."""

    text: str
    params: int | None = None
    note: str = ""
    glyph: str = ""
    glyph_opts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stage:
    """A titled container with rows of blocks. ``joins[i]`` is drawn between the blocks of row ``i``."""

    title: str
    color: str
    rows: tuple[tuple[Block, ...], ...]
    joins: tuple[str, ...] = ()
    dashed: bool = False
    side_label: str = ""


@dataclass(frozen=True)
class Bypass:
    """A path that skips the encoder: it leaves stage ``from_stage`` and joins the head through a concat node."""

    title: str
    detail: str
    params: int
    from_stage: int = 0


@dataclass(frozen=True)
class DiagramSpec:
    model_id: str
    variant: str
    label: str
    caption: str
    input_title: str
    inputs: tuple[str, ...]
    encoder_title: str
    stages: tuple[Stage, ...]
    head: Stage
    output: str
    bypass: Bypass | None = None
    total_params: int = 0
    input_glyphs: tuple[str, ...] = ()  # one drawing per input pill (keys of GLYPHS); empty = text-only pills
    arrangement: str = "stack"  # "stack": one tall column; "columns": three side-by-side columns (wide figure)

    def block_params(self) -> int:
        """Parameters printed in the boxes (the sum must equal the model's parameter count)."""

        blocks = [b for s in (*self.stages, self.head) for row in s.rows for b in row]
        return sum(b.params or 0 for b in blocks) + (self.bypass.params if self.bypass else 0)


# ---------------------------------------------------------------------------
# Text measurement (no renderer needed) and wrapping
# ---------------------------------------------------------------------------


def _prop(size: float, weight: str = "normal", style: str = "normal") -> FontProperties:
    return FontProperties(family=[serif_family(), "DejaVu Serif"], size=size, weight=weight, style=style)


def text_width(text: str, size: float, weight: str = "normal", style: str = "normal") -> float:
    """Width of one line in inches."""

    width, _, _ = text_to_path.get_text_width_height_descent(text, _prop(size, weight, style), False)
    return width / 72.0


def wrap(text: str, max_width: float, size: float, weight: str = "normal") -> list[str]:
    """Greedy word wrap on measured width. Explicit newlines are kept."""

    lines: list[str] = []
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split():
            trial = word if not current else f"{current} {word}"
            if not current or text_width(trial, size, weight) <= max_width:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def _line_h(size: float) -> float:
    return size * LINE / 72.0


# ---------------------------------------------------------------------------
# Scene: draw operations with y measured downward, flipped on render
# ---------------------------------------------------------------------------


@dataclass
class _Rect:
    x: float
    y: float  # top edge
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


class _Scene:
    def __init__(self) -> None:
        self.ops: list[tuple[str, dict[str, Any]]] = []

    def box(self, r: _Rect, edge: str, fill: str, *, lw: float = 1.3, dashed: bool = False, radius: float = 0.07,
            at: int | None = None) -> None:
        op = ("box", dict(r=r, edge=edge, fill=fill, lw=lw, dashed=dashed, radius=radius))
        self.ops.insert(len(self.ops) if at is None else at, op)

    def text(self, x: float, y: float, s: str, size: float, *, weight: str = "normal", style: str = "normal",
             color: str = INK, ha: str = "center", va: str = "center", rotation: float = 0.0,
             fit: _Rect | None = None, spacing: float = LINE, at: int | None = None) -> None:
        op = ("text", dict(x=x, y=y, s=s, size=size, weight=weight, style=style, color=color, ha=ha, va=va,
                           rotation=rotation, fit=fit, spacing=spacing))
        self.ops.insert(len(self.ops) if at is None else at, op)

    def arrow(self, start: tuple[float, float], end: tuple[float, float], color: str, *, lw: float = 1.3,
              head: bool = True) -> None:
        self.ops.append(("arrow", dict(start=start, end=end, color=color, lw=lw, head=head)))

    def circle(self, cx: float, cy: float, radius: float, color: str, symbol: str) -> None:
        self.ops.append(("circle", dict(cx=cx, cy=cy, radius=radius, color=color, symbol=symbol)))

    def line(self, pts: list[tuple[float, float]], color: str, *, lw: float = 1.0, dashed: bool = False) -> None:
        self.ops.append(("line", dict(pts=pts, color=color, lw=lw, dashed=dashed)))

    def dot(self, cx: float, cy: float, radius: float, fill: str, edge: str, *, lw: float = 0.8) -> None:
        self.ops.append(("dot", dict(cx=cx, cy=cy, radius=radius, fill=fill, edge=edge, lw=lw)))

    def render(self, height: float, width: float = WIDTH) -> Figure:
        fig = Figure(figsize=(width, height), facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")
        fits: list[tuple[Any, _Rect]] = []
        for order, (kind, p) in enumerate(self.ops):
            z = 1 + order * 1e-3
            if kind == "box":
                r: _Rect = p["r"]
                k = p["radius"]
                ax.add_patch(FancyBboxPatch(
                    (r.x + k, height - r.bottom + k), r.w - 2 * k, r.h - 2 * k,
                    boxstyle=f"round,pad={k},rounding_size={k}", facecolor=p["fill"], edgecolor=p["edge"],
                    linewidth=p["lw"], linestyle=(0, (4, 2.5)) if p["dashed"] else "-", zorder=z))
            elif kind == "text":
                artist = ax.text(p["x"], height - p["y"], p["s"],
                                 fontproperties=_prop(p["size"], p["weight"], p["style"]), color=p["color"],
                                 ha=p["ha"], va=p["va"], rotation=p["rotation"], linespacing=p["spacing"],
                                 zorder=z + 5)
                if p["fit"] is not None:
                    fits.append((artist, p["fit"]))
            elif kind == "arrow":
                ax.annotate("", xy=(p["end"][0], height - p["end"][1]), xytext=(p["start"][0], height - p["start"][1]),
                            arrowprops=dict(arrowstyle="-|>" if p["head"] else "-", color=p["color"], lw=p["lw"],
                                            shrinkA=0, shrinkB=0, mutation_scale=9), zorder=z + 2)
            elif kind == "circle":
                ax.add_patch(Circle((p["cx"], height - p["cy"]), p["radius"], facecolor="white", edgecolor=p["color"],
                                    linewidth=1.3, zorder=z + 2))
                ax.text(p["cx"], height - p["cy"], p["symbol"], fontproperties=_prop(9.5, "bold"), color=p["color"],
                        ha="center", va="center", zorder=z + 5)
            elif kind == "line":
                ax.plot([q[0] for q in p["pts"]], [height - q[1] for q in p["pts"]], color=p["color"], lw=p["lw"],
                        ls=(0, (3, 2)) if p["dashed"] else "-", solid_capstyle="round", zorder=z + 1)
            elif kind == "dot":
                ax.add_patch(Circle((p["cx"], height - p["cy"]), p["radius"], facecolor=p["fill"], edgecolor=p["edge"],
                                    linewidth=p["lw"], zorder=z + 3))
        fig.arch_fits = [(a, (r.x, height - r.bottom, r.right, height - r.y)) for a, r in fits]  # type: ignore[attr-defined]
        fig.arch_ax = ax  # type: ignore[attr-defined]
        return fig


# ---------------------------------------------------------------------------
# Glyphs: small drawings that show what a block computes. They use toy values (never data) and draw only with the
# scene primitives, so they stay inside the block that owns them. Signature: (scene, rect, colour, opts, fit_rect).
# ---------------------------------------------------------------------------

OKABE = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000")
TOY = (0.12, 0.20, 0.10, 0.35, 0.18, 0.90, 0.30, 0.15, 0.22, 0.28)  # |dV| of ten nodes in one toy scenario
TOY_HIT = 5  # the node that carries the fault in the toy scenario
INPUT_GLYPH_H = 0.56


def _mix(color: str, t: float) -> str:
    """``color`` blended with white; t = 1 is the colour itself."""

    r, g, b = to_rgb(color)
    return to_hex((1 - t + t * r, 1 - t + t * g, 1 - t + t * b))


def _note(scene: _Scene, x: float, y: float, s: str, fit: _Rect, *, ha: str = "center", color: str = MUTED,
          weight: str = "normal", size: float = SIZE_NOTE) -> None:
    scene.text(x, y, s, size, color=color, ha=ha, weight=weight, fit=fit)


def _chip(scene: _Scene, rect: _Rect, s: str, color: str, fit: _Rect) -> None:
    scene.box(rect, color, "white", lw=0.8, radius=0.04)
    scene.text(rect.cx, rect.cy, s, SIZE_NOTE, fit=fit)


def _cells(scene: _Scene, x: float, y: float, n: int, w: float, h: float, color: str, *, seed: int = 0,
           horizontal: bool = False) -> None:
    """A vector drawn as ``n`` cells with varying tint."""

    for i in range(n):
        t = 0.25 + 0.75 * (((i * 5 + seed * 3) % 7) / 6)
        rect = _Rect(x + (i * w if horizontal else 0.0), y + (0.0 if horizontal else i * h), w, h)
        scene.box(rect, color, _mix(color, t), lw=0.35, radius=0.004)


def _bars(scene: _Scene, x: float, base: float, values: tuple[float, ...], w: float, gap: float, scale: float,
          color: str, hit: int | None = None) -> None:
    for i, v in enumerate(values):
        hot = i == hit
        scene.box(_Rect(x + i * (w + gap), base - v * scale, w, v * scale), DIRECT if hot else color,
                  DIRECT if hot else _mix(color, 0.45), lw=0.6, radius=0.006)


def _toy_stats() -> tuple[float, float, float]:
    """Rank, max-normalised value and z-score of the faulty toy node (the same formulas as the model)."""

    n, v = len(TOY), TOY[TOY_HIT]
    below, equal = sum(x < v for x in TOY), sum(x == v for x in TOY)
    mean = sum(TOY) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in TOY) / n)
    return (2 * below + equal) / (2 * n), v / max(TOY), (v - mean) / sd


def _g_feeder(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    cx = r.cx
    pos = [(cx, r.y + 0.07), (cx - 0.3, r.y + 0.26), (cx + 0.3, r.y + 0.26), (cx - 0.5, r.y + 0.46),
           (cx - 0.12, r.y + 0.46), (cx + 0.12, r.y + 0.46), (cx + 0.5, r.y + 0.46)]
    for a, b in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        scene.line([pos[a], pos[b]], color, lw=1.0)
    for i, (x, y) in enumerate(pos):
        scene.dot(x, y, 0.065 if i == 0 else 0.048, HEAD if i == 0 else "white", color)


def _g_channels(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    cw, ch = 0.115, 0.075
    x0, y0 = r.cx - 0.47, r.y + 0.16
    _note(scene, x0 + 2 * cw, r.y + 0.06, "fault", fit)
    _note(scene, x0 + 0.02 + 6 * cw, r.y + 0.06, "pre-fault", fit)
    for row in range(4):
        for col in range(8):
            base = PILL_EDGE if col < 4 else FRAME_EDGE
            t = 0.2 + 0.7 * (((row * 3 + col * 5) % 6) / 5)
            scene.box(_Rect(x0 + col * cw + (0.02 if col >= 4 else 0.0), y0 + row * ch, cw, ch), base, _mix(base, t),
                      lw=0.3, radius=0.004)


def _g_types(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    for idx in range(11):
        row, i = divmod(idx, 6)
        scene.dot(r.cx + (i - 2.5) * 0.17, r.y + 0.17 + row * 0.21, 0.06, OKABE[idx % 8], INK, lw=0.5)


def _g_diff(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    base = r.y + 0.46
    scene.box(_Rect(r.x + 0.1, base - 0.4, 0.2, 0.4), FRAME_EDGE, _mix(FRAME_EDGE, 0.35), lw=0.7, radius=0.01)
    scene.box(_Rect(r.x + 0.42, base - 0.16, 0.2, 0.16), color, _mix(color, 0.6), lw=0.7, radius=0.01)
    scene.line([(r.x + 0.3, base - 0.4), (r.x + 0.66, base - 0.4)], MUTED, lw=0.6, dashed=True)
    scene.arrow((r.x + 0.74, base - 0.4), (r.x + 0.74, base - 0.16), color, lw=1.0)
    _note(scene, r.x + 0.2, base + 0.09, "before", fit)
    _note(scene, r.x + 0.52, base + 0.09, "fault", fit)
    for i, s in enumerate(("change: fault − before", "size of change", "ratio, log scale")):
        _chip(scene, _Rect(r.x + 0.92, r.y + 0.03 + i * 0.19, r.w - 0.94, 0.15), s, color, fit)


def _g_contrast(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    base = r.y + 0.5
    _bars(scene, r.x + 0.02, base, TOY, 0.075, 0.03, 0.46, color, hit=TOY_HIT)
    _note(scene, r.x + 0.57, base + 0.09, "one quantity, 10 nodes", fit)
    rank, ratio, z = _toy_stats()
    top_x = r.x + 0.02 + TOY_HIT * 0.105 + 0.075
    top_y = base - TOY[TOY_HIT] * 0.46
    for i, s in enumerate((f"rank {rank:.2f}", f"vs max {ratio:.2f}", f"z-score {z:+.1f}")):
        rect = _Rect(r.x + 1.22, r.y + 0.03 + i * 0.19, r.w - 1.24, 0.15)
        _chip(scene, rect, s, DIRECT, fit)
        scene.line([(top_x, top_y), (rect.x - 0.03, rect.cy)], DIRECT, lw=0.6, dashed=True)


def _g_periodic(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    cy = r.y + 0.3
    _chip(scene, _Rect(r.x + 0.02, cy - 0.1, 0.34, 0.2), "x", color, fit)
    _note(scene, r.x + 0.02, r.y + 0.5, "one value", fit, ha="left")
    scene.arrow((r.x + 0.39, cy), (r.x + 0.63, cy), color)
    for k, freq in enumerate((1.0, 2.6, 4.5)):
        yc = r.y + 0.08 + 0.15 * k
        scene.line([(r.x + 0.68 + 1.2 * t / 40, yc - 0.05 * math.sin(2 * math.pi * freq * t / 40)) for t in range(41)],
                   color, lw=0.9)
    _note(scene, r.x + 1.28, r.y + 0.56, "waves with learned speeds", fit)
    scene.arrow((r.x + 2.0, cy), (r.x + 2.24, cy), color)
    d_embed = int(opts[0]) if opts else 8
    _cells(scene, r.x + 2.28, cy - 0.22, d_embed, 0.14, 0.055, color)
    _note(scene, r.x + 2.48, cy, f"{d_embed} numbers", fit, ha="left", color=INK)


def _g_linear(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    cy = r.y + 0.34
    _chip(scene, _Rect(r.x + 0.02, cy - 0.1, 0.34, 0.2), "x", color, fit)
    scene.arrow((r.x + 0.39, cy), (r.x + 0.63, cy), color)
    scene.line([(r.x + 0.7, cy + 0.2), (r.x + 1.9, cy - 0.2)], color, lw=1.2)
    _note(scene, r.x + 1.3, r.y + 0.62, "w · x + b, then ReLU", fit)
    scene.arrow((r.x + 2.0, cy), (r.x + 2.24, cy), color)
    d_embed = int(opts[0]) if opts else 8
    _cells(scene, r.x + 2.28, cy - 0.24, d_embed, 0.14, 0.06, color)
    _note(scene, r.x + 2.5, cy, f"{d_embed} numbers per feature", fit, ha="left")


def _g_sum(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    cy = r.y + 0.34
    strip = _Rect(r.x + 0.02, cy - 0.06, 0.8, 0.13)
    for i in range(43):
        scene.box(_Rect(strip.x + i * strip.w / 43, strip.y, strip.w / 43, strip.h), color,
                  _mix(color, 0.25 + 0.6 * ((i * 5 % 7) / 6)), lw=0.2, radius=0.002)
    _note(scene, strip.cx, strip.y - 0.09, opts[0] if opts else "", fit)
    scene.arrow((strip.right + 0.04, cy), (r.x + 1.12, cy), color)
    _note(scene, strip.right + 0.2, cy - 0.12, "W", fit, color=color, weight="bold")
    items = [("W·f", color)] + [(name, {"type": HEAD, "depth": DIRECT}[name]) for name in opts[1:]]
    x = r.x + 1.15
    for i, (label, col) in enumerate(items):
        _cells(scene, x, cy - 0.2, 6, 0.14, 0.065, col, seed=i)
        _note(scene, x + 0.07, cy + 0.26, label, fit)
        _note(scene, x + 0.33, cy, "+" if i < len(items) - 1 else "=", fit, color=INK, weight="bold", size=SIZE_BLOCK + 2)
        x += 0.52
    _cells(scene, x, cy - 0.2, 6, 0.14, 0.065, OUTPUT, seed=5)
    _note(scene, x + 0.07, cy + 0.26, "h₀", fit)


def _g_resblock(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    film = "film" in opts
    ym, top = r.y + 0.3, r.y + 0.06
    scene.text(r.x + 0.1, ym, "in", SIZE_NOTE, weight="bold", color=color, fit=fit)
    prev, x, film_rect = r.x + 0.26, r.x + 0.4, None
    for label, w in (("LayerNorm", 0.72), *((("FiLM by type", 0.78),) if film else ()), ("MLP", 0.5)):
        scene.arrow((prev, ym), (x, ym), color, lw=1.0)
        rect = _Rect(x, ym - 0.11, w, 0.22)
        scene.box(rect, color, "white", lw=0.9, radius=0.04)
        scene.text(rect.cx, ym, label, SIZE_NOTE, fit=fit)
        film_rect = rect if label.startswith("FiLM") else film_rect
        prev, x = x + w, x + w + 0.2
    plus = x + 0.05
    scene.arrow((prev, ym), (plus - 0.09, ym), color, lw=1.0)
    scene.circle(plus, ym, 0.09, color, "+")
    scene.arrow((plus + 0.09, ym), (plus + 0.3, ym), color, lw=1.0)
    scene.text(plus + 0.38, ym, "out", SIZE_NOTE, weight="bold", color=color, fit=fit)
    scene.dot(r.x + 0.3, ym, 0.02, color, color)
    scene.line([(r.x + 0.3, ym), (r.x + 0.3, top), (plus, top)], color, lw=1.0)
    scene.arrow((plus, top), (plus, ym - 0.09), color, lw=1.0)
    if film_rect is not None:
        chip = _Rect(film_rect.cx - 0.56, ym + 0.2, 1.12, 0.15)
        _chip(scene, chip, "node type sets scale and shift", HEAD, fit)
        scene.arrow((chip.cx, chip.y), (chip.cx, film_rect.bottom), HEAD, lw=0.9)


def _g_edge(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    """A piece of the feeder: one line between two nodes, described by three numbers that feed a 32-number vector."""

    cy = r.y + 0.3
    src, a, b = (r.x + 0.3, r.y + 0.1), (r.x + 0.2, r.y + 0.42), (r.x + 0.62, r.y + 0.5)
    scene.line([src, a], MUTED, lw=0.7)  # rest of the feeder, faint
    scene.line([a, b], color, lw=2.2)  # the edge being described
    scene.dot(*src, 0.05, HEAD, color)
    scene.dot(*a, 0.045, "white", color)
    scene.dot(*b, 0.045, "white", color)
    _note(scene, src[0] + 0.1, src[1], "source", fit, ha="left")
    _note(scene, a[0] - 0.1, a[1] + 0.02, "A", fit, ha="right", color=INK)
    _note(scene, b[0] + 0.1, b[1] + 0.02, "B", fit, ha="left", color=INK)
    rows = ("value differences  (8)", "rank differences  (8)", "points toward source?  (1)")
    for i, s in enumerate(rows):
        rect = _Rect(r.x + 1.0, r.y + 0.04 + i * 0.2, 1.62, 0.15)
        _chip(scene, rect, s, color, fit)
        scene.arrow((rect.right + 0.03, rect.cy), (r.x + 2.92, cy + (i - 1) * 0.08), color, lw=0.7)
    _cells(scene, r.x + 2.97, cy - 0.2, 6, 0.14, 0.065, color)
    _note(scene, r.x + 2.97, cy + 0.26, "32 numbers", fit, ha="left", color=INK)


def _g_attention(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    logits = (2.0, 1.4, 0.7, -0.2)
    alpha = [math.exp(v) / sum(math.exp(w) for w in logits) for v in logits]
    target = (r.x + 1.0, r.cy)
    for i, a in enumerate(alpha):
        src = (r.x + 0.62, r.y + 0.1 + i * 0.16)
        scene.line([(src[0] + 0.05, src[1]), (target[0] - 0.07, target[1])], color, lw=0.5 + 5.0 * a)
        scene.dot(*src, 0.05, _mix(color, 0.5), color)
        _note(scene, r.x + 0.02, src[1], f"weight {a:.2f}", fit, ha="left")
    scene.dot(*target, 0.075, HEAD, color)
    _note(scene, target[0] + 0.12, target[1] + 0.2, "weighted sum", fit, ha="left", color=INK)


def _g_context(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    base, node = r.y + 0.66, (r.x + 0.5, r.y + 0.09)
    _bars(scene, r.x + 0.06, base, TOY[:8], 0.07, 0.04, 0.42, color)
    for i, v in enumerate(TOY[:8]):
        scene.line([node, (r.x + 0.06 + i * 0.11 + 0.035, base - v * 0.42)], color, lw=0.4, dashed=True)
    scene.dot(*node, 0.06, HEAD, color)
    _note(scene, r.x + 0.95, r.y + 0.2, "average and max", fit, ha="left", color=INK)
    _note(scene, r.x + 0.95, r.y + 0.36, "over all nodes,", fit, ha="left")
    _note(scene, r.x + 0.95, r.y + 0.5, "added to each", fit, ha="left")
    _note(scene, r.x + 0.95, r.y + 0.64, "node", fit, ha="left")


def _softmax(values: list[float]) -> list[float]:
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def _g_scores(scene: _Scene, r: _Rect, color: str, opts: tuple[str, ...], fit: _Rect) -> None:
    """Ten nodes of one scenario: raw scores on the left, probabilities after softmax on the right (they sum to 1)."""

    scores = list(TOY)
    probs = _softmax([4.0 * v for v in scores])  # sharpened so the picture is readable; the real model uses the raw scores
    base = r.y + 0.42
    width, gap = 0.11, 0.04
    left_w = len(scores) * (width + gap)
    _bars(scene, r.x + 0.1, base, scores, width, gap, 0.36, color, hit=TOY_HIT)
    _note(scene, r.x + 0.1 + left_w / 2, base + 0.1, "raw score per node", fit)
    right_x = r.x + 2.3
    scene.arrow((r.x + 0.1 + left_w + 0.1, base - 0.2), (right_x - 0.1, base - 0.2), color, lw=1.2)
    _note(scene, (r.x + 0.1 + left_w + right_x) / 2, base - 0.32, "softmax", fit, color=color, weight="bold")
    _bars(scene, right_x, base, probs, width, gap, 0.7, DIRECT, hit=TOY_HIT)
    _note(scene, right_x + left_w / 2, base + 0.1, "probability (sums to 1)", fit)
    _note(scene, r.x + 0.1, base + 0.24, "Top-1 = most likely fault node;  Top-3 and Top-5 = shortlist of candidates",
          fit, ha="left", color=INK)


GLYPHS: dict[str, Callable[..., None]] = {
    "feeder": _g_feeder, "channels": _g_channels, "types": _g_types, "diff": _g_diff, "contrast": _g_contrast,
    "periodic": _g_periodic, "linear": _g_linear, "sum": _g_sum, "resblock": _g_resblock, "edge": _g_edge,
    "attention": _g_attention, "context": _g_context, "scores": _g_scores,
}
GLYPH_H = {"diff": 0.64, "contrast": 0.64, "periodic": 0.72, "linear": 0.72, "sum": 0.7, "resblock": 0.78,
           "edge": 0.66, "attention": 0.7, "context": 0.72, "scores": 0.8}


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _block_note(block: Block) -> str:
    return f"{block.params:,} parameters" if block.params else block.note


def _block_height(block: Block, width: float) -> float:
    lines = wrap(block.text, width - 0.16, SIZE_BLOCK)
    glyph = GLYPH_H.get(block.glyph, 0.0) + 0.04 if block.glyph else 0.0
    return 0.12 + glyph + len(lines) * _line_h(SIZE_BLOCK) + (_line_h(SIZE_NOTE) + 0.02 if _block_note(block) else 0.0)


def _row_metrics(row: tuple[Block, ...], width: float) -> tuple[float, float]:
    """Block width and common height of one row laid out over ``width``."""

    block_w = (width - GAP_BLOCK * (len(row) - 1)) / len(row)
    return block_w, max(_block_height(b, block_w) for b in row)


def _stage_height(stage: Stage, width: float) -> float:
    heights = [_row_metrics(row, width - 2 * PAD)[1] for row in stage.rows]
    return PAD + _line_h(SIZE_TITLE) + 0.05 + sum(heights) + GAP_ROW * (len(heights) - 1) + PAD


def _draw_block(scene: _Scene, block: Block, r: _Rect, color: str, fill: str) -> None:
    scene.box(r, color, fill, lw=0.9, radius=0.05)
    lines = wrap(block.text, r.w - 0.16, SIZE_BLOCK)
    note = _block_note(block)
    lh = _line_h(SIZE_BLOCK)
    if block.glyph:
        gh = GLYPH_H[block.glyph]
        GLYPHS[block.glyph](scene, _Rect(r.x + 0.06, r.y + 0.06, r.w - 0.12, gh), color, block.glyph_opts, r)
        y = r.y + 0.06 + gh + 0.04
    else:
        y = r.cy - (len(lines) * lh + (_line_h(SIZE_NOTE) + 0.02 if note else 0.0)) / 2
    for line in lines:
        scene.text(r.cx, y + lh / 2, line, SIZE_BLOCK, fit=r)
        y += lh
    if note:
        scene.text(r.cx, y + 0.02 + _line_h(SIZE_NOTE) / 2, note, SIZE_NOTE, color=MUTED, style="italic", fit=r)


def _draw_stage(scene: _Scene, stage: Stage, x: float, y: float, width: float) -> _Rect:
    outer = _Rect(x, y, width, _stage_height(stage, width))
    scene.box(outer, stage.color, "white", lw=1.5, dashed=stage.dashed, radius=0.08)
    scene.text(outer.cx, y + PAD + _line_h(SIZE_TITLE) / 2, stage.title, SIZE_TITLE, weight="bold", color=stage.color,
               fit=outer)
    inner_x, inner = x + PAD, width - 2 * PAD
    cursor = y + PAD + _line_h(SIZE_TITLE) + 0.05
    fill = TINT.get(stage.color, "#F5F5F5")
    joins = stage.joins or (ARROW,) * len(stage.rows)
    previous: _Rect | None = None
    for row, join in zip(stage.rows, joins):
        block_w, row_h = _row_metrics(row, inner)
        rects = [_Rect(inner_x + i * (block_w + GAP_BLOCK), cursor, block_w, row_h) for i in range(len(row))]
        for block, rect in zip(row, rects):
            _draw_block(scene, block, rect, stage.color, fill)
        for left, right in zip(rects, rects[1:]):
            if join == "+":
                scene.text((left.right + right.x) / 2, left.cy, "+", 11, weight="bold", color=stage.color)
            else:
                scene.arrow((left.right + 0.02, left.cy), (right.x - 0.02, right.cy), stage.color)
        if previous is not None:
            scene.arrow((outer.cx, previous.bottom + 0.02), (outer.cx, cursor - 0.02), stage.color)
        previous = _Rect(inner_x, cursor, inner, row_h)
        cursor += row_h + GAP_ROW
    return outer


def layout(spec: DiagramSpec) -> Figure:
    """Draw ``spec`` and return the figure (height fitted to the content)."""

    if spec.arrangement == "columns":
        return layout_columns(spec)
    scene = _Scene()
    main_x = WIDTH - 0.2 - MAIN_WIDTH if spec.bypass else (WIDTH - MAIN_WIDTH) / 2
    cx = main_x + MAIN_WIDTH / 2
    y = 0.15

    # Input frame with pills
    pill_w = (MAIN_WIDTH - 2 * 0.12 - 0.14 * (len(spec.inputs) - 1)) / len(spec.inputs)
    pill_lines = [wrap(text, pill_w - 0.14, SIZE_BLOCK, "bold") for text in spec.inputs]
    glyph_h = INPUT_GLYPH_H + 0.04 if spec.input_glyphs else 0.0
    pill_h = 0.14 + glyph_h + max(len(lines) for lines in pill_lines) * _line_h(SIZE_BLOCK)
    frame = _Rect(main_x, y, MAIN_WIDTH, PAD + _line_h(SIZE_TITLE) + 0.06 + pill_h + 0.14)
    scene.box(frame, FRAME_EDGE, FRAME_FILL, lw=1.3, radius=0.08)
    scene.text(frame.cx, frame.y + PAD + _line_h(SIZE_TITLE) / 2, spec.input_title, SIZE_TITLE, weight="bold",
               color=MUTED, fit=frame)
    pill_top = frame.y + PAD + _line_h(SIZE_TITLE) + 0.06
    lh = _line_h(SIZE_BLOCK)
    for i, lines in enumerate(pill_lines):
        pill = _Rect(main_x + 0.12 + i * (pill_w + 0.14), pill_top, pill_w, pill_h)
        scene.box(pill, PILL_EDGE, PILL_FILL, lw=1.1, radius=0.1)
        first = pill.bottom - 0.07 - len(lines) * lh if spec.input_glyphs else pill.cy - len(lines) * lh / 2
        if spec.input_glyphs:
            GLYPHS[spec.input_glyphs[i]](scene, _Rect(pill.x + 0.07, pill.y + 0.07, pill.w - 0.14, INPUT_GLYPH_H),
                                          PILL_EDGE, (), pill)
        for j, line in enumerate(lines):
            scene.text(pill.cx, first + lh * (j + 0.5), line, SIZE_BLOCK, weight="bold", fit=pill)
    y = frame.bottom
    scene.arrow((cx, y + 0.02), (cx, y + GAP_STAGE - 0.02), ENCODER)
    y += GAP_STAGE

    # Encoder container; it is inserted behind its stages once their extent is known
    side = 0.42
    stage_x, stage_w = main_x + side, MAIN_WIDTH - side - 0.14
    enc_top = y
    enc_index = len(scene.ops)
    cursor = enc_top + PAD + _line_h(SIZE_TITLE) + 0.08
    placed: list[_Rect] = []
    for index, stage in enumerate(spec.stages):
        rect = _draw_stage(scene, stage, stage_x, cursor, stage_w)
        placed.append(rect)
        if stage.side_label:
            scene.arrow((main_x + 0.3, rect.y + 0.05), (main_x + 0.3, rect.bottom - 0.05), stage.color, lw=1.6)
            scene.text(main_x + 0.14, rect.cy, stage.side_label, SIZE_NOTE + 0.5, color=stage.color, weight="bold",
                       rotation=90)
        cursor = rect.bottom
        if index < len(spec.stages) - 1:
            mid = stage_x + stage_w / 2
            scene.arrow((mid, cursor + 0.02), (mid, cursor + GAP_STAGE - 0.02), stage.color)
            cursor += GAP_STAGE
    enc = _Rect(main_x, enc_top, MAIN_WIDTH, cursor + PAD - enc_top)
    scene.box(enc, ENCODER, ENCODER_FILL, lw=1.6, radius=0.1, at=enc_index)
    scene.text(enc.cx, enc_top + PAD + _line_h(SIZE_TITLE) / 2, spec.encoder_title, SIZE_TITLE, weight="bold",
               color=ENCODER, fit=enc, at=enc_index + 1)
    y = enc.bottom
    scene.arrow((cx, y + 0.02), (cx, y + GAP_STAGE - 0.02), HEAD)
    y += GAP_STAGE

    # Head
    head = _draw_stage(scene, spec.head, main_x, y, MAIN_WIDTH)
    y = head.bottom

    # Side path: leaves a stage, runs down the left lane and joins the head through a concat node
    if spec.bypass is not None:
        bypass, source = spec.bypass, placed[spec.bypass.from_stage]
        top = source.cy - 0.3
        lane = _Rect(0.2, top, LANE_WIDTH, head.cy - 0.45 - top)
        scene.box(lane, DIRECT, TINT[DIRECT], lw=1.5, radius=0.09)
        body = wrap(bypass.detail, lane.h - 0.3, SIZE_BLOCK)
        scene.text(lane.cx - 0.2, lane.cy, bypass.title, SIZE_BLOCK + 0.5, weight="bold", color=DIRECT, rotation=90,
                   fit=lane)
        scene.text(lane.cx + 0.1, lane.cy, "\n".join([*body, f"{bypass.params:,} parameters"]), SIZE_BLOCK,
                   rotation=90, fit=lane, spacing=1.35)
        scene.arrow((source.x, source.cy), (lane.right, source.cy), DIRECT, lw=1.6)
        join_x = main_x - 0.28
        scene.arrow((lane.cx, lane.bottom), (lane.cx, head.cy), DIRECT, lw=1.6, head=False)
        scene.arrow((lane.cx, head.cy), (join_x - 0.1, head.cy), DIRECT, lw=1.6)
        scene.circle(join_x, head.cy, 0.1, DIRECT, "‖")
        scene.arrow((join_x + 0.1, head.cy), (main_x, head.cy), DIRECT, lw=1.6)
    scene.arrow((cx, y + 0.02), (cx, y + GAP_STAGE - 0.02), OUTPUT)
    y += GAP_STAGE

    # Output pill
    size_out = SIZE_BLOCK + 0.5
    out_lines = wrap(spec.output, MAIN_WIDTH - 0.3, size_out, "bold")
    out = _Rect(main_x, y, MAIN_WIDTH, 0.16 + len(out_lines) * _line_h(size_out))
    scene.box(out, OUTPUT, OUTPUT, lw=1.1, radius=0.12)
    for j, line in enumerate(out_lines):
        scene.text(out.cx, out.cy - len(out_lines) * _line_h(size_out) / 2 + _line_h(size_out) * (j + 0.5), line,
                   size_out, weight="bold", color="white", fit=out)
    y = out.bottom + 0.3

    # Caption
    for line in wrap(f"{spec.label} {spec.caption}", WIDTH - 0.4, SIZE_CAPTION):
        scene.text(0.2, y + _line_h(SIZE_CAPTION) / 2, line, SIZE_CAPTION, ha="left")
        y += _line_h(SIZE_CAPTION)
    return scene.render(y + 0.12)


COLUMN_GAP = 0.45  # between the three columns of the wide layout (the encoder frame spans the first two)


def _input_band(scene: _Scene, spec: DiagramSpec, main_x: float, y: float, main_w: float) -> _Rect:
    """The Input frame with its pills laid out across ``main_w`` (same content as the stacked layout)."""

    pill_w = (main_w - 2 * 0.12 - 0.14 * (len(spec.inputs) - 1)) / len(spec.inputs)
    pill_lines = [wrap(text, pill_w - 0.14, SIZE_BLOCK, "bold") for text in spec.inputs]
    glyph_h = INPUT_GLYPH_H + 0.04 if spec.input_glyphs else 0.0
    pill_h = 0.14 + glyph_h + max(len(lines) for lines in pill_lines) * _line_h(SIZE_BLOCK)
    frame = _Rect(main_x, y, main_w, PAD + _line_h(SIZE_TITLE) + 0.06 + pill_h + 0.14)
    scene.box(frame, FRAME_EDGE, FRAME_FILL, lw=1.3, radius=0.08)
    scene.text(frame.cx, frame.y + PAD + _line_h(SIZE_TITLE) / 2, spec.input_title, SIZE_TITLE, weight="bold",
               color=MUTED, fit=frame)
    pill_top = frame.y + PAD + _line_h(SIZE_TITLE) + 0.06
    lh = _line_h(SIZE_BLOCK)
    for i, lines in enumerate(pill_lines):
        pill = _Rect(main_x + 0.12 + i * (pill_w + 0.14), pill_top, pill_w, pill_h)
        scene.box(pill, PILL_EDGE, PILL_FILL, lw=1.1, radius=0.1)
        first = pill.bottom - 0.07 - len(lines) * lh if spec.input_glyphs else pill.cy - len(lines) * lh / 2
        if spec.input_glyphs:
            GLYPHS[spec.input_glyphs[i]](scene, _Rect(pill.x + 0.07, pill.y + 0.07, pill.w - 0.14, INPUT_GLYPH_H),
                                          PILL_EDGE, (), pill)
        for j, line in enumerate(lines):
            scene.text(pill.cx, first + lh * (j + 0.5), line, SIZE_BLOCK, weight="bold", fit=pill)
    return frame


def _stack(scene: _Scene, stages: list[Stage], x: float, side_x: float, y: float, width: float) -> list[_Rect]:
    """Stages one under another, with the arrows and side labels of the stacked layout."""

    rects: list[_Rect] = []
    cursor = y
    for index, stage in enumerate(stages):
        rect = _draw_stage(scene, stage, x, cursor, width)
        rects.append(rect)
        if stage.side_label:
            scene.arrow((side_x + 0.3, rect.y + 0.05), (side_x + 0.3, rect.bottom - 0.05), stage.color, lw=1.6)
            scene.text(side_x + 0.14, rect.cy, stage.side_label, SIZE_NOTE + 0.5, color=stage.color, weight="bold",
                       rotation=90)
        cursor = rect.bottom
        if index < len(stages) - 1:
            mid = x + width / 2
            scene.arrow((mid, cursor + 0.02), (mid, cursor + GAP_STAGE - 0.02), stage.color)
            cursor += GAP_STAGE
    return rects


def layout_columns(spec: DiagramSpec) -> Figure:
    """Wide layout: Input across the top; columns 1 and 2 form the encoder, column 3 the readout and output.

    Column 1 holds the first encoder stage, column 2 the rest of the encoder (stacked), column 3 the head and the
    output. Each column keeps the width of the stacked layout, so the glyphs keep their geometry."""

    scene = _Scene()
    side = 0.42
    stage_w = MAIN_WIDTH - side - 0.14
    col = [0.2 + i * (MAIN_WIDTH + COLUMN_GAP) for i in range(3)]
    width = col[2] + MAIN_WIDTH + 0.2
    total = width - 0.4

    inp = _input_band(scene, spec, 0.2, 0.15, total)
    y = inp.bottom
    scene.arrow((width / 2, y + 0.02), (width / 2, y + GAP_STAGE - 0.02), ENCODER)
    y += GAP_STAGE

    enc_top = y
    enc_index = len(scene.ops)
    top = enc_top + PAD + _line_h(SIZE_TITLE) + 0.08
    first = _draw_stage(scene, spec.stages[0], col[0] + side, top, stage_w)
    rest = _stack(scene, list(spec.stages[1:]), col[1] + side, col[1], top, stage_w)
    if rest:
        scene.arrow((first.right + 0.02, rest[0].cy), (rest[0].x - 0.02, rest[0].cy), spec.stages[0].color)
    last = rest[-1] if rest else first
    enc_bottom = max([first.bottom, *(r.bottom for r in rest)]) + PAD
    enc = _Rect(col[0], enc_top, 2 * MAIN_WIDTH + COLUMN_GAP, enc_bottom - enc_top)
    scene.box(enc, ENCODER, ENCODER_FILL, lw=1.6, radius=0.1, at=enc_index)
    scene.text(enc.cx, enc_top + PAD + _line_h(SIZE_TITLE) / 2, spec.encoder_title, SIZE_TITLE, weight="bold",
               color=ENCODER, fit=enc, at=enc_index + 1)

    head_h = _stage_height(spec.head, stage_w)
    head_y = last.cy - head_h / 2
    scene.arrow((last.right + 0.02, last.cy), (col[2] + side - 0.02, last.cy), HEAD)
    head = _draw_stage(scene, spec.head, col[2] + side, head_y, stage_w)

    if spec.bypass is not None:
        raise ValueError("the columns layout does not draw bypass paths")
    scene.arrow((col[2] + MAIN_WIDTH / 2, head.bottom + 0.02), (col[2] + MAIN_WIDTH / 2, head.bottom + GAP_STAGE - 0.02),
                OUTPUT)
    out_y = head.bottom + GAP_STAGE
    size_out = SIZE_BLOCK + 0.5
    out_lines = wrap(spec.output, MAIN_WIDTH - 0.3, size_out, "bold")
    out = _Rect(col[2], out_y, MAIN_WIDTH, 0.16 + len(out_lines) * _line_h(size_out))
    scene.box(out, OUTPUT, OUTPUT, lw=1.1, radius=0.12)
    for j, line in enumerate(out_lines):
        scene.text(out.cx, out.cy - len(out_lines) * _line_h(size_out) / 2 + _line_h(size_out) * (j + 0.5), line,
                   size_out, weight="bold", color="white", fit=out)

    y = max(enc.bottom, out.bottom) + 0.3
    for line in wrap(f"{spec.label} {spec.caption}", total, SIZE_CAPTION):
        scene.text(0.2, y + _line_h(SIZE_CAPTION) / 2, line, SIZE_CAPTION, ha="left")
        y += _line_h(SIZE_CAPTION)
    return scene.render(y + 0.12, width)


def plot_architecture(spec: DiagramSpec) -> Figure:
    """Figure of one model architecture. Raises if the boxes do not add up to the model's parameter count."""

    if spec.block_params() != spec.total_params:
        raise ValueError(
            f"{spec.model_id}/{spec.variant}: boxes add up to {spec.block_params():,} parameters, "
            f"the model has {spec.total_params:,}"
        )
    return layout(spec)


def text_overflows(fig: Figure, tolerance_px: float = 1.0) -> list[str]:
    """Texts whose rendered extent leaves the box they belong to (empty list = everything fits)."""

    renderer = fig.canvas.get_renderer()
    ax = fig.arch_ax  # type: ignore[attr-defined]
    problems: list[str] = []
    for artist, (x0, y0, x1, y1) in fig.arch_fits:  # type: ignore[attr-defined]
        bbox = artist.get_window_extent(renderer)
        (px0, py0), (px1, py1) = ax.transData.transform((x0, y0)), ax.transData.transform((x1, y1))
        if (bbox.x0 < px0 - tolerance_px or bbox.x1 > px1 + tolerance_px
                or bbox.y0 < py0 - tolerance_px or bbox.y1 > py1 + tolerance_px):
            problems.append(artist.get_text().replace("\n", " / "))
    return problems


# ---------------------------------------------------------------------------
# SweepGnn
# ---------------------------------------------------------------------------


def _count(model: Any, *prefixes: str) -> int:
    return sum(p.numel() for name, p in model.named_parameters() if name.startswith(prefixes))


def sweep_gnn_spec(model: Any, label: str = "Fig.") -> DiagramSpec:
    """Diagram of a built ``SweepGnn``; the layout follows typed, pool, sweeps and direct."""

    d, rank, types = model.hidden_dim, model.rank, model.n_types
    typed, pool, sweeps, direct = model.typed, model.pool, model.sweeps, model.direct
    channels = model.in_channels - 1 if typed else model.in_channels
    total = sum(p.numel() for p in model.parameters())

    if typed:
        init = Stage("Node initialisation", ENCODER, (
            (Block(f"Input projection\nLinear {channels} {ARROW} {d}", _count(model, "input_proj")),
             Block(f"Type embedding\n{types} × {d}", _count(model, "type_emb"))),
            (Block("Node state  h0 = ReLU( W x + E[type] )"),)), ("+", ARROW))
    else:
        init = Stage("Node initialisation", ENCODER, (
            (Block(f"Node state  h0 = ReLU( W [x, type code] )\nLinear {channels} {ARROW} {d}",
                   _count(model, "input_proj")),),))
    stages: list[Stage] = [init]

    def message(side: str, who: str) -> Block:
        weights = _count(model, f"{side}_message", f"{side}_v", f"{side}_u")
        if typed:
            return Block(f"Typed low-rank message\nReLU( W h + U_t V_t^T h )\nrank {rank}, t = {who} type", weights)
        return Block("Message  ReLU( W h )", weights)

    if sweeps in ("both", "up"):
        pool_text = "Max || mean pooling over the children" if pool == "maxmean" else "Mean pooling over the children"
        stages.append(Stage(
            "Backward sweep: leaves to substation", BACKWARD,
            ((message("up", "child"), Block(pool_text)),
             (Block("GRU update of the parent state", _count(model, "up_cell")),)),
            side_label="for depth D ... 1"))
    if sweeps in ("both", "down"):
        seed = "h_up" if sweeps == "both" else "h0"
        stages.append(Stage(
            "Forward sweep: substation to leaves", FORWARD,
            ((Block(f"Root seed  ReLU( W {seed}[root] )", _count(model, "root_proj")),),
             (message("down", "parent"), Block(f"GRU update, state = {seed} of the node", _count(model, "down_cell")))),
            side_label="for depth 1 ... D"))

    unused = _count(model, "down_", "root_proj") if sweeps == "up" else _count(model, "up_") if sweeps == "down" else 0
    if unused:
        stages.append(Stage("Unused in this configuration", FRAME_EDGE,
                            ((Block("Parameters that are allocated but never read", unused),),)))

    parts = {"both": "h_up || h_down", "up": "h_up", "down": "h_down"}[sweeps]
    concat = parts + (" || type embedding" if typed else "") + " || depth encoding" + (" || direct" if direct else "")
    n_parts = 2 if sweeps == "both" else 1
    readout_in = n_parts * d + (d if typed else 0) + 8 + (3 * model.direct_dim if direct else 0)
    head = Stage("Readout head", HEAD, (
        (Block(f"Concatenate  [ {concat} ]", note=f"{readout_in} features; depth encoding has no parameters"),),
        (Block(f"MLP  {readout_in} {ARROW} {d} {ARROW} 1", _count(model, "readout_hidden", "readout_out")),)), dashed=True)

    bypass = None
    if direct:
        bypass = Bypass("Direct channels (ungated)",
                        f"subtree peak, subtree mean and root-path mean of h0, each projected to {model.direct_dim} features",
                        _count(model, "peak_proj", "mean_proj", "path_proj"))

    switches = f"typed={typed}, pool={pool}, sweeps={sweeps}, direct={direct}"
    sweep_text = {
        "both": "swept once from the leaves to the substation and once back",
        "up": "swept once from the leaves to the substation",
        "down": "swept once from the substation to the leaves",
    }[sweeps]
    caption = (
        f"Architecture of SweepGnn ({switches}; hidden size {d}). The rooted feeder tree is {sweep_text}, one tree "
        f"depth per step (no message-passing rounds to tune); "
        + ("messages depend on the node type of the sender. " if typed else "messages ignore the node type. ")
        + f"A readout MLP scores every node and the scores are normalised over the feeder's nodes in the loss. "
        f"{total:,} parameters in total."
    )
    return DiagramSpec(
        model_id="sweep_gnn", variant="direct" if direct else "base", label=label, caption=caption,
        input_title="Input",
        inputs=("Rooted feeder tree\n(BFS from the source)", f"Node features\n({channels} electrical channels)",
                f"Node type\n({types} classes)"),
        encoder_title="Sweep encoder (one pass over the tree depth)", stages=tuple(stages), head=head,
        output="Per-node fault score (softmax over the feeder nodes)", bypass=bypass, total_params=total)


# ---------------------------------------------------------------------------
# ContrastGnn
# ---------------------------------------------------------------------------


def _count_regex(model: Any, pattern: str) -> int:
    import re

    rx = re.compile(pattern)
    return sum(p.numel() for name, p in model.named_parameters() if rx.match(name))


def contrast_gnn_spec(model: Any, label: str = "Fig.") -> DiagramSpec:
    """Diagram of a built ``ContrastGnn``; stages follow graph_layers, virtual_node, typed and the embedding kind."""

    from models.proposed.contrast_gnn import N_BASE, N_CONTRAST, N_FEATURES

    d, k = model.hidden_dim, model.graph_layers
    total = sum(p.numel() for p in model.parameters())
    embed = "Periodic" if model.numeric_embedding == "periodic" else "Linear"
    grouping = "within-type" if model.typed else "within-scenario"
    extras = " + ".join(part for part, on in (("type embedding", model.typed), ("depth encoding", model.use_depth)) if on)
    flags = tuple(name for name, on in (("type", model.typed), ("depth", model.use_depth)) if on)
    stages: list[Stage] = [Stage("Features that compare each node with its scenario", ENCODER, (
        (Block("Raw values and simple differences", note=f"{N_BASE} features, fixed formulas (not learned)", glyph="diff"),
         Block("Compare each node with the others in its scenario",
               note=f"{3 * N_CONTRAST} features, fixed formulas (not learned)", glyph="contrast")),
        (Block(f"Turn each feature value into a short vector", _count(model, "num_emb"),
               glyph="periodic" if model.numeric_embedding == "periodic" else "linear",
               glyph_opts=(str(model.d_embed), str(N_FEATURES))),),
        (Block("Mix into one starting node state" + (f" (+ {extras})" if extras else ""),
               _count(model, "in_proj", "type_emb", "depth_proj"), glyph="sum",
               glyph_opts=(f"{N_FEATURES} × {model.d_embed} = {N_FEATURES * model.d_embed}", *flags)),),
    ), ("+", ARROW, ARROW))]
    if model.mlp_blocks:
        stages.append(Stage("Tabular node encoder", BACKWARD, (
            (Block(f"Residual MLP block × {model.mlp_blocks}: rescale, refine, add the input back", _count(model, "blocks."),
                   glyph="resblock", glyph_opts=("film",) if model.typed else ()),),)))
    if k:
        attention = Block(f"Attention over neighbours, {model.heads} heads (uses edge features)",
                          _count_regex(model, r"layers\.\d+\.attn"), glyph="attention")
        middle = (attention, Block("Whole-scenario summary", _count_regex(model, r"layers\.\d+\.ctx"), glyph="context")) \
            if model.virtual_node else (attention,)
        stages.append(Stage(f"Relational layers (parameters summed over K = {k})", FORWARD, (
            (Block("Describe each feeder line by how its two ends differ", _count(model, "edge_mlp"), glyph="edge"),),
            middle,
            (Block("Feed-forward", _count_regex(model, r"layers\.\d+\.ffn")),),
        ), (ARROW, "+", ARROW), side_label=f"repeat K = {k} layers"))
    head = Stage("Readout head", HEAD, (
        (Block("Score every node, then turn the scores into probabilities", _count(model, "readout"), glyph="scores"),),),
        dashed=True)
    switches = (f"graph_layers={k}, mlp_blocks={model.mlp_blocks}, numeric_embedding={model.numeric_embedding}, "
                f"virtual_node={model.virtual_node}, typed={model.typed}, use_depth={model.use_depth}")
    graph_text = ("Then K attention layers let each node exchange information with its neighbours on the feeder graph "
                  "and with the whole scenario. " if k else "No graph layer is used (no-graph control). ")
    caption = (
        f"Architecture of ContrastGnn ({switches}; hidden size {d}). Each scenario has exactly one fault. The model gives "
        f"every node of the feeder a score, the scores become probabilities over the nodes (they sum to 1), and the node "
        f"with the highest probability is the predicted fault location. The small drawings show what each block does, on "
        f"toy values rather than real data. Each node is first compared with the other nodes of its scenario (rank, size "
        f"relative to the largest, z-score within {grouping} nodes), then each feature is turned into a short vector and "
        f"combined. {graph_text}{total:,} parameters in total."
    )
    return DiagramSpec(
        model_id="contrast_gnn", variant=f"k{k}", label=label, caption=caption, input_title="Input",
        inputs=("Feeder graph\n(rooted at the source)", "Node features\n(8 electrical channels)",
                f"Node type\n({model.n_types} classes)"),
        encoder_title="Contrast encoder", stages=tuple(stages), head=head,
        output="Ranked list of nodes, most likely fault first", total_params=total,
        input_glyphs=("feeder", "channels", "types"), arrangement="columns")


def peer_rerank_spec(model: Any, label: str = "Fig.") -> DiagramSpec:
    """Diagram of a built ``PeerRerank``: the ContrastGnn stages, then the shortlist and the pairwise reranker."""

    from models.proposed.peer_rerank import N_PAIR

    base = contrast_gnn_spec(model.stage1, label)
    total = sum(p.numel() for p in model.parameters())
    k, layers, heads = model.candidates, model.rerank_layers, model.layers[0].heads
    shortlist = Stage("Stage 1: score every node, keep the top K", HEAD, (
        (Block("Score every node (ContrastGnn readout)", _count(model.stage1, "readout"), glyph="scores"),),
        (Block(f"Keep the K = {k} highest-scoring nodes", note="fixed rule (top-K of the scores, not learned)"),),
    ), (ARROW, ARROW))
    rerank = Stage(f"Stage 2: compare the candidates (summed over {layers} layers)", FORWARD, (
        (Block("One token per candidate (state, score gap to the best, depth)", _count(model, "token_in")),),
        (Block(f"Candidate pairs: tree hops, common-ancestor depth, rank gaps ({N_PAIR} values)",
               _count_regex(model, r"layers\.\d+\.pair_")),),
        (Block(f"Attention between candidates, {heads} heads", _count_regex(model, r"layers\.\d+\.(norm|qkv|out)"),
               glyph="attention"),),
        (Block("Feed-forward", _count_regex(model, r"layers\.\d+\.ffn")),),
    ), (ARROW, ARROW, ARROW, ARROW), side_label=f"repeat {layers} layers")
    head = Stage("Final scores", HEAD, (
        (Block("Correction added to each candidate's score (starts at zero)", _count(model, "head_norm", "head.")),),),
        dashed=True)
    caption = (
        f"Architecture of PeerRerank (K = {k} candidates, {layers} pair-attention layers). Stage 1 is ContrastGnn: it "
        f"scores every node and keeps the K best. Stage 2 lets the K candidates attend to each other, using how far "
        f"apart they are on the feeder tree, how deep their common ancestor is, and how their within-scenario ranks "
        f"differ, and adds a correction to each candidate's score. Nodes outside the shortlist keep their stage-1 "
        f"score, so the output is still one probability per node. The correction starts at zero. {total:,} parameters."
    )
    return DiagramSpec(
        model_id="peer_rerank", variant=f"{base.variant}_k{k}_l{layers}", label=label, caption=caption,
        input_title=base.input_title, inputs=base.inputs, encoder_title=base.encoder_title,
        stages=(*base.stages, shortlist, rerank), head=head, output=base.output, total_params=total,
        input_glyphs=base.input_glyphs, arrangement=base.arrangement)


ARCH_SPECS: dict[str, Callable[..., DiagramSpec]] = {
    "sweep_gnn": sweep_gnn_spec, "contrast_gnn": contrast_gnn_spec, "peer_rerank": peer_rerank_spec,
}
