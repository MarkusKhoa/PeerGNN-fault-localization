"""Render the publication figure for the three-expert PeerGNN architecture."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.path import Path as DrawingPath
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


WIDTH_MM, HEIGHT_MM = 178, 160
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "reports" / "peer_architecture_review" / "peer_fusion_paper"
)
INK = "#192938"
MUTED = "#3C5161"
LINE = "#647683"
BLUE, SKY, PALE_BLUE = "#286589", "#A8CEE2", "#EEF6FB"
TEAL, MINT, PALE_TEAL = "#356957", "#AFCEB8", "#EFF6F0"
OCHRE, GOLD, PALE_GOLD = "#925521", "#EDC48E", "#FCF2E6"
PLUM, LILAC, PALE_PLUM = "#644B79", "#CCB8DD", "#F4EFF8"
GRAY, PAPER = "#D7DFE5", "#F7F9FB"


def label(ax, x, y, text, *, size=7.2, weight="normal", color=INK, align="left"):
    ax.text(x, y, text, fontsize=size, fontweight=weight, color=color,
            ha=align, va="center", linespacing=1.14, zorder=8)


def box(ax, x, y, w, h, *, fill="white", edge="none", dashed=False,
        corner=1.15, order=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={corner}",
        facecolor=fill, edgecolor=edge, linewidth=.72,
        linestyle=(0, (3.6, 2.3)) if dashed else "solid", zorder=order,
    ))


def wire(ax, *points, color=INK, dashed=False, arrow=True, width=.82, scale=7):
    style = (0, (3, 2.1)) if dashed else "solid"
    if arrow:
        ax.add_patch(FancyArrowPatch(
            path=DrawingPath(points), arrowstyle="-|>", mutation_scale=scale,
            linewidth=width, linestyle=style, color=color, zorder=5,
        ))
    else:
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, lw=width, ls=style, zorder=5)


def circle(ax, x, y, radius, *, fill="white", edge=INK, width=.75, order=6):
    ax.add_patch(Circle((x, y), radius, facecolor=fill,
                        edgecolor=edge, linewidth=width, zorder=order))


def joint(ax, x, y):
    circle(ax, x, y, .4, fill=INK, edge="none")


def operator(ax, x, y, symbol, *, radius=2, edge=INK):
    circle(ax, x, y, radius, edge=edge)
    label(ax, x, y, symbol, size=8.4, weight="bold", color=edge, align="center")


def heading(ax, x, y, letter, title, *, color=INK):
    label(ax, x, y, f"({letter})", size=9.4, weight="bold", color=color)
    label(ax, x + 7.4, y, title, size=9.4, weight="bold", color=color)


def prism(ax, x, y, w, h, color, outline, *, depth=1.2):
    """Draw a shallow axonometric block with a readable front face."""
    red, green, blue = to_rgb(color)
    light = tuple(.72 * channel + .28 for channel in (red, green, blue))
    shade = tuple(.81 * channel for channel in (red, green, blue))
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    cap = [(x, y), (x + depth, y - depth), (x + w + depth, y - depth), (x + w, y)]
    side = [(x + w, y), (x + w + depth, y - depth), (x + w + depth, y + h - depth),
            (x + w, y + h)]
    for polygon, face in [(cap, light), (side, shade), (front, color)]:
        ax.add_patch(Polygon(polygon, facecolor=face, edgecolor=outline, linewidth=.48,
                             joinstyle="miter", zorder=4))


def tensor(ax, x, y, groups, *, rows=4, cell=1.6, outline=BLUE):
    """Use grouped columns to show the kinds of values in a schematic tensor."""
    columns = [color for count, color in groups for _ in range(count)]
    depth = min(1.8, 1.1 * cell)
    prism(ax, x, y, cell * len(columns), cell * rows, columns[-1], outline, depth=depth)
    for col, color in enumerate(columns):
        for row in range(rows):
            ax.add_patch(Rectangle(
                (x + col * cell, y + row * cell), cell, cell,
                facecolor=color, edgecolor="white", linewidth=.36, zorder=4.2,
            ))
    ax.add_patch(Rectangle((x, y), cell * len(columns), cell * rows,
                           fill=False, edgecolor=outline, linewidth=.52, zorder=4.3))


def feeder(ax, x, y, *, scale=1):
    points = [(x + dx * scale, y + dy * scale)
              for dx, dy in [(0, 0), (4.5, 0), (9, -3.1), (9, 3.1), (13.8, -3.1), (13.8, 3.1)]]
    for src, dst in [(0, 1), (1, 2), (1, 3), (2, 4), (3, 5)]:
        wire(ax, points[src], points[dst], color=BLUE, arrow=False, width=.75)
    ax.add_patch(Rectangle((x - .8, y - .8), 1.6, 1.6,
                           facecolor=BLUE, edgecolor="none", zorder=6))
    for dx, dy in points[1:]:
        circle(ax, dx, dy, .75, edge=BLUE)


def embedding(ax, x, y, *, periodic, augmented=False):
    wire(ax, (x, y), (x + 5.3, y), color=LINE, arrow=False, width=.38)
    if periodic:
        path = DrawingPath(
            [(x, y), (x + .91, y - 2.35), (x + 1.7, y - 2.35), (x + 2.65, y),
             (x + 3.56, y + 2.35), (x + 4.4, y + 2.35), (x + 5.3, y)],
            [DrawingPath.MOVETO] + [DrawingPath.CURVE4] * 6,
        )
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-", linewidth=.95,
                                     color=TEAL, zorder=6))
    else:
        wire(ax, (x + .18, y + 1.62), (x + 5.12, y - 1.62), color=TEAL, arrow=False)

    if augmented:
        # Schematic perturbations illustrate the training data around the shared curve.
        for dx, dy in [(.6, .89), (1.39, -2.93), (2.56, 1.11), (3.85, 2.94), (4.97, -.89)]:
            circle(ax, x + dx, y + dy, .31, fill=OCHRE, edge="white", width=.22, order=7)


def draw_overview(ax):
    heading(ax, 3, 5.25, "a", "Noise-adaptive PeerGNN fusion")
    box(ax, 2, 10, 26, 38.3, fill=PALE_BLUE)
    box(ax, 30, 10, 36.5, 38.3, fill=PALE_GOLD)
    box(ax, 68.5, 10, 53.5, 38.3, fill=PALE_TEAL, edge=TEAL, dashed=True)
    box(ax, 124, 10, 52, 38.3, fill=PALE_PLUM)
    label(ax, 15, 13.9, "Feeder event", weight="bold", color=BLUE, align="center")
    label(ax, 48.25, 13.9, "Snapshot restoration", weight="bold", color=OCHRE, align="center")
    label(ax, 95.25, 13.9, "PeerGNN experts (b)", weight="bold", color=TEAL, align="center")
    label(ax, 139.5, 13.9, "Logit fusion", weight="bold", color=PLUM, align="center")
    label(ax, 165.8, 13.9, "Fault ranking", weight="bold", color=PLUM, align="center")

    feeder(ax, 7.3, 21.8)
    label(ax, 24.2, 21.8, r"$G$", color=BLUE, align="center")
    wire(ax, (26, 21.8), (27.2, 21.8), (27.2, 8.9), (71.5, 8.9), (71.5, 19.65),
         color=BLUE, width=.66, scale=5.5)
    tensor(ax, 7.3, 30.5, [(4, SKY), (4, MINT), (1, GOLD)], rows=4, cell=1.6)
    label(ax, 15, 42.2, "Voltage, current\nand device type", size=7.1, color=BLUE, align="center")
    wire(ax, (22.8, 33.4), (29, 33.4), (29, 29), (33.1, 29))

    diamond = [(33.2, 29), (36.6, 25.6), (40, 29), (36.6, 32.4)]
    ax.add_patch(Polygon(diamond, facecolor="white", edgecolor=OCHRE, linewidth=.82, zorder=4))
    label(ax, 36.6, 29, "?", size=8, weight="bold", color=OCHRE, align="center")
    label(ax, 48.25, 44.65, "Estimable noise tail?", size=7, color=OCHRE, align="center")
    box(ax, 43.3, 17.6, 18.6, 9.2, fill="white", edge=OCHRE, order=3)
    label(ax, 52.6, 22.2, "Denoise by\ndevice type", size=7.1, align="center")
    box(ax, 43.3, 32, 18.6, 7.8, fill="white", edge=LINE, order=3)
    label(ax, 52.6, 35.9, "Keep raw", size=7, align="center")
    wire(ax, (36.6, 25.6), (36.6, 22.2), (43.3, 22.2), color=OCHRE)
    wire(ax, (38.7, 30.4), (41, 30.4), (41, 35.9), (43.3, 35.9), color=MUTED)
    label(ax, 39.8, 19.7, "yes", size=6.8, color=OCHRE, align="center")
    label(ax, 37.7, 34.75, "no", size=6.8, color=MUTED, align="center")
    wire(ax, (61.9, 22.2), (64.1, 22.2), (64.1, 35.9), (61.9, 35.9), arrow=False)
    wire(ax, (64.1, 29), (71.5, 29), arrow=False)
    joint(ax, 64.1, 29)
    wire(ax, (71.5, 20), (71.5, 38), arrow=False)

    experts = [
        (20, "Linear adjusted", "Sobol type-z · no tail", r"$\ell_{\mathrm{L}}$", False, False),
        (29, "Periodic clean", "Clean-only training", r"$\ell_{\mathrm{C}}$", True, False),
        (38, "Periodic Gaussian", "Noise-augmented fit", r"$\ell_{\mathrm{G}}$", True, True),
    ]
    for y, name, detail, logit, periodic, augmented in experts:
        wire(ax, (71.5, y), (75, y))
        box(ax, 75, y - 3.95, 35, 7.9, fill="white", edge=TEAL, order=3)
        embedding(ax, 77, y, periodic=periodic, augmented=augmented)
        label(ax, 83.7, y - 1.35, name, size=7, weight="bold", color=TEAL)
        label(ax, 83.7, y + 1.7, detail, size=6.7, color=OCHRE if augmented else MUTED)
        wire(ax, (110, y), (112.2, y), scale=5)
        tensor(ax, 113, y - 2.15, [(1, LILAC)], rows=3, cell=1.22, outline=PLUM)
        label(ax, 117.6, y - 2, logit, size=7.4, color=PLUM)
        wire(ax, (115.7, y), (125.5, y), (135.8, 29 + (y - 29) * .34), color=PLUM)
    joint(ax, 71.5, 29)

    operator(ax, 139.2, 29, r"$\Sigma$", radius=3.35, edge=PLUM)
    label(ax, 139.2, 41.85, "Weighted mean\nof node logits", size=7.15, color=PLUM, align="center")
    wire(ax, (142.55, 29), (154.9, 29), color=PLUM)
    for index, length in enumerate((11.7, 8.4, 5.2), start=1):
        y = 24.5 + (index - 1) * 3.5
        label(ax, 157.5, y + .53, str(index), size=6.8, color=PLUM)
        ax.add_patch(Rectangle((161, y), length, 1.06,
                               facecolor=PLUM if index == 1 else LILAC, zorder=4))
    label(ax, 165.4, 41.85, "Most likely\nfault locations", size=7.15, color=PLUM, align="center")
    box(ax, 34.5, 51.2, 96, 8.4, fill=PALE_GOLD, edge=OCHRE, order=2)
    label(ax, 38, 55.4, "Noise estimate", weight="bold", color=OCHRE)
    label(ax, 61, 55.4, "Raw measurement tails set expert weights", size=7.2, color=OCHRE)
    wire(ax, (26, 33.4), (26, 55.4), (34.5, 55.4), color=OCHRE, dashed=True)
    wire(ax, (130.5, 55.4), (152.3, 55.4), (152.3, 34.4), (141.8, 31.15),
         color=OCHRE, dashed=True)
    joint(ax, 26, 33.4)


def feature_row(ax, x, y, width, count, name, fill):
    box(ax, x, y - 2.6, width, 5.2, fill="white", edge=GRAY, corner=.65)
    box(ax, x, y - 2.6, 5.5, 5.2, fill=fill, corner=.65, order=2)
    label(ax, x + 2.75, y, str(count), size=7.05, weight="bold", align="center")
    label(ax, x + 6.7, y, name, size=6.85)


def draw_backbone(ax):
    box(ax, 2, 65.7, 68, 86.6, fill=PAPER, edge=TEAL, dashed=True)
    heading(ax, 5, 70.55, "b", "PeerGNN expert backbone", color=TEAL)
    label(ax, 20.8, 77.25, "43 features per node", weight="bold", color=BLUE, align="center")
    label(ax, 53, 77.25, "17 edge features", weight="bold", color=BLUE, align="center")

    node_groups = [
        (19, "Base features", GRAY, 5),
        (8, "Scenario midranks", SKY, 2),
        (8, "Max-scaled values", MINT, 2),
        (8, "z-scores by type", GOLD, 2),
    ]
    tensor(ax, 11.85, 82.85, [(columns, fill) for _, _, fill, columns in node_groups],
           rows=4, cell=1.45)
    for row, (count, name, fill, _) in enumerate(node_groups):
        feature_row(ax, 5.55, 92 + row * 5.75, 30.8, count, name, fill)

    circle(ax, 45.6, 85.5, 1.18, edge=BLUE)
    circle(ax, 60.3, 85.5, 1.18, fill=SKY, edge=BLUE)
    label(ax, 42.2, 85.5, r"$j$", size=7.25, color=BLUE, align="center")
    label(ax, 63.6, 85.5, r"$i$", size=7.25, color=BLUE, align="center")
    wire(ax, (47.05, 85.5), (58.9, 85.5), color=BLUE)
    edge_groups = [
        (97.75, 8, "Contrast gaps", MINT),
        (103.5, 8, "Midrank gaps", SKY),
        (109.25, 1, "Source direction", GOLD),
    ]
    for y, count, name, fill in edge_groups:
        feature_row(ax, 38.65, y, 28.7, count, name, fill)

    wire(ax, (20.2, 111.85), (20.2, 116))
    wire(ax, (52.5, 111.85), (52.5, 116))
    prism(ax, 6.9, 116, 26.6, 6.35, MINT, TEAL)
    label(ax, 20.2, 119.175, "Node embedding", weight="bold", size=7.1, align="center")
    prism(ax, 40.4, 116, 24.2, 6.35, SKY, BLUE)
    label(ax, 52.5, 119.175, "Edge projection", weight="bold", size=7.1, align="center")

    wire(ax, (20.2, 122.35), (20.2, 125.9))
    prism(ax, 6.9, 125.9, 26.6, 6.1, MINT, TEAL)
    label(ax, 20.2, 128.95, "FiLM modulation", size=7.1, weight="bold", align="center")
    label(ax, 20.2, 134.55, "Scale and shift by type", size=7, align="center")
    wire(ax, (20.2, 136.65), (20.2, 140.4))

    wire(ax, (52.5, 122.35), (52.5, 126.35), scale=5.5)
    tensor(ax, 46.9, 127, [(7, SKY)], rows=1, cell=1.36)
    label(ax, 60, 127.7, r"$e_{ji}$", color=BLUE, align="center")
    wire(ax, (51.65, 129.1), (51.65, 137.3), (32.9, 137.3), (28.9, 140.4))

    box(ax, 6.9, 140.4, 36, 8.5, fill=PALE_BLUE, edge=BLUE, order=3)
    label(ax, 24.9, 144.65, "Relational layers (c)", weight="bold", color=BLUE, align="center")
    wire(ax, (42.9, 144.65), (46.8, 144.65))
    box(ax, 46.8, 140.4, 20, 8.5, fill=PALE_PLUM, edge=PLUM, order=3)
    label(ax, 56.8, 144.65, "Readout", size=7.15, weight="bold", color=PLUM, align="center")


def draw_relational_layer(ax):
    box(ax, 73, 65.7, 103, 86.6, fill=PAPER, edge=BLUE, dashed=True)
    heading(ax, 76, 70.55, "c", "One relational layer", color=BLUE)
    box(ax, 74.8, 79.3, 48.1, 58.3, fill=PALE_BLUE)
    box(ax, 123.8, 79.3, 26.9, 58.3, fill=PALE_PLUM)
    box(ax, 151.7, 79.3, 22.5, 58.3, fill=PALE_TEAL)
    label(ax, 98.9, 82.45, "Edge-conditioned attention", weight="bold", color=BLUE, align="center")
    label(ax, 137.25, 82.45, "Feeder context", weight="bold", color=PLUM, align="center")
    label(ax, 162.95, 82.45, "Feed-forward", weight="bold", color=TEAL, align="center")

    # The normalized node states and edge embedding feed two distinct projections.
    box(ax, 78.5, 85.5, 41.9, 5.65, fill="white", edge=BLUE, order=3)
    box(ax, 85.25, 86.45, 6.25, 3.7, fill=PALE_BLUE, edge=BLUE, order=4)
    label(ax, 88.375, 88.3, "LN", size=6.9, color=BLUE, align="center")
    label(ax, 94, 88.3, r"Node states $z$", size=7.2, color=BLUE)
    wire(ax, (75.9, 140.8), (75.9, 88.3), (78.5, 88.3), scale=5.5)
    wire(ax, (80, 91.15), (80, 94.6), (77, 94.6), (77, 108.05), (78.35, 108.05),
         color=BLUE, scale=5.5)
    wire(ax, (118.65, 91.15), (118.65, 94.6), (122.15, 94.6), (122.15, 108.05), (120.85, 108.05),
         color=BLUE, scale=5.5)

    box(ax, 93.1, 92.65, 12.65, 4.95, fill="white", edge=OCHRE, order=3)
    label(ax, 99.425, 95.1, r"Edge $e_{ji}$", size=7.1, color=OCHRE, align="center")
    wire(ax, (99.425, 97.6), (99.425, 99.55), arrow=False, color=OCHRE)
    wire(ax, (99.425, 99.55), (87.35, 99.55), (87.35, 102.15), color=OCHRE, scale=5.5)
    wire(ax, (99.425, 99.55), (109.1, 99.55), (109.1, 102.15), color=OCHRE, scale=5.5)

    box(ax, 78.35, 102.15, 18, 12.4, fill="white", edge=BLUE, order=3)
    label(ax, 87.35, 104.85, r"Score $s_{ji}$", size=7, weight="bold", color=BLUE, align="center")
    label(ax, 87.35, 108.35, r"$+\,W_e e_{ji}$", size=7.35, color=BLUE, align="center")
    label(ax, 87.35, 111.85, r"$\mathrm{softmax}_j$", size=7.1, color=BLUE, align="center")

    box(ax, 97.15, 102.15, 23.7, 12.4, fill="white", edge=BLUE, order=3)
    label(ax, 109, 104.85, "Message", size=7, weight="bold", color=BLUE, align="center")
    label(ax, 109, 109.8, r"$m_{ji}\!=\!W_m z_j+W_{me}e_{ji}$", size=7, color=BLUE, align="center")

    # Each head multiplies the message by its weight and sums incoming contributions.
    operator(ax, 99.425, 121.8, r"$\times$", radius=1.66, edge=BLUE)
    wire(ax, (87.35, 114.55), (87.35, 120), (98.07, 120.86), color=BLUE, scale=5.5)
    wire(ax, (109.1, 114.55), (109.1, 120), (100.78, 120.86), color=BLUE, scale=5.5)
    label(ax, 91.4, 117.65, r"$\alpha_{ji}$", size=7.3, color=BLUE)
    label(ax, 111.15, 117.65, r"$m_{ji}$", size=7.3, color=BLUE)
    wire(ax, (99.425, 123.46), (99.425, 125.6), color=BLUE, scale=5.5)
    box(ax, 85, 125.6, 20.7, 6.7, fill="white", edge=BLUE, order=3)
    label(ax, 95.35, 129, r"$\sum_j\alpha_{ji}m_{ji}$", size=7.6, color=BLUE, align="center")
    wire(ax, (105.7, 129), (107.9, 129), color=BLUE, scale=4.5)
    operator(ax, 109.25, 129, r"$\Vert$", radius=1.35, edge=BLUE)
    wire(ax, (110.6, 129), (113.4, 129), color=BLUE, scale=4.5)
    box(ax, 113.4, 126.55, 7.8, 4.9, fill="white", edge=BLUE, order=3)
    label(ax, 117.3, 129, r"$W_o$", size=7.0, color=BLUE, align="center")
    wire(ax, (117.3, 131.45), (117.3, 138.8), color=BLUE)

    # Pool along the node axis, project the concatenated statistics and broadcast.
    label(ax, 137.25, 87, "Pool per channel", size=7, color=PLUM, align="center")
    tensor(ax, 125.65, 92.4, [(4, LILAC)], rows=4, cell=1.46, outline=PLUM)
    label(ax, 135.3, 95.05, "All nodes", size=7, color=PLUM)
    box(ax, 124.85, 120.3, 6.5, 5, fill="white", edge=PLUM, order=3)
    label(ax, 128.1, 122.8, "LN", size=7, color=PLUM, align="center")
    wire(ax, (128.1, 140.8), (128.1, 125.3))
    wire(ax, (128.1, 120.3), (128.1, 98.6), color=PLUM)
    wire(ax, (132.7, 95.45), (133.9, 95.45), (133.9, 110.85), arrow=False, color=PLUM)
    for y, name in [(102.45, "Mean"), (110.85, "Max")]:
        box(ax, 135.4, y - 2.4, 8.4, 4.8, fill="white", edge=PLUM, order=3)
        label(ax, 139.6, y, name, size=6.85, color=PLUM, align="center")
        wire(ax, (133.9, y), (135.4, y), color=PLUM, scale=4.5)
        wire(ax, (143.8, y), (144.95, y), (146.1, 106.65 + (y - 106.65) * .32),
             color=PLUM, scale=4.5)
    operator(ax, 147.1, 106.65, r"$\Vert$", radius=1.55, edge=PLUM)
    wire(ax, (147.1, 108.2), (147.1, 116.45), color=PLUM)
    prism(ax, 141.6, 116.45, 7.5, 4.7, LILAC, PLUM, depth=.65)
    label(ax, 145.35, 118.8, "Proj.", size=6.8, color=PLUM, align="center")
    wire(ax, (145.35, 121.15), (145.35, 129.1), (147.7, 129.1), (147.7, 138.8), color=PLUM)
    label(ax, 142.4, 128.65, r"$g$", color=PLUM, align="center")
    label(ax, 137.1, 146.75, r"Add $g$ to each node", size=7.0, color=PLUM, align="center")

    # The final residual branch updates each node independently.
    label(ax, 162.95, 87, "Node-wise update", size=7, color=TEAL, align="center")
    box(ax, 154, 107.4, 6.3, 5.2, fill="white", edge=TEAL, order=3)
    label(ax, 157.15, 110, "LN", size=7.0, color=TEAL, align="center")
    wire(ax, (157.15, 140.8), (157.15, 112.6))
    prism(ax, 163.4, 106.8, 7.5, 6.4, MINT, TEAL, depth=.75)
    label(ax, 167.15, 110, "FFN", size=6.85, weight="bold", color=TEAL, align="center")
    wire(ax, (160.3, 110), (163.4, 110), color=TEAL, scale=5.25)
    wire(ax, (171.65, 110), (172.1, 110), (172.1, 138.8), color=TEAL)

    for start, end in [(74.8, 115.3), (119.3, 145.7), (149.7, 170.1), (174.1, 175.2)]:
        wire(ax, (start, 140.8), (end, 140.8), scale=5.75)
    for xpos in (75.9, 128.1, 157.15):
        joint(ax, xpos, 140.8)
    for xpos, color in [(117.3, BLUE), (147.7, PLUM), (172.1, TEAL)]:
        operator(ax, xpos, 140.8, "+", edge=color)
    for xpos, state in [(76.6, "H"), (121.7, "U"), (152.25, "V"), (172.6, "H'")]:
        label(ax, xpos, 145.55, f"${state}$", size=7.5, align="center")


def draw_legend(ax):
    y = 156.2
    tensor(ax, 3, y - 1, [(4, SKY)], rows=2, cell=1.14)
    label(ax, 10.2, y, "Tensor", size=7.1)
    prism(ax, 29, y - 1.5, 5.7, 3.1, MINT, TEAL, depth=.74)
    label(ax, 37.4, y, "Learned transform", size=7.1)
    wire(ax, (69.7, y), (78, y), color=OCHRE, dashed=True)
    label(ax, 81, y, "Noise weights", size=7.1)
    operator(ax, 109.7, y, "+", radius=1.59)
    label(ax, 114, y, "Residual addition", size=7.1)
    operator(ax, 145.5, y, r"$\Vert$", radius=1.59)
    label(ax, 149.5, y, "Concatenate", size=7.1)


def make_figure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "peer-fusion-architecture",
    })
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH_MM), ylim=(HEIGHT_MM, 0))
    ax.set_axis_off()
    draw_overview(ax)
    draw_backbone(ax)
    draw_relational_layer(ax)
    draw_legend(ax)
    return fig


def save_figure(figure, stem, title, description):
    figure.savefig(stem.with_suffix(".pdf"), metadata={"Title": title, "CreationDate": None})
    figure.savefig(stem.with_suffix(".svg"), metadata={
        "Title": title,
        "Description": description,
        "Date": None,
    })
    figure.savefig(stem.with_suffix(".png"), dpi=600, metadata={"Title": title})
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="Figure output directory.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    save_figure(
        make_figure(),
        args.out / "peergnn_fusion_architecture",
        "Noise-adaptive PeerGNN fusion architecture",
        "Three experts fuse node logits according to measurement noise. Four node feature groups and "
        "three directed edge feature groups feed a backbone with FiLM, edge-conditioned attention and "
        "feeder-wide mean and max pooling.",
    )


if __name__ == "__main__":
    main()

