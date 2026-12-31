"""Draw the README picture of a whole network from a finished run.

    python docs/make_network_figure.py app_runs/<run folder>

Every molecule of the run is a dot and every product-precursor link a hairline. Co-reagents
(water, oxygen, hydrogen, CO, ...) are left out, because they link to almost everything and would
pull the picture into a few hubs. Links come in two weights: the link from a molecule to the one it
was proposed for carries the structure, the rest is faint texture. The dot colour is how many steps
a molecule is from the target, which sits in the middle in red. There is no text in the picture,
the caption in the README carries it.

Needs matplotlib, networkx and pandas, which the main environment has.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

W, H = 7.2, 4.6                              # inches, the width every README figure uses
SEED = 7
BLUE_INK, BLUE_FILL, RED = "#144785", "#5B84BD", "#D0656C"
TARGET_AREA = 34.0                           # pt^2, clearly the biggest dot
R_TARGET = math.sqrt(TARGET_AREA) / 2 / 72   # its radius in inches
CLEAR = 0.12                                 # free space around the target before the first molecules


def tint(colour, a=0.32):
    """A lighter version of a colour, mixed with white."""
    r, g, b = to_rgb(colour)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


DEPTH_STYLE = {1: (BLUE_INK, 6.0), 2: (BLUE_FILL, 2.4), 3: (tint(BLUE_FILL, 0.55), 1.5)}


def build(run: Path, stocks: Path):
    with open(stocks, encoding="utf-8") as fh:
        co_reagents = {r["smiles"] for r in csv.DictReader(fh) if r["role"] != "feedstock"}
    nodes = pd.read_csv(run / "nodes.csv")
    edges = pd.read_csv(run / "edges.csv")[["product smiles", "precursor smiles"]].drop_duplicates()
    depth = dict(zip(nodes["smiles"], nodes["depth"]))
    target = nodes.loc[nodes["depth"] == 0, "smiles"].iloc[0]

    G = nx.Graph()
    G.add_nodes_from(s for s in depth if s not in co_reagents)
    parent_of = {}
    for prod, pre in edges.itertuples(index=False):
        if prod in G and pre in G and prod != pre:
            G.add_edge(prod, pre)
            if depth.get(pre) == depth.get(prod, -9) + 1:      # one step closer to the target
                parent_of.setdefault(pre, prod)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    tree = {frozenset((c, p)) for c, p in parent_of.items() if c in G and p in G}
    return G, depth, target, tree


def layout(G, target, tree):
    """Force layout around the target, turned so the cloud sits as evenly around it as it can.

    The target's own links pull hardest, so it settles in the dense core, then the structural links,
    then the cross-links, which keeps the fan of each molecule together.
    """
    for a, b in G.edges():
        G[a][b]["w"] = 6.0 if target in (a, b) else (1.5 if frozenset((a, b)) in tree else 0.6)
    pos = nx.spring_layout(G, weight="w", k=1.5 / math.sqrt(G.number_of_nodes()), iterations=300, seed=SEED)
    x0, y0 = pos[target]
    points = {m: (float(p[0] - x0), float(p[1] - y0)) for m, p in pos.items()}

    def rotated(angle):
        c, s = math.cos(angle), math.sin(angle)
        return {m: (x * c - y * s, x * s + y * c) for m, (x, y) in points.items()}

    def lopsided(p):
        xs = [v[0] for v in p.values()]
        ys = [v[1] for v in p.values()]
        return abs(max(xs) + min(xs)) / (max(xs) - min(xs)) + abs(max(ys) + min(ys)) / (max(ys) - min(ys))

    best = min((i * math.pi / 90 for i in range(180)), key=lambda a: lopsided(rotated(a)))
    return rotated(best)


def draw(G, depth, target, tree, out_png: Path):
    pos = layout(G, target, tree)
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    cx, cy = W / 2, H / 2
    ex = max(abs(p[0]) for p in pos.values())
    ey = max(abs(p[1]) for p in pos.values())
    sx, sy = (W / 2 - 0.22) / ex, (H / 2 - 0.20) / ey
    s = min(sx, sy * 1.35)                   # a mild stretch uses the wide frame
    sx, sy = min(sx, s), min(sy, s)

    # open up the middle: the outer edge stays where the fit put it
    r0 = R_TARGET + CLEAR
    scaled = {m: (x * sx, y * sy) for m, (x, y) in pos.items()}
    r_max = max(math.hypot(*v) for v in scaled.values())
    xy = {}
    for m, (x, y) in scaled.items():
        r = math.hypot(x, y)
        if m != target and r > 0:
            f = (r0 + r * (1 - r0 / r_max)) / r
            x, y = x * f, y * f
        xy[m] = (cx + x, cy + y)

    texture, structure, colours = [], [], []
    for a, b in G.edges():
        segment = [xy[a], xy[b]]
        if frozenset((a, b)) in tree:
            structure.append(segment)
            d = max(depth.get(a, 3), depth.get(b, 3))
            colours.append(tint(BLUE_INK, {1: 0.85, 2: 0.60}.get(d, 0.42)))
        else:
            texture.append(segment)
    ax.add_collection(LineCollection(texture, colors=tint(BLUE_INK, 0.45), linewidths=0.18, alpha=0.35,
                                     zorder=1))
    ax.add_collection(LineCollection(structure, colors=colours, linewidths=0.32, alpha=0.9, zorder=2))

    for d in (3, 2, 1):
        molecules = [m for m in G if depth.get(m) == d]
        colour, size = DEPTH_STYLE[d]
        ax.scatter([xy[m][0] for m in molecules], [xy[m][1] for m in molecules], s=size, color=colour,
                   lw=0, zorder=3 + (3 - d))
    ax.scatter([cx], [cy], s=TARGET_AREA, color=RED, lw=0, zorder=10)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path, help="a finished run folder, with nodes.csv and edges.csv")
    ap.add_argument("--stocks", type=Path, default=REPO / "stocks" / "bought.csv")
    ap.add_argument("--out", type=Path, default=HERE / "img" / "network.png")
    args = ap.parse_args()
    G, depth, target, tree = build(args.run, args.stocks)
    print(f"{G.number_of_nodes():,} molecules, {G.number_of_edges():,} links, {len(tree):,} structural")
    draw(G, depth, target, tree, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
