"""Draw docs/img/pipeline.png, the diagram of one round of a run.

    python docs/make_figures.py

Needs matplotlib. The figure holds no data from any run.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "img")

INK, GREY, LIGHT = "#1A1A1A", "#6E6E6E", "#BFBFBF"
NAVY, BLUE, ROSE, SEA = "#2E3B46", "#3F6184", "#8C4A52", "#5E7F75"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 9, "text.color": INK,
})


def canvas(w, h, xlim, ylim):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=8.5, color=INK, weight="normal", ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)


def arrow(ax, x0, y0, x1, y1, color=LIGHT, lw=1.3, z=2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9))


def save(fig, name):
    fig.savefig(os.path.join(IMG, name + ".png"), dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join("docs", "img", name + ".png"))


def fig_pipeline():
    """One round of a run: propose, score, fix, check, repair, join."""
    y = 0.35
    fig, ax = canvas(6.6, 2.9, (-0.6, 8.9), (-2.0, 2.6))

    ax.add_patch(Circle((0, y), 0.32, fc=ROSE, ec=ROSE, zorder=4))
    text(ax, 0, y - 0.62, "Target", weight="bold")

    colours = [NAVY, SEA, BLUE, BLUE, BLUE, BLUE]
    i = 0
    for yy in (y + 0.2, y - 0.2):
        for xx in (1.35, 1.75, 2.15):
            ax.add_patch(Circle((xx, yy), 0.14, fc=colours[i], ec=colours[i], lw=1.2, zorder=4))
            i += 1
    text(ax, 1.75, y - 0.62, "Propose", weight="bold")
    text(ax, 1.75, y - 0.9, "six generators", size=7.5, color=GREY)

    ax.plot([2.95, 2.95], [y - 0.55, y + 0.55], color=INK, lw=4, solid_capstyle="butt", zorder=4)
    text(ax, 2.95, y - 0.78, "blind", size=7.5, weight="bold")

    ax.add_patch(Circle((3.95, y), 0.48, fc=NAVY, ec=NAVY, lw=1.2, zorder=4))
    text(ax, 3.95, y - 0.78, "Debate", weight="bold")
    text(ax, 3.95, y - 1.06, "every line gets a score $p$", size=7.5, color=GREY)

    def square(x, size):
        ax.add_patch(FancyBboxPatch((x - size / 2, y - size / 2), size, size,
                                    boxstyle="round,pad=0,rounding_size=%f" % (size * 0.12),
                                    fc="white", ec=NAVY, lw=1.3, zorder=4))

    square(5.95, 0.62)
    text(ax, 5.95, y - 0.62, "Check", weight="bold")
    text(ax, 5.95, y - 0.9, "plain code, no LLM", size=7.5, color=GREY)

    square(7.75, 0.62)
    text(ax, 7.75, y - 0.62, "Join", weight="bold")
    text(ax, 7.75, y - 0.9, "the network grows", size=7.5, color=GREY)

    for x0, x1 in ((0.36, 1.15), (2.35, 2.85), (3.05, 3.43), (4.47, 5.6), (6.3, 7.4)):
        arrow(ax, x0, y, x1, y)

    def loop(x_from, x_to, top, caption):
        ax.plot([x_from, x_from, x_to], [y + (0.5 if x_from == 3.95 else 0.35), top, top],
                color=NAVY, lw=1.3, zorder=2)
        arrow(ax, x_to, top, x_to, y + 0.38, color=NAVY)
        t = text(ax, (x_from + x_to) / 2, top + 0.18, caption, size=7.5, color=NAVY, weight="bold")
        t.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])

    loop(3.95, 1.43, 1.35, "Fix: a low score goes back to the LLM, up to 10 rounds")
    loop(5.95, 1.27, 2.0, "Repair: a failed check goes back to the LLM, up to 10 rounds")

    ax.plot([7.75, 7.75, 0.0, 0.0], [y - 1.12, -1.6, -1.6, y - 0.85], color=LIGHT, lw=1.3, zorder=1)
    arrow(ax, 0, -1.35, 0, y - 0.82, color=LIGHT)
    text(ax, 3.9, -1.8, "next round: the most promising open molecules", size=7.5, color=GREY)
    save(fig, "pipeline")


if __name__ == "__main__":
    os.makedirs(IMG, exist_ok=True)
    fig_pipeline()
