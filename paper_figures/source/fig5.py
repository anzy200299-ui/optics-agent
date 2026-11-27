"""Functional sample accuracy versus design coverage on PICBench.

Publication style: exact, unjittered data coordinates, equal axis scales,
and a right-hand key instead of leader-line annotations. GLM-5.3 and
Qwen3.6-27B are emphasized because the ranking flips between the two axes.
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from style import BLUE, CORAL, GRAY, MUTED, NAVY, TEAL, WHITE, save, setup

W, H = 6.9, 3.35
# name, functional Pass@1, functional Pass@5, fill, emphasized
MODELS = (
    ("Qwen3.5-9B", 0.83, 4.17, CORAL, False),
    ("DeepSeek-V4-Pro", 31.67, 62.50, TEAL, False),
    ("Qwen3.6-27B", 30.83, 70.83, BLUE, True),
    ("GLM-5.3", 39.17, 54.17, CORAL, True),
    ("DeepSeek-V4.1-Flash", 30.00, 58.33, WHITE, False),
)
# Right-hand key rows, in figure coordinates (y from top of the key block).
KEY_Y = (0.78, 0.665, 0.55, 0.435, 0.32)


def build() -> None:
    fig = plt.figure(figsize=(W, H), dpi=140)
    ax = fig.add_axes([0.085, 0.16, 0.475, 0.80])

    # The equal-rate reference is explained in the caption, not on the plot.
    ax.plot([0, 78], [0, 78], color=GRAY, ls=(0, (4, 4)), lw=1, zorder=1)

    for name, p1, p5, fill, emph in MODELS:
        ax.scatter(p1, p5, s=96 if emph else 74,
                   marker="o" if fill != WHITE else "D",
                   facecolor=fill, edgecolor=NAVY,
                   linewidth=1.0 if emph else 0.8, zorder=5)

    ax.set_xlim(-3, 80)
    ax.set_ylim(-3, 82)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.tick_params(labelsize=8, length=3)
    ax.grid(color=GRAY, alpha=0.28, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(GRAY)
    ax.set_xlabel("Functional Pass@1 (% of samples)", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Functional Pass@5 (% of designs)", fontsize=9.5, labelpad=6)

    # Right-hand key: one swatch + name + both rates per model.
    for (name, p1, p5, fill, emph), fy in zip(MODELS, KEY_Y):
        marker = "D" if fill == WHITE else "o"
        mfc = fill if fill != WHITE else WHITE
        fig.add_artist(plt.Line2D(
            [0.585], [fy], transform=fig.transFigure, marker=marker,
            markersize=8 if emph else 7, linestyle="none",
            markerfacecolor=mfc, markeredgecolor=NAVY,
            markeredgewidth=1.0 if emph else 0.8, clip_on=False))
        fig.text(0.615, fy + 0.028, name, fontsize=8.8, color=NAVY,
                 fontweight="bold" if emph else "normal", va="center")
        fig.text(0.615, fy - 0.026,
                 f"{p1:.2f}% samples · {p5:.2f}% designs",
                 fontsize=7.8, color=MUTED, va="center")

    save(fig, "fig5_model_pareto")


if __name__ == "__main__":
    setup()
    build()
