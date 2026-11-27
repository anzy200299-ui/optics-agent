"""Stage-of-failure audit as a hand-drawn evaluation pipeline (paper Figure 3).

Instead of stacked bars, each model gets a five-stage flow: every reply falls
out at the first stage that rejects it. Node size carries the count; the two
rows share one geometry so the shapes can be compared stage by stage.

Counts (Qwen3.5-9B / DeepSeek-V4-Pro), out of 120 samples each:
  no result span     7 / 1
  json.loads reject 72 / 0
  SAX / schema      37 / 44
  spectrum mismatch  3 / 37
  spectrum match     1 / 38
"""
from __future__ import annotations

import math

from matplotlib.patches import Circle

from style import (
    AMBER, AMBER_DEEP, BLUE, CORAL, GRAY, MUTED, NAVY, TEAL, WHITE,
    arrow, canvas, rounded, save, setup, text,
)

W, H = 7.0, 4.35

# name, fill, count-ink, hatch
STAGES = (
    ("No result\nspan", AMBER, NAVY, ".."),
    ("JSON parse\nfailure", AMBER_DEEP, WHITE, None),
    ("SAX / schema\nreject", BLUE, WHITE, "///"),
    ("Spectrum\nmismatch", CORAL, NAVY, "xx"),
    ("Spectrum\nmatch", TEAL, WHITE, None),
)
COUNTS = ((7, 72, 37, 3, 1), (1, 0, 44, 37, 38))
MODELS = ("Qwen3.5-9B", "DeepSeek-V4-Pro")

# Public geometry used by check_geometry.py: two row cards.
ROW_Y = (2.34, 0.62)
ROW_H = 1.52
CARD = (0.12, W - 0.24)
XS = (2.06, 3.10, 4.14, 5.18, 6.22)  # node centers, shared by both rows
R_MAX, R_MIN = 0.34, 0.085


def radius(count: int) -> float:
    if count == 0:
        return R_MIN
    return R_MIN + (R_MAX - R_MIN) * math.sqrt(count / 72.0)


def row(ax, y0, name, counts) -> None:
    rounded(ax, CARD[0], y0, CARD[1], ROW_H, WHITE, ec=NAVY, lw=1.0,
            radius=0.08)
    cy = y0 + ROW_H / 2.0 + 0.06
    text(ax, CARD[0] + 0.16, cy + 0.10, name, fontsize=7.4,
         fontweight="bold")
    text(ax, CARD[0] + 0.16, cy - 0.14, "120 samples", fontsize=7.2,
         color=MUTED)

    for (label, fc, ink, hatch), x, c in zip(STAGES, XS, counts):
        r = radius(c)
        if c == 0:
            ax.add_patch(Circle((x, cy), r, facecolor=WHITE, edgecolor=GRAY,
                                lw=1.0, linestyle=(0, (2.5, 2)), zorder=4))
            text(ax, x, cy, "0", fontsize=8.0, color=GRAY, ha="center",
                 fontweight="bold", zorder=5)
        else:
            ax.add_patch(Circle((x, cy), r, facecolor=fc, edgecolor=NAVY,
                                lw=0.9, hatch=hatch, zorder=4))
            fs = 10.5 if c >= 30 else (9.0 if c >= 7 else 7.6)
            if r < 0.14:  # tiny nodes: count sits just above the circle
                text(ax, x, cy + r + 0.09, str(c), fontsize=8.4, color=NAVY,
                     ha="center", fontweight="bold", zorder=5)
            else:
                text(ax, x, cy, str(c), fontsize=fs, color=ink, ha="center",
                     fontweight="bold", zorder=5)

    # flow arrows between consecutive nodes
    for i in range(4):
        x1 = XS[i] + radius(counts[i]) + 0.03
        x2 = XS[i + 1] - radius(counts[i + 1]) - 0.03
        arrow(ax, x1, cy, x2, cy, color=MUTED, lw=1.0, ms=7)


def build() -> None:
    fig, ax = canvas(W, H)

    # Column headers above the cards, aligned with the shared node centers.
    for (label, fc, _, _), x in zip(STAGES, XS):
        text(ax, x, 4.16, label, fontsize=8.6, ha="center", va="center",
             fontweight="bold", linespacing=1.25)
    text(ax, XS[0] - 0.02, 3.985, "", fontsize=1)
    text(ax, (XS[0] + XS[2]) / 2.0, 3.94, "rejected before a spectrum",
         fontsize=7.4, color=MUTED, ha="center")
    ax.plot([XS[0] - 0.42, XS[2] + 0.42], [4.02, 4.02], color=GRAY, lw=0.8)
    text(ax, (XS[3] + XS[4]) / 2.0, 3.94, "simulable",
         fontsize=7.4, color=MUTED, ha="center")
    ax.plot([XS[3] - 0.42, XS[4] + 0.42], [4.02, 4.02], color=GRAY, lw=0.8)

    row(ax, ROW_Y[0], MODELS[0], COUNTS[0])
    row(ax, ROW_Y[1], MODELS[1], COUNTS[1])

    # Footer: the two take-aways, kept short.
    text(ax, 0.16, 0.40,
         "Circle area grows with the count; every sample stops at its first rejecting stage.",
         fontsize=8.0, color=NAVY)
    text(ax, 0.16, 0.18,
         "Conditional match rate: Qwen 1/4 = 25%   ·   DeepSeek-V4-Pro 38/75 = 50.7%.",
         fontsize=8.0, color=MUTED)
    save(fig, "fig1_failure_audit")


if __name__ == "__main__":
    setup()
    build()
