"""Stage-of-failure audit: where each of the 120 Without-EF samples stopped.

Five mutually exclusive stages, stacked per model on one linear percent axis.
Qwen's four simulable samples are a sliver at this scale, so an enlarged inset
to the right repeats them at equal width, clearly outside the 0--100 axis.

Counts (Qwen3.5-9B / DeepSeek-V4-Pro):
  no result span     7 / 1
  json.loads reject 72 / 0
  SAX / schema      37 / 44
  spectrum mismatch  3 / 37
  spectrum match     1 / 38
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from style import (
    AMBER, AMBER_DEEP, BLUE, CORAL, GRAY, MUTED, NAVY, TEAL, WHITE,
    curve_arrow, save, setup,
)

W, H = 7.0, 2.55

# name, (Qwen count, DeepSeek count), fill, hatch, count-label ink
STAGES = (
    ("No result span", (7, 1), AMBER, "..", NAVY),
    ("JSON parse failure", (72, 0), AMBER_DEEP, None, WHITE),
    ("SAX / schema reject", (37, 44), BLUE, "///", WHITE),
    ("Spectrum mismatch", (3, 37), CORAL, "xx", NAVY),
    ("Spectrum match", (1, 38), TEAL, None, WHITE),
)
MODELS = ("Qwen3.5-9B", "DeepSeek-V4-Pro")
SYNTAX_PCT = (96.67, 37.5)  # where the simulable region begins


def build() -> None:
    fig, ax = plt.subplots(figsize=(W, H), dpi=120)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    fig.subplots_adjust(left=0.205, bottom=0.36, right=0.97, top=0.90)

    ypos = [1, 0]
    left = [0.0, 0.0]
    for _, counts, color, hatch, ink in STAGES:
        pcts = [c / 1.2 for c in counts]
        ax.barh(ypos, pcts, left=left, height=0.50, color=color,
                edgecolor=NAVY, lw=0.7, hatch=hatch, zorder=3)
        for i, y in enumerate(ypos):
            if counts[i] >= 8:
                ax.text(left[i] + pcts[i] / 2.0, y, str(counts[i]),
                        ha="center", va="center", fontsize=9.5, color=ink,
                        fontweight="bold", zorder=4)
        left = [l + p for l, p in zip(left, pcts)]

    # Navy tick marks where SAX starts: simulable netlists begin to its right.
    # DeepSeek's tick is labelled above its bar; Qwen's label is carried by
    # the enlarged inset, since 96.67 leaves no room beside the axis end.
    for y, xb in zip(ypos, SYNTAX_PCT):
        ax.plot([xb, xb], [y + 0.26, y + 0.52], color=NAVY, lw=1.4, zorder=5)
        if xb < 90:
            ax.text(xb, y + 0.58, "SAX starts", ha="center", va="bottom",
                    fontsize=7.8, color=NAVY, fontweight="bold", zorder=5)

    ax.set_yticks(ypos)
    ax.set_yticklabels(MODELS, fontsize=10, color=NAVY, fontweight="bold")
    ax.set_ylim(-0.72, 1.92)
    ax.tick_params(axis="y", which="both", left=False, length=0)
    ax.set_xlim(0, 121)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", labelsize=8.5, length=4, width=0.8)
    ax.set_xlabel("Percent of 120 Without-EF samples", fontsize=9, labelpad=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NAVY)
        ax.spines[side].set_linewidth(0.9)
    ax.grid(True, axis="x", color=GRAY, lw=0.5, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)

    # Conditional match rate, in the empty band above the Qwen bar.
    ax.text(1.0, 1.70,
            "Conditional on a spectrum:  Qwen 1/4  ·  DeepSeek 38/75",
            fontsize=8.0, color=MUTED, ha="left", va="center")

    # Legend: two rows of stage swatches, below the axis.
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=color, edgecolor=NAVY, lw=0.6,
                  hatch=hatch, label=name)
        for name, _, color, hatch, _ in STAGES
    ]
    leg = ax.legend(handles=handles, loc="upper center",
                    bbox_to_anchor=(0.47, -0.34), ncol=3, fontsize=8.2,
                    frameon=False, handlelength=1.35, handleheight=1.0,
                    columnspacing=1.5, handletextpad=0.55, borderpad=0.2)

    # Enlarged inset for Qwen's four simulable samples, outside the axis.
    ax.text(104.0, 1.62, "Qwen's 4 simulable\nsamples, enlarged\n(SAX starts at 96.67%)",
            ha="left", va="top", fontsize=7.4, color=MUTED)
    cells = ((CORAL, "3"), (CORAL, ""), (CORAL, ""), (TEAL, "1"))
    ix, cell = 102.0, 3.7
    iy = 0.78
    for k, (c, lab) in enumerate(cells):
        ax.add_patch(Rectangle((ix + k * cell, iy), cell - 0.5, 0.34,
                               facecolor=c, edgecolor=NAVY, lw=0.7, zorder=4))
        if lab:
            ax.text(ix + k * cell + (cell - 0.5) / 2, iy + 0.17, lab,
                    ha="center", va="center", fontsize=7.4, color=NAVY,
                    fontweight="bold", zorder=5)
    curve_arrow(ax, 98.6, 0.98, 101.4, 0.96, bend=0.10, color=MUTED, lw=0.9, ms=7)
    ax.text(102.0, 0.52, "mismatch (3) + match (1)", ha="left", va="center",
            fontsize=7.2, color=MUTED)
    ax.text(102.0, 0.28, "outside the 0–100 axis", ha="left", va="center",
            fontsize=7.2, color=MUTED)

    save(fig, "fig1_failure_audit")


if __name__ == "__main__":
    setup()
    build()
