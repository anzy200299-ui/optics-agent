"""Circuit-first question generation, as a four-step hand-drawn workflow.

1. Choose a locus (fixed, test-informed allocation).
2. Build a legal SAX graph (widths {2,3,5,6}, ports checked).
3. Probe with SAX on eight wavelengths (finiteness only, not equality).
4. Write the prose; the reference JSON is stored, never shown.

The family allocation was fixed before the stage re-audit and not refit.
"""
from __future__ import annotations

from matplotlib.patches import Circle

from style import (
    AMBER, AMBER_SOFT, BLUE, BLUE_SOFT, CORAL, GRAY, GRAY_SOFT,
    LOCUS_COLOR, MUTED, NAVY, TEAL, TEAL_SOFT, WHITE,
    arrow, canvas, rounded, save, setup, text,
)

W, H = 7.0, 3.5
LOCI = (("Ellipsis", 280), ("Comment", 160), ("Wrong model", 280),
        ("Ports", 80), ("Functional", 120), ("Graft", 80))
# Public geometry used by check_geometry.py: four equal cards.
CW = (1.54, 1.54, 1.54, 1.54)
XS = (0.12, 1.86, 3.60, 5.34)
CARD_Y, CARD_H = 0.72, 2.34


def heading(ax, x, number, title, color):
    ax.add_patch(Circle((x + 0.17, 3.36), 0.125, facecolor=color,
                        edgecolor=NAVY, lw=0.7, zorder=3))
    text(ax, x + 0.17, 3.36, str(number), color=WHITE, ha="center",
         fontsize=9, fontweight="bold")
    text(ax, x + 0.38, 3.36, title, fontsize=9.6, fontweight="bold")


def graph(ax, x, y):
    # A schematic split--phase--merge circuit, not an evaluated example.
    for xx in (x + 0.14, x + 1.00):
        rounded(ax, xx, y + 0.11, 0.13, 0.50, BLUE_SOFT, lw=0.9, radius=0.04)
    for yy in (y + 0.21, y + 0.50):
        ax.plot([x + 0.27, x + 1.00], [yy, yy], color=NAVY, lw=1.5)
    ax.plot([x, x + 0.14], [y + 0.36, y + 0.36], color=NAVY, lw=1.5)
    ax.plot([x + 1.13, x + 1.28], [y + 0.36, y + 0.36], color=NAVY, lw=1.5)
    rounded(ax, x + 0.52, y + 0.44, 0.23, 0.12, AMBER, lw=0.7, radius=0.02, z=5)
    text(ax, x + 0.635, y + 0.72, "one parameter", fontsize=7.6,
         color=MUTED, ha="center")


def build() -> None:
    fig, ax = canvas(W, H)

    heading(ax, XS[0], 1, "Choose a locus", AMBER)
    heading(ax, XS[1], 2, "Build the graph", BLUE)
    heading(ax, XS[2], 3, "Probe with SAX", TEAL)
    heading(ax, XS[3], 4, "Write the prose", CORAL)
    for i, (x, fc) in enumerate(zip(XS, (AMBER_SOFT, BLUE_SOFT, TEAL_SOFT, WHITE))):
        rounded(ax, x, CARD_Y, CW[i], CARD_H, fc, radius=0.08)

    # --- card 1: the fixed allocation -------------------------------------
    for i, (name, count) in enumerate(LOCI):
        yy = 2.78 - i * 0.255
        ax.add_patch(Circle((XS[0] + 0.14, yy), 0.035,
                            facecolor=LOCUS_COLOR[name], edgecolor="none"))
        text(ax, XS[0] + 0.24, yy, name, fontsize=8.6)
        text(ax, XS[0] + CW[0] - 0.13, yy, str(count), ha="right",
             fontsize=8.6, fontweight="bold")
    text(ax, XS[0] + 0.13, 1.10, "1,000 questions,", fontsize=7.4,
         fontweight="bold")
    text(ax, XS[0] + 0.13, 0.92, "fixed allocation", fontsize=7.4, color=MUTED)

    # --- card 2: graph construction ----------------------------------------
    graph(ax, XS[1] + 0.13, 2.06)
    text(ax, XS[1] + 0.77, 1.74, "Wire first.", fontsize=9, ha="center",
         fontweight="bold")
    text(ax, XS[1] + 0.77, 1.52, "Describe later.", fontsize=9, ha="center",
         fontweight="bold")
    text(ax, XS[1] + 0.77, 1.24, "Widths {2, 3, 5, 6}", fontsize=8.2,
         ha="center", color=MUTED)
    text(ax, XS[1] + 0.77, 1.00, "Valid ports,", fontsize=7.8, ha="center",
         color=MUTED)
    text(ax, XS[1] + 0.77, 0.82, "no duplicate use", fontsize=7.8, ha="center",
         color=MUTED)

    # --- card 3: eight probe wavelengths ------------------------------------
    bx, by = XS[2] + 0.16, 2.42
    ax.plot([bx, bx + 1.22], [by, by], color=NAVY, lw=0.9)
    for i in range(8):
        xx = bx + 0.06 + i * 1.10 / 7
        ax.plot([xx, xx], [by, by + 0.36], color=TEAL, lw=1.6)
        ax.plot(xx, by + 0.36, "o", ms=2.7, color=TEAL)
    text(ax, XS[2] + 0.77, 2.20, "1.51–1.59 um", ha="center", fontsize=7.8,
         color=MUTED)
    text(ax, XS[2] + 0.77, 1.74, "8 probes:", ha="center", fontsize=9,
         fontweight="bold")
    text(ax, XS[2] + 0.77, 1.52, "finite |S|²", ha="center", fontsize=9,
         fontweight="bold")
    text(ax, XS[2] + 0.77, 1.24, "Admission check only", ha="center",
         fontsize=8.0)
    text(ax, XS[2] + 0.77, 1.00, "Not spectrum", ha="center", fontsize=7.8,
         color=MUTED)
    text(ax, XS[2] + 0.77, 0.82, "equality", ha="center", fontsize=7.8,
         color=MUTED)

    # --- card 4: the two outputs --------------------------------------------
    rounded(ax, XS[3] + 0.16, 2.20, 1.22, 0.62, WHITE, ec=TEAL, radius=0.07)
    text(ax, XS[3] + 0.77, 2.62, "Prompt", fontsize=9.2, ha="center",
         color=TEAL, fontweight="bold")
    text(ax, XS[3] + 0.77, 2.38, "shown to the model", fontsize=7.4,
         ha="center", color=MUTED)
    rounded(ax, XS[3] + 0.16, 1.30, 1.22, 0.62, WHITE, ec=MUTED, radius=0.07,
            ls=(0, (3, 2)))
    text(ax, XS[3] + 0.77, 1.72, "Reference JSON", fontsize=9.2, ha="center",
         fontweight="bold")
    text(ax, XS[3] + 0.77, 1.48, "stored, never shown", fontsize=7.4,
         ha="center", color=MUTED)
    text(ax, XS[3] + 0.77, 1.00, "Same pool feeds", ha="center", fontsize=7.8,
         color=MUTED)
    text(ax, XS[3] + 0.77, 0.82, "both training arms", ha="center",
         fontsize=7.8, color=MUTED)

    for i in range(3):
        arrow(ax, XS[i] + CW[i] + 0.02, 1.90, XS[i + 1] - 0.03, 1.90,
              lw=1.1, ms=9)

    ax.plot([0.15, 6.85], [0.52, 0.52], color=GRAY, lw=0.7)
    text(ax, 0.16, 0.32,
         "Widths 4 and 8 excluded  ·  No exact expert-graph fingerprint overlap",
         fontsize=8.5, color=NAVY)
    text(ax, 0.16, 0.12,
         "Test failures inform the families; zero exact overlap does not rule out near-duplicates.",
         fontsize=8, color=MUTED)
    save(fig, "fig2_failure_verbalization")


if __name__ == "__main__":
    setup()
    build()
