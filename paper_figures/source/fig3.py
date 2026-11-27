"""Figure 3. Executability moved; the functional bar was not cleared.

Top card: teacher filter (901 as stored, 84 identity-repaired, 15 dropped).
Middle card: three measured rows on common 0--40 lollipop scales.
Bottom card: the two pre-specified effect-size criteria, drawn as bars with
threshold ticks. Neither criterion is a significance test.
"""

from __future__ import annotations

from style import (
    AMBER_SOFT,
    BLUE,
    CORAL,
    GRAY,
    GRAY_SOFT,
    MUTED,
    NAVY,
    TEAL,
    WHITE,
    canvas,
    rect,
    rounded,
    save,
    setup,
    text,
)

W, H = 7.0, 4.75
# Public geometry used by check_geometry.py.
FILTER = (0.16, 3.62, W - 0.32, 1.30)
STUDENTS = (0.16, 1.62, W - 0.32, 1.86)
CRITERIA = (0.16, 0.10, W - 0.32, 1.40)


def filter_card(ax) -> None:
    x, y, w, h = FILTER
    rounded(ax, x, y, w, h, AMBER_SOFT, ec=NAVY, lw=1.0, radius=0.08)
    text(ax, x + 0.22, y + h - 0.24, "Teacher filter", fontsize=10.0,
         fontweight="bold")
    text(ax, x + 1.62, y + h - 0.24,
         "1,000-point |S|² equality against the synthetic references",
         fontsize=7.2, color=MUTED)

    parts = (
        (901, TEAL, None, WHITE),
        (84, BLUE, "///", WHITE),
        (15, CORAL, "xx", NAVY),
    )
    x0, by, bh, width = x + 0.22, y + 0.62, 0.30, 4.70
    scale = width / 1000.0
    cursor = x0
    for count, fc, hatch, ink in parts:
        seg = count * scale
        rect(ax, cursor, by, seg, bh, fc, ec=WHITE, lw=0.6, hatch=hatch, z=4)
        if seg > 0.55:
            text(ax, cursor + seg / 2, by + bh / 2, str(count), ha="center",
                 va="center", fontsize=8.6, color=ink, fontweight="bold",
                 zorder=5)
        cursor += seg
    text(ax, x0 + width + 0.06, by + bh / 2, "15", ha="left", va="center",
         fontsize=7.4, color=CORAL, fontweight="bold")

    labels = (
        (0.22, TEAL, None, "901 as stored"),
        (1.85, BLUE, "///", "84 repaired"),
        (3.35, CORAL, "xx", "15 dropped"),
    )
    for dx, fc, hatch, label in labels:
        rect(ax, x + dx, y + 0.24, 0.16, 0.11, fc, ec=NAVY, lw=0.4,
             hatch=hatch, z=4)
        text(ax, x + dx + 0.24, y + 0.295, label, fontsize=7.2)

    rounded(ax, x + 5.30, y + 0.44, 1.36, 0.60, WHITE, ec=TEAL, lw=1.1,
            radius=0.07)
    text(ax, x + 5.98, y + 0.82, "985 kept", ha="center", fontsize=9.4,
         fontweight="bold", color=TEAL)
    text(ax, x + 5.98, y + 0.58, "for training", ha="center", fontsize=7.0,
         color=MUTED)


def lollipop(ax, x0, y, value, scale, color, label) -> None:
    x = x0 + value * scale
    ax.plot([x0, x], [y, y], color=color, lw=2.0, solid_capstyle="round",
            zorder=4)
    ax.plot(x, y, marker="o", ms=8, color=color, markeredgecolor=NAVY,
            markeredgewidth=0.6, zorder=5)
    text(ax, x + 0.10, y, label, fontsize=8.2, va="center", color=NAVY,
         fontweight="bold")


def students_card(ax) -> None:
    x, y, w, h = STUDENTS
    rounded(ax, x, y, w, h, WHITE, ec=NAVY, lw=1.0, radius=0.08)
    text(ax, x + 0.22, y + h - 0.22, "PICBench evaluation, 120 samples",
         fontsize=10.0, fontweight="bold")
    text(ax, x + w - 0.22, y + h - 0.22, "All three rows are measured.",
         fontsize=7.2, color=MUTED, ha="right")

    names = ("Zero-shot 9B", "Teacher-answer, epoch 8",
             "Reference-JSON, epoch 8")
    ys = (y + h - 0.62, y + h - 0.98, y + h - 1.34)
    for name, yy in zip(names, ys):
        text(ax, x + 0.22, yy, name, fontsize=7.8, fontweight="bold",
             color=NAVY)

    panels = (
        (x + 2.55, "Simulable / 120", BLUE, (4, 27, 31)),
        (x + 4.72, "Matching / 120", TEAL, (1, 4, 0)),
    )
    scale = 1.52 / 40.0
    for px, title, color, values in panels:
        text(ax, px, y + h - 0.44, title, fontsize=8.0, fontweight="bold",
             color=color)
        x1 = px + 40 * scale
        ax.plot([px, x1], [y + 0.30, y + 0.30], color=GRAY, lw=0.8, zorder=2)
        for tick in (0, 20, 40):
            tx = px + tick * scale
            ax.plot([tx, tx], [y + 0.30, y + 0.25], color=GRAY, lw=0.8)
            text(ax, tx, y + 0.18, str(tick), ha="center", va="top",
                 fontsize=6.8, color=MUTED)
        for yy, value in zip(ys, values):
            lollipop(ax, px, yy, value, scale, color, str(value))


def gap_bar(ax, x0, y, value, bar_max, threshold, color, met) -> None:
    """One criterion row: observed gap bar, threshold tick, and verdict."""
    scale = 3.10 / bar_max
    ax.plot([x0, x0 + bar_max * scale], [y, y], color=GRAY, lw=0.8, zorder=2)
    for tick in range(0, bar_max + 1, 2):
        tx = x0 + tick * scale
        ax.plot([tx, tx], [y - 0.055, y - 0.095], color=GRAY, lw=0.7)
        if tick % 4 == 0 or tick == bar_max:
            text(ax, tx, y - 0.13, str(tick), ha="center", va="top",
                 fontsize=6.4, color=MUTED)
    rect(ax, x0, y - 0.045, value * scale, 0.09, color, ec=NAVY, lw=0.5, z=4)
    tx = x0 + threshold * scale
    ax.plot([tx, tx], [y - 0.10, y + 0.14], color=NAVY, lw=1.4, zorder=5)
    text(ax, tx, y + 0.17, f"bar {threshold}", ha="center", va="bottom",
         fontsize=6.8, color=NAVY, fontweight="bold")
    verdict = "met" if met else "not met"
    ink = TEAL if met else CORAL
    text(ax, x0 + bar_max * scale + 0.28, y,
         f"+{value}   {verdict}", fontsize=8.2, va="center", color=ink,
         fontweight="bold")


def criteria_card(ax) -> None:
    x, y, w, h = CRITERIA
    rounded(ax, x, y, w, h, GRAY_SOFT, ec="none", lw=0, radius=0.07)
    text(ax, x + 0.22, y + h - 0.22,
         "Teacher-answer minus reference-JSON, epoch 8", fontsize=9.0,
         fontweight="bold")
    text(ax, x + 0.22, y + 0.72, "Sample accuracy\n(matches / 120)",
         fontsize=7.6, color=NAVY, linespacing=1.3)
    gap_bar(ax, x + 2.10, y + 0.74, 4, 10, 10, TEAL, met=False)
    text(ax, x + 0.22, y + 0.30, "Design coverage\n(designs / 24)",
         fontsize=7.6, color=NAVY, linespacing=1.3)
    gap_bar(ax, x + 2.10, y + 0.32, 4, 8, 2, TEAL, met=True)
    text(ax, x + 0.22, y + 0.10,
         "Effect-size criteria specified before evaluation; not significance tests. Checkpoint sensitivity: Appendix A.",
         fontsize=6.9, color=MUTED)


def build() -> None:
    fig, ax = canvas(W, H)
    filter_card(ax)
    students_card(ax)
    criteria_card(ax)
    save(fig, "fig3_teacher_sft")


if __name__ == "__main__":
    setup()
    build()
