"""Figure 6. The scored object is the JSON netlist, not the mask.

Four hand-drawn panels in the same visual language as fig1..fig5:

  (a) the netlist -- the JSON PICBench scores.  instances, connections and
      ports are drawn in full; the models map is elided.
  (b) the circuit -- the graph that JSON names, with the phase setting and the
      arm lengths on the elements that carry them.
  (c) the spectrum -- a schematic |S|^2 panel: what the judge actually
      compares (1,000 wavelengths, ten-decimal rounding, set equality).
      The two curves are an illustration of "match" vs "mismatch", NOT a
      measured spectrum; nothing here was passed through SAX.
  (d) the chip layout -- a schematic mask of the same topology, which no
      spectrum match places, routes, or checks against a PDK cell.

The netlist is an illustration of one Mach-Zehnder, written in PICBench's own
schema: an mmi1x2 splitter and combiner, one straight_heat_metal phase shifter
at 90 on the top arm, and straight arms of 55.0 and 45.0 um.  It is not one of
the 24 expert files and it was not passed through SAX.
"""

from __future__ import annotations

import re

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MPath
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.textpath import TextPath

from style import (
    AMBER,
    BLUE,
    BLUE_SOFT,
    CORAL,
    GRAY,
    GRAY_SOFT,
    MUTED,
    NAVY,
    TEAL,
    WHITE,
    arrow,
    canvas,
    rect,
    rounded,
    save,
    setup,
    text,
)

W, H = 7.0, 5.75

# Card geometry.  (a) is tall and narrow because a JSON listing needs lines.
# (b), (c), (d) stack to its right: circuit, spectrum, layout.
AX, AY, AW, AH = 0.12, 0.20, 3.32, 5.35
BX, BY, BW, BH = 3.68, 3.79, 3.20, 1.76
SX, SY, SW, SH = 3.68, 2.05, 3.20, 1.58
CX, CY, CW, CH = 3.68, 0.20, 3.20, 1.69

CODE_KEY = "#2E5F8A"
CODE_STR = "#1E7A6B"
CODE_NUM = "#BC5A57"
CODE_PUN = MUTED
CODE_SIZE = 6.6
CODE_FONT = "DejaVu Sans Mono"
CORAL_D = "#B45653"
MIN_TYPE = 6.0

LISTING = (
    '{',
    '  "netlist": {',
    '    "instances": {',
    '      "splitter": "mmi",',
    '      "combiner": "mmi",',
    '      "ps_top": {',
    '        "component": "straight_heat_metal",',
    '        "settings": {"length": 55.0, "phase_shift": 90}',
    '      },',
    '      "ps_bot": {',
    '        "component": "straight",',
    '        "settings": {"length": 45.0}',
    '      }',
    '    },',
    '    "connections": {',
    '      "splitter,O1": "ps_top,I1",',
    '      "splitter,O2": "ps_bot,I1",',
    '      "ps_top,O1": "combiner,O1",',
    '      "ps_bot,O1": "combiner,O2"',
    '    },',
    '    "ports": {',
    '      "I1": "splitter,I1",',
    '      "O1": "combiner,I1"',
    '    }',
    '  },',
    '  "models": {...}',
    '}',
)

_TOKEN = re.compile(
    r'(?P<key>"(?:[^"\\]|\\.)*"(?=\s*:))'
    r'|(?P<str>"(?:[^"\\]|\\.)*")'
    r'|(?P<num>-?\d+(?:\.\d+)?)'
    r'|(?P<ell>\{\.\.\.\})'
    r'|(?P<pun>\s+|.)'
)


def _mono_advance(size: float) -> float:
    prop = FontProperties(family=CODE_FONT, size=size)
    one = TextPath((0, 0), "M", prop=prop).get_extents().width
    two = TextPath((0, 0), "MM", prop=prop).get_extents().width
    return (two - one) / 72.0


def _tokens(line: str):
    for m in _TOKEN.finditer(line):
        kind = m.lastgroup
        color = {
            "key": CODE_KEY,
            "str": CODE_STR,
            "num": CODE_NUM,
            "ell": MUTED,
            "pun": CODE_PUN,
        }[kind]
        yield m.group(), color


def badge(ax, x, y, letter, accent) -> None:
    ax.add_patch(Circle((x, y), 0.145, facecolor=accent, edgecolor=NAVY,
                        lw=0.8, zorder=4))
    text(ax, x, y - 0.012, letter, fontsize=8.2, color=WHITE,
         fontweight="bold", ha="center", va="center", zorder=5)


def panel_a(ax) -> None:
    rounded(ax, AX, AY, AW, AH, WHITE, ec=NAVY, lw=1.0, radius=0.08)
    badge(ax, AX + 0.26, AY + AH - 0.26, "a", AMBER)
    text(ax, AX + 0.48, AY + AH - 0.175, "the netlist", fontsize=8.6,
         fontweight="bold", va="center")
    text(ax, AX + 0.48, AY + AH - 0.345, "(JSON, scored)", fontsize=8.6,
         fontweight="bold", va="center")

    top, bottom = AY + AH - 0.52, AY + 0.18
    lead = (top - bottom) / float(len(LISTING))
    adv = _mono_advance(CODE_SIZE)
    x0 = AX + 0.15
    widest = 0.0
    for i, line in enumerate(LISTING):
        y = top - (i + 0.5) * lead
        x = x0
        for chunk, color in _tokens(line):
            if chunk.strip():
                ax.text(x, y, chunk, fontsize=CODE_SIZE, family=CODE_FONT,
                        color=color, ha="left", va="center", zorder=5)
            x += adv * len(chunk)
        widest = max(widest, x)
    if widest > AX + AW - 0.10:
        raise SystemExit(f"fig6: listing overruns the card by {widest - (AX + AW - 0.10):.3f} in")


# --- panel (b): the circuit graph -------------------------------------------

def guide(ax, pts, lw=1.5, color=NAVY) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=color, lw=lw, solid_joinstyle="round",
            solid_capstyle="round", zorder=4)


def mmi(ax, x, y, w, h, split=True) -> None:
    lo, hi = y + 0.15 * h, y + 0.85 * h
    if split:
        pts = [(x, lo + 0.06 * h), (x + w, y), (x + w, y + h), (x, hi - 0.06 * h)]
    else:
        pts = [(x, y), (x + w, lo + 0.06 * h), (x + w, hi - 0.06 * h), (x, y + h)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=BLUE, edgecolor=NAVY,
                         lw=0.7, zorder=5))


def port(ax, x, y, name, va="center") -> None:
    ax.add_patch(Circle((x, y), 0.035, facecolor=TEAL, edgecolor=NAVY,
                        lw=0.6, zorder=6))
    text(ax, x - 0.07, y, name, fontsize=6.4, fontweight="bold", ha="right",
         va=va, color=NAVY)


def elem_label(ax, x, y, name, param, above) -> None:
    d = 0.09 if above else -0.09
    e = 0.175 if above else -0.175
    text(ax, x, y + d, name, fontsize=6.4, fontweight="bold", ha="center",
         va="center")
    text(ax, x, y + e, param, fontsize=MIN_TYPE, color=MUTED, ha="center",
         va="center")


def panel_b(ax) -> None:
    rounded(ax, BX, BY, BW, BH, BLUE_SOFT, ec=NAVY, lw=1.0, radius=0.08)
    badge(ax, BX + 0.26, BY + BH - 0.26, "b", BLUE)
    text(ax, BX + 0.48, BY + BH - 0.175, "the circuit", fontsize=8.6,
         fontweight="bold", va="center")
    text(ax, BX + 0.48, BY + BH - 0.345, "(graph)", fontsize=8.6,
         fontweight="bold", va="center")

    x0, y0 = BX + 0.12, BY + 0.10
    y_t, y_b = y0 + 0.84, y0 + 0.22
    y_hi, y_lo = y0 + 0.68, y0 + 0.38
    cy_arm = y0 + 0.53
    x_in = x0 + 0.26
    x_m1, x_m1e = x0 + 0.44, x0 + 0.78
    x_a0, x_a1 = x0 + 0.94, x0 + 2.02
    x_m2, x_m2e = x0 + 2.18, x0 + 2.52
    x_out = x0 + 2.70

    port(ax, x_in, cy_arm, "I1")
    guide(ax, [(x_in, cy_arm), (x_m1, cy_arm)])
    mmi(ax, x_m1, y0 + 0.30, 0.34, 0.46, split=True)
    text(ax, (x_m1 + x_m1e) / 2, y0 + 0.16, "splitter", fontsize=6.4,
         fontweight="bold", ha="center", va="center")

    guide(ax, [(x_m1e, y_hi), (x_a0, y_t)])
    guide(ax, [(x_m1e, y_lo), (x_a0, y_b)])
    guide(ax, [(x_a1, y_t), (x_m2, y_hi)])
    guide(ax, [(x_a1, y_b), (x_m2, y_lo)])

    mmi(ax, x_m2, y0 + 0.30, 0.34, 0.46, split=False)
    text(ax, (x_m2 + x_m2e) / 2, y0 + 0.16, "combiner", fontsize=6.4,
         fontweight="bold", ha="center", va="center")
    guide(ax, [(x_m2e, cy_arm), (x_out, cy_arm)])
    ax.add_patch(Circle((x_out, cy_arm), 0.035, facecolor=TEAL,
                        edgecolor=NAVY, lw=0.6, zorder=6))
    text(ax, x_out + 0.07, cy_arm, "O1", fontsize=6.4, fontweight="bold",
         va="center")

    x_c = (x_a0 + x_a1) / 2
    rect(ax, x_a0, y_t - 0.05, x_a1 - x_a0, 0.10, AMBER, ec=NAVY, lw=0.5, z=6)
    guide(ax, [(x_a0, y_t), (x_a1, y_t)], lw=1.2)
    rect(ax, x_a0, y_b - 0.05, x_a1 - x_a0, 0.10, WHITE, ec=NAVY, lw=0.5, z=6)
    guide(ax, [(x_a0, y_b), (x_a1, y_b)], lw=1.2)

    elem_label(ax, x_c, y_t, "ps_top", "heat_metal, 55.0, phase 90", above=True)
    elem_label(ax, x_c, y_b, "ps_bot", "straight, 45.0", above=False)


# --- panel (c): the spectrum the judge compares ------------------------------

def panel_c(ax) -> None:
    rounded(ax, SX, SY, SW, SH, WHITE, ec=NAVY, lw=1.0, radius=0.08)
    badge(ax, SX + 0.26, SY + SH - 0.26, "c", TEAL)
    text(ax, SX + 0.48, SY + SH - 0.175, "the spectrum", fontsize=8.6,
         fontweight="bold", va="center")
    text(ax, SX + 0.48, SY + SH - 0.345, "(schematic, not measured)",
         fontsize=8.6, fontweight="bold", va="center", color=MUTED)

    # Plot frame inside the card.
    px0, px1 = SX + 0.44, SX + SW - 0.16
    py0, py1 = SY + 0.34, SY + SH - 0.52
    ax.plot([px0, px1], [py0, py0], color=NAVY, lw=0.9)
    ax.plot([px0, px0], [py0, py1], color=NAVY, lw=0.9)
    text(ax, px0 - 0.06, (py0 + py1) / 2, "|S|²", fontsize=7.0, color=NAVY,
         ha="right", va="center", rotation=90)
    for frac, lab in ((0.0, "1.51"), (1.0, "1.59")):
        xx = px0 + frac * (px1 - px0)
        ax.plot([xx, xx], [py0, py0 - 0.04], color=NAVY, lw=0.8)
        text(ax, xx, py0 - 0.08, lab, fontsize=6.2, color=MUTED, ha="center",
             va="top")
    text(ax, (px0 + px1) / 2, SY + 0.10, "wavelength (um), 1,000-point grid",
         fontsize=6.4, color=MUTED, ha="center", va="center")

    # Two schematic interference curves: an expert curve and a candidate that
    # misses it.  Illustrative only -- nothing here was passed through SAX.
    t = np.linspace(0.0, 1.0, 240)
    expert = 0.5 + 0.46 * np.cos(2.0 * np.pi * (2.6 * t + 0.08)) ** 2
    wrong = 0.5 + 0.46 * np.cos(2.0 * np.pi * (3.4 * t + 0.30)) ** 2
    xs = px0 + t * (px1 - px0)
    ys_e = py0 + 0.06 + (expert - 0.5) * (py1 - py0 - 0.12) / 0.46 * 0.46
    ys_w = py0 + 0.06 + (wrong - 0.5) * (py1 - py0 - 0.12) / 0.46 * 0.46
    ax.plot(xs, ys_e, color=TEAL, lw=1.4, zorder=4)
    ax.plot(xs, ys_w, color=CORAL, lw=1.2, ls=(0, (4, 2)), zorder=4)

    lx = px1 - 1.10
    ax.plot([lx, lx + 0.20], [py1 - 0.05, py1 - 0.05], color=TEAL, lw=1.4)
    text(ax, lx + 0.26, py1 - 0.05, "expert", fontsize=6.4, color=NAVY,
         va="center")
    ax.plot([lx, lx + 0.20], [py1 - 0.17, py1 - 0.17], color=CORAL, lw=1.2,
            ls=(0, (4, 2)))
    text(ax, lx + 0.26, py1 - 0.17, "candidate (miss)", fontsize=6.4,
         color=NAVY, va="center")

    text(ax, SX + SW - 0.16, SY + SH - 0.175,
         "match: equal after", fontsize=6.6, color=TEAL, ha="right",
         va="center", fontweight="bold")
    text(ax, SX + SW - 0.16, SY + SH - 0.315,
         "10-decimal rounding", fontsize=6.6, color=TEAL, ha="right",
         va="center", fontweight="bold")


# --- panel (d): the chip layout ----------------------------------------------

def grating(ax, cx, cy) -> None:
    w, h = 0.20, 0.28
    rounded(ax, cx - w / 2, cy - h / 2, w, h, BLUE_SOFT, ec=NAVY, lw=0.7,
            radius=0.02, z=5)
    for i in range(5):
        xx = cx - w / 2 + 0.028 + i * 0.036
        ax.plot([xx, xx], [cy - h / 2 + 0.04, cy + h / 2 - 0.04],
                color=NAVY, lw=0.5, zorder=6)


def sbend(ax, x0, y0, x1, y1, lw=1.8) -> None:
    xm = (x0 + x1) / 2.0
    path = MPath(
        [(x0, y0), (xm, y0), (xm, y1), (x1, y1)],
        [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4],
    )
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=NAVY, lw=lw,
                           capstyle="round", zorder=4))


def panel_d(ax) -> None:
    rounded(ax, CX, CY, CW, CH, WHITE, ec=NAVY, lw=1.0, radius=0.08)
    badge(ax, CX + 0.26, CY + CH - 0.26, "d", GRAY)
    text(ax, CX + 0.48, CY + CH - 0.175, "the chip layout", fontsize=8.6,
         fontweight="bold", va="center")
    text(ax, CX + 0.48, CY + CH - 0.345, "(not scored)", fontsize=8.6,
         fontweight="bold", va="center", color=CORAL_D)

    sx0, sy0, sx1, sy1 = CX + 0.12, CY + 0.24, CX + CW - 0.12, CY + CH - 0.46
    rounded(ax, sx0, sy0, sx1 - sx0, sy1 - sy0, GRAY_SOFT, ec=GRAY, lw=0.8,
            radius=0.05, z=2)

    cy = (sy0 + sy1) / 2.0
    y_t, y_b = sy1 - 0.26, sy0 + 0.26
    x_in, x_out = sx0 + 0.26, sx1 - 0.26
    x_b0, x_b1 = x_in + 0.46, x_out - 0.46
    x_mid = (x_b0 + x_b1) / 2.0

    grating(ax, x_in, cy)
    grating(ax, x_out, cy)
    arrow(ax, sx0 + 0.02, cy, x_in - 0.12, cy, color=MUTED, lw=0.9, ms=6, z=5)

    sbend(ax, x_in + 0.10, cy, x_b0, y_t)
    sbend(ax, x_in + 0.10, cy, x_b0, y_b)
    ax.plot([x_b0, x_b1], [y_t, y_t], color=NAVY, lw=1.8,
            solid_capstyle="round", zorder=4)
    ax.plot([x_b0, x_b1], [y_b, y_b], color=NAVY, lw=1.8,
            solid_capstyle="round", zorder=4)
    sbend(ax, x_b1, y_t, x_out - 0.10, cy)
    sbend(ax, x_b1, y_b, x_out - 0.10, cy)

    hx0, hx1 = x_mid - 0.38, x_mid + 0.38
    rect(ax, hx0, y_t - 0.05, hx1 - hx0, 0.10, AMBER, ec=NAVY, lw=0.5, z=6)
    px0, py0, pw, ph = hx0 + 0.18, y_t + 0.09, 0.40, 0.11
    rounded(ax, px0, py0, pw, ph, BLUE, ec=NAVY, lw=0.6, radius=0.02, z=6)
    ax.plot([px0 + pw / 2, px0 + pw / 2], [py0, y_t + 0.05], color=NAVY,
            lw=0.8, zorder=5)
    text(ax, hx1 + 0.07, py0 + ph / 2, "metal pad", fontsize=6.0, color=NAVY,
         ha="left", va="center")

    text(ax, x_mid, cy + 0.09, "heater (phase shifter)", fontsize=6.0,
         color=NAVY, ha="center", va="center")
    text(ax, x_mid, cy - 0.11, "the navy line is the waveguide core",
         fontsize=6.0, color=NAVY, ha="center", va="center")

    for x, s in ((x_in, "input coupler"), (x_mid, "silicon substrate"),
                 (x_out, "output coupler")):
        weight = "bold" if s == "silicon substrate" else "normal"
        text(ax, x, CY + 0.12, s, fontsize=6.0,
             color=MUTED if weight == "normal" else NAVY,
             ha="center", va="center", fontweight=weight)


def flow(ax) -> None:
    arrow(ax, AX + AW + 0.02, BY + BH / 2, BX - 0.02, BY + BH / 2,
          color=NAVY, lw=1.2, ms=9)
    mid = BX + BW / 2.0
    arrow(ax, mid, BY - 0.02, mid, SY + SH + 0.02, color=NAVY, lw=1.2, ms=9)
    arrow(ax, mid, SY - 0.02, mid, CY + CH + 0.02, color=GRAY, lw=1.1, ms=9)
    text(ax, mid + 0.10, (SY + CY + CH) / 2.0, "not implied", fontsize=6.4,
         color=MUTED, va="center")


def build() -> None:
    fig, ax = canvas(W, H)
    panel_a(ax)
    panel_b(ax)
    panel_c(ax)
    panel_d(ax)
    flow(ax)
    save(fig, "fig6_netlist_layout")


if __name__ == "__main__":
    setup()
    build()
