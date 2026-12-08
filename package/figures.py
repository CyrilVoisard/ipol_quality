# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later

import functools
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from .params import FEET, GRAVITY, SENSORS
from .scoring import combine
from .indicators.uturn import heading, turn
from .stillness import gyr_activity, quietest, rest_window

# --- palette -------------------------------------------------------------------------------
BACKGROUND = "#ffffff"           # warm alternative: "#fbf8f3"
HALO = "#f5f2ed"
INK, INK2, MUTED, TRACK, GRID = "#2f3142", "#6b6e80", "#b9b5ac", "#ece7df", "#e9e4dc"
# one colour per sensor, kept away from the three quality colours (terracotta, honey, sage green)
# and used in every figure; on the body, the ring round a sensor takes the colour of its quality
SENSOR_COLORS = {"HE": "#3f63b5", "LB": "#7a52ab", "LF": "#1e93ad", "RF": "#b0478a"}
SENSOR_NAMES = {"HE": "head", "LB": "lower back", "LF": "left foot", "RF": "right foot"}
# axes in greys, so that only the qualities are in colour
AXIS_COLORS = {"X": "#c3cbd4", "Y": "#e1e5ea", "Z": "#a5b0bd"}
_LOW, _MID, _HIGH = "#e07a5f", "#f2c14e", "#6ab187"
GROUP_TITLES = {"raw": "Raw data", "sensor": "Sensor at rest", "orientation": "Orientation", "protocol": "Protocol",
                "uturn": "U-turn", "segmentation": "Segmentation"}

# --- font: Inter is shipped with the code (SIL Open Font License, package/fonts/OFL.txt) so that
# the figures look the same everywhere; DejaVu Sans (matplotlib) is the fallback -----------------
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
for _f in ("Inter-Regular.otf", "Inter-Bold.otf"):
    try:
        font_manager.fontManager.addfont(os.path.join(_FONT_DIR, _f))
    except (OSError, RuntimeError):
        pass
STYLE = {"font.family": ["Inter", "DejaVu Sans"]}


def styled(function):
    """Draw the figure with the house style (font)."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return function(*args, **kwargs)
    return wrapper


def quality_color(q):
    """Colour of the class of a quality: terracotta up to 50 (critical), from a terracotta-honey
    mix to honey above 50 up to 75 (acceptable), sage green above 75 (good); grey if not available."""
    if q is None:
        return MUTED
    if q <= 50:
        return _LOW
    if q > 75:
        return _HIGH
    v = 0.5 + 0.5 * (q - 50) / 25.0
    return tuple((1 - v) * np.array(mcolors.to_rgb(_LOW)) + v * np.array(mcolors.to_rgb(_MID)))


def _fmt(q):
    return "–" if q is None else "{:.0f}".format(q)


# ---------------------------------------------------------------------------------------
# Score figure
# ---------------------------------------------------------------------------------------

def _arc(ax, cx, cy, r, a0, a1, color, lw, zorder=2, ls="-", alpha=1.0):
    """Arc of radius r from angle a0 to a1 (degrees, counter-clockwise) with round caps."""
    t = np.radians(np.linspace(a0, a1, max(2, int(abs(a1 - a0)))))
    ax.plot(cx + r * np.cos(t), cy + r * np.sin(t), color=color, lw=lw, solid_capstyle="round",
            dash_capstyle="round", ls=ls, zorder=zorder, alpha=alpha)


def _progress_ring(ax, cx, cy, r, value, lw, fontsize, label=None):
    _arc(ax, cx, cy, r, 0, 360, TRACK, lw, zorder=1)
    if value is not None and value > 0.5:
        _arc(ax, cx, cy, r, 90, 90 - 3.6 * min(value, 99.7), quality_color(value), lw)
    ax.text(cx, cy, _fmt(value), ha="center", va="center", fontsize=fontsize, weight="bold", zorder=5,
            color=_LOW if value is not None and value <= 50 else INK)
    if label:
        ax.text(cx, cy - 0.33 * r - 0.08, label, ha="center", va="top", fontsize=fontsize * 0.32, color=INK2, zorder=5)


def _critical_rows(assessment, n_max=10):
    """Rows (group, indicator, quality, reason) of the placement corrections, of the indicators at 75
    or below and of the indicators left out of the scores, and the heading of the list."""
    from .report import left_out, placement_messages
    st = assessment.params["settings"]
    crit = sorted([i for i in assessment.indicators if i.quality is not None and i.quality <= st["good"]],
                  key=lambda i: i.quality)
    rows = [("Placement", m, None, None) for m in placement_messages(assessment)]
    for i in crit[:n_max]:
        why = i.note if i.note else "value {:.3g} {}".format(i.value, i.unit) if i.value is not None else ""
        rows.append((GROUP_TITLES[i.group], "{} {}".format(i.name, i.sensor or "").strip(), i.quality, why))
    if len(crit) > n_max:
        rows.append(("", "… and {} more indicators at 75 or below (see quality.txt)".format(len(crit) - n_max),
                     None, None))
    skipped = left_out(assessment)
    for name, sensors, reason in skipped:
        rows.append(("Left out", "{} {}".format(name, sensors).strip(), "–", reason))
    head = "Indicators at 75 or below (critical up to 50)" if crit else "No indicator at 75 or below"
    if skipped:
        head += "  ·  indicators left out of the scores"
    return head, rows


# ---------------------------------------------------------------------------------------
# Score figure: the sensors on a schematic body, the groups and the global score on the right
# ---------------------------------------------------------------------------------------

SENSOR_TITLES = {"HE": "Head", "LB": "Lower back", "LF": "Left foot", "RF": "Right foot"}
SKIN = "#ebe8e3"
# layout of the score figure, in inches: width, title band, main area, colour scale, list rows
_W, _TOP, _MAIN, _SCALE, _ROW = 13.0, 0.75, 7.0, 0.8, 0.25
# columns of the list (inches from the left): group, indicator, quality, reason, right margin
_COLS = (0.45, 2.05, 4.75, 5.15, 12.6)


def _pill(ax, x, y, w, h, text, q, fontsize=9):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size={}".format(h / 2),
                                facecolor=quality_color(q), edgecolor="none", alpha=0.95 if q is not None else 0.5,
                                zorder=4))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fontsize, weight="bold", zorder=5,
            color=INK if q is None or q > 50 else "white")


def _glyph(ax, x, y, theta, size=0.34):
    """Axes of a sensor in the picture plane: X (up for a classic sensor), Y, and Z towards the
    viewer; theta = rotation of the sensor in its plane (degrees)."""
    for name, base, color in (("X", 90.0, INK), ("Y", 180.0, INK2)):
        a = np.radians(base + theta)
        dx, dy = size * np.cos(a), size * np.sin(a)
        ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=0, shrinkB=0, mutation_scale=9))
        ax.text(x + 1.36 * dx, y + 1.36 * dy, name, ha="center", va="center", fontsize=8.5, color=color, zorder=6,
                weight="bold")
    ax.plot(x, y, "o", ms=7, mfc="white", mec=INK, mew=1.1, zorder=6)
    ax.plot(x, y, "o", ms=2, color=INK, zorder=7)
    ax.text(x + 0.17, y - 0.22, "Z", fontsize=8, color=INK2, zorder=6)


def _body(ax, cx, y0, k):
    """Schematic body seen from the back: centre cx, feet at y0, scale k (figure units)."""
    P = lambda bx, by: (cx + k * bx, y0 + k * by)        # noqa: E731
    patch = lambda xy, w, h, r: ax.add_patch(FancyBboxPatch(  # noqa: E731
        P(*xy), k * w, k * h, boxstyle="round,pad=0,rounding_size={}".format(k * r), facecolor=SKIN,
        edgecolor="none", zorder=1))
    patch((-1.55, 5.2), 3.1, 4.3, 0.7)            # trunk
    patch((-2.25, 5.6), 0.55, 3.7, 0.27)          # arms
    patch((1.7, 5.6), 0.55, 3.7, 0.27)
    patch((-1.25, 0.55), 1.0, 5.0, 0.45)          # legs
    patch((0.25, 0.55), 1.0, 5.0, 0.45)
    patch((-0.35, 9.4), 0.7, 0.6, 0.2)            # neck
    ax.add_patch(plt.Circle(P(0, 10.65), k * 0.95, color=SKIN, zorder=1))
    ax.add_patch(FancyBboxPatch(P(-1.45, 0.0), k * 1.4, k * 0.6, boxstyle="round,pad=0,rounding_size={}".format(k * 0.3),
                                facecolor=SKIN, edgecolor="none", zorder=1))
    ax.add_patch(FancyBboxPatch(P(0.05, 0.0), k * 1.4, k * 0.6, boxstyle="round,pad=0,rounding_size={}".format(k * 0.3),
                                facecolor=SKIN, edgecolor="none", zorder=1))
    return {"HE": P(0, 10.65), "LB": P(0, 7.0), "LF": P(-0.75, 0.3), "RF": P(0.75, 0.3)}


def _sensor_card(ax, x, y, s, assessment, w=3.2, h=1.22):
    sc = assessment.scores.per_sensor[s]
    present = s in assessment.aligned.acc
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="white", edgecolor="#dedad3", lw=1.0, zorder=3))
    ax.add_patch(FancyBboxPatch((x, y - h / 2), 0.07, h, boxstyle="square,pad=0", facecolor=SENSOR_COLORS[s],
                                edgecolor="none", zorder=4))
    ax.text(x + 0.2, y + h / 2 - 0.24, "{} ({})".format(SENSOR_TITLES[s], s), fontsize=11.5, weight="bold",
            color=SENSOR_COLORS[s], va="center", zorder=5)
    if not present:
        ax.text(x + 0.2, y - 0.14, "not provided", fontsize=10, color=MUTED, va="center", zorder=5)
        return
    p = (assessment.placement or {}).get(s)
    # the placement is reported, not scored: neutral colours, not those of the quality
    if p is None or not p.checked:
        status, color = "frame assumed classic", INK2
    elif p.classic:
        status, color = "classic placement", INK2
    else:
        status = "rotated {} in its plane, corrected".format({90: "+90°", 180: "180°", 270: "−90°"}[p.rotation])
        color = INK
    ax.text(x + 0.2, y + h / 2 - 0.55, status, fontsize=9.5, color=color, va="center", zorder=5)
    pw, gap = 0.9, 0.07
    for k, (g, label) in enumerate((("raw", "raw"), ("sensor", "rest"), ("orientation", "orient."))):
        _pill(ax, x + 0.2 + k * (pw + gap), y - h / 2 + 0.27, pw, 0.32, "{} {}".format(label, _fmt(sc[g])), sc[g])


def _wrap(text, width_in, fontsize):
    """Lines of ``text`` that fit in ``width_in`` inches at ``fontsize`` points (average glyph width)."""
    import textwrap
    return textwrap.wrap(str(text), max(20, int(width_in * 72 / (0.52 * fontsize)))) or [""]


def _scale_and_list(fig, assessment, top_in, H, rows, head):
    """Colour scale with the three classes, then the list of the indicators to look at, under the main
    area of the score figure (``top_in``: inches from the top of the figure)."""
    x0, x1 = 6.65, 12.55
    cax = fig.add_axes([x0 / _W, 1 - (top_in + 0.42) / H, (x1 - x0) / _W, 0.13 / H])
    grad = np.linspace(0, 100, 256)
    cax.imshow([grad], aspect="auto", extent=(0, 100, 0, 1),
               cmap=mcolors.ListedColormap([quality_color(v) for v in grad]))
    cax.set_yticks([])
    cax.set_xticks([0, 50, 75, 100])
    cax.tick_params(labelsize=9, colors=INK2, length=0, pad=3)
    for side in cax.spines.values():
        side.set_visible(False)
    for v, name in ((25, "critical"), (62.5, "acceptable"), (87.5, "good")):
        cax.text(v, 1.6, name, ha="center", va="bottom", fontsize=9, color=INK2)
    y = top_in + _SCALE + 0.1
    fig.text(_COLS[0] / _W, 1 - y / H, head, fontsize=11.5, color=INK, weight="bold", va="top")
    y += 0.42
    for group, what, q, why in rows:
        if why is None:                        # a message over the whole width (placement, "and more")
            lines = _wrap(what, _COLS[4] - _COLS[1], 10)
            fig.text(_COLS[0] / _W, 1 - y / H, group, fontsize=10, color=INK2, va="top")
            for k, line in enumerate(lines):
                fig.text(_COLS[1] / _W, 1 - (y + k * _ROW) / H, line, fontsize=10, color=INK, va="top")
            y += _ROW * len(lines)
            continue
        lines = _wrap(why, _COLS[4] - _COLS[3], 10)
        fig.text(_COLS[0] / _W, 1 - y / H, group, fontsize=10, color=INK2, va="top")
        fig.text(_COLS[1] / _W, 1 - y / H, what, fontsize=10, color=INK, va="top", weight="bold")
        value = q if isinstance(q, str) else _fmt(q)
        fig.text((_COLS[3] - 0.15) / _W, 1 - y / H, value, fontsize=10, va="top", ha="right", weight="bold",
                 color=MUTED if isinstance(q, str) else _LOW if q <= 50 else INK)
        for k, line in enumerate(lines):
            fig.text(_COLS[3] / _W, 1 - (y + k * _ROW) / H, line, fontsize=10, color=INK2, va="top")
        y += _ROW * len(lines)


def _list_height(rows):
    n = 0
    for group, what, q, why in rows:
        n += len(_wrap(what, _COLS[4] - _COLS[1], 10)) if why is None else len(_wrap(why, _COLS[4] - _COLS[3], 10))
    return n * _ROW


@styled
def score_figure(assessment, title=None):
    """Score at a glance. Left: the four sensors on a schematic body seen from the back, each with
    its card (placement detected and corrected, scores of its raw data, rest and orientation).
    Right: the three sensor-level groups, the global score and the three trial-level groups
    (protocol, U-turn, segmentation). Below: the colour scale and the indicators to look at."""
    sc = assessment.scores
    head, rows = _critical_rows(assessment)
    H = _TOP + _MAIN + _SCALE + 0.55 + _list_height(rows) + 0.3
    fig = plt.figure(figsize=(_W, H), facecolor=BACKGROUND)
    ax = fig.add_axes([0.0, 1 - (_TOP + _MAIN) / H, 1.0, _MAIN / H])
    ax.set_xlim(0, _W)
    ax.set_ylim(0, _MAIN)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.45 / _W, 1 - 0.28 / H, title or "Recording quality", fontsize=18, color=INK, weight="bold", va="top")

    # --- sensors: body, discs and cards --------------------------------------------------------------
    cx, card_x = 1.55, 3.0
    pos = _body(ax, cx, 0.3, 0.52)
    ax.text((0.38 + card_x + 3.2) / 2, _MAIN - 0.25, "Sensors", ha="center", fontsize=13, weight="bold", color=INK)
    cards = {"HE": 5.85, "LB": 4.12, "LF": 2.39, "RF": 0.71}
    for s in SENSORS:
        x, y = pos[s]
        ax.plot([x, card_x], [y, cards[s]], color=SENSOR_COLORS[s], lw=1.0, alpha=0.6, zorder=2)
        if s in assessment.aligned.acc:
            p = (assessment.placement or {}).get(s)
            # disc in the colour of the sensor, ring in the colour of its quality (the lowest of its
            # raw data, rest and orientation scores)
            q = combine([sc.per_sensor[s][g] for g in ("raw", "sensor", "orientation")])
            ax.add_patch(plt.Circle((x, y), 0.36, color=SENSOR_COLORS[s], alpha=0.22, lw=0, zorder=2))
            ax.add_patch(plt.Circle((x, y), 0.36, facecolor="none", edgecolor=quality_color(q), lw=3.2, zorder=2.5))
            _glyph(ax, x, y, p.rotation if p is not None else 0)
        else:
            ax.add_patch(plt.Circle((x, y), 0.25, facecolor="white", edgecolor=MUTED, ls=(0, (1, 2)), zorder=2))
        _sensor_card(ax, card_x, cards[s], s, assessment)

    # --- the six groups around the global score ------------------------------------------------------
    gx, gy, lx, tx = 9.6, 3.5, 7.25, 11.95
    ys = (5.6, 3.5, 1.4)
    ax.add_patch(plt.Circle((gx, gy), 1.38, color=HALO, zorder=0))
    _progress_ring(ax, gx, gy, 1.05, sc.global_score, lw=19, fontsize=44)
    from .scoring import quality_class
    klass = quality_class(sc.global_score, assessment.params["settings"])
    ax.text(gx, gy - 1.65, klass or "not assessed", ha="center", va="center", fontsize=11.5, color=INK2)
    ax.text(lx, _MAIN - 0.25, "All sensors", ha="center", fontsize=13, weight="bold", color=INK)
    ax.text(tx, _MAIN - 0.25, "Trial", ha="center", fontsize=13, weight="bold", color=INK)
    for column, x0, side in (((("raw", "Raw data"), ("sensor", "Sensor at rest"), ("orientation", "Orientation")), lx, -1),
                             ((("protocol", "Protocol"), ("uturn", "U-turn"), ("segmentation", "Segmentation")), tx, 1)):
        for (g, label), y in zip(column, ys):
            ax.plot([gx + side * 1.42, x0 - side * 0.62], [gy, y], color=quality_color(sc.groups[g]), lw=2.5,
                    alpha=0.5, solid_capstyle="round", zorder=0)
            ax.add_patch(plt.Circle((x0, y), 0.66, color=BACKGROUND, zorder=0.5))
            _progress_ring(ax, x0, y, 0.55, sc.groups[g], lw=8, fontsize=16)
            ax.text(x0, y - 0.88, label, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)

    _scale_and_list(fig, assessment, _TOP + _MAIN, H, rows, head)
    return fig


# ---------------------------------------------------------------------------------------
# Construction sheet
# ---------------------------------------------------------------------------------------

def _ind(a, name, sensor=None):
    for i in a.indicators:
        if i.name == name and i.sensor == sensor:
            return i
    return None


def _chips(ax, items):
    """Row of rounded labels coloured by quality just above an axes: items = [(text, quality)]."""
    x = 0.0
    for text, q in items:
        w = 0.6 * 8.5 * len(text) + 10.0                # points
        ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(x + w / 2, 10), textcoords="offset points",
                    ha="center", va="center", fontsize=8.5, weight="bold", annotation_clip=False,
                    color=INK if q is None or q > 50 else "white",
                    bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.75", facecolor=quality_color(q),
                              edgecolor="none", alpha=0.9 if q is not None else 0.5))
        x += w + 5.0


def _panel(ax, group, title, score, chips, xlabel=None, ylabel=None):
    ax.set_facecolor("white")
    ax.annotate(" {} ".format(_fmt(score)), xy=(0, 1), xycoords="axes fraction", xytext=(0, 28),
                textcoords="offset points", fontsize=12, color=INK, weight="bold", va="bottom",
                annotation_clip=False, bbox=dict(boxstyle="round,pad=0.25", facecolor=quality_color(score),
                                                 edgecolor="none", alpha=0.9))
    ax.annotate("{}  ·  {}".format(GROUP_TITLES[group], title) if title else GROUP_TITLES[group], xy=(0, 1),
                xycoords="axes fraction", xytext=(38, 28), textcoords="offset points", fontsize=11.5, color=INK,
                weight="bold", va="bottom", annotation_clip=False)
    _chips(ax, chips)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(labelsize=9, colors=INK2)
    ax.grid(True, color=GRID, linewidth=0.7)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color=INK2)


def _sensor_chips(a, group):
    return [("{} {}".format(s, _fmt(a.scores.per_sensor[s][group])), a.scores.per_sensor[s][group]) for s in a.aligned.sensors]


def _rest_slice(a, s, window=None):
    """Quietest second of sensor s in the standing period (the whole recording without a usable
    standing period: shown, not scored)."""
    if window is None and a.stillness.rest is None:
        st = a.params["settings"]
        act = gyr_activity(a.aligned, s, st["still_win"])
        return slice(*quietest(act, int(round(st["rest_sub"] * a.aligned.freq))))
    return rest_window(a.aligned, a.stillness, s, a.params["settings"], window)


@styled
def construction_sheet(assessment):
    """Signals and intermediate results behind every indicator."""
    a, al, st, seg = assessment, assessment.aligned, assessment.stillness, assessment.segmentation
    freq, t, sensors = al.freq, al.time, al.sensors
    fig = plt.figure(figsize=(14, 17), facecolor=BACKGROUND)
    # as the score figure: the sensors on the left (raw data, rest, orientation), the trial on the
    # right (protocol, U-turn, segmentation)
    outer = fig.add_gridspec(1, 2, wspace=0.17, left=0.095, right=0.97, top=0.895, bottom=0.035)
    col_s = outer[0, 0].subgridspec(5, 1, hspace=0.62)
    col_t = outer[0, 1].subgridspec(3, 1, height_ratios=[0.8, 1.1, 1.1], hspace=0.3)
    fig.text(0.035, 0.985, "Construction of the quality score", fontsize=17, color=INK, weight="bold", va="top")
    for x, head in ((0.035, "Sensors"), (0.555, "Trial")):
        fig.text(x, 0.952, head, fontsize=13, color=INK, weight="bold", va="center")

    # A. data stream ------------------------------------------------------------------------
    ax = fig.add_subplot(col_s[0])
    for k, s in enumerate(SENSORS):
        y = len(SENSORS) - k
        if s not in al.stats:
            ax.text(0, y, "  not provided", va="center", fontsize=9, color=MUTED)
            continue
        stats = al.stats[s]
        ax.plot([(stats.first - al.start) / freq, (stats.last - al.start) / freq], [y, y],
                color=SENSOR_COLORS[s], lw=9, solid_capstyle="round")
        for first, length in stats.gaps:
            ax.plot([(first - al.start) / freq, (first + length - al.start) / freq], [y, y], color="black", lw=9,
                    solid_capstyle="butt", zorder=3)
        ax.annotate("{} lost".format(stats.n_missing), xy=((stats.last - al.start) / freq, y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(SENSORS), 0, -1), [SENSOR_NAMES[s] for s in SENSORS])
    ax.set_ylim(0.4, len(SENSORS) + 0.6)
    _panel(ax, "raw", "stream of each sensor (lost samples in black)", a.scores.groups["raw"],
           _sensor_chips(a, "raw"), xlabel="time (s)")

    # B. standing periods and walk --------------------------------------------------------------
    ax = fig.add_subplot(col_t[0])
    for w in (st.before, st.after):
        if w is not None:
            ax.axvspan(w.start / freq, w.end / freq, color="#e6eaf0", zorder=0)
            ax.text((w.start + w.end) / 2 / freq, 0.93, "standing {:.2f} s".format(w.duration(freq)),
                    transform=ax.get_xaxis_transform(), ha="center", fontsize=8.5, color=INK2)
    ax.axvspan(st.active.start / freq, st.active.end / freq, color="#f6efe3", zorder=0)
    ax.text((st.active.start + st.active.end) / 2 / freq, 0.93, "walk", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=8.5, color=INK2)
    ax.plot(t, np.clip(st.zeta, 1e-2, None), color=INK, lw=0.8)
    ax.axhline(1, color=INK2, lw=0.9, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, max(10.0, float(np.max(st.zeta)) * 2))
    i = _ind(a, "still_time")
    _panel(ax, "protocol", "standing {:.1f} s before the walk, {:.1f} s after".format(st.t_before, st.t_after),
           a.scores.groups["protocol"], [("standing time {}".format(_fmt(i.quality)), i.quality),
                                         ("U-turns {}".format(_fmt(_ind(a, "n_uturns").quality)), _ind(a, "n_uturns").quality)],
           xlabel="time (s)", ylabel="ζ (1: threshold)")

    # C. acceleration at rest ------------------------------------------------------------------
    ax = fig.add_subplot(col_s[1])
    for s in sensors:
        w = _rest_slice(a, s)
        x = np.arange(w.stop - w.start) / freq
        ax.plot(x, np.linalg.norm(al.acc[s][w], axis=1) - GRAVITY, color=SENSOR_COLORS[s], lw=1.1, label=s)
    ax.axhline(0, color=INK, lw=0.8, ls=":")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))            # room for the legend above the curves
    ax.legend(fontsize=8.5, frameon=False, ncol=4, loc="upper right")
    where = "quietest second {} the walk".format(st.rest.label) if st.rest is not None else \
        "no usable standing period, not scored"
    _panel(ax, "sensor", "|acceleration| − g, {}".format(where),
           a.scores.groups["sensor"], [("{} {}".format(s, _fmt(_ind(a, "still_acc", s).quality)), _ind(a, "still_acc", s).quality)
                                       for s in sensors], xlabel="time in the window (s)", ylabel="m/s²")

    # D. angular velocity at rest -------------------------------------------------------------------
    ax = fig.add_subplot(col_s[2])
    for s in sensors:
        w = _rest_slice(a, s)
        x = np.arange(w.stop - w.start) / freq
        bias = np.degrees(np.linalg.norm(np.mean(al.gyr[s][w], axis=0)))
        ax.plot(x, np.degrees(np.cumsum(al.gyr[s][w], axis=0) / freq) @ np.ones(3) / np.sqrt(3), color=SENSOR_COLORS[s],
                lw=1.1, label="{}  {:.2f}°/s".format(s, bias))
    ax.legend(fontsize=8.5, frameon=False, ncol=2, loc="upper left")
    chips = []
    for s in sensors:
        i = _ind(a, "gyro_bias", s)
        chips.append(("bias {} not scored".format(s), None) if i is None else
                     ("bias {} {}".format(s, _fmt(i.quality)), i.quality))
    _panel(ax, "sensor", "integrated angular velocity at rest (slope = bias)", a.scores.groups["sensor"], chips,
           xlabel="time in the window (s)", ylabel="deg")

    # E. orientation at rest, placement detected ------------------------------------------------------
    ax = fig.add_subplot(col_s[3])
    axes_rest = a.params["settings"]["rest_axes"]
    for k, s in enumerate(SENSORS):
        if s not in al.acc:
            continue
        g = np.mean(al.acc[s][_rest_slice(a, s)], axis=0)
        share = g ** 2 / np.sum(g ** 2)
        left = 0.0
        for j, axis in enumerate("XYZ"):
            expected = axis in axes_rest[s]
            ax.barh(k, share[j], left=left, color=AXIS_COLORS[axis], height=0.55,
                    edgecolor=INK if expected else "none", linewidth=1.2 if expected else 0)
            if share[j] > 0.08:
                ax.text(left + share[j] / 2, k, "{}{}".format("−" if g[j] < 0 else "+", axis), ha="center", va="center",
                        fontsize=8.5, color=INK)
            left += share[j]
        o, stab = _ind(a, "orient_rest", s), _ind(a, "orient_stability", s)
        p = (a.placement or {}).get(s)
        if o is not None and o.note.startswith("gravity along -"):
            where, color = "wrong sign", _LOW
        elif p is None or not p.checked:
            where, color = "frame assumed classic", INK2
        elif p.classic:
            where, color = "classic placement", INK2
        else:
            where, color = "rotated {}, corrected".format({90: "+90°", 180: "180°", 270: "−90°"}[p.rotation]), INK
        tilt = "Δtilt {:.1f}°".format(stab.value) if stab is not None and stab.value is not None else \
            "Δtilt –" if stab is not None else "orientation not scored (head)"
        if p is not None and p.R_tilt is not None and \
                p.tilt_corrected >= a.params["settings"].get("tilt_report_deg", 10.0):
            tilt += " · aligned {:.0f}°".format(p.tilt_corrected)   # alignment of the corrected file
        ax.text(1.03, k - 0.05, where, va="center", fontsize=8.5, color=color)
        ax.text(1.03, k + 0.33, tilt, va="center", fontsize=7.8, color=INK2)
    ax.set_yticks(range(len(SENSORS)), [SENSOR_NAMES[s] for s in SENSORS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.42)
    ax.set_xticks([0, 0.5, 1])
    _panel(ax, "orientation", "gravity per axis at rest (expected axes outlined)", a.scores.groups["orientation"],
           _sensor_chips(a, "orientation"), xlabel="share of the gravity")

    # F. walking plane ------------------------------------------------------------------------------------
    ax = fig.add_subplot(col_s[4])
    labels, k = [], 0
    act = st.active.slice()
    for s in sensors:
        e = np.mean((al.acc[s][act] - np.mean(al.acc[s][act], axis=0)) ** 2, axis=0)
        rows = [("acceleration " + s, e / np.sum(e), ("X", "Z"))]
        if s in FEET:
            eg = np.mean(al.gyr[s][act] ** 2, axis=0)
            rows.append(("rotation " + s, eg / np.sum(eg), ("Y",)))
        for name, share, good in rows:
            left = 0.0
            for j, axis in enumerate("XYZ"):
                ax.barh(k, share[j], left=left, color=AXIS_COLORS[axis], height=0.55,
                        edgecolor=INK if axis in good else "none", linewidth=1.2 if axis in good else 0)
                if share[j] > 0.08:
                    ax.text(left + share[j] / 2, k, axis, ha="center", va="center", fontsize=8.5, color=INK)
                left += share[j]
            labels.append(name)
            k += 1
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    chips = [("acc {} {}".format(s, _fmt(_ind(a, "walk_plane_acc", s).quality)), _ind(a, "walk_plane_acc", s).quality)
             for s in sensors if _ind(a, "walk_plane_acc", s) is not None]
    chips += [("rot {} {}".format(s, _fmt(_ind(a, "walk_plane_gyr", s).quality)), _ind(a, "walk_plane_gyr", s).quality) for s in FEET]
    _panel(ax, "orientation", "energy of the walk per axis (expected axes outlined)", a.scores.groups["orientation"], chips,
           xlabel="share of the energy")

    # G. U-turn -------------------------------------------------------------------------------------------
    ax = fig.add_subplot(col_t[1])
    chips = [(lab + " " + _fmt(_ind(a, n).quality), _ind(a, n).quality)
             for lab, n in (("amplitude", "uturn_amplitude"), ("head/trunk", "head_trunk"), ("drift", "drift_ratio"),
                            ("fit", "uturn_fit"))]
    draw_uturn(ax, a)
    _panel(ax, "uturn", "", a.scores.groups["uturn"], chips, xlabel="time (s)", ylabel="deg")

    # H. gait events ---------------------------------------------------------------------------------------
    ax = fig.add_subplot(col_t[2])
    n_ev = 0 if seg.gait_events is None else len(seg.gait_events)
    chips = [(lab + " " + _fmt(_ind(a, n).quality), _ind(a, n).quality)
             for lab, n in (("alternation", "alternation"), ("both feet off", "flight"))]
    draw_gait_events(ax, a)
    _panel(ax, "segmentation", "{} events".format(n_ev), a.scores.groups["segmentation"], chips, xlabel="time (s)")
    return fig


_LABELS = {
    "en": {"lb": "lower back", "he": "head", "no_uturn": "U-turn not segmented", "no_events": "no gait events",
           "turn": "turn {:.0f}°"},
    "fr": {"lb": "tronc", "he": "tête", "no_uturn": "demi-tour non segmenté", "no_events": "pas d'événements de marche",
           "turn": "rotation {:.0f}°"},
}


def draw_uturn(ax, assessment, lang="en"):
    """Heading of the lower back and of the head about the vertical (the input of uturn_amplitude
    and head_trunk), with the boundaries of the U-turn and the windows of 1 s over which the heading
    is averaged on each side (no quality value)."""
    a, al, seg = assessment, assessment.aligned, assessment.segmentation
    freq, t, u, lab = al.freq, al.time, seg.uturn, _LABELS[lang]
    if u is None:
        ax.text(0.5, 0.5, "{}\n{}".format(lab["no_uturn"], seg.uturn_error), transform=ax.transAxes, ha="center",
                va="center", fontsize=9, color=_LOW)
        return
    st = a.params["settings"]
    m = int(round(st["turn_margin"] * freq))
    ax.axvspan(u.start / freq, u.end / freq, color="#f6efe3", zorder=0)
    for lo, hi in ((max(u.start - m, 0), u.start), (u.end, min(u.end + m, al.n))):
        ax.axvspan(lo / freq, hi / freq, color="#e6eaf0", zorder=0)
    h_lb = heading(al, a.stillness, "LB", st)
    sign = 1.0 if h_lb[min(u.end, al.n - 1)] >= h_lb[u.start] else -1.0     # drawn as an increasing turn
    curves = [("LB", lab["lb"], h_lb)]
    if "HE" in al.acc:
        curves.append(("HE", lab["he"], heading(al, a.stillness, "HE", st)))
    for s, name, h in curves:
        h = sign * (h - np.mean(h[max(u.start - m, 0):max(u.start, 1)]))
        ax.plot(t, h, color=SENSOR_COLORS[s], lw=1.3,
                label="{}, {}".format(name, lab["turn"].format(turn(h, u.start, u.end, m))))
    for b in (u.start, u.end):
        ax.axvline(b / freq, color=INK, lw=0.8)
    ax.axhline(0, color=INK2, lw=0.6, ls=":")
    ax.axhline(180, color=INK2, lw=0.6, ls=":")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")


def draw_gait_events(ax, assessment, lang="en"):
    """Angular velocity of the feet about their medio-lateral axis, with the swing phases (toe-off to
    heel strike) found by the segmentation (no quality value)."""
    al, seg = assessment.aligned, assessment.segmentation
    freq, t, ev, u = al.freq, al.time, seg.gait_events, seg.uturn
    offset = {0: 0.0, 1: -1.0}
    for foot, s in ((0, "LF"), (1, "RF")):
        gy = np.degrees(al.gyr[s][:, 1])
        scale = np.percentile(np.abs(gy), 99) or 1.0
        ax.plot(t, gy / scale / 2.2 + offset[foot], color=SENSOR_COLORS[s], lw=0.9)
        ax.text(-0.01, offset[foot], s, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5,
                color=SENSOR_COLORS[s], weight="bold")
        if ev is not None:
            for r in ev[ev.Foot == foot].itertuples():
                ax.axvspan(r.TO / freq, r.HS / freq, ymin=(offset[foot] + 1.5) / 2.0 - 0.24,
                           ymax=(offset[foot] + 1.5) / 2.0 + 0.24, color=SENSOR_COLORS[s], alpha=0.16, lw=0)
    if u is not None:
        ax.axvspan(u.start / freq, u.end / freq, color="#f6efe3", zorder=0)
    ax.set_ylim(-1.5, 0.5)
    ax.set_yticks([])
    if ev is None:
        ax.text(0.5, 0.5, "{}\n{}".format(_LABELS[lang]["no_events"], seg.gait_events_error), transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color=_LOW)
