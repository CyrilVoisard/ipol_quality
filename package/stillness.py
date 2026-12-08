# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standing periods and walk (article, Section 2.3, "Standing periods").

Each sample is labelled as rest or movement, without any sliding window, so that the
boundaries of the standing periods are exact:

1. for each sensor of S0 (the two feet: the trunk and the head may sway while the subject stands),
   the offset b_s of the gyroscope and the norm g_s of the acceleration at rest are estimated on
   its quietest second of the whole recording;
2. zeta(i) is the largest deviation from these references over the sensors, each deviation
   divided by its threshold (a fraction rho of its level on the central third of the recording):
   zeta(i) < 1 when both feet are at rest;
3. the labels rest / move minimise the costs max(zeta - 1, 0) at rest and max(1 - zeta, 0) in
   movement, plus beta for each change of state (exact solution by dynamic programming);
4. the walk is the longest movement period, once the pauses shorter than 1 s are merged into it;
   the standing period before (after) the walk is the longest rest period before (after) it.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Window:
    label: str
    start: int        # first sample
    end: int          # last sample + 1

    def slice(self):
        return slice(self.start, self.end)

    def duration(self, freq):
        return (self.end - self.start) / freq


@dataclass
class Stillness:
    t_before: float               # duration of the standing period before the walk (s), 0 without it
    t_after: float                # duration of the standing period after the walk (s), 0 without it
    before: Optional[Window]      # R_b: longest rest period before the walk
    after: Optional[Window]       # R_a: longest rest period after the walk
    rest: Optional[Window]        # standing period of the rest values: R_b if usable, else R_a (None)
    active: Window                # the walk A
    zeta: np.ndarray              # statistic zeta(i)
    at_rest: np.ndarray           # labels (True: rest)
    min_rest: int                 # samples from which a standing period is usable

    def usable(self, window):
        """A standing period is usable for the rest values when it lasts at least 0.3 s."""
        return window is not None and window.end - window.start >= self.min_rest


# --- small tools ------------------------------------------------------------------------------

def runs(mask):
    """(start, end) of the runs of True values of a boolean array (end excluded)."""
    edges = np.diff(np.concatenate(([0], np.asarray(mask, dtype=int), [0])))
    return list(zip(np.where(edges == 1)[0].tolist(), np.where(edges == -1)[0].tolist()))


def moving_std(x, win):
    """Centred moving standard deviation over ``win`` samples."""
    return pd.Series(x).rolling(win, center=True, min_periods=1).std(ddof=0).to_numpy()


def gyr_activity(aligned, sensor, win_s):
    """Criterion of the quietest second (article, Equation quietest): norm of the moving standard
    deviations of the three axes of the angular velocity. It does not depend on the offset."""
    win = max(3, int(round(win_s * aligned.freq)))
    gyr = aligned.gyr[sensor]
    return np.sqrt(sum(moving_std(gyr[:, k], win) ** 2 for k in range(3)))


def quietest(activity, length, lo=0, hi=None):
    """(start, end) of the window of ``length`` samples of smallest mean activity in [lo, hi),
    or the whole of [lo, hi) when it is shorter."""
    hi = len(activity) if hi is None else hi
    length = max(1, min(length, hi - lo))
    c = np.concatenate(([0.0], np.cumsum(activity[lo:hi])))
    k = int(np.argmin(c[length:] - c[:-length]))
    return lo + k, lo + k + length


def rest_window(aligned, stillness, sensor, settings, window=None):
    """Quietest second W_s of ``sensor`` in ``window`` (default: the standing period of the rest
    values, stillness.rest), as a slice."""
    window = window or stillness.rest
    activity = gyr_activity(aligned, sensor, settings["still_win"])
    length = int(round(settings["rest_sub"] * aligned.freq))
    return slice(*quietest(activity, length, window.start, window.end))


# --- the three steps ---------------------------------------------------------------------------

def zeta(aligned, settings):
    """Statistic zeta(i) (article, Equation zeta) and the thresholds of each sensor.

    For each sensor of S0: deviation of the angular velocity from its offset at rest and of the
    norm of the acceleration from its value at rest, each divided by its threshold, a fraction rho
    of its root mean square on the central third of the recording (with a lower bound)."""
    n = aligned.n
    centre = slice(n // 3, 2 * n // 3)
    length = int(round(settings["rest_sub"] * aligned.freq))
    ratios, thresholds = [], {}
    for s in settings["standing_sensors"]:
        q = slice(*quietest(gyr_activity(aligned, s, settings["still_win"]), length))
        b = np.mean(aligned.gyr[s][q], axis=0)                         # offset of the gyroscope
        g = np.mean(np.linalg.norm(aligned.acc[s][q], axis=1))          # norm of the acceleration
        dev_gyr = np.linalg.norm(aligned.gyr[s] - b, axis=1)
        dev_acc = np.abs(np.linalg.norm(aligned.acc[s], axis=1) - g)
        tau_gyr = max(settings["still_floor_gyr"], settings["still_rel"] * np.sqrt(np.mean(dev_gyr[centre] ** 2)))
        tau_acc = max(settings["still_floor_acc"], settings["still_rel"] * np.sqrt(np.mean(dev_acc[centre] ** 2)))
        ratios += [dev_gyr / tau_gyr, dev_acc / tau_acc]
        thresholds[s] = (float(tau_gyr), float(tau_acc))
    return np.max(ratios, axis=0), thresholds


def rest_labels(z, beta):
    """Labels rest (True) / move (False) minimising (article, Equation labels)

        sum_i c(e_i, zeta(i)) + beta * (number of changes of state),
        c(rest, zeta) = max(zeta - 1, 0),  c(move, zeta) = max(1 - zeta, 0).

    Exact solution by dynamic programming (Viterbi algorithm with two states)."""
    cost = np.vstack([np.maximum(z - 1.0, 0.0), np.maximum(1.0 - z, 0.0)])     # row 0: rest, row 1: move
    n = len(z)
    total = cost[:, 0].copy()                 # best total cost of the labels up to i, ending in each state
    came_from = np.zeros((2, n), dtype=np.int8)
    for i in range(1, n):
        new = np.empty(2)
        for state in (0, 1):
            stay, switch = total[state], total[1 - state] + beta
            came_from[state, i] = state if stay <= switch else 1 - state
            new[state] = min(stay, switch) + cost[state, i]
        total = new
    labels = np.empty(n, dtype=np.int8)       # backtracking
    labels[-1] = int(np.argmin(total))
    for i in range(n - 1, 0, -1):
        labels[i - 1] = came_from[labels[i], i]
    return labels == 0


def detect_stillness(aligned, settings):
    """Standing periods before and after the walk, and the walk."""
    freq, n = aligned.freq, aligned.n
    z, _ = zeta(aligned, settings)
    at_rest = rest_labels(z, settings["still_penalty"] * freq)

    # the walk: longest movement period, the pauses shorter than 1 s being part of it
    gap = int(round(settings["still_merge_gap"] * freq))
    merged = []
    for b, e in runs(~at_rest):
        if merged and b - merged[-1][1] < gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((b, e))
    i0, i1 = max(merged, key=lambda r: r[1] - r[0]) if merged else (n, n)

    # standing periods: longest rest period before and after the walk (the closest to the walk
    # in case of a tie)
    before = [r for r in runs(at_rest[:i0])]
    after = [(i1 + b, i1 + e) for b, e in runs(at_rest[i1:])]
    before = Window("before", *max(before, key=lambda r: (r[1] - r[0], r[0]))) if before else None
    after = Window("after", *max(after, key=lambda r: (r[1] - r[0], -r[0]))) if after else None

    still = Stillness(t_before=0.0 if before is None else before.duration(freq),
                      t_after=0.0 if after is None else after.duration(freq),
                      before=before, after=after, rest=None, active=Window("walk", i0, max(i1, i0)),
                      zeta=z, at_rest=at_rest, min_rest=int(round(settings["still_min_duration"] * freq)))
    # rest values: in the standing period before the walk, else after it
    still.rest = before if still.usable(before) else after if still.usable(after) else None
    return still
