# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later
"""U-turn detection: is the segmentation consistent? (article, Section 4.5)

Apart from uturn_fit, the indicators only use the boundaries [u0, u1] of the U-turn, so that they do
not depend on the segmentation algorithm."""

import numpy as np

from ..segmentation import low_pass
from ..stillness import rest_window
from .base import absent, impossible, make, not_assessed

GROUP = "uturn"
NAMES = (("uturn_amplitude", "deg"), ("head_trunk", "-"), ("drift_ratio", "-"), ("uturn_fit", "-"))


def heading(aligned, stillness, sensor, settings):
    """Heading h_s of a sensor (deg, article, Equation heading): integral of its angular velocity
    about the vertical. The angular velocity is low-pass filtered (Butterworth, order 8, 14 Hz) and
    taken without its offset at rest (when there is a usable standing period); the vertical is the
    direction of the mean acceleration of the sensor over the walk."""
    gyr = low_pass(aligned.gyr[sensor], aligned.freq)
    if stillness.rest is not None:
        gyr = gyr - np.mean(aligned.gyr[sensor][rest_window(aligned, stillness, sensor, settings)], axis=0)
    walk = stillness.active.slice() if stillness.active.end - stillness.active.start >= 2 else slice(None)
    g = np.mean(aligned.acc[sensor][walk], axis=0)
    return np.degrees(np.cumsum(gyr @ (g / np.linalg.norm(g))) / aligned.freq)


def turn(h, start, end, margin):
    """Delta_s: change of the heading h across the U-turn [start, end], the heading being averaged
    over ``margin`` samples (about a stride) before and after, to cancel the oscillation of the steps."""
    before = h[max(start - margin, 0):max(start, 1)]
    after = h[min(end, len(h) - 1):min(end + margin, len(h))]
    return float(abs(np.mean(after) - np.mean(before)))


def compute(aligned, stillness, segmentation, params):
    st = params["settings"]
    u = segmentation.uturn
    if u is None:
        reason = "U-turn not segmented ({})".format(segmentation.uturn_error)
        return [absent(n, GROUP, None, unit) if n == "head_trunk" and "HE" not in aligned.acc
                else impossible(n, GROUP, None, unit, reason) for n, unit in NAMES]

    margin = int(round(st["turn_margin"] * aligned.freq))
    turn_lb = turn(heading(aligned, stillness, "LB", st), u.start, u.end, margin)
    out = [make("uturn_amplitude", GROUP, None, turn_lb, "deg", abs(180.0 - turn_lb), params,
                note="trunk turn {:.0f} deg".format(turn_lb))]

    # head_trunk: 1 - min / max of the turns of the head and of the trunk
    if "HE" not in aligned.acc:
        out.append(absent("head_trunk", GROUP, None, "-"))
    else:
        turn_he = turn(heading(aligned, stillness, "HE", st), u.start, u.end, margin)
        ratio = min(turn_he, turn_lb) / max(turn_he, turn_lb) if max(turn_he, turn_lb) > 0 else 0.0
        out.append(make("head_trunk", GROUP, None, ratio, "-", 1.0 - ratio, params,
                        note="head {:.0f} deg, trunk {:.0f} deg".format(turn_he, turn_lb)))

    out.append(drift_ratio(aligned, stillness, u, turn_lb, params))

    # uturn_fit: 1 - R^2 of the turning model, when the segmentation has one
    if u.r2 is None:
        out.append(not_assessed("uturn_fit", GROUP, None, "-", "no R² in the segmentation file"))
    else:
        out.append(make("uturn_fit", GROUP, None, u.r2, "-", max(0.0, 1.0 - u.r2), params))
    return out


def drift_ratio(aligned, stillness, u, turn_lb, params):
    """Offset of the trunk gyroscope about the vertical at rest compared with the mean turning rate:
    delta = offset x duration of the U-turn / turn of the trunk, the share of the turn that the
    offset adds over the U-turn."""
    if stillness.rest is None:
        return not_assessed("drift_ratio", GROUP, None, "-", "no usable standing period (scored by still_time)")
    duration = (u.end - u.start) / aligned.freq
    if turn_lb <= 0 or duration <= 0:
        return impossible("drift_ratio", GROUP, None, "-", "U-turn of zero amplitude or duration")
    w = rest_window(aligned, stillness, "LB", params["settings"])
    abar = np.mean(aligned.acc["LB"][w], axis=0)
    offset = abs(float(np.degrees(np.mean(aligned.gyr["LB"][w], axis=0) @ (abar / np.linalg.norm(abar)))))
    ratio = offset * duration / turn_lb
    return make("drift_ratio", GROUP, None, ratio, "-", ratio, params,
                note="trunk offset {:.2f} deg/s about the vertical over a U-turn of {:.1f} s: {:.1f} deg added "
                     "to a turn of {:.0f} deg".format(offset, duration, offset * duration, turn_lb))
