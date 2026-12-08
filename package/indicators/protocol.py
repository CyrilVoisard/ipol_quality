# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Protocol: was the protocol respected? (article, Section 4.4), and
Orientation: is each sensor aligned as expected? (article, Section 4.3)"""

import numpy as np

from ..params import FEET, SENSORS
from ..stillness import rest_window
from .base import absent, impossible, make, not_assessed

GROUP = "protocol"              # trial level: number of U-turns, standing time
ORIENTATION = "orientation"     # per sensor (lower back, feet)
NO_REST = "no usable standing period (scored by still_time)"
_AXIS = {"X": 0, "Y": 1, "Z": 2}


def compute(aligned, stillness, segmentation, params):
    return protocol(stillness, segmentation, params) + orientation(aligned, stillness, params)


def protocol(stillness, segmentation, params):
    st = params["settings"]
    out = []

    # n_uturns: a table of qualities (100 for one U-turn, 75 for two, 50 for three, 0 otherwise)
    u = segmentation.uturn
    if u is None:
        out.append(impossible("n_uturns", GROUP, None, "-", "U-turn not segmented ({})".format(segmentation.uturn_error)))
    elif u.n_uturns is None:
        out.append(impossible("n_uturns", GROUP, None, "-", "no number of U-turns in the segmentation file"))
    else:
        table = {int(k): float(v) for k, v in st["n_uturns_quality"].items()}
        out.append(make("n_uturns", GROUP, None, u.n_uturns, "-", abs(u.n_uturns - 1), params,
                        q=table.get(u.n_uturns, 0.0),
                        note="{} U-turn{} counted".format(u.n_uturns, "s" if u.n_uturns != 1 else "")))

    # still_time: the standing period before the walk decides; the one after the walk weighs a
    # quarter. delta = max(1 - s_b / T_b, (1 - s_a / T_a) / 4), so Q = min(100 s_b / T_b, 75 + 25 s_a / T_a)
    tb, ta, w = st["still_before_target"], st["still_after_target"], st["still_after_weight"]
    sb, sa = min(stillness.t_before, tb), min(stillness.t_after, ta)
    note = "standing {:.1f} s before the walk ({:g} s expected) and {:.1f} s after ({:g} s expected)".format(
        stillness.t_before, tb, stillness.t_after, ta)
    if stillness.t_after == 0:
        note += "; feet still moving at the end: the end of the walk is not recorded"
    delta = max(1.0 - sb / tb, w * (1.0 - sa / ta))
    out.append(make("still_time", GROUP, None, sb + sa, "s", delta, params, note=note))
    return out


def orientation(aligned, stillness, params):
    st = params["settings"]
    out = []
    a = stillness.active.slice()
    walk = stillness.active.end - stillness.active.start >= 2
    for s in SENSORS:
        if s not in st["still_sensors"]:
            continue    # the head: its tilt and its sway are behaviour, not a defect of the recording
        if s not in aligned.acc:
            out += [absent("orient_rest", ORIENTATION, s, "-"), absent("walk_plane_acc", ORIENTATION, s, "-")]
            out += [absent("walk_plane_gyr", ORIENTATION, s, "-")] if s in FEET else []
            out += [absent("orient_stability", ORIENTATION, s, "deg")]
            continue
        acc, gyr = aligned.acc[s], aligned.gyr[s]
        out.append(orient_rest(aligned, stillness, s, params))

        # walk_plane_acc: share of the energy of the dynamic acceleration along Y (out of the
        # sagittal plane); walk_plane_gyr (feet): 1 - share of the angular velocity energy along Y
        if walk:
            dyn = acc[a] - np.mean(acc[a], axis=0)
            energy = np.mean(dyn ** 2, axis=0)
            off = float(sum(energy[_AXIS[k]] for k in "XYZ" if k not in st["sagittal_axes"]) / np.sum(energy))
            out.append(make("walk_plane_acc", ORIENTATION, s, off, "-", off, params))
            if s in FEET:
                e = np.mean(gyr[a] ** 2, axis=0)
                along_y = float(e[_AXIS[st["foot_gyr_axis"]]] / np.sum(e))
                out.append(make("walk_plane_gyr", ORIENTATION, s, along_y, "-", 1.0 - along_y, params))
        else:
            out.append(impossible("walk_plane_acc", ORIENTATION, s, "-", "no walk detected"))
            if s in FEET:
                out.append(impossible("walk_plane_gyr", ORIENTATION, s, "-", "no walk detected"))

        # orient_stability: angle between the mean accelerations of the quietest seconds in R_b and R_a
        missing = [label for label, w in (("before", stillness.before), ("after", stillness.after))
                   if not stillness.usable(w)]
        if missing:
            out.append(not_assessed("orient_stability", ORIENTATION, s, "deg",
                                    "no usable standing period {} the walk (scored by still_time)".format(
                                        " and ".join(missing))))
        else:
            g0 = np.mean(acc[rest_window(aligned, stillness, s, st, stillness.before)], axis=0)
            g1 = np.mean(acc[rest_window(aligned, stillness, s, st, stillness.after)], axis=0)
            cos = np.dot(g0, g1) / (np.linalg.norm(g0) * np.linalg.norm(g1))
            angle = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
            out.append(make("orient_stability", ORIENTATION, s, angle, "deg", angle, params))
    return out


def orient_rest(aligned, stillness, s, params):
    """Share gamma_s of the gravity at rest on the expected axes; quality 0 when the gravity is not
    on the positive side of each expected axis (sensor upside down, axes swapped)."""
    st = params["settings"]
    if stillness.rest is None:
        return not_assessed("orient_rest", ORIENTATION, s, "-", NO_REST)
    abar = np.mean(aligned.acc[s][rest_window(aligned, stillness, s, st)], axis=0)
    axes = st["rest_axes"][s]
    gamma = float(sum(abar[_AXIS[k]] ** 2 for k in axes) / np.sum(abar ** 2))
    gate = 1.0 if all(abar[_AXIS[k]] > 0 for k in axes) else 0.0
    main = int(np.argmax(np.abs(abar)))
    if not gate:
        note = "gravity along -{} instead of +{}: sensor upside down or axes swapped".format(
            "/".join(k for k in axes if abar[_AXIS[k]] <= 0), "/".join(axes))
    elif gamma < 0.75 and s in st.get("tilt_sensors", ()):
        note = "tilted {:.0f}° from the vertical at rest ({:.0f} % of the gravity on X): " \
               "X aligned on the vertical in corrected_{}.txt".format(np.degrees(np.arccos(np.sqrt(gamma))),
                                                                      100 * gamma, s)
    elif gamma < 0.75:
        note = "gravity mostly along {}{} ({:.0f} % on {}): sensor rotated or axes swapped".format(
            "+" if abar[main] > 0 else "-", "XYZ"[main], 100 * gamma, "+".join(axes))
    else:
        note = ""
    return make("orient_rest", ORIENTATION, s, gamma, "-", 1.0 - gamma, params, gate=gate, note=note)
