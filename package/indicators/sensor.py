# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sensor at rest: does it behave as expected at rest? (article, Section 4.2)

The four indicators are computed on the quietest second W_s of the standing period, before any
correction. Without a usable standing period they are not assessed (still_time scores it)."""

import numpy as np

from ..params import GRAVITY, SENSORS
from ..stillness import rest_window  # noqa: F401  (also imported from here by older scripts)
from .base import absent, impossible, make, not_assessed

GROUP = "sensor"
NAMES = (("still_acc", "m/s^2"), ("rest_acc", "-"), ("rest_gyr", "-"), ("gyro_bias", "deg/s"))
#: indicators not computed for the head, which may move while the subject stands still
BODY_ONLY = ("rest_acc", "rest_gyr", "gyro_bias")
NO_REST = "no usable standing period (scored by still_time)"


def compute(aligned, stillness, segmentation, params):
    st = params["settings"]
    out = []
    a = stillness.active.slice()
    walk = stillness.active.end - stillness.active.start >= 2
    for s in SENSORS:
        names = [(n, u) for n, u in NAMES if s in st["still_sensors"] or n not in BODY_ONLY]
        if s not in aligned.acc:
            out += [absent(name, GROUP, s, unit) for name, unit in names]
            continue
        if stillness.rest is None:
            out += [not_assessed(name, GROUP, s, unit, NO_REST) for name, unit in names]
            continue
        acc, gyr = aligned.acc[s], aligned.gyr[s]
        w = rest_window(aligned, stillness, s, st)                   # W_s
        where = "quietest second of the standing period {} the walk".format(stillness.rest.label)

        # still_acc: | mean norm of the acceleration on W_s - g |
        norm = np.mean(np.linalg.norm(acc[w], axis=1))
        out.append(make("still_acc", GROUP, s, norm, "m/s^2", abs(norm - GRAVITY), params,
                        note="|a| = {:.2f} m/s^2 on the {}".format(norm, where)))
        if s not in st["still_sensors"]:
            continue

        # rest_acc, rest_gyr: movement at rest relative to the walk, offsets removed
        abar, wbar = np.mean(acc[w], axis=0), np.mean(gyr[w], axis=0)
        if not walk:
            out += [impossible("rest_acc", GROUP, s, "-", "no walk detected"),
                    impossible("rest_gyr", GROUP, s, "-", "no walk detected")]
        else:
            acc_rest = np.mean(np.linalg.norm(acc[w] - abar, axis=1))
            acc_walk = np.mean(np.linalg.norm(acc[a] - abar, axis=1))
            gyr_rest = np.mean(np.linalg.norm(gyr[w] - wbar, axis=1))
            gyr_walk = np.mean(np.linalg.norm(gyr[a] - np.mean(gyr[a], axis=0), axis=1))
            for name, rest, moving in (("rest_acc", acc_rest, acc_walk), ("rest_gyr", gyr_rest, gyr_walk)):
                if moving > 0:
                    ratio = rest / moving
                    out.append(make(name, GROUP, s, ratio, "-", ratio, params,
                                    note="{:.0f} % of the walking level".format(100 * ratio)))
                else:
                    out.append(impossible(name, GROUP, s, "-", "no movement during the walk"))

        # gyro_bias: norm of the offset of the gyroscope at rest (deg/s)
        bias = float(np.degrees(np.linalg.norm(wbar)))
        out.append(make("gyro_bias", GROUP, s, bias, "deg/s", bias, params, note="offset {:.1f} deg/s".format(bias)))
    return out
