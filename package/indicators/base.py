# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..params import quality

GROUPS = ("raw", "sensor", "orientation", "protocol", "uturn", "segmentation")


@dataclass
class Indicator:
    name: str
    group: str
    sensor: Optional[str]        # None for a trial-level indicator
    value: Optional[float]
    unit: str
    delta: Optional[float]
    quality: Optional[float]
    note: str = ""


def make(name, group, sensor, value, unit, delta, params, gate=1.0, note="", q=None, delta50=None):
    """Computed indicator: quality gate * Q(delta) (params.quality, with the parameters of
    ``name``; ``delta50`` replaces the half-quality deviation when given), or gate * q when the
    quality ``q`` comes from a table (number of U-turns, time with both feet in the air).

    A deviation that cannot be evaluated (None, NaN, infinite) makes the indicator not computable."""
    d = _num(delta)
    if d is None:
        return impossible(name, group, sensor, unit, "invalid value ({})".format(delta), note)
    if q is None:
        q = quality(d, params["delta50"][name] if delta50 is None else delta50,
                    params.get("delta100", {}).get(name, 0.0), params.get("scale", {}).get(name, "linear"))
    q = float(gate) * float(q)
    return Indicator(name, group, sensor, _num(value), unit, d, q, note)


# The three other states: reported with their reason and left out of the scores (scoring.py).

def impossible(name, group, sensor, unit, reason, note=""):
    """Indicator not computable because of the recording or of the segmentation."""
    return Indicator(name, group, sensor, None, unit, None, None,
                     (note + "; " if note else "") + "not computable: " + reason)


def not_assessed(name, group, sensor, unit, reason):
    """Indicator not assessed because its precondition is a protocol step scored elsewhere
    (e.g. no usable standing period, scored by still_time)."""
    return Indicator(name, group, sensor, None, unit, None, None, "not assessed: " + reason)


def absent(name, group, sensor, unit):
    """Indicator of a sensor that was not provided."""
    return Indicator(name, group, sensor, None, unit, None, None, "sensor not provided")


def _num(x):
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None
