# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Segmentation file (article, Section 2.2): the U-turn and the gait events are not recomputed.

The score reads, in one JSON object with the keys "uturn" and "gait_events":
    uturn:        "UturnBoundaries" [u0, u1] (samples of the lower-back file),
                  "Indicators": {"UTurns": number of U-turns, "R2": R^2 of the turning model} (optional)
    gait_events:  "LeftFootEvents", "RightFootEvents": [[toe-off, heel strike], ...] (samples of
                  each foot file)
as given by the IPOL U-turn and gait-event demos. The other keys are ignored, so that any
segmentation written in this format can be used.
"""

import json
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from .io import events_table

#: Low-pass filter of the angular velocity, as in the IPOL U-turn code (Butterworth, order, Hz)
FILTER_ORDER, FILTER_FC = 8, 14.0


@dataclass
class UTurn:
    start: int                       # u0, on the common time grid
    end: int                         # u1
    n_uturns: Optional[int] = None   # number of U-turns counted (1 expected)
    r2: Optional[float] = None       # R^2 of the turning model, when the segmentation has one


@dataclass
class Segmentation:
    uturn: Optional[UTurn] = None
    uturn_error: Optional[str] = None
    gait_events: Optional[pd.DataFrame] = None     # Foot (0 left, 1 right), TO, HS on the common grid
    gait_events_error: Optional[str] = None
    source: str = ""


def _uturn(d, aligned):
    """U-turn from the "uturn" part of the segmentation file."""
    u0, u1 = d["UturnBoundaries"][:2]
    ind = d.get("Indicators") or {}
    n, r2 = ind.get("UTurns"), ind.get("R2")
    return UTurn(start=aligned.to_grid("LB", u0), end=aligned.to_grid("LB", u1),
                 n_uturns=None if n is None else int(n), r2=None if r2 is None else float(r2))


def _gait_events(d, aligned):
    """Gait events on the common time grid from the "gait_events" part of the segmentation file."""
    table = events_table(d.get("LeftFootEvents"), d.get("RightFootEvents"))
    if table is None:
        return None
    for foot, sensor in ((0, "LF"), (1, "RF")):
        rows = table.Foot == foot
        for col in ("TO", "HS"):
            table.loc[rows, col] = [aligned.to_grid(sensor, i) for i in table.loc[rows, col]]
    return table.sort_values("HS").reset_index(drop=True)


def read_segmentation(source, aligned):
    """Segmentation from a segmentation file (path or already loaded dictionary)."""
    if isinstance(source, dict):
        d, name = source, "segmentation file"
    else:
        with open(source, "r") as file_id:
            d, name = json.load(file_id), str(source)
    if not isinstance(d, dict):
        raise ValueError("the segmentation file must contain a JSON object")
    seg = Segmentation(source=name)
    # the result file of one of the two IPOL demos may also be given alone
    if "UturnBoundaries" in d:
        d = {"uturn": d, "gait_events_error": "only the U-turn result was given (no gait events)"}
    elif "LeftFootEvents" in d or "RightFootEvents" in d:
        d = {"gait_events": d, "uturn_error": "only the gait events were given (no U-turn result)"}

    if d.get("uturn"):
        try:
            seg.uturn = _uturn(d["uturn"], aligned)
        except (KeyError, TypeError, ValueError, IndexError) as error:
            seg.uturn_error = "unreadable U-turn result ({}: {})".format(type(error).__name__, error)
    else:
        seg.uturn_error = d.get("uturn_error") or "no U-turn segmentation given"

    if d.get("gait_events"):
        try:
            seg.gait_events = _gait_events(d["gait_events"], aligned)
            if seg.gait_events is None:
                seg.gait_events_error = "no gait events in the segmentation file"
        except (KeyError, TypeError, ValueError) as error:
            seg.gait_events_error = "unreadable gait events ({}: {})".format(type(error).__name__, error)
    else:
        seg.gait_events_error = d.get("gait_events_error") or "no gait events given"
    return seg


def from_metadata(aligned):
    """Gait events published in the metadata of the public data sets (no U-turn)."""
    meta = aligned.meta
    seg = Segmentation(source="metadata", uturn_error="no U-turn in the metadata")
    if meta is None or meta.gait_events is None:
        seg.gait_events_error = "no gait events in the metadata"
    else:
        seg.gait_events = meta.gait_events.copy()
    return seg


def low_pass(x, freq, order=FILTER_ORDER, fc=FILTER_FC):
    """Zero-phase Butterworth low-pass filter along the first axis."""
    x = np.asarray(x, dtype=float)
    if fc >= freq / 2.0:
        return x
    b, a = butter(order, fc / (freq / 2.0), btype="low")
    return filtfilt(b, a, x, axis=0)
