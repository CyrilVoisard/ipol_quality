# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Raw data: was all of the data received? (article, Section 4.1)"""

from ..params import SENSORS
from .base import absent, make

GROUP = "raw"
NAMES = (("missing", "-"), ("max_gap", "s"), ("disconnection", "s"))


def missing_delta50(freq, params):
    """Half-quality share of lost samples, 1 - 40/F: the share that brings the effective sampling
    rate down to 40 Hz (a value of params["delta50"]["missing"] replaces it)."""
    given = params["delta50"].get("missing")
    return given if given is not None else 1.0 - params["settings"]["min_freq"] / freq


def compute(aligned, params):
    out = []
    freq = aligned.freq
    g_first, g_last = aligned.global_span            # span of all the sensors together
    n_all = g_last - g_first + 1
    d50 = missing_delta50(freq, params)
    for s in SENSORS:
        if s not in aligned.stats:
            out += [absent(name, GROUP, s, unit) for name, unit in NAMES]
            continue
        st = aligned.stats[s]
        missing = st.n_missing / st.span                 # m_s / N_s
        gap = st.longest_gap / freq                      # L_s / F
        disconnection = (n_all - st.span) / freq         # (N_all - N_s) / F
        note = _missing_note(st, len(aligned.beyond_full_scale.get(s, ())))
        if d50 > 0:
            out.append(make("missing", GROUP, s, missing, "-", missing, params, note=note, delta50=d50))
        else:
            # acquisition at 40 Hz or less: any lost sample brings the rate below 40 Hz
            note = (note + "; " if note else "") + "acquisition frequency of {:g} Hz".format(freq)
            out.append(make("missing", GROUP, s, missing, "-", missing, params, note=note,
                            q=100.0 if st.n_missing == 0 else 0.0))
        out.append(make("max_gap", GROUP, s, gap, "s", gap, params, note=_gap_note(st, g_first, freq)))
        out.append(make("disconnection", GROUP, s, disconnection, "s", disconnection, params,
                        note=_span_note(st, g_first, g_last, freq)))
    return out


def _missing_note(st, beyond=0):
    if not st.n_missing:
        return ""
    note = "{} samples lost in {} gap{}".format(st.n_missing, len(st.gaps), "s" if len(st.gaps) > 1 else "")
    return note + (", {} of them beyond the full scale of the sensor".format(beyond) if beyond else "")


def _gap_note(st, g_first, freq):
    if not st.gaps:
        return ""
    first, length = max(st.gaps, key=lambda g: g[1])
    return "longest gap: {:.2f} s, from t = {:.1f} s".format(length / freq, (first - g_first) / freq)


def _span_note(st, g_first, g_last, freq):
    late, early = (st.first - g_first) / freq, (g_last - st.last) / freq
    parts = []
    if late > 0:
        parts.append("starts {:.2f} s after the others".format(late))
    if early > 0:
        parts.append("stops {:.2f} s before the others".format(early))
    return ", ".join(parts)
