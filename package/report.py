# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import os
from datetime import datetime

from . import __version__
from .params import SENSORS
from .scoring import quality_class

#: what each segmentation reads from the raw files of the other demos
SEGMENTATION_SENSORS = {"LB": "the U-turn segmentation", "LF": "the gait events", "RF": "the gait events"}
CLASS_NAMES = {"good": "good", "acceptable": "acceptable", "critical": "critical", None: ""}


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def to_dict(assessment):
    """JSON-serialisable summary: scores, indicators, standing periods, segmentation, parameters."""
    a, st, seg, sc = assessment, assessment.stillness, assessment.segmentation, assessment.scores
    u = seg.uturn
    return {
        "software": "ipol_quality " + __version__,
        "date": str(datetime.now()),
        "trial": a.trial_id,
        "freq": a.aligned.freq,
        "n_samples": a.aligned.n,
        "sensors": a.aligned.sensors,
        "alignment": a.aligned.alignment,
        "warnings": a.aligned.warnings,
        "scores": {"global": _r(sc.global_score, 1),
                   "class": quality_class(sc.global_score, a.params["settings"]),
                   "groups": {g: _r(v, 1) for g, v in sc.groups.items()},
                   "group_classes": {g: quality_class(v, a.params["settings"]) for g, v in sc.groups.items()},
                   "per_sensor": {s: {g: _r(v, 1) for g, v in sc.per_sensor[s].items()} for s in SENSORS},
                   "critical": [{"group": g, "indicator": n, "sensor": s, "quality": _r(q, 1)} for g, n, s, q in sc.critical]},
        "indicators": [{"group": i.group, "name": i.name, "sensor": i.sensor, "value": _r(i.value, 4), "unit": i.unit,
                        "quality": _r(i.quality, 1), "note": i.note} for i in a.indicators],
        "standing": {"before_s": _r(st.t_before, 2), "after_s": _r(st.t_after, 2),
                     "before": None if st.before is None else [st.before.start, st.before.end],
                     "after": None if st.after is None else [st.after.start, st.after.end],
                     "rest_values": None if st.rest is None else st.rest.label,
                     "walk": [st.active.start, st.active.end]},
        "segmentation": {"source": seg.source,
                         "uturn": None if u is None else {"start": u.start, "end": u.end, "r2": _r(u.r2, 4),
                                                          "n_uturns": u.n_uturns},
                         "uturn_error": seg.uturn_error,
                         "gait_events": 0 if seg.gait_events is None else len(seg.gait_events),
                         "gait_events_error": seg.gait_events_error},
        "placement": None if not a.placement else {
            s: {"rotation_deg": p.rotation, "classic": p.classic, "mapping": p.mapping(), "description": p.describe("en"),
                "tilt_rest_deg": _r(p.tilt_rest, 1), "tilt_walk_deg": _r(p.tilt_walk, 1),
                "tilt_corrected_deg": _r(p.tilt_corrected, 1), "tilt_reference": p.tilt_reference,
                "corrected_matrix": [[round(float(v), 6) for v in row] for row in p.R_corrected]}
            for s, p in a.placement.items()},
        "placement_messages": placement_messages(a),
        "parameters": a.params,
    }


def placement_messages(assessment):
    """Sentences for the operator about the sensors turned in their plane: the axes were corrected
    before the indicators, and a segmentation computed on the raw file of such a sensor by another
    demo may be wrong."""
    a, out = assessment, []
    unchecked = [s for s, p in (a.placement or {}).items() if not p.checked]
    if unchecked:
        out.append("no usable standing period: placement not checked and nothing corrected ({}), classic "
                   "frames assumed".format(", ".join(unchecked)))
    for s, p in (a.placement or {}).items():
        if p.classic:
            continue
        angle = {90: "+90°", 180: "180°", 270: "-90°"}[p.rotation]
        out.append("{} rotated by {} in its plane: axes corrected before the indicators "
                   "(X, Y, Z = raw {})".format(s, angle, p.mapping()))
        seg = a.segmentation
        used = (s == "LB" and seg.uturn is not None) or (s in ("LF", "RF") and seg.gait_events is not None)
        if used:
            out.append("{} feeds {}: if computed on the raw file, rerun it on corrected_{}.txt".format(
                s, SEGMENTATION_SENSORS[s], s))
    limit = a.params["settings"].get("tilt_report_deg", 10.0)
    for s, p in (a.placement or {}).items():
        if p.R_tilt is not None and p.tilt_corrected >= limit:
            walk = "" if p.tilt_walk is None else " ({:.0f}° during the walk)".format(p.tilt_walk)
            out.append("{} tilted {:.0f}° at rest{}: X aligned on the vertical at rest in corrected_{}.txt, "
                       "on which the U-turn and the gait parameters should be computed".format(s, p.tilt_rest, walk, s))
    return out


def left_out(assessment):
    """[(name, sensors, reason)] of the indicators not computable or not assessed (left out of the
    scores); the indicators of a sensor not provided are not listed."""
    groups = {}
    for i in assessment.indicators:
        if i.quality is None and i.note != "sensor not provided":
            groups.setdefault((i.name, i.note), []).append(i.sensor or "")
    return [(name, ", ".join(s for s in sensors if s), reason) for (name, reason), sensors in groups.items()]


def text_report(assessment):
    """Short text report (displayed by the IPOL demo)."""
    sc = assessment.scores
    fmt = lambda v: "   -" if v is None else "{:4.0f}".format(v)
    st = assessment.params["settings"]
    cls = lambda v: "  " + CLASS_NAMES[quality_class(v, st)]    # noqa: E731
    lines = ["Recording quality score -- {}".format(assessment.trial_id), "-" * 60,
             "{:<34}{}{}".format("Global score", fmt(sc.global_score), cls(sc.global_score)),
             "Classes: good above {:g}, acceptable above {:g} up to {:g}, critical up to {:g}".format(
                 st["good"], st["critical"], st["good"], st["critical"]), ""]
    names = {"raw": "Raw data", "sensor": "Sensor at rest", "orientation": "Orientation",
             "protocol": "Protocol", "uturn": "U-turn detection", "segmentation": "Gait events detection"}
    for g, v in sc.groups.items():
        lines.append("  {:<32}{}{}".format(names[g], fmt(v), cls(v) if v is not None else "  not assessed"))
    lines += ["", "Per sensor            raw    rest  orientation"]
    for s in SENSORS:
        p = sc.per_sensor[s]
        if all(v is None for v in p.values()):
            lines.append("  {:<18}  not provided".format(s))
        else:
            lines.append("  {:<18}{}    {}      {}".format(s, fmt(p["raw"]), fmt(p["sensor"]), fmt(p["orientation"])))
    if assessment.placement:
        lines += ["", "Placement of the sensors (detected, corrected before the indicators)"]
        for s, p in assessment.placement.items():
            tilt = p.describe_tilt()
            lines.append("  {:<6}{}{}".format(s, p.describe("en"), "" if tilt is None else "; " + tilt))
        for m in placement_messages(assessment):
            lines.append("  " + m)
    low = sorted([i for i in assessment.indicators if i.quality is not None and i.quality <= st["good"]],
                 key=lambda i: i.quality)
    if low:
        lines += ["", "Indicators at {:g} or below (critical up to {:g})".format(st["good"], st["critical"])]
        for i in low:
            lines.append("  {:<13}{:<17}{:<4}{}{}  {}".format(i.group, i.name, i.sensor or "", fmt(i.quality),
                                                            cls(i.quality), i.note))
    skipped = left_out(assessment)
    if skipped:
        lines += ["", "Left out of the scores"]
        for name, sensors, reason in skipped:
            lines.append("  {:<17}{:<16}{}".format(name, sensors, reason))
    if assessment.aligned.warnings:
        lines.append("")
        lines += ["Note: " + w for w in assessment.aligned.warnings]
    return "\n".join(lines) + "\n"


def write_reports(assessment, output, prefix=""):
    """Write quality.json, quality.txt and indicators.csv in ``output``."""
    os.makedirs(output, exist_ok=True)
    with open(os.path.join(output, prefix + "quality.json"), "w") as f:
        json.dump(to_dict(assessment), f, indent=2)
    with open(os.path.join(output, prefix + "quality.txt"), "w") as f:
        f.write(text_report(assessment))
    assessment.table().to_csv(os.path.join(output, prefix + "indicators.csv"), index=False)


def save_figures(assessment, output, prefix="", dpi=200, formats=("png",)):
    """Write score and construction figures in ``output``, in each of ``formats`` ("png", and "pdf"
    or "svg" for vector figures, e.g. for an article)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import STYLE, construction_sheet, score_figure
    os.makedirs(output, exist_ok=True)
    for name, draw in (("score", score_figure), ("construction", construction_sheet)):
        fig = draw(assessment)
        with plt.rc_context(dict(STYLE, **{"pdf.fonttype": 42, "svg.fonttype": "none"})):
            for fmt in formats:
                fig.savefig(os.path.join(output, prefix + name + "." + fmt), dpi=dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
