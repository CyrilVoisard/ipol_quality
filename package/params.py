# Copyright (C) 2026 Cyril Voisard
# SPDX-License-Identifier: AGPL-3.0-or-later

import copy

import numpy as np

GRAVITY = 9.81  # m/s^2
# Full scale of the inertial sensors (MTw Awinda: +-16 g, +-2000 deg/s). A value beyond it cannot
# have been measured: it is a transmission artefact (typically two consecutive samples of opposite
# sign around +-1e5), and the sample is treated as lost.
FULL_SCALE_ACC = 160.0               # m/s^2, on each axis
FULL_SCALE_GYR = float(np.deg2rad(2000.0))   # rad/s, on each axis

SENSORS = ("HE", "LB", "LF", "RF")   # head, lower back, left foot, right foot
FEET = ("LF", "RF")
REQUIRED_SENSORS = ("LB", "LF", "RF")  # the head sensor is optional

#: Half-quality deviation of each indicator (unit of the deviation in brackets).
DELTA50 = {
    # --- raw data (per sensor) ---------------------------------------------------------------
    "missing": None,            # [-] share of lost samples: 1 - 40/F, computed from the frequency F
    "max_gap": 0.5,             # [s] longest run of lost samples
    "disconnection": 2.0,       # [s] part of the recording not covered by the sensor
    # --- sensor at rest (per sensor) -----------------------------------------------------------
    "still_acc": 1.0,           # [m/s^2] | mean norm of the acceleration - g |
    "rest_acc": 0.4,            # [-] dynamic acceleration at rest / during the walk
    "rest_gyr": 0.4,            # [-] angular velocity at rest / during the walk, offsets removed
    "gyro_bias": 9.0,           # [deg/s] norm of the mean angular velocity at rest
    # --- orientation (lower back, feet) --------------------------------------------------------
    "orient_rest": 0.8,         # [-] 1 - share of the gravity on the expected axes at rest
    "walk_plane_acc": 0.9,      # [-] share of the walking acceleration energy along Y
    "walk_plane_gyr": 0.9,      # [-] 1 - share of the angular velocity energy of the feet along Y
    "orient_stability": 15.0,   # [deg] change of tilt between the standing periods
    # --- protocol (trial) -------------------------------------------------------------------------
    "still_time": 0.5,          # [-] missing share of the standing time before, or 1/4 of the share after
    # --- U-turn (trial) ---------------------------------------------------------------------------
    "uturn_amplitude": 45.0,    # [deg] | 180 - turn of the trunk |
    "head_trunk": 0.3,          # [-] 1 - ratio of the head and trunk turns
    "drift_ratio": 0.2,         # [-] trunk offset x U-turn duration / turn of the trunk
    "uturn_fit": 0.1,           # [-] 1 - R^2 of the turning model
    # --- gait events (trial) -----------------------------------------------------------------------
    "alternation": 0.1,         # [-] 1 - proportion of foot changes
}

#: Tolerance: deviation up to which the quality stays 100 (0 when not listed).
DELTA100 = {
    "gyro_bias": 3.0,           # an offset this small is within the specifications of the sensors
    "walk_plane_acc": 0.5,      # half of the energy of the walk in the expected plane is enough
    "walk_plane_gyr": 0.5,
    "drift_ratio": 0.025,       # 4.5 deg added over a U-turn of 180 deg
}

#: Scale of the mapping ("linear" when not listed): "log" for a ratio whose deviations span several
#: orders of magnitude (100 up to 0.025, 75 at 0.07, 50 at 0.2 for drift_ratio). The number of U-turns
#: and the time with both feet in the air follow a table instead (SETTINGS).
SCALE = {"drift_ratio": "log"}

SETTINGS = {
    # expected axes of the gravity at rest, with a positive sign (X along the cranio-caudal axis for
    # the head and the lower back, foot flat with the gravity shared between X and Z)
    "rest_axes": {"HE": ("X",), "LB": ("X",), "LF": ("X", "Z"), "RF": ("X", "Z")},
    # axes of the sagittal plane, and axis of the main angular velocity of the feet
    "sagittal_axes": ("X", "Z"),
    "foot_gyr_axis": "Y",
    # missing: the half-quality share of lost samples brings the effective sampling rate down to this
    "min_freq": 40.0,           # [Hz]
    # the head may move while the subject stands: it is left out of the indicators of movement and
    # offset at rest and of the orientation group
    "still_sensors": ("LB", "LF", "RF"),
    # standing periods (stillness.py): found from the feet, since the trunk and the head may sway
    # while the subject stands. rho and beta were calibrated on the standing durations given by the
    # expert for 400 trials of the public data set (local/calibrate_standing.py)
    "standing_sensors": ("LF", "RF"),
    "still_win": 0.5,           # [s] window of the moving standard deviation (quietest second)
    "rest_sub": 1.0,            # [s] length of the quietest second
    "still_rel": 0.2,           # rho: each threshold of zeta is this fraction of the walking level
    "still_floor_gyr": 0.05,    # [rad/s] lower bound of the angular velocity thresholds
    "still_floor_acc": 0.10,    # [m/s^2] lower bound of the acceleration thresholds
    "still_penalty": 0.2,       # [s] beta / F: cost of a change of state of the labels
    "still_merge_gap": 1.0,     # [s] rest periods shorter than this inside the walk are pauses
    "still_min_duration": 0.3,  # [s] a standing period is usable for the rest values from this duration
    # protocol: standing time expected by the score before and after the walk (s). The standing
    # period before the walk gives the rest values; the one after only shows that the walk ended, and
    # weighs a quarter: without it the quality is at most 75
    "still_before_target": 2.0,
    "still_after_target": 2.0,
    "still_after_weight": 0.25,
    # quality of the number of U-turns (0 beyond 3)
    "n_uturns_quality": {0: 0.0, 1: 100.0, 2: 75.0, 3: 50.0},
    # quality of the share of the straight walks with both feet in the air: 100 at 0, then
    # (threshold, quality above it)
    "flight_quality": ((0.0, 75.0), (0.10, 50.0)),
    # U-turn: the heading is averaged over this duration before and after the U-turn (about a stride)
    "turn_margin": 1.0,         # [s]
    # classes: good above "good", acceptable above "critical" up to "good", critical up to
    # "critical" (a quality on a boundary falls in the more severe class)
    "critical": 50.0,
    "good": 75.0,
    # placement of the sensors: "detect" finds the rotation of each sensor in its plane and corrects
    # it before the indicators; "fixed" assumes the classic frames
    "placement": "detect",
    # rotations in the plane that can occur (deg about Z): head and lower back can be strapped any
    # way round, a foot sensor only in the classic placement or with a half turn
    "placement_rotations": {"HE": (0, 90, 180, 270), "LB": (0, 90, 180, 270), "LF": (0, 180), "RF": (0, 180)},
    # alignment of the X axis of the lower back on the vertical at rest, in the corrected files only
    # (the indicators keep the tilt as recorded)
    "tilt_sensors": ("LB",),
    "tilt_report_deg": 10.0,    # [deg] tilt from which the alignment is reported
    "tilt_max_deg": 75.0,       # [deg] no alignment beyond (the sensor may be on another face)
}


def default_params():
    """Deep copy of the default parameters, to be modified freely."""
    return {"delta50": copy.deepcopy(DELTA50), "delta100": copy.deepcopy(DELTA100), "scale": copy.deepcopy(SCALE),
            "settings": copy.deepcopy(SETTINGS)}


def quality(delta, delta50, delta100=0.0, scale="linear"):
    """Quality Q in [0, 100] of a deviation (article, Equation quality): 100 up to delta100, then
    100 max(0, 1 - u/2) with u = (delta - delta100) / (delta50 - delta100) on the linear scale and
    u = ln(delta / delta100) / ln(delta50 / delta100) on the logarithmic scale. Hence 75 halfway
    (geometric mean on the log scale), 50 at delta50, 0 from 2 delta50 - delta100 (delta50^2 / delta100).
    None if delta is None."""
    if delta is None:
        return None
    d, d50, d100 = float(delta), float(delta50), float(delta100)
    if d <= d100:
        return 100.0
    if scale == "log":
        u = np.log(d / d100) / np.log(d50 / d100)
    else:
        u = (d - d100) / (d50 - d100)
    return 100.0 * max(0.0, 1.0 - u / 2.0)


def load_params(path=None):
    """Default parameters, updated with a JSON file {"delta50": {...}, "delta100": {...},
    "scale": {...}, "settings": {...}} if given."""
    import json
    params = default_params()
    if path:
        with open(path, "r") as f:
            custom = json.load(f)
        for key in ("delta50", "delta100", "scale", "settings"):
            unknown = set(custom.get(key, {})) - (set(params[key]) if key != "delta100" and key != "scale"
                                                  else set(params["delta50"]))
            if unknown:
                raise ValueError("unknown {} parameters: {}".format(key, sorted(unknown)))
            params[key].update(custom.get(key, {}))
    return params
