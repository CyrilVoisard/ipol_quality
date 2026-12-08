# Indicators of the recording quality score

Reference definition of the score implemented in `package/`, as described in the IPOL article. The
default values of the parameters are those of `package/params.py`.

## 1. Data

The test is a standing period, a 10 m straight walk, a U-turn, a 10 m walk back and a standing
period. The protocols ask for 2 to 6 s of standing before the walk and 1 to 3 s after it; the
score asks for 4 s before and 2 s after, the standing period before the walk weighing more (see
still_time). Sensors: head HE (optional), lower back LB, left foot LF,
right foot RF; set $\mathcal{S}$, feet $\mathcal{F}=\{LF,RF\}$. For a sensor $s$ and a sample $i$:
acceleration $\mathbf{a}_s(i)$ (m/s², gravity included), angular velocity $\boldsymbol{\omega}_s(i)$
(rad/s), packet counter $c_s(i)$; frequency $F$; $g=9.81$ m/s².

**Segmentation file** (`segmentation.py`). The U-turn and the gait events are not recomputed. The
score reads, in one JSON object with the keys `uturn` and `gait_events` (the result files of the
IPOL U-turn and gait-event demos): the boundaries $[u_0,u_1]$ of the U-turn (`UturnBoundaries`),
the number of U-turns $n_u$ (`Indicators.UTurns`), the $R^2$ of the turning model when there is one
(`Indicators.R2`), and the pairs [toe-off, heel strike] of the steps of each foot
(`LeftFootEvents`, `RightFootEvents`). The indices are samples of the raw file of the lower back
(U-turn) and of each foot (gait events), lost samples included. The other keys are ignored.

## 2. Preprocessing (article, Section 2.3)

**Units.** In automatic mode, the acceleration is in $g$ when the median of $\lVert\mathbf{a}\rVert$
over the recording is between 0.5 and 2, and the angular velocity in deg/s when the 99.5th
percentile of $|\omega|$ exceeds 40.

**Saturation.** A sample beyond the full scale of the sensors (160 m/s² or 2000 deg/s on one axis)
is an artefact: it is removed and counted as a lost sample.

**Alignment** (`timebase.py`). The 16-bit counters are unwrapped and synchronized; sensor $s$
spans $N_s$ samples, $m_s$ of them lost, the longest gap having $L_s$ samples. The signals are
linearly interpolated on the integer counters of the intersection of the spans.

**Quietest second** (`stillness.py`). With $\sigma$ the moving standard deviation over 0.5 s, the
quietest second of sensor $s$ in a span is the window of 1 s of this span with the smallest mean of
$\big(\sum_k\sigma(\omega_{s,k})^2\big)^{1/2}$ (the whole span when it lasts less than 1 s). It does
not depend on the offset of the gyroscope.

**Standing periods** (`stillness.py`), found from the feet, $\mathcal{S}_0=\{LF,RF\}$ (the trunk and
the head may sway while the subject stands). For each $s\in\mathcal{S}_0$, the offset $\mathbf{b}_s$ of the gyroscope and the norm $g_s$ of the
acceleration at rest are estimated on its quietest second of the whole recording, and

$$\zeta(i)=\max_{s\in\mathcal{S}_0}\max\left(\frac{\lVert\boldsymbol\omega_s(i)-\mathbf{b}_s\rVert}{\tau_s^\omega},\
\frac{\big|\lVert\mathbf{a}_s(i)\rVert-g_s\big|}{\tau_s^a}\right),$$

each threshold being $\rho=0.2$ times the root mean square of the same quantity on the central
third of the recording (mostly walking), with lower bounds 0.05 rad/s and 0.1 m/s². $\zeta(i)<1$
when both feet are at rest. The labels $e_i\in\{\text{rest},\text{move}\}$ minimise

$$\sum_i c\big(e_i,\zeta(i)\big)+\beta\,\big|\{i: e_{i+1}\neq e_i\}\big|,\qquad
c(\text{rest},\zeta)=\max(\zeta-1,0),\quad c(\text{move},\zeta)=\max(1-\zeta,0),$$

with $\beta=0.2F$, solved exactly by dynamic programming (Viterbi algorithm). A standing period
costs two changes of state, so it must last at least 0.4 s to be detected (0.2 s at an end of the
recording); a short peak of $\zeta$ does not interrupt it and a short dip during the walk is not
taken as rest. $\rho$ and $\beta$ were calibrated on the standing durations given by an expert for
400 trials of the public data set (weighted kappa 0.95 before the walk and 0.89 after it).

The walk $A=[i_0,i_1)$ is the longest movement period, once the rest periods shorter than 1 s are
merged into it (pauses during the walk). The standing period before the walk $R_b=[b_0,b_1)$ is the
longest rest period before $i_0$, the one after the walk $R_a=[a_0,a_1)$ the longest after $i_1$ (the
closest to the walk in case of a tie). Their durations are $t_b=(b_1-b_0)/F$ and
$t_a=(a_1-a_0)/F$, 0 without such a period. A standing period does not need to start the recording.

**Rest values.** A standing period is usable from 0.3 s. The rest values of sensor $s$ are taken on
its quietest second $W_s$ in $R_b$, or in $R_a$ when $R_b$ is not usable; $\bar{\mathbf{a}}_s$ and
$\bar{\boldsymbol\omega}_s$ are the means on $W_s$. Without a usable standing period, the indicators
that need rest values are not assessed.

**Placement of the sensors** (`placement.py`). The head and lower-back sensors can be strapped any
way round (rotations $\theta\in\{0,90,180,270\}$ degrees in their plane), a foot sensor only in the
classic placement or with a half turn ($\theta\in\{0,180\}$). A sensor turned by $\theta$ measures
the classic vectors rotated by $-\theta$: its gravity at rest lies at $-\theta$ in its $XY$ plane, and
$\theta$ is the allowed rotation whose direction $-\theta$ is the nearest to
$\operatorname{atan2}(\bar a_{s,Y},\bar a_{s,X})$. The signals are brought back to the classic frame by
a rotation of $+\theta$ about $Z$ before any indicator is computed. Without a usable standing period
nothing is corrected.

**Alignment on the vertical** (lower back, corrected file only). The vertical is the mean
acceleration at rest after the rotation in the plane, $\hat{\mathbf{g}}=\bar{\mathbf{a}}_{LB}/\lVert\bar{\mathbf{a}}_{LB}\rVert$,
and the smallest rotation taking $\hat{\mathbf{g}}$ onto $+X$ (Rodrigues) is written in
`corrected_LB.txt`. It is not applied without a usable standing period, when the gravity at rest is
not on $+X$, or when the tilt exceeds 75°. The indicators are computed before it.

## 3. From a deviation to a quality (article, Section 3.2)

Each indicator is a deviation $\delta\ge0$ from its ideal value, turned into a quality $Q$ by one of
three scales (`params.SCALE`, `params.DELTA100`, `params.DELTA50`):

- **linear**: $Q=100$ for $\delta\le\delta_{100}$, otherwise $Q=100\max(0,1-u/2)$ with
  $u=(\delta-\delta_{100})/(\delta_{50}-\delta_{100})$: 75 halfway between $\delta_{100}$ and
  $\delta_{50}$, 50 at $\delta_{50}$, 0 from $2\delta_{50}-\delta_{100}$;
- **logarithmic** (drift_ratio): the same formula with $u=\ln(\delta/\delta_{100})/\ln(\delta_{50}/\delta_{100})$:
  75 at $\sqrt{\delta_{100}\delta_{50}}$, 0 from $\delta_{50}^2/\delta_{100}$;
- **table**: the number of U-turns (`settings["n_uturns_quality"]`) and the time with both feet in
  the air (`settings["flight_quality"]`).

**Classes.** Good above 75, acceptable above 50 up to 75, critical up to 50: a value on a boundary
falls in the more severe class.

**Status of an indicator** (`indicators/base.py`). *Computed*: quality $Q(\delta)$ (times 0 when the
sign gate of orient_rest fails). *Not computable* because of the recording or of the segmentation
(U-turn not segmented, no gait events, no walk detected, invalid value), *not assessed* (its
precondition is a protocol step scored elsewhere, e.g. no usable standing period, scored by
still_time) and *sensor not provided* (head): no quality, the reason is reported, and the indicator
is left out of the scores.

## 4. Aggregation

The minimum of the qualities (`scoring.combine`): a recording is as good as its weakest point. Per
sensor for the three sensor-level groups (raw data, sensor at rest, orientation), then over the
sensors for each of these groups; directly over the indicators for the three trial-level groups
(protocol, U-turn, gait events). A group without any computed indicator is not assessed. The global
score is the lowest of the assessed group scores.

## 5. Indicators

### Raw data — was all of the data received? (per sensor)

| indicator | deviation $\delta$ | scale | $\delta_{100}$ | $\delta_{50}$ |
|---|---|---|---|---|
| missing | $m_s/N_s$, share of lost samples | linear | 0 | $1-40/F$ |
| max_gap | $L_s/F$ (s), longest gap: half a stride can hide a gait event | linear | 0 | 0.5 |
| disconnection | $(N_{all}-N_s)/F$ (s), part of the recording not covered by the sensor at its start and end, $N_{all}$ the span of all the sensors together | linear | 0 | 2 |

missing: 40 Hz is the recommended sampling rate, and $\delta_{50}=1-40/F$ is the share of lost
samples that brings the effective rate down to 40 Hz. At 40 Hz or less, any lost sample gives 0.

### Sensor at rest — does it behave as expected at rest? (per sensor, on $W_s$)

rest_acc, rest_gyr and gyro_bias are not computed for the head, which may move while the subject
stands still.

| indicator | deviation $\delta$ | scale | $\delta_{100}$ | $\delta_{50}$ |
|---|---|---|---|---|
| still_acc | $\big\lvert\mathrm{mean}_{W_s}\lVert\mathbf{a}_s\rVert-g\big\rvert$ (m/s²) | linear | 0 | 1 |
| rest_acc | $\mathrm{mean}_{W_s}\lVert\mathbf{a}_s-\bar{\mathbf{a}}_s\rVert\,/\,\mathrm{mean}_{A}\lVert\mathbf{a}_s-\bar{\mathbf{a}}_s\rVert$ | linear | 0 | 0.4 |
| rest_gyr | $\mathrm{mean}_{W_s}\lVert\boldsymbol\omega_s-\bar{\boldsymbol\omega}_s\rVert\,/\,\mathrm{mean}_{A}\lVert\boldsymbol\omega_s-\bar{\boldsymbol\omega}_{s,A}\rVert$, $\bar{\boldsymbol\omega}_{s,A}$ the mean over the walk | linear | 0 | 0.4 |
| gyro_bias | $\lVert\bar{\boldsymbol\omega}_s\rVert$ (deg/s) | linear | 3 | 9 |

### Orientation — is it aligned as expected? (lower back and feet)

Computed after the rotation in the plane and before the alignment on the vertical. $E_s$: expected
axes of the gravity, $\{X\}$ for the lower back, $\{X,Z\}$ for the feet.

| indicator | deviation $\delta$ | scale | $\delta_{100}$ | $\delta_{50}$ |
|---|---|---|---|---|
| orient_rest | $1-\gamma_s$, $\gamma_s=\sum_{k\in E_s}\bar a_{s,k}^2/\lVert\bar{\mathbf{a}}_s\rVert^2$; quality 0 when the gravity is not on the positive side of each expected axis | linear | 0 | 0.8 |
| walk_plane_acc | share of the energy of the dynamic acceleration (minus its mean over the walk) along $Y$, out of the sagittal plane, during the walk | linear | 0.5 | 0.9 |
| walk_plane_gyr (feet) | $1-$ share of the energy of $\boldsymbol\omega_s$ along $Y$ during the walk | linear | 0.5 | 0.9 |
| orient_stability | angle (deg) between the mean accelerations of the quietest seconds in $R_b$ and in $R_a$; not assessed when one of them is missing or not usable | linear | 0 | 15 |

orient_rest is not assessed without a usable standing period.

### Protocol — was the protocol respected? (trial)

| indicator | deviation $\delta$ | scale | $\delta_{100}$ | $\delta_{50}$ |
|---|---|---|---|---|
| n_uturns | $\lvert n_u-1\rvert$: 100 for one U-turn, 75 for two, 50 for three, 0 for none or more than three | table | – | – |
| still_time | $\max\big(1-s_b/T_b,\ (1-s_a/T_a)/4\big)$, $s_b=\min(t_b,T_b)$, $s_a=\min(t_a,T_a)$, $T_b=4$ s, $T_a=2$ s | linear | 0 | 0.5 |

Hence $Q=\min(100\,s_b/T_b,\ 75+25\,s_a/T_a)$. The standing period before the walk gives the rest
values: below 2 s the quality is critical. The one after the walk only shows that the walk ended and
weighs a quarter: a recording that ends while the feet still move ($t_a=0$) is at most acceptable (75).

### U-turn detection — is the segmentation consistent? (trial)

Apart from uturn_fit, the indicators only use the boundaries $[u_0,u_1]$, so that they do not depend
on the segmentation algorithm; they are not computable when the U-turn is not segmented. The heading
of sensor $s$ is the integral of its angular velocity about the vertical,

$$h_s(i)=\frac1F\sum_{k\le i}\big(\tilde{\boldsymbol\omega}_s(k)-\bar{\boldsymbol\omega}_s\big)\cdot\mathbf{v}_s,$$

with $\tilde{\boldsymbol\omega}_s$ low-pass filtered (Butterworth, order 8, 14 Hz), $\bar{\boldsymbol\omega}_s$
its offset at rest (none without a usable standing period) and $\mathbf{v}_s$ the direction of the mean
acceleration of the sensor over the walk. The turn of the sensor,
$\Delta_s=\big|\mathrm{mean}_{[u_1,\,u_1+1\,\mathrm{s}]}h_s-\mathrm{mean}_{[u_0-1\,\mathrm{s},\,u_0]}h_s\big|$,
averages the heading over about a stride on each side to cancel the oscillation of the steps.

| indicator | deviation $\delta$ | scale | $\delta_{100}$ | $\delta_{50}$ |
|---|---|---|---|---|
| uturn_amplitude | $\lvert180-\Delta_{LB}\rvert$ (deg) | linear | 0 | 45 |
| head_trunk | $1-\min(\Delta_{HE},\Delta_{LB})/\max(\Delta_{HE},\Delta_{LB})$ | linear | 0 | 0.3 |
| drift_ratio | $\bar\omega_v\,(u_1-u_0)/(F\,\Delta_{LB})$, with $\bar\omega_v=\lvert\bar{\boldsymbol\omega}_{LB}\cdot\bar{\mathbf{a}}_{LB}\rvert/\lVert\bar{\mathbf{a}}_{LB}\rVert$ the offset of the trunk gyroscope about the vertical at rest (deg/s): the share of the turn that the offset adds over the U-turn; not assessed without a usable standing period | log | 0.025 | 0.2 |
| uturn_fit | $1-R^2$ of the turning model; not assessed when the segmentation gives no $R^2$ | linear | 0 | 0.1 |

### Gait events detection — are the gait events consistent? (trial)

| indicator | deviation $\delta$ | scale | $\delta_{100}$ | $\delta_{50}$ |
|---|---|---|---|---|
| alternation | mean over the two straight walks of $1-\eta$, $\eta$ the proportion of foot changes between consecutive initial contacts (heel strikes); $\eta=0$ with fewer than two initial contacts | linear | 0 | 0.1 |
| flight | share of the time of the straight walks (from their first to their last gait event) with both feet in the air, a foot being in the air from the toe-off to the heel strike of each of its steps (a step whose heel strike comes before its toe-off counts over its whole span): 100 at 0, 75 above 0, 50 above 0.1 | table | – | – |

The two straight walks are the walks before and after the U-turn (the whole walk when the U-turn is
not segmented).

## 6. Figures

`score.png`: on the left, the four sensors on a schematic body seen from the back, with the axes of
each sensor as detected and a card per sensor (placement, scores of its raw data, of its behaviour
at rest and of its orientation). In the centre, the global score between the three sensor-level
groups and the three trial-level groups. Below, the placement corrections, the indicators at 75 or
below and the indicators left out of the scores, with their reasons.

`construction.png`: the signals behind every indicator. Sensors (left): stream of each sensor with
the lost samples in black; $\lVert\mathbf{a}\rVert-g$ on the quietest second; integrated angular
velocity at rest, whose slope is the offset; share of the gravity per axis at rest with the
placement detected; energy of the walk per axis. Trial (right): $\zeta$ with the standing periods and
the walk; headings of the lower back and of the head with the U-turn and the two windows of 1 s;
angular velocity of the feet about $Y$ with the swing phases.

Both are written at 200 dpi; `save_figures(..., formats=("png", "pdf"))` also writes vector figures.
