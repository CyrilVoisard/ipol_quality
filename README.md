# Recording Quality Score of a Walk with U-Turn Measured with Four Inertial Sensors

## General information

IPOL article: Voisard et al., *A Gait Signal Quality Index for IMU-Instrumented Walk with U-Turn Test: an in-Depth Look at the Algorithm* (in preparation).
IPOL demo: (link given once the article is published)
Contact: cyril.voisard@gmail.com
License: GNU Affero General Public License v3 or later (see `LICENSE`).

## What the code does

The test is a standing period, a 10 m straight walk, a U-turn, a 10 m walk back and a standing
period, recorded with four inertial sensors: head (optional), lower back, left foot and right foot.
In the spirit of the signal quality indices of the electrocardiogram, the code tells whether the
recording can be trusted before any gait parameter is computed from it.

The standing periods and the walk are first found sample by sample (a penalized change point
detection on the deviation of the feet from their values at rest), which gives the exact time
spent standing still before and after the walk. The placement of each sensor is then detected: a
sensor strapped in another way (turned in its own plane by 90, 180 or 270 degrees for the head and
the lower back, by 180 degrees for the feet) is reported, its axes are brought back to the classic
frame before the indicators are computed, and its corrected file is written (`corrected_XX.txt`) so
that the U-turn and gait-event segmentations can be computed again on the right axes. The X axis of
the lower-back sensor is also aligned on the vertical in its corrected file (the tilt is still
scored by the orientation group, computed before this alignment). Nineteen indicators are then
computed, in six groups, three per sensor and three for the trial:

| group | question | indicators |
|---|---|---|
| Raw data | was all of the data received? | missing, max_gap, disconnection (per sensor) |
| Sensor at rest | does each sensor behave as expected at rest? | still_acc, rest_acc, rest_gyr, gyro_bias (per sensor) |
| Orientation | is each sensor aligned as expected? | orient_rest, walk_plane_acc, walk_plane_gyr, orient_stability (lower back, feet) |
| Protocol | was the protocol respected? | n_uturns, still_time |
| U-turn detection | is the U-turn segmentation consistent? | uturn_amplitude, head_trunk, drift_ratio, uturn_fit |
| Gait events detection | are the gait events consistent? | alternation, flight |

Each indicator is a deviation from its ideal value, turned into a quality between 0 and 100 by a
linear scale, a logarithmic scale or a table (100 up to a tolerance, 50 at a half-quality deviation).
Defects that the usual pre-processing corrects without effect on the gait algorithms are tolerated.
The head, which may move while the subject stands still, is not scored on movement or gyroscope
offset at rest nor on its orientation (its placement is still detected and corrected). An indicator
that is not computable (U-turn not segmented, no gait events...), not assessed (no usable standing
period, which still_time already scores) or whose sensor was not provided is reported with its
reason and left out of the scores. A recording is as good as its weakest point: the per-sensor and
group scores are the minimum of what they contain, and the global score is the lowest of the
assessed group scores. Three classes are reported: good above 75, acceptable above 50 up to 75,
critical up to 50 (a value on a boundary falls in the more severe class). Every definition is given
in [`indicators.md`](indicators.md), and the notebook
[`example_datasets/step_by_step.ipynb`](example_datasets/step_by_step.ipynb) computes each step on an
example.

## Inputs

| input | content | required |
|---|---|---|
| `input_0` | raw file of the head sensor | no |
| `input_1` | raw file of the lower-back sensor | yes |
| `input_2` | raw file of the left foot sensor | yes |
| `input_3` | raw file of the right foot sensor | yes |
| `input_4` | segmentation file (JSON) | no (without it, the U-turn and gait-event indicators are not computable) |

**Raw files**: text tables (tab, space or comma separated) with the columns `PacketCounter`,
`Acc_X`, `Acc_Y`, `Acc_Z`, `Gyr_X`, `Gyr_Y`, `Gyr_Z` (other columns are ignored, header lines
before `PacketCounter` are skipped). The packet counter is used to detect lost samples and to
align the sensors (16-bit wrap-around handled). Sensor frames of the public data sets: X along the
cranio-caudal axis for the head and the lower back, foot sensors on the dorsum with Y as the
medio-lateral axis. Sensors turned in their own plane are detected and corrected (see
`indicators.md`, section 4).

**Segmentation file**: the results of the two IPOL segmentation demos, gathered in one JSON object

```json
{
  "uturn":       { ... content of uturn.json given by the U-turn segmentation demo ... },
  "gait_events": { ... content of gait_events.json given by the MP-DTW demo ... }
}
```

- U-turn: Voisard et al., *U-Turn Segmentation with a Lower-Back Inertial Sensor: an
  Implementation of the Model of Salarian et al.*, IPOL (code: `ipol_uturn`);
- gait events: Voisard et al., *Automatic Gait Events Detection with IMU: An in-Depth Look at the
  MP-DTW Algorithm*, IPOL (code: `ipol_gaitevents`).

The score only reads the U-turn boundaries (`UturnBoundaries`), the number of U-turns
(`Indicators.UTurns`), the R² of the turning model (`Indicators.R2`, optional) and the gait events
(`LeftFootEvents`, `RightFootEvents`: pairs [toe-off, heel strike]); any other segmentation written in
this format can be used. Both demos count the samples from the first packet counter of each file,
lost packets included: the score uses the same convention. The result file of one demo alone is
also accepted (the other part is then left out of the scores, with the reason). A failed
segmentation can be reported as `{"uturn_error": "...", "gait_events_error": "..."}`.

**Parameters**: acquisition frequency (Hz), unit of the acceleration (m/s², g or automatic) and of
the angular velocity (rad/s, deg/s or automatic).

## Outputs

| file | content |
|---|---|
| `score.png` | on the left the four sensors on a schematic body (placement detected, scores of the raw data, of the rest and of the orientation of each sensor); in the centre the three sensor-level groups, the global score and the three trial-level groups (protocol, U-turn, segmentation); below, the placement corrections and the indicators at 75 or below with their reason |
| `construction.png` | the signals behind each group, with the same layout: on the left the sensors (stream, rest, gravity per axis with the placement detected, energy of the walk per axis), on the right the trial (standing periods and walk, U-turn, gait events) |
| `quality.txt` | scores and classes, per-sensor scores, placement of each sensor, indicators at 75 or below with their reason |
| `quality.json` | every value, deviation, quality and parameter |
| `indicators.csv` | one row per indicator and sensor |
| `corrected_XX.txt` | raw file of each sensor with its axes in the classic frame and, for the lower back, its X axis aligned on the vertical (same columns and samples, except the samples beyond the full scale of the sensor, left out as lost packets): input of the U-turn, gait-event and gait-parameter algorithms |

## Running the code

Python 3.9 or later with the packages of `requirements.txt`:

```bash
pip install -r requirements.txt
python main.py -i0 head.txt -i1 lower_back.txt -i2 left_foot.txt -i3 right_foot.txt \
               -i4 segmentation.json -freq 100 -acc_unit m/s2 -gyr_unit rad/s
```

`-i0` may be omitted. The outputs are written in the current folder; if the trial cannot be scored
(required file missing, unreadable file), the reason is written in `demo_failure.txt`.

**Recommended order**: run the code first without `-i4`, to get the corrected files; run the U-turn and
gait-event demos on these corrected files; then run the code again on the raw files with `-i4`: the
score keeps the trace of the placement and judges the segmentation actually used.

From Python:

```python
from package import assess_files
from package.report import save_figures, write_reports

a = assess_files({"HE": "head.txt", "LB": "lower_back.txt", "LF": "left_foot.txt", "RF": "right_foot.txt"},
                 "segmentation.json", freq=100)
print(a.table())
write_reports(a, "out")
save_figures(a, "out")                            # 200 dpi PNG
save_figures(a, "out", formats=("png", "pdf"))    # and vector figures, e.g. for an article
```

## Example data

`example_datasets/` holds four trials of the public data set (Voisard et al., *A dataset of
clinical gait signals with wearable sensors from healthy, neurological, and orthopedic cohorts*,
Scientific Data, 2025), with the segmentation given by the two IPOL demos:

| example | trial | global score |
|---|---|---|
| `1_healthy_good` | HS_58_2, healthy subject (XSens) | 87, good |
| `2_patient_good` | PD_20_1, Parkinson's disease (TechnoConcept) | 90, good |
| `3_healthy_acceptable` | HS_17_4, healthy subject (XSens) | 60, acceptable: the left-foot sensor moved by 12° between the two standing periods (orientation 60) |
| `4_healthy_critical` | HS_48_4, healthy subject (TechnoConcept) | 28, critical: 1.1 s of standing before the walk and none after (protocol 28); gait events normal |

The notebook `example_datasets/step_by_step.ipynb` follows the article on the first example: the
preprocessing with its figures, then the computation of every indicator and of the scores.

## Code organisation

| file | role |
|---|---|
| `main.py` | entry point of the IPOL demo |
| `package/io.py` | reading of the raw files and units |
| `package/timebase.py` | packet counters, lost samples, alignment of the sensors |
| `package/stillness.py` | standing periods and walk (statistic zeta, labels by dynamic programming) |
| `package/segmentation.py` | reading of the segmentation file |
| `package/placement.py` | placement of the sensors: detection and correction |
| `package/indicators/` | the six groups of indicators |
| `package/params.py` | half-quality deviations and settings |
| `package/scoring.py` | aggregation into scores |
| `package/pipeline.py` | from the files to the scores |
| `package/report.py`, `package/figures.py` | text, JSON, CSV and figures |
| `package/synthetic.py` | synthetic trials with known defects (tests) |
