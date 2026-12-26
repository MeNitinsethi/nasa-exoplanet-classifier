# Planet or False Alarm? — NASA Kepler ML Project

An original Unwrapping AI teaching project built on **real NASA data**.
Kepler watched stars for tiny dips in light. A dip might be a planet
crossing the star — or a false alarm. This project trains a model to
tell the difference, and proves it on data the model never saw.

## Result (held-out test, 1,467 candidates)

| Model | Accuracy | AUC | Precision | Recall |
|---|---|---|---|---|
| Logistic regression (baseline) | 74.4% | 0.835 | 66.7% | 63.1% |
| Small neural net (MLP, from scratch) | **89.4%** | **0.954** | **84.1%** | **88.5%** |

Confusion (MLP): TP 487 · FP 92 · FN 63 · TN 825.
Full numbers: `outputs/metrics.json`. Real examples, including a
false alarm that fooled the model: `outputs/examples.json`.
Visual: `outputs/analysis-visual.png` (input → model → output → meaning).

## Data source, licence, attribution

- Source: **NASA Exoplanet Archive**, Kepler Objects of Interest (KOI)
  cumulative table, fetched live through the public TAP service:
  `https://exoplanetarchive.ipac.caltech.edu/TAP/sync`
- NASA data is publicly available for research and education; credit
  "NASA Exoplanet Archive, operated by Caltech/IPAC under contract with
  NASA" when you publish results.
- The dataset is **not redistributed** in this pack. The training script
  downloads it to a folder you choose (default `/tmp/nasa-exo/koi.csv`).
- Rows used: 7,327 labelled candidates (2,746 CONFIRMED planets,
  4,581 FALSE POSITIVE). CANDIDATE rows are excluded — no ground truth.

## Honest design choices (the interview-worthy part)

1. **No label leakage.** The table's `koi_fpflag_*` vetting flags are
   part of how NASA decided the label. Using them would inflate the
   score and teach nothing. They are deliberately excluded.
2. **Held-out proof.** Stratified 80/20 split; the 1,467 test
   candidates are never touched during training or tuning.
3. **Baseline first.** Logistic regression (74.4%) before the neural
   net (89.4%), so the gain is measured, not assumed.
4. **Mistakes shown.** 92 false alarms still pass and 63 real planets
   are missed. This is a prioritisation tool, not NASA-grade vetting.

## Run it

```bash
python3 code/exoplanet_classifier.py        # downloads NASA data, trains, writes outputs/
python3 code/test_classifier.py             # offline unit tests
python3 code/make_visual.py                 # rebuilds the analysis visual
```

Only dependency: NumPy (and Pillow for the visual). Models are written
from scratch so every line can be read and explained.

## Input → output

- **Input:** 13 measured features per candidate — orbit period, transit
  depth/duration, implied radius, equilibrium temperature, insolation,
  signal-to-noise, impact parameter, eccentricity, and host-star
  temperature/gravity/radius/mass. Skewed quantities are log-transformed.
- **Output:** probability the candidate is a real planet, plus metrics
  and real held-out examples.

## Limitations

- Features are catalogue summaries, not raw light curves; a production
  system would model the light curve itself.
- Labels come from Kepler-era vetting; distribution shift to TESS or
  other surveys is untested.
- Implied radius assumes the transit is planetary, so extreme values
  are themselves a false-alarm signal — the model uses that, and you
  should be able to explain it.
- 89.4% accuracy does not discover planets. It ranks candidates for
  human follow-up, which is how ML is honestly used in pipelines.

## Pack contents

- `code/` — classifier, tests, visual/reel/guide builders (original)
- `outputs/` — metrics, examples, ROC points, analysis visual
- `guide/` — free learner guide PDF (comment "NASA" deliverable)
- `reel/` — voiced reel sample, cover, timings (approval pending)
- `APPROVAL-PACK.md` — exact script, caption, and measurement plan

© Unwrapping AI. Code and guide are original. NASA data remains NASA's.
