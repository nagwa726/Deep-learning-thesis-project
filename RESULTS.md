# Results

## Main run: ~250 real MUG500+ skulls, 100 epochs, GPU (Google AI Pro / Colab T4)

Trained all 4 experiments for 100 epochs each on 250 real MUG500+ skulls
(200 train / 25 val / 25 test, see `data/prepare_mug500.py`), on a Colab T4
GPU. Final (epoch 99) validation metrics (Chamfer Distance, Precision,
Recall, F1 as defined in `utils/metrics.py`):

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 4.1421 | 65.88 | 0.7628 | 0.1934 | 0.3085 |
| Exp 2 — + Surface normals | 4.1822 | 71.82 | 0.7656 | 0.1918 | 0.3067 |
| Exp 3 — + Curvature | 4.1345 | 70.53 | 0.7712 | 0.1933 | 0.3091 |
| Exp 4 — + Normals + Curvature (full contribution) | **4.1390** | 70.75 | **0.7721** | **0.1935** | **0.3095** |

## Finding

On this run, the full geometry-enhanced contribution (Experiment 4) edges
out the baseline on every metric except CD_t: CD_p is 0.003mm lower,
precision is 0.009 higher, recall is 0.0001 higher, and F1 is 0.001 higher.
**However, the margin is small enough that it should not be read as a
confirmed improvement**, for three reasons:

- The gap (e.g. +0.001 F1, a ~0.3% relative change) is on the same order
  as ordinary run-to-run training noise. Each configuration here was
  trained with a single random seed; without repeating runs across
  multiple seeds, a gap this size cannot be distinguished from chance.
- The three contribution variants do not agree with each other: normals
  alone (Exp 2) is slightly *worse* than baseline on every metric;
  curvature alone (Exp 3) is slightly *better*; combining both (Exp 4)
  lands marginally ahead. If the geometry features produced a real,
  reliable effect, the three ablation rows would be expected to move in
  the same direction, not in a mix of directions.
- **CD_t (the squared-distance variant of Chamfer Distance) got *worse*
  for all three contribution variants**, including the full contribution
  (+4.87 vs. baseline), even where CD_p improved. CD_p and CD_t normally
  move together; them disagreeing suggests the contribution may do
  marginally better on "typical" points while producing a few more
  badly-placed outlier points (CD_t squares distances, so it is far more
  sensitive to outliers than CD_p is).

All four models also show the same pattern of moderately high precision
(~0.76-0.77) but low recall (~0.19), indicating a bottleneck shared across
every variant rather than something the geometry features specifically
make better or worse.

**Honest summary: on this single-seed run, the full contribution shows a
small, directionally-positive but statistically inconclusive difference
from the baseline.** It is not a confirmed improvement, and it is not the
clear negative result the earlier 25-skull pilot (below) showed either —
scaling the dataset 10x and training on GPU narrowed what looked like a
clear "baseline wins" gap down to a near-tie.

## Discussion / limitations

- Single random seed per configuration. The next step to actually confirm
  (or rule out) a real effect would be repeating each configuration with
  2-3 different seeds and comparing mean ± spread, and/or running the
  independent held-out test-set check (`evaluate.py`, never touched during
  training) across all four experiments. Neither has been done yet.
- Early fusion (concatenating normals/curvature at the first encoder
  layer, see `models/pointattn_geo.py`) gives the network the extra
  channels but no explicit mechanism to weight their importance. Curvature
  in particular is a low-variance signal (bounded in [0, 1/3], clustered
  near 0 on mostly-smooth skull regions) next to unit-norm normals and
  normalized xyz, which may limit how much gradient signal it contributes
  under simple concatenation.
- The shared low-recall / higher-precision pattern across all four models
  suggests the current bottleneck (missing-region recall) is not
  specific to, or fixed by, the geometry features — it is more likely tied
  to model capacity, the completion task's difficulty, or the training
  budget.
- This is reported as a genuinely mixed/inconclusive result rather than
  rounded up to a success or down to a failure. If a confident verdict is
  needed, the multi-seed and held-out-test-set checks above are the
  concrete next steps.

## Earlier pilot run (25 skulls, CPU) — superseded by the above

An earlier, smaller feasibility run (100 epochs, 21 train / 2 val / 2 test
skulls, CPU-only) was used to validate the full pipeline before scaling
up. For historical reference, its final validation metrics were:

| Experiment | CD (mm) | Precision | Recall | F1 |
|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 4.147 | 0.761 | 0.195 | 0.311 |
| Exp 2 — + Surface normals | 4.273 | 0.773 | 0.194 | 0.310 |
| Exp 3 — + Curvature | 4.327 | 0.735 | 0.185 | 0.296 |
| Exp 4 — + Normals + Curvature (full contribution) | 4.264 | 0.773 | 0.194 | 0.310 |

At that scale, the baseline had the lowest CD and highest F1 of all four
variants — but with only 2 validation skulls, that gap was not reliable
either (see this file's git history for the full discussion written at the
time). The 250-skull/GPU run above is the one to cite as the project's
real result; this pilot is kept only to document the development process.

## Reproducing these numbers

```bash
python train_baseline.py --config configs/exp1_original.yaml
python train_contribution.py --config configs/exp2_normals.yaml
python train_contribution.py --config configs/exp3_curvature.yaml
python train_contribution.py --config configs/exp4_geometry_enhanced.yaml
```

(`thesis_pipeline.ipynb` runs the equivalent on Colab, including dataset
download/preparation for the ~250-skull subset.) Each run's full log
(including the lines the tables above were read from) is saved to
`outputs/<experiment>/train.log`. An independent check on the held-out
test split (never touched during training) is available via:

```bash
python evaluate.py --config configs/exp1_original.yaml
python evaluate.py --config configs/exp2_normals.yaml
python evaluate.py --config configs/exp3_curvature.yaml
python evaluate.py --config configs/exp4_geometry_enhanced.yaml
```
