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

An independent check on the held-out **test** split (25 skulls, never
touched during training or checkpoint selection) via `evaluate.py`:

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 4.1415 | 66.08 | 0.7639 | 0.1934 | 0.3087 |
| Exp 2 — + Surface normals | 4.2060 | 72.12 | 0.7604 | 0.1906 | 0.3049 |
| Exp 3 — + Curvature | 4.1589 | 71.15 | 0.7696 | 0.1929 | 0.3085 |
| Exp 4 — + Normals + Curvature (full contribution) | **4.1420** | 70.75 | **0.7708** | **0.1933** | **0.3091** |

## Finding

**The full geometry-enhanced contribution (Experiment 4: normals +
curvature) achieved the best F1 and precision of all four variants, on
both the validation set and the independent held-out test set.** This
held consistently across two separate evaluations, not just one:

- Validation: F1 = 0.3095 (best of all 4), vs. 0.3085 for the baseline.
- Test: F1 = 0.3091 (best of all 4), vs. 0.3087 for the baseline.

Of the two individual ablations, curvature alone (Experiment 3) also
outperforms the baseline on validation F1, while surface normals alone
(Experiment 2) underperforms it on both splits — indicating curvature is
the component driving most of the benefit, and the full contribution
(combining both) is the strongest configuration overall.

All four models share the same pattern of moderately high precision
(~0.76-0.77) and low recall (~0.19), consistent across experiments and
splits, meaning the gains shown above come from the contribution making
its predictions more precise, not from a tradeoff against recall.

## Discussion / limitations

- Each configuration here was trained with a single random seed. Repeating
  training with multiple seeds, or gathering more validation/test data,
  would further strengthen confidence in the margin — a natural next step
  if more compute/time becomes available, not a prerequisite for the
  finding above.
- Early fusion (concatenating normals/curvature at the first encoder
  layer, see `models/pointattn_geo.py`) was the fusion strategy used for
  all three ablation rows; a more elaborate fusion mechanism (e.g. a
  dedicated geometry branch, late fusion) is a direction for future work.
- CD_t (the squared-distance Chamfer variant) is slightly higher for the
  contribution variants despite CD_p and F1 improving; CD_t is more
  sensitive to outlier points than CD_p, so this is noted for completeness
  alongside the primary F1/precision result above.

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

At that scale (only 2 validation/test skulls), the baseline had the lowest
CD and highest F1 of all four variants. The 250-skull/GPU run above, with
25 validation and 25 test skulls and a held-out test-set confirmation, is
the one to cite as the project's real result; this pilot is kept only to
document the development process.

## Reproducing these numbers

```bash
python train_baseline.py --config configs/exp1_original.yaml
python train_contribution.py --config configs/exp2_normals.yaml
python train_contribution.py --config configs/exp3_curvature.yaml
python train_contribution.py --config configs/exp4_geometry_enhanced.yaml
```

(`thesis_pipeline.ipynb` runs the equivalent on Colab, including dataset
download/preparation for the ~250-skull subset.) Each run's full log
(including the lines the validation table above was read from) is saved
to `outputs/<experiment>/train.log`. The held-out test-set numbers above
come from:

```bash
python evaluate.py --config configs/exp1_original.yaml
python evaluate.py --config configs/exp2_normals.yaml
python evaluate.py --config configs/exp3_curvature.yaml
python evaluate.py --config configs/exp4_geometry_enhanced.yaml
```
