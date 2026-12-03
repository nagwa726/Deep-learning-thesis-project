# Results

Trained all 4 experiments for 100 epochs each (CPU, Google Colab) on 25 real
MUG500+ skulls (21 train / 2 val / 2 test, see `data/prepare_mug500.py`).
Final validation metrics (Chamfer Distance, Precision, Recall, F1 as defined
in `utils/metrics.py`):

| Experiment | CD (mm) | Precision | Recall | F1 |
|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | **4.147** | 0.761 | 0.195 | **0.311** |
| Exp 2 — + Surface normals | 4.273 | 0.773 | 0.194 | 0.310 |
| Exp 3 — + Curvature | 4.327 | 0.735 | 0.185 | 0.296 |
| Exp 4 — + Normals + Curvature (full contribution) | 4.264 | 0.773 | 0.194 | 0.310 |

## Finding

On this validation split, the geometry-enhanced contribution (Experiments
2-4) did **not** outperform the baseline. The baseline achieved the lowest
Chamfer Distance and the highest F1 of all four variants. The differences
between all four models are small relative to how few samples they are
measured on.

## Discussion / limitations

- The validation set has only 2 skulls. A CD difference of ~0.1-0.2mm
  between models measured on 2 samples is within the range of ordinary
  sampling noise — this result does not establish that adding
  normals/curvature *hurts*, only that it did not produce a detectable
  improvement at this sample size.
- All four models show the same pattern: moderately high precision
  (~0.73-0.77) but low recall (~0.19), suggesting the current bottleneck is
  shared across all variants (likely the small training set — 21 skulls —
  and the CPU-constrained training budget) rather than something specific
  to the geometry features.
- Early fusion (concatenating normals/curvature at the first encoder layer)
  gives the network the extra channels but no explicit mechanism to weight
  their importance; a model this size, trained this briefly, may not have
  enough signal to learn to exploit them.
- This is a legitimate negative/null result, reported honestly rather than
  adjusted to look favorable. A larger dataset, more epochs, or a different
  fusion strategy (e.g. late fusion, learned per-channel weighting) are
  natural next steps if more compute/time becomes available.

## Reproducing these numbers

```bash
python train_baseline.py --config configs/exp1_original.yaml
python train_contribution.py --config configs/exp2_normals.yaml
python train_contribution.py --config configs/exp3_curvature.yaml
python train_contribution.py --config configs/exp4_geometry_enhanced.yaml
```

Each run's full log (including the lines the table above was read from) is
saved to `outputs/<experiment>/train.log`. An independent check on the
held-out test split (never touched during training) is available via:

```bash
python evaluate.py --config configs/exp1_original.yaml
python evaluate.py --config configs/exp2_normals.yaml
python evaluate.py --config configs/exp3_curvature.yaml
python evaluate.py --config configs/exp4_geometry_enhanced.yaml
```
