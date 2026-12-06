"""
evaluate.py
-----------
Standalone held-out TEST-set evaluation for any of the 4 experiments.

Why this exists: the [val] lines already in each experiment's train.log
come from the validation split, which was monitored throughout training
(even though no checkpoint-selection/early-stopping was ever done on it --
every run simply trains to the configured nepoch and keeps whatever
checkpoint results). The TEST split, by contrast, is never touched by any
training run. Evaluating the final checkpoint on it here gives a second,
fully independent number for each experiment -- useful because the val
split here is only 2 skulls, so a second (also small, but independent)
sample is worth having before drawing conclusions from the comparison.

Usage (run from the repo root, after the corresponding train_*.py run has
produced outputs/<experiment>/model_last.pth):
    python evaluate.py --config configs/exp1_original.yaml
    python evaluate.py --config configs/exp2_normals.yaml
    python evaluate.py --config configs/exp3_curvature.yaml
    python evaluate.py --config configs/exp4_geometry_enhanced.yaml
"""

import argparse
import os

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.skull_dataset import SkullCompletionDataset, collate_skull_batch, GEO_MODE_DIM
from utils.metrics import evaluate_batch
from utils.normalization import load_norm_params, denormalize


def denormalize_batch_to_mm(points_norm_batch: torch.Tensor, sample_ids: list[str], processed_dir: str) -> torch.Tensor:
    """Identical in spirit to the same-named helper in train_baseline.py /
    train_contribution.py -- metrics must be computed in physical (mm)
    units, using each sample's own saved (center, scale)."""
    out = torch.empty_like(points_norm_batch)
    for b, sid in enumerate(sample_ids):
        norm_path = os.path.join(processed_dir, f"{sid}_norm.json")
        center, scale, _ = load_norm_params(norm_path)
        pts_np = points_norm_batch[b].detach().cpu().numpy()
        out[b] = torch.from_numpy(denormalize(pts_np, center, scale).astype(np.float32)).to(out.device)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True, help="path to a configs/*.yaml file")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    geo_mode = cfg.get("geo_mode", "none")
    ckpt_path = os.path.join(cfg["work_dir"], "model_last.pth")
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"No checkpoint at {ckpt_path} -- train this experiment first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    test_ds = SkullCompletionDataset(cfg["processed_dir"], split="test", geo_mode=geo_mode)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False,
                              num_workers=cfg["workers"], collate_fn=collate_skull_batch)
    print(f"[{cfg['experiment_name']}] test samples={len(test_ds)}")

    class _Args:
        dataset = "pcn"

    if geo_mode == "none":
        from models.pointattn_baseline import Model
        net = Model(_Args()).to(device)
    else:
        from models.pointattn_geo import ModelGeo
        geo_dim = GEO_MODE_DIM[geo_mode]
        net = ModelGeo(_Args(), geo_dim=geo_dim).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    net.load_state_dict(ckpt["net_state_dict"])
    net.eval()
    print(f"loaded checkpoint from epoch {ckpt['epoch']}")

    # per-metric list of (batch_mean, batch_size), so the overall mean
    # below is correctly weighted even if the last batch is a different
    # size than the others
    per_batch = {k: [] for k in ["cd_p", "cd_t", "precision", "recall", "f1"]}
    with torch.no_grad():
        for batch in test_loader:
            partial = batch["partial"].to(device)
            complete = batch["complete"].to(device)
            if geo_mode == "none":
                result = net(partial, complete, is_training=False)
            else:
                geo_feats = batch["geo_feats"].to(device)
                result = net(partial, geo_feats, complete, is_training=False)
            fine1 = result["out2"]

            fine1_mm = denormalize_batch_to_mm(fine1, batch["sample_id"], cfg["processed_dir"])
            complete_mm = denormalize_batch_to_mm(complete, batch["sample_id"], cfg["processed_dir"])

            metrics = evaluate_batch(complete_mm, fine1_mm, threshold=cfg["f1_threshold_mm"])
            bsz = partial.shape[0]
            for k in per_batch:
                per_batch[k].append((metrics[k].mean().item(), bsz))

    print(f"\n[{cfg['experiment_name']}] TEST SET RESULTS (checkpoint epoch {ckpt['epoch']}, n={len(test_ds)}):")
    results = {}
    for k, vals in per_batch.items():
        total_n = sum(n for _, n in vals)
        weighted = sum(v * n for v, n in vals) / total_n
        results[k] = weighted
        print(f"  {k} = {weighted:.4f}")

    return results


if __name__ == "__main__":
    main()
