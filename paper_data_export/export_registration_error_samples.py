#!/usr/bin/env python3
"""
Export true per-pair registration error samples from generated registration
feature .npz files (created by experiments/registration/test_registration.py).

For each .npz pair, this script computes:
  - RRE (deg), RTE (m) from ground truth transform + estimated_transform
  - overlap (from evaluate_correspondences on correspondence points)
  - distance proxy = ||t_gt||
  - accepted mask = (RRE < rre_threshold) & (RTE < rte_threshold)

Output is a single .npz file containing arrays so MATLAB can generate
histograms/CDF/boxplots without simulation.
"""

import argparse
import glob
import os
import numpy as np

import sys

# Make sure we can import the repo modules regardless of the current working directory.
INNER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "LCR-Net-main"))
if INNER_ROOT not in sys.path:
    sys.path.insert(0, INNER_ROOT)

from utils.utils.registration import compute_registration_error, evaluate_correspondences


def load_npz_dict(path: str):
    return np.load(path, allow_pickle=True)


def safe_get(data, *keys):
    for k in keys:
        if k in data:
            return data[k]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True,
                        help="folder containing registration .npz files")
    parser.add_argument("--out_npz", required=True,
                        help="output .npz path, e.g. paper_figures_data/error_samples_baseline.npz")
    parser.add_argument("--rre_threshold", type=float, default=5.0)
    parser.add_argument("--rte_threshold", type=float, default=2.0)
    parser.add_argument("--positive_radius", type=float, default=0.6,
                        help="positive_radius used to compute overlap/inlier statistics")
    args = parser.parse_args()

    if not os.path.isdir(args.features_dir):
        raise NotADirectoryError(args.features_dir)

    file_names = sorted(glob.glob(os.path.join(args.features_dir, "*.npz")))
    if not file_names:
        raise FileNotFoundError(f"No .npz found under: {args.features_dir}")

    rre_list = []
    rte_list = []
    rx_list = []
    ry_list = []
    rz_list = []

    overlap_list = []
    inlier_ratio_list = []
    dist_list = []
    num_corr_list = []
    accepted_list = []

    for fn in file_names:
        data = load_npz_dict(fn)

        gt_transform = safe_get(data, "transform")
        est_transform = safe_get(data, "estimated_transform", "estimated_transform_lgr")
        if gt_transform is None or est_transform is None:
            # Skip incompatible feature files
            continue

        gt_transform = np.asarray(gt_transform)
        est_transform = np.asarray(est_transform)

        rre, rte, rx, ry, rz = compute_registration_error(gt_transform, est_transform)

        # Correspondence points are required to compute overlap
        pos_corr_points = safe_get(data, "pos_corr_points", "ref_corr_points")
        anc_corr_points = safe_get(data, "anc_corr_points", "src_corr_points")
        if pos_corr_points is None or anc_corr_points is None:
            overlap = np.nan
            inlier_ratio = np.nan
        else:
            pos_corr_points = np.asarray(pos_corr_points)
            anc_corr_points = np.asarray(anc_corr_points)
            fine = evaluate_correspondences(pos_corr_points, anc_corr_points, gt_transform,
                                            positive_radius=args.positive_radius)
            overlap = fine.get("overlap", np.nan)
            inlier_ratio = fine.get("inlier_ratio", np.nan)

        dist = float(np.linalg.norm(gt_transform[:3, 3]))

        accepted = (rre < args.rre_threshold) and (rte < args.rte_threshold)

        num_corr = int(pos_corr_points.shape[0]) if pos_corr_points is not None else 0

        rre_list.append(float(rre))
        rte_list.append(float(rte))
        rx_list.append(float(rx))
        ry_list.append(float(ry))
        rz_list.append(float(rz))
        overlap_list.append(float(overlap) if np.isfinite(overlap) else np.nan)
        inlier_ratio_list.append(float(inlier_ratio) if np.isfinite(inlier_ratio) else np.nan)
        dist_list.append(dist)
        num_corr_list.append(num_corr)
        accepted_list.append(bool(accepted))

    out_dir = os.path.dirname(args.out_npz)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    np.savez_compressed(
        args.out_npz,
        rre=np.asarray(rre_list, dtype=np.float64),
        rte=np.asarray(rte_list, dtype=np.float64),
        rx=np.asarray(rx_list, dtype=np.float64),
        ry=np.asarray(ry_list, dtype=np.float64),
        rz=np.asarray(rz_list, dtype=np.float64),
        overlap=np.asarray(overlap_list, dtype=np.float64),
        inlier_ratio=np.asarray(inlier_ratio_list, dtype=np.float64),
        dist=np.asarray(dist_list, dtype=np.float64),
        num_corr=np.asarray(num_corr_list, dtype=np.int64),
        accepted=np.asarray(accepted_list, dtype=np.bool_),
        features_dir=args.features_dir,
        rre_threshold=np.asarray(args.rre_threshold, dtype=np.float64),
        rte_threshold=np.asarray(args.rte_threshold, dtype=np.float64),
        positive_radius=np.asarray(args.positive_radius, dtype=np.float64),
    )

    print("✓ Export registration error samples done")
    print(f"  features_dir: {args.features_dir}")
    print(f"  #pairs: {len(rre_list)}")
    print(f"  #accepted: {int(np.sum(accepted_list))}")
    print(f"  Saved: {args.out_npz}")


if __name__ == "__main__":
    main()

