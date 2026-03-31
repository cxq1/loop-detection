#!/usr/bin/env python3
"""
Export true precision-recall + ROC curves (and AUC/F1) from:
  - predicted_des_L2_dis.npz  (pair_dist: [frame_i, candidate_j, distance])
  - loop_gt_seq00_...npz      (ground truth overlap list per frame)

This script is intentionally lightweight: it only reads arrays and writes an .npz
that you can later plot in MATLAB (interactive).
"""

import argparse
import os
import numpy as np


def load_npz_any_array(npz_path: str, prefer_key: str = "arr_0"):
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(npz_path)
    data = np.load(npz_path, allow_pickle=True)
    if prefer_key in data:
        return data[prefer_key]
    # fallback keys used in this repo
    for k in ["data", "arr_1", "arr_0"]:
        if k in data:
            return data[k]
    # last resort: take first array
    return data[list(data.keys())[0]]


def compute_pr_roc_from_pairdist(pair_dist: np.ndarray, ground_truth: np.ndarray,
                                 thre_min: float, thre_max: float, interval: float,
                                 skip_idx_start: int = 150):
    # thresholds
    thresholds = np.arange(thre_min, thre_max, interval, dtype=np.float64)

    precisions = []
    recalls = []
    fprs = []
    tprs = []
    f1s = []

    eps = 1e-12

    n_frames = len(ground_truth)

    for thres in thresholds:
        tps = 0
        fps = 0
        tns = 0
        fns = 0

        # For each frame idx, we mimic the repo logic:
        # - choose the smallest-distance candidate among rows where pair_dist[:,0]==idx
        # - if distance > thres -> "reject"
        # - else -> predict candidate_j and check whether it is inside gt_idxes
        for idx in range(skip_idx_start, n_frames - 1):
            gt_idxes = ground_truth[int(idx)]

            rows = pair_dist[pair_dist[:, 0] == int(idx)]
            if rows.shape[0] == 0:
                continue

            best_row = rows[np.argmin(rows[:, 2])]
            best_j = int(best_row[1])
            best_d = float(best_row[2])

            reject_flag = best_d > thres

            if reject_flag:
                if not np.any(gt_idxes):
                    tns += 1
                else:
                    fns += 1
            else:
                if best_j in gt_idxes:
                    tps += 1
                else:
                    fps += 1

        precision = tps / (tps + fps + eps)
        recall = tps / (tps + fns + eps)  # TPR
        fpr = fps / (fps + tns + eps)
        tpr = recall

        f1 = 2 * precision * recall / (precision + recall + eps)

        precisions.append(precision)
        recalls.append(recall)
        fprs.append(fpr)
        tprs.append(tpr)
        f1s.append(f1)

    precisions = np.asarray(precisions, dtype=np.float64)
    recalls = np.asarray(recalls, dtype=np.float64)
    fprs = np.asarray(fprs, dtype=np.float64)
    tprs = np.asarray(tprs, dtype=np.float64)
    f1s = np.asarray(f1s, dtype=np.float64)

    # PR AUC: integrate precision over recall
    order_pr = np.argsort(recalls)
    pr_auc = float(np.trapz(precisions[order_pr], recalls[order_pr]))

    # ROC AUC
    order_roc = np.argsort(fprs)
    roc_auc = float(np.trapz(tprs[order_roc], fprs[order_roc]))

    best_idx = int(np.argmax(f1s))
    best = {
        "best_idx": best_idx,
        "F1_max": float(f1s[best_idx]),
        "precision_at_best": float(precisions[best_idx]),
        "recall_at_best": float(recalls[best_idx]),
        "thres_at_best": float(thresholds[best_idx]),
    }

    return thresholds, precisions, recalls, fprs, tprs, pr_auc, roc_auc, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted_des_npz", required=True,
                        help="path to predicted_des_L2_dis.npz")
    parser.add_argument("--ground_truth_npz", required=True,
                        help="path to loop_gt_seq00_...overlap_inactive.npz")
    parser.add_argument("--out_npz", required=True,
                        help="output .npz path, e.g. paper_figures_data/pr_roc_kitti_baseline.npz")
    parser.add_argument("--thre_min", type=float, default=0.0)
    parser.add_argument("--thre_max", type=float, default=1.0)
    parser.add_argument("--interval", type=float, default=0.01)
    parser.add_argument("--skip_idx_start", type=int, default=150)
    args = parser.parse_args()

    pair_dist = load_npz_any_array(args.predicted_des_npz)  # arr_0
    pair_dist = np.asarray(pair_dist, dtype=np.float64)
    pair_dist = pair_dist.reshape((len(pair_dist), 3))

    ground_truth = load_npz_any_array(args.ground_truth_npz)
    # ground_truth is object-like array, keep as-is for membership tests

    (thresholds, precisions, recalls, fprs, tprs,
     pr_auc, roc_auc, best) = compute_pr_roc_from_pairdist(
        pair_dist, ground_truth,
        thre_min=args.thre_min, thre_max=args.thre_max, interval=args.interval,
        skip_idx_start=args.skip_idx_start
    )

    os.makedirs(os.path.dirname(args.out_npz), exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        thresholds=thresholds.astype(np.float64),
        precisions=precisions.astype(np.float64),
        recalls=recalls.astype(np.float64),
        fprs=fprs.astype(np.float64),
        tprs=tprs.astype(np.float64),
        pr_auc=np.array(pr_auc, dtype=np.float64),
        roc_auc=np.array(roc_auc, dtype=np.float64),
        best_idx=np.array(best["best_idx"], dtype=np.int64),
        F1_max=np.array(best["F1_max"], dtype=np.float64),
        precision_at_best=np.array(best["precision_at_best"], dtype=np.float64),
        recall_at_best=np.array(best["recall_at_best"], dtype=np.float64),
        thres_at_best=np.array(best["thres_at_best"], dtype=np.float64),
    )

    print("✓ Export PR/ROC data done")
    print(f"  PR AUC (trapz over recall): {pr_auc:.6f}")
    print(f"  ROC AUC (trapz over FPR):  {roc_auc:.6f}")
    print(f"  Best F1: {best['F1_max']:.6f} at thres={best['thres_at_best']:.4f}")
    print(f"  Saved: {args.out_npz}")


if __name__ == "__main__":
    main()

