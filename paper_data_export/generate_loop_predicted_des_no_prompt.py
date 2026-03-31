#!/usr/bin/env python3
"""
Generate:
  predicted_des_L2_dis.npz
for loop detection PR/ROC export.

This wrapper avoids the interactive prompt in infer_loop_detection_descriptor_generation.py
by instantiating the Tester class directly and calling it.

Important:
  - Requires CUDA
  - Must be run with a valid --snapshot checkpoint for the loop detection descriptor model.
  - The output folder is determined by experiments.lcrnet.config_ld.make_cfg()
    (cfg.ld_feature_dir + cfg.dataset).
"""

import argparse


def main():
    # We intentionally do not define extra --dataset/--seq parsing here:
    # BaseTester will parse these from sys.argv inside Tester initializers.
    # So we keep this wrapper simple: just parse snapshot/thres defaults and let BaseTester handle the rest.
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, help="checkpoint path for loop detection descriptor model")
    parser.add_argument("--thres", type=float, default=0.22, help="thres passed to inference_one_epoch (top1 filtering only)")
    args, _ = parser.parse_known_args()

    # Ensure repo modules are importable.
    import os
    import sys
    INNER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "LCR-Net-main"))
    if INNER_ROOT not in sys.path and os.path.isdir(INNER_ROOT):
        sys.path.insert(0, INNER_ROOT)
    # Fallback: add parent if nested repo folder isn't present.
    OUTER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if OUTER_ROOT not in sys.path:
        sys.path.insert(0, OUTER_ROOT)

    from experiments.lcrnet.config_ld import make_cfg
    from experiments.inference.infer_loop_detection_descriptor_generation import Tester as DescriptorTester
    from experiments.inference.infer_loop_detection_find_top1 import inference_one_epoch

    # BaseTester has its own argument parser and does NOT know our wrapper-only flag `--thres`.
    # Filter it out from sys.argv so DescriptorTester init won't crash.
    filtered = []
    skip_next = False
    for tok in sys.argv:
        if skip_next:
            skip_next = False
            continue
        if tok == "--thres":
            skip_next = True
            continue
        filtered.append(tok)
    sys.argv = filtered

    cfg = make_cfg()
    tester = DescriptorTester(cfg)
    # generate descriptors (anc_global) -> {seq_id}_{idx}.npz
    tester.run(args.snapshot)

    # force recompute predicted_des_L2_dis by deleting existing file (if any)
    features_root = cfg.ld_feature_dir + cfg.dataset
    pred_file = features_root + "/predicted_des_L2_dis.npz"
    if os.path.isfile(pred_file):
        os.remove(pred_file)

    # compute pair distances -> predicted_des_L2_dis.npz
    inference_one_epoch(cfg, cfg.seq, args.thres)

    print("✓ predicted_des_L2_dis.npz generated/updated.")


if __name__ == "__main__":
    main()

