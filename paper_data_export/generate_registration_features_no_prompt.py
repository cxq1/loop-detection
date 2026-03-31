#!/usr/bin/env python3
"""
Generate registration feature .npz files (pos/anc points, correspondences, estimated_transform)
for true error distribution export.

It wraps experiments/registration/test_registration.py Tester without modifying its logic.

Usage (example, in WSL where CUDA is available):
  python paper_data_export/generate_registration_features_no_prompt.py \
    --dataset kitti \
    --snapshot /path/to/best-model-reg.tar

Additional BaseTester args like --reg_text_root can also be passed through.
"""

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, help="checkpoint path for registration model")
    args, _ = parser.parse_known_args()

    from experiments.lcrnet.config_reg import make_cfg
    from experiments.registration.test_registration import Tester as RegTester

    # Ensure repo modules are importable regardless of current working directory.
    import os
    import sys
    INNER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "LCR-Net-main"))
    if INNER_ROOT not in sys.path:
        sys.path.insert(0, INNER_ROOT)

    cfg = make_cfg()
    tester = RegTester(cfg)
    tester.run(args.snapshot)

    print("✓ registration features generated.")


if __name__ == "__main__":
    main()

