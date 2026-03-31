#!/usr/bin/env python3
"""
Resume training for your frequency-fusion (LCRNet_Matching_V3_Fixed) models and extend by +N epochs.

Why:
 - existing "continue" scripts for kitti360 are hard-coded to small epoch ranges.
 - this wrapper lets you resume from the latest checkpoint in a given output dir,
   then trains for (extra_epochs) more epochs and writes new checkpoint_epoch{epoch}.pth
   and best_model.pth back into the same resume_dir.
"""

import argparse
import glob
import os
import re
from pathlib import Path

import torch
from tqdm import tqdm


def _setup_import_paths():
    # This script will usually run from: /root/autodl-tmp/LCR-Net-main
    # Repo has nested folder: LCR-Net-main/LCR-Net-main/...
    repo_root = Path(__file__).resolve().parent.parent
    nested_root = repo_root / "LCR-Net-main"
    if str(nested_root) not in os.sys.path:
        os.sys.path.insert(0, str(nested_root))
    # Add experiments folder if needed
    exp_root = nested_root / "experiments"
    if str(exp_root) not in os.sys.path:
        os.sys.path.insert(0, str(exp_root))


def _pick_latest_checkpoint(resume_dir: str) -> str:
    ckpts = glob.glob(os.path.join(resume_dir, "checkpoint_epoch*.pth"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint_epoch*.pth found under: {resume_dir}")

    def _epoch_from_path(p: str) -> int:
        m = re.search(r"checkpoint_epoch(\d+)\.pth$", os.path.basename(p))
        if not m:
            return -1
        return int(m.group(1))

    ckpts.sort(key=_epoch_from_path)
    return ckpts[-1]


def _load_state_dict_from_checkpoint(ckpt: dict):
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt["model"]
    if "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
        return ckpt["model_state_dict"]
    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        return ckpt["state_dict"]
    # fallback: if ckpt itself looks like a state_dict
    if all(isinstance(k, str) for k in ckpt.keys()):
        return ckpt
    raise KeyError("Cannot find model state dict in checkpoint.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["kitti", "kitti360", "mulran"])
    parser.add_argument("--resume_dir", type=str, required=True, help="Folder containing checkpoint_epoch*.pth and best_model.pth")
    parser.add_argument("--extra_epochs", type=int, default=20, help="Additional epochs to train (e.g., +20)")
    parser.add_argument("--beta", type=float, default=0.1, help="SpatialFrequencyFusionFixed beta used in training")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument(
        "--save_last_as_best",
        action="store_true",
        default=True,
        help="Always overwrite best_model.pth with the last epoch checkpoint (helps ensure SLAM uses extended-trained weights).",
    )
    args = parser.parse_args()

    _setup_import_paths()

    from experiments.lcrnet.config_reg import make_cfg
    from experiments.lcrnet.dataset_loop_closure import train_valid_data_loader
    from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import LCRNet_Matching_V3_Fixed
    from experiments.lcrnet.model_family.LCRNet_Matching import OverallLoss_new

    resume_dir = os.path.abspath(args.resume_dir)
    ckpt_path = _pick_latest_checkpoint(resume_dir)

    print("=" * 80)
    print("频域融合续训（通用版）")
    print(f"dataset      = {args.dataset}")
    print(f"resume_dir   = {resume_dir}")
    print(f"latest ckpt  = {ckpt_path}")
    print(f"extra_epochs = {args.extra_epochs}")
    print(f"beta         = {args.beta}")
    print("=" * 80)

    cfg = make_cfg()
    cfg.output_dir = "/mnt/e/keyan_project/LCR-Net-main/outputs"
    cfg.train.batch_size = 1
    cfg.train.num_workers = args.num_workers
    cfg.train.max_epoch = 999999  # placeholder; we control loop epochs directly

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    print(f"device = {device}")

    print("\n[1/5] Load train/val data loader ...")
    train_loader, val_loader, neighbor_limits = train_valid_data_loader(cfg, distributed=False, dataset=args.dataset)
    cfg.neighbor_limits = neighbor_limits
    print(f"Train samples: {len(train_loader.dataset)}")

    print("\n[2/5] Build model ...")
    model = LCRNet_Matching_V3_Fixed(cfg, beta=args.beta).to(device)
    criterion = OverallLoss_new(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("\n[3/5] Resume checkpoint ...")
    ckpt = torch.load(ckpt_path, map_location=device)
    model_state = _load_state_dict_from_checkpoint(ckpt)
    model.load_state_dict(model_state, strict=False)
    if "optimizer" in ckpt and isinstance(ckpt["optimizer"], dict):
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            print("Warning: optimizer state not compatible, continue with fresh optimizer.")

    start_epoch = int(ckpt.get("epoch", -1))
    if start_epoch < 0:
        # fallback to parse from file name
        m = re.search(r"checkpoint_epoch(\d+)\.pth$", os.path.basename(ckpt_path))
        if not m:
            raise RuntimeError("Cannot infer epoch from checkpoint.")
        start_epoch = int(m.group(1))
    start_epoch = start_epoch + 1
    target_epoch = (start_epoch - 1) + args.extra_epochs
    print(f"Resume from epoch {start_epoch} ... target_epoch={target_epoch}")

    best_loss = float("inf")
    if "loss" in ckpt:
        best_loss = float(ckpt["loss"])

    print("\n[4/5] Training ...")
    last_ckpt_out = None
    for epoch in range(start_epoch, target_epoch + 1):
        model.train()
        epoch_loss_sum = 0.0
        valid_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{target_epoch}")
        for batch_idx, data_dict in enumerate(pbar):
            try:
                for key in data_dict:
                    if isinstance(data_dict[key], torch.Tensor):
                        data_dict[key] = data_dict[key].to(device)
                    elif isinstance(data_dict[key], list):
                        data_dict[key] = [x.to(device) if isinstance(x, torch.Tensor) else x for x in data_dict[key]]

                optimizer.zero_grad(set_to_none=True)
                output_dict = model(data_dict)
                loss_dict = criterion(output_dict, data_dict)
                loss = loss_dict["loss"]

                if torch.isnan(loss) or torch.isinf(loss):
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                loss_val = float(loss.item())
                epoch_loss_sum += loss_val
                valid_batches += 1
                pbar.set_postfix({"loss": f"{loss_val:.4f}", "avg": f"{epoch_loss_sum / max(1, valid_batches):.4f}"})
            except Exception as e:
                # keep going; dataset might have occasional broken samples
                if batch_idx < 5:
                    print(f"Warning: batch {batch_idx} failed: {e}")
                continue

        if valid_batches == 0:
            print(f"Epoch {epoch}: no valid batches, skip saving.")
            continue

        avg_loss = epoch_loss_sum / valid_batches
        print(f"\nEpoch {epoch} done. avg_loss={avg_loss:.6f}, best_loss={best_loss:.6f}")

        # Save checkpoint_epoch{epoch}.pth
        ckpt_out = {
            "epoch": epoch,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "loss": avg_loss,
        }
        ckpt_path_out = os.path.join(resume_dir, f"checkpoint_epoch{epoch}.pth")
        torch.save(ckpt_out, ckpt_path_out)
        print(f"Saved: {ckpt_path_out}")

        last_ckpt_out = ckpt_path_out

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(resume_dir, "best_model.pth")
            torch.save(ckpt_out, best_path)
            print(f"✓ Updated best_model.pth (loss={best_loss:.6f})")

        # free cache
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.save_last_as_best and last_ckpt_out is not None:
        # Ensure the "extended trained" model is used for downstream comparisons
        ckpt_final = torch.load(last_ckpt_out, map_location="cpu")
        best_path = os.path.join(resume_dir, "best_model.pth")
        torch.save(ckpt_final, best_path)
        print(f"\nSaved last-epoch checkpoint as best_model.pth: {best_path}")

    print("\nTraining extension completed.")
    print("=" * 80)


if __name__ == "__main__":
    main()

