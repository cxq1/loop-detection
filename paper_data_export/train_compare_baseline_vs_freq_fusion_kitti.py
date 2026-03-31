#!/usr/bin/env python3
"""
KITTI: 从头训练 Baseline(原始LCR-Net) vs 频域增强(ours, LCRNet_Matching_V3_Fixed)
只做训练端准备，不做集成/不画图。

满足需求点：
- 每个数据集一个独立脚本：本脚本仅处理 kitti
- 从头训练：不使用 resume checkpoint（只从预训练权重初始化）
- 频域增强额外 +20 轮（默认 extra_epochs=20）
"""

import argparse
import os
import sys
from datetime import datetime

import torch
from tqdm import tqdm


def _add_repo_to_path():
    # 运行位置通常是 /root/autodl-tmp/LCR-Net-main
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    lcrnet_main = os.path.join(repo_root, "LCR-Net-main")
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if os.path.isdir(lcrnet_main) and lcrnet_main not in sys.path:
        sys.path.insert(0, lcrnet_main)


def _move_batch_to_device(batch, device):
    for key in batch:
        if isinstance(batch[key], torch.Tensor):
            batch[key] = batch[key].to(device)
        elif isinstance(batch[key], list):
            batch[key] = [x.to(device) if isinstance(x, torch.Tensor) else x for x in batch[key]]
    return batch


def train_one_side(cfg, dataset: str, model, optimizer, criterion, train_loader, max_epoch: int, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    device = next(model.parameters()).device

    best_loss = float("inf")
    best_model_path = os.path.join(output_dir, "best_model.pth")

    for epoch in range(1, max_epoch + 1):
        model.train()
        epoch_loss_sum = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"[{dataset}] Epoch {epoch}/{max_epoch}")
        for _, data_dict in enumerate(pbar):
            try:
                data_dict = _move_batch_to_device(data_dict, device)
                optimizer.zero_grad()
                output_dict = model(data_dict)
                loss_dict = criterion(output_dict, data_dict)
                loss = loss_dict["loss"] if isinstance(loss_dict, dict) and "loss" in loss_dict else loss_dict
                if torch.isnan(loss) or torch.isinf(loss):
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss_sum += float(loss.item())
                num_batches += 1
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "avg": f"{epoch_loss_sum/max(1,num_batches):.4f}"})
            except Exception as e:
                print(f"Warning: train batch failed at epoch={epoch}, err={e}")
                continue

        avg_loss = epoch_loss_sum / max(1, num_batches)
        ckpt_path = os.path.join(output_dir, f"checkpoint_epoch{epoch}.pth")
        state_dict = model.state_dict()
        torch.save(
            {
                "epoch": epoch,
                "model": state_dict,
                "model_state_dict": state_dict,
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            },
            ckpt_path,
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model": state_dict,
                    "model_state_dict": state_dict,
                    "loss": best_loss,
                },
                best_model_path,
            )

        print(f"[{dataset}] epoch {epoch} done, avg_loss={avg_loss:.6f}, best_loss={best_loss:.6f}")

    return best_model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=0.1, help="freq fusion beta")
    parser.add_argument("--baseline_epochs", type=int, default=10, help="baseline max_epoch")
    parser.add_argument("--me_total_epochs", type=int, default=30, help="freq fusion(mE) total epochs (default 30)")
    parser.add_argument("--output_root", type=str, default="outputs", help="outputs base dir")
    parser.add_argument("--pretrained_path", type=str, default="LCR-Net-main/weights/best-model-mixed.tar")
    args = parser.parse_args()

    _add_repo_to_path()

    from experiments.lcrnet.config_reg import make_cfg
    from experiments.lcrnet.dataset_loop_closure import train_valid_data_loader
    from experiments.lcrnet.model_family.LCRNet_Matching import LCRNet_Matching, OverallLoss_new
    from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import LCRNet_Matching_V3_Fixed

    print("=" * 80)
    print("Train: KITTI baseline vs ours(freq_fusion)")
    print("=" * 80)
    print(f"beta={args.beta}, baseline_epochs={args.baseline_epochs}, me_total_epochs={args.me_total_epochs}")

    if not os.path.isabs(args.pretrained_path):
        # 兼容用户在 /root/autodl-tmp/LCR-Net-main 下运行
        args.pretrained_path = os.path.join(os.path.abspath("."), args.pretrained_path)

    if not os.path.exists(args.pretrained_path):
        raise FileNotFoundError(f"pretrained_path not found: {args.pretrained_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    baseline_out = os.path.join(args.output_root, f"baseline_kitti_{timestamp}_from_scratch")
    ours_out = os.path.join(args.output_root, f"freq_fusion_kitti_beta{args.beta}_{timestamp}_from_scratch")

    # shared cfg
    cfg = make_cfg()
    cfg.output_dir = args.output_root
    cfg.train.batch_size = 1
    cfg.train.num_workers = 0

    train_loader, _, neighbor_limits = train_valid_data_loader(cfg, distributed=False, dataset="kitti")
    cfg.neighbor_limits = neighbor_limits

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ========== baseline ==========
    print("\n[1/2] Baseline train...")
    cfg.train.max_epoch = args.baseline_epochs
    baseline_model = LCRNet_Matching(cfg).to(device)
    baseline_optimizer = torch.optim.Adam(baseline_model.parameters(), lr=1e-4, weight_decay=1e-6)
    criterion = OverallLoss_new(cfg).to(device)

    # init from pretrained (no resume)
    ckpt = torch.load(args.pretrained_path, map_location="cpu")
    pretrained_state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    baseline_model.load_state_dict(pretrained_state, strict=False)

    train_one_side(
        cfg=cfg,
        dataset="kitti",
        model=baseline_model,
        optimizer=baseline_optimizer,
        criterion=criterion,
        train_loader=train_loader,
        max_epoch=args.baseline_epochs,
        output_dir=baseline_out,
    )

    # ========== ours ==========
    print("\n[2/2] Ours(train freq fusion +extra epochs)...")
    cfg.train.max_epoch = args.me_total_epochs
    ours_model = LCRNet_Matching_V3_Fixed(cfg, beta=args.beta).to(device)
    ours_optimizer = torch.optim.Adam(ours_model.parameters(), lr=1e-4, weight_decay=1e-6)
    criterion = OverallLoss_new(cfg).to(device)

    ckpt = torch.load(args.pretrained_path, map_location="cpu")
    pretrained_state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    # 只用于初始化 backbone/公共结构，freq fusion 新增参数会从随机开始学习
    ours_model.load_state_dict(pretrained_state, strict=False)

    train_one_side(
        cfg=cfg,
        dataset="kitti",
        model=ours_model,
        optimizer=ours_optimizer,
        criterion=criterion,
        train_loader=train_loader,
        max_epoch=args.me_total_epochs,
        output_dir=ours_out,
    )

    print("\nAll done.")
    print(f"Baseline best: {os.path.join(baseline_out, 'best_model.pth')}")
    print(f"Ours best:     {os.path.join(ours_out, 'best_model.pth')}")


if __name__ == "__main__":
    main()

