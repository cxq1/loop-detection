#!/usr/bin/env python3
"""
train_01_lcrnet_baseline.py
LCRNet 原版 Baseline 训练脚本
先训注册(registration) -> 再训回环检测(loop_detection)
数据集：KITTI(seq06) / KITTI360 / MulRan，各 30 轮
输出目录：/root/LCR-Net-main/outputs/lcrnet_baseline/
"""
import os, sys, argparse, time
from datetime import datetime
import torch
import torch.optim as optim
from tqdm import tqdm

REPO_ROOT  = "/root/LCR-Net-main"
LCRNET_DIR = os.path.join(REPO_ROOT, "LCR-Net-main")
for _p in [REPO_ROOT, LCRNET_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

PRETRAINED = os.path.join(LCRNET_DIR, "weights", "best-model-mixed.tar")
MAX_EPOCH_REG = 30   # 注册任务轮数
MAX_EPOCH_LD  = 30   # 回环检测任务轮数
OUTPUT_ROOT   = os.path.join("/root/autodl-tmp", "outputs", "lcrnet_baseline")
DATASETS = ["kitti", "kitti360", "mulran"]

# ─────────────────────────────────────────────────────────
def move_to_device(batch, device):
    for k in batch:
        if isinstance(batch[k], torch.Tensor):
            batch[k] = batch[k].to(device)
        elif isinstance(batch[k], list):
            batch[k] = [x.to(device) if isinstance(x, torch.Tensor) else x
                        for x in batch[k]]
    return batch


def save_ckpt(path, epoch, model, optimizer, loss):
    sd = model.state_dict()
    torch.save({"epoch": epoch, "model": sd, "model_state_dict": sd,
                "optimizer_state_dict": optimizer.state_dict(), "loss": loss}, path)


def train_epochs(tag, model, optimizer, loader, loss_fn, max_epoch, out_dir, device, scheduler=None):
    os.makedirs(out_dir, exist_ok=True)
    best_loss, best_path = float("inf"), os.path.join(out_dir, "best_model.pth")
    for epoch in range(1, max_epoch + 1):
        model.train()
        total, n = 0.0, 0
        pbar = tqdm(loader, desc=f"[{tag}] Epoch {epoch}/{max_epoch}")
        for batch in pbar:
            try:
                batch = move_to_device(batch, device)
                optimizer.zero_grad()
                out  = model(batch)
                ld   = loss_fn(out, batch)
                loss = ld["loss"] if isinstance(ld, dict) else ld
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item(); n += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{total/n:.4f}")
            except Exception as e:
                print(f"  [warn] batch skip: {e}")
        if scheduler:
            scheduler.step()
        avg = total / max(n, 1)
        save_ckpt(os.path.join(out_dir, f"ckpt_ep{epoch}.pth"), epoch, model, optimizer, avg)
        if avg < best_loss:
            best_loss = avg
            save_ckpt(best_path, epoch, model, optimizer, avg)
        print(f"[{tag}] epoch={epoch} avg_loss={avg:.6f} best={best_loss:.6f}")
    return best_path


# ─────────────────────────────────────────────────────────
def train_registration(dataset, device, cfg, out_dir):
    from experiments.lcrnet.dataset_loop_closure import train_valid_data_loader
    from experiments.lcrnet.model_family.LCRNet_Matching import LCRNet_Matching, OverallLoss_new

    loader, _, neighbor_limits = train_valid_data_loader(cfg, distributed=False, dataset=dataset)
    cfg.neighbor_limits = neighbor_limits

    model    = LCRNet_Matching(cfg).to(device)
    # 加载预训练权重初始化
    ckpt = torch.load(PRETRAINED, map_location="cpu")
    state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    print(f"  [reg] loaded pretrained weights from {PRETRAINED}")

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    loss_fn   = OverallLoss_new(cfg).to(device)

    return train_epochs(f"{dataset}-reg", model, optimizer, loader, loss_fn,
                        MAX_EPOCH_REG, out_dir, device, scheduler)


def train_loop_detection(dataset, device, cfg, reg_best_path, out_dir):
    from experiments.lcrnet.model_family.LCRNet_GlobalDescrition import create_model, TripletLoss
    from experiments.lcrnet.adan import Adan

    # kitti360/mulran 无 triplet LD 数据，直接复用 reg 模型作为 LD 模型
    if dataset in ('kitti360', 'mulran'):
        import shutil
        os.makedirs(out_dir, exist_ok=True)
        best_path = os.path.join(out_dir, 'best_model.pth')
        shutil.copy2(reg_best_path, best_path)
        print(f'  [ld] kitti360/mulran: reuse reg model as LD model -> {best_path}')
        return best_path

    cfg.train_mode = "online"
    from experiments.lcrnet.dataset_loop_detection import train_valid_data_loader
    loader, _, neighbor_limits = train_valid_data_loader(cfg, distributed=False, dataset=dataset)
    cfg.neighbor_limits = neighbor_limits

    model = create_model(cfg).to(device)
    # 用注册阶段训练好的权重初始化
    ckpt  = torch.load(reg_best_path, map_location="cpu")
    state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    print(f"  [ld] loaded reg weights from {reg_best_path}")

    optimizer = Adan(model.parameters(), lr=1e-4, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    loss_fn   = TripletLoss(margin=0.5).to(device)

    def _ld_loss(out, batch):
        return loss_fn(out)

    return train_epochs(f"{dataset}-ld", model, optimizer, loader, _ld_loss,
                        MAX_EPOCH_LD, out_dir, device, scheduler)


# ─────────────────────────────────────────────────────────
def main():
    global MAX_EPOCH_REG, MAX_EPOCH_LD
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS,
                        choices=DATASETS, help="datasets to train on")
    parser.add_argument("--reg_epochs", type=int, default=MAX_EPOCH_REG)
    parser.add_argument("--ld_epochs",  type=int, default=MAX_EPOCH_LD)
    parser.add_argument("--skip_reg", action="store_true",
                        help="skip registration stage, use --reg_model_path")
    parser.add_argument("--reg_model_kitti",   type=str, default="",
                        help="pre-trained reg model for kitti")
    parser.add_argument("--reg_model_kitti360", type=str, default="",
                        help="pre-trained reg model for kitti360")
    parser.add_argument("--reg_model_mulran",  type=str, default="",
                        help="pre-trained reg model for mulran")
    args = parser.parse_args()

    MAX_EPOCH_REG = args.reg_epochs
    MAX_EPOCH_LD  = args.ld_epochs

    reg_model_map = {
        "kitti":   args.reg_model_kitti,
        "kitti360": args.reg_model_kitti360,
        "mulran":  args.reg_model_mulran,
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Datasets: {args.datasets}")
    print(f"Reg epochs: {MAX_EPOCH_REG}, LD epochs: {MAX_EPOCH_LD}")
    print("=" * 70)

    from experiments.lcrnet.config_reg import make_cfg as make_reg_cfg
    from experiments.lcrnet.config_ld  import make_cfg as make_ld_cfg

    for ds in args.datasets:
        print(f"\n{'='*70}")
        print(f"  Dataset: {ds.upper()}")
        print(f"{'='*70}")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        reg_out = os.path.join(OUTPUT_ROOT, ds, f"reg_{ts}")
        ld_out  = os.path.join(OUTPUT_ROOT, ds, f"ld_{ts}")

        # ── 第一阶段：注册训练 ──
        provided_reg = reg_model_map.get(ds, "")
        if args.skip_reg and provided_reg and os.path.exists(provided_reg):
            reg_best = provided_reg
            print(f"  [Stage 1] Skipped (using: {reg_best})")
        else:
            print(f"\n[Stage 1] Registration training on {ds} ...")
            cfg_reg = make_reg_cfg()
            cfg_reg.train.batch_size = 1
            cfg_reg.train.num_workers = 4
            reg_best = train_registration(ds, device, cfg_reg, reg_out)
            print(f"  Best reg model: {reg_best}")

        # ── 第二阶段：回环检测训练 ──
        print(f"\n[Stage 2] Loop Detection training on {ds} ...")
        cfg_ld = make_ld_cfg()
        cfg_ld.train.batch_size = 1
        cfg_ld.train.num_workers = 0
        cfg_ld.train.point_limit = 4096
        ld_best = train_loop_detection(ds, device, cfg_ld, reg_best, ld_out)
        print(f"  Best LD model: {ld_best}")

        print(f"\n  [{ds}] DONE")
        print(f"    Reg model -> {reg_best}")
        print(f"    LD  model -> {ld_best}")

    print("\n" + "="*70)
    print("ALL DATASETS TRAINING COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
