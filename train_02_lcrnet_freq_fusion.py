#!/usr/bin/env python3
"""
train_02_lcrnet_freq_fusion.py
LCRNet 频域增强版（本文方法）训练脚本
先训注册(registration) -> 再训回环检测(loop_detection)
数据集：KITTI / KITTI360 / MulRan，各 50 轮（比 baseline 多 20 轮）
输出目录：/root/LCR-Net-main/outputs/lcrnet_freq_fusion/
"""
import os, sys, argparse
from datetime import datetime
import torch
import torch.optim as optim
from tqdm import tqdm

REPO_ROOT  = "/root/LCR-Net-main"
LCRNET_DIR = os.path.join(REPO_ROOT, "LCR-Net-main")
for _p in [REPO_ROOT, LCRNET_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

PRETRAINED    = os.path.join(LCRNET_DIR, "weights", "best-model-mixed.tar")
MAX_EPOCH_REG = 50   # 注册任务 50 轮
MAX_EPOCH_LD  = 50   # 回环检测 50 轮
BETA          = 0.1  # 频域融合系数
OUTPUT_ROOT   = os.path.join("/root/autodl-tmp", "outputs", "lcrnet_freq_fusion")
DATASETS = ["kitti", "kitti360", "mulran"]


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


def train_registration(dataset, device, cfg, out_dir):
    from experiments.lcrnet.dataset_loop_closure import train_valid_data_loader
    from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import LCRNet_Matching_V3_Fixed
    from experiments.lcrnet.model_family.LCRNet_Matching import OverallLoss_new

    loader, _, neighbor_limits = train_valid_data_loader(cfg, distributed=False, dataset=dataset)
    cfg.neighbor_limits = neighbor_limits

    model = LCRNet_Matching_V3_Fixed(cfg, beta=BETA).to(device)
    ckpt  = torch.load(PRETRAINED, map_location="cpu")
    state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    print(f"  [reg] loaded pretrained weights (strict=False), freq_fusion modules init from scratch")

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    loss_fn   = OverallLoss_new(cfg).to(device)

    return train_epochs(f"{dataset}-reg-freq", model, optimizer, loader, loss_fn,
                        MAX_EPOCH_REG, out_dir, device, scheduler)


def train_loop_detection(dataset, device, cfg, reg_best_path, out_dir):
    from experiments.lcrnet.model_family.LCRNet_GlobalDescrition import create_model, TripletLoss
    from experiments.lcrnet.adan import Adan

    cfg.train_mode = "online"

    # kitti360/mulran: 用 reg 模型的 KPEncoder backbone 权重初始化 LD 模型，再训练
    # 不能直接 copy reg 模型（结构不同），必须提取 backbone 部分
    if dataset in ('kitti360', 'mulran'):
        print(f'  [ld] {dataset}: init LD model from reg backbone, then train')
        from experiments.lcrnet.dataset_loop_detection import train_valid_data_loader as ld_loader_fn
        try:
            loader, _, neighbor_limits = ld_loader_fn(cfg, distributed=False, dataset=dataset)
            cfg.neighbor_limits = neighbor_limits
        except Exception as e:
            print(f'  [ld] {dataset}: no LD data ({e}), skip LD training, copy reg model')
            import shutil
            os.makedirs(out_dir, exist_ok=True)
            best_path = os.path.join(out_dir, 'best_model.pth')
            shutil.copy2(reg_best_path, best_path)
            return best_path

        model = create_model(cfg).to(device)
        # 从 reg 模型提取 backbone 权重（encoder 部分）初始化 LD 模型
        reg_ckpt = torch.load(reg_best_path, map_location='cpu')
        reg_state = reg_ckpt.get('model', reg_ckpt.get('model_state_dict', reg_ckpt))
        # 只加载 encoder 相关权重（KPConv backbone）
        ld_state  = model.state_dict()
        matched   = {k: v for k, v in reg_state.items()
                     if k in ld_state and ld_state[k].shape == v.shape}
        ld_state.update(matched)
        model.load_state_dict(ld_state, strict=False)
        print(f'  [ld] {dataset}: loaded {len(matched)}/{len(ld_state)} weights from reg backbone')

        optimizer = Adan(model.parameters(), lr=1e-4, weight_decay=1e-6)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        loss_fn   = TripletLoss(margin=0.5).to(device)

        def _ld_loss(out, batch):
            return loss_fn(out)

        return train_epochs(f"{dataset}-ld-freq", model, optimizer, loader, _ld_loss,
                            MAX_EPOCH_LD, out_dir, device, scheduler)

    from experiments.lcrnet.dataset_loop_detection import train_valid_data_loader
    loader, _, neighbor_limits = train_valid_data_loader(cfg, distributed=False, dataset=dataset)
    cfg.neighbor_limits = neighbor_limits

    model = create_model(cfg).to(device)
    ckpt  = torch.load(reg_best_path, map_location='cpu')
    state = ckpt.get('model', ckpt.get('model_state_dict', ckpt))
    model.load_state_dict(state, strict=False)
    print(f'  [ld] loaded freq_fusion reg weights from {reg_best_path}')

    optimizer = Adan(model.parameters(), lr=1e-4, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    loss_fn   = TripletLoss(margin=0.5).to(device)

    def _ld_loss(out, batch):
        return loss_fn(out)

    return train_epochs(f"{dataset}-ld-freq", model, optimizer, loader, _ld_loss,
                        MAX_EPOCH_LD, out_dir, device, scheduler)
    from experiments.lcrnet.dataset_loop_detection import train_valid_data_loader
    loader, _, neighbor_limits = train_valid_data_loader(cfg, distributed=False, dataset=dataset)
    cfg.neighbor_limits = neighbor_limits

    model = create_model(cfg).to(device)
    ckpt  = torch.load(reg_best_path, map_location="cpu")
    state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(state, strict=False)
    print(f"  [ld] loaded freq_fusion reg weights from {reg_best_path}")

    optimizer = Adan(model.parameters(), lr=1e-4, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    loss_fn   = TripletLoss(margin=0.5).to(device)

    def _ld_loss(out, batch):
        return loss_fn(out)

    return train_epochs(f"{dataset}-ld-freq", model, optimizer, loader, _ld_loss,
                        MAX_EPOCH_LD, out_dir, device, scheduler)


def main():
    global MAX_EPOCH_REG, MAX_EPOCH_LD, BETA
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--reg_epochs", type=int, default=MAX_EPOCH_REG)
    parser.add_argument("--ld_epochs",  type=int, default=MAX_EPOCH_LD)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--skip_reg", action="store_true")
    parser.add_argument("--reg_model_kitti",    type=str, default="")
    parser.add_argument("--reg_model_kitti360", type=str, default="")
    parser.add_argument("--reg_model_mulran",   type=str, default="")
    args = parser.parse_args()

    MAX_EPOCH_REG = args.reg_epochs
    MAX_EPOCH_LD  = args.ld_epochs
    BETA          = args.beta

    reg_model_map = {
        "kitti":    args.reg_model_kitti,
        "kitti360": args.reg_model_kitti360,
        "mulran":   args.reg_model_mulran,
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Datasets: {args.datasets}  |  beta={BETA}")
    print(f"Reg epochs: {MAX_EPOCH_REG}, LD epochs: {MAX_EPOCH_LD}")
    print("=" * 70)

    from experiments.lcrnet.config_reg import make_cfg as make_reg_cfg
    from experiments.lcrnet.config_ld  import make_cfg as make_ld_cfg

    for ds in args.datasets:
        print(f"\n{'='*70}")
        print(f"  Dataset: {ds.upper()}  [FREQ FUSION - OUR METHOD]")
        print(f"{'='*70}")

        ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
        reg_out = os.path.join(OUTPUT_ROOT, ds, f"reg_{ts}")
        ld_out  = os.path.join(OUTPUT_ROOT, ds, f"ld_{ts}")

        print(f"\n[Stage 1] Registration training on {ds} (freq_fusion, {MAX_EPOCH_REG} epochs)...")
        provided_reg = reg_model_map.get(ds, "")
        if args.skip_reg and provided_reg and os.path.exists(provided_reg):
            reg_best = provided_reg
            print(f"  [Stage 1] Skipped (using: {reg_best})")
        else:
            cfg_reg = make_reg_cfg()
            cfg_reg.train.batch_size = 1
            cfg_reg.train.num_workers = 4
            reg_best = train_registration(ds, device, cfg_reg, reg_out)
            print(f"  Best reg model: {reg_best}")

        print(f"\n[Stage 2] Loop Detection training on {ds} (freq_fusion, {MAX_EPOCH_LD} epochs)...")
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
    print("ALL DATASETS FREQ FUSION TRAINING COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
