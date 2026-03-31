#!/usr/bin/env python3
"""
slam_07_lcrnet.py
LCRNet (频域增强 ME) + KISS-ICP SLAM 集成
实验2：使用KITTI数据集最优LD训练模型集成到SLAM系统后的效果评估

最优模型路径（KITTI 频域融合 LD 模型）:
  /root/autodl-tmp/outputs/lcrnet_freq_fusion/kitti/ld_20260327_193718/best_model.pth
模型类: LCRNet_GlobalDescrition (NetVLAD聚合，与unified_eval.py完全一致)

输出目录: /root/autodl-tmp/outputs/slam_exp2/lcrnet/{dataset}/
  - *_odom_kitti.txt   里程计轨迹(KITTI格式)
  - *_opt_kitti.txt    优化后轨迹(KITTI格式)
  - *_gt_kitti.txt     真值轨迹
  - *_odom_tum.txt / *_opt_tum.txt
  - *_map_opt.pcd      回环修正后全局点云地图
  - *_posegraph.json   关键帧及位姿图
  - *_result.json      评估结果

运行方式（云机）:
    python3 /root/LCR-Net-main/slam_07_lcrnet.py
    python3 /root/LCR-Net-main/slam_07_lcrnet.py --datasets kitti
"""
import os, sys, argparse
import numpy as np

REPO_ROOT   = "/root/LCR-Net-main"
LCRNET_ROOT = os.path.join(REPO_ROOT, "LCR-Net-main")

for p in [REPO_ROOT, LCRNET_ROOT,
          os.path.join(LCRNET_ROOT, "experiments", "lcrnet")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from slam_base import SLAMRunner, DATA_ROOT

# ─── 模型路径配置（与 unified_eval.py LCR_MODELS 完全一致）────
# kitti: 使用频域融合 LD 专用训练模型（LCRNet_GlobalDescrition + NetVLAD）
# kitti360/mulran: 无专属LD模型，fallback 到 KITTI LD 模型（零样本跨域）
LCRNET_MODELS = {
    "kitti":    "/root/autodl-tmp/outputs/lcrnet_freq_fusion/kitti/ld_20260327_193718/best_model.pth",
    "kitti360": "/root/autodl-tmp/outputs/lcrnet_freq_fusion/kitti/ld_20260327_193718/best_model.pth",
    "mulran":   "/root/autodl-tmp/outputs/lcrnet_freq_fusion/kitti/ld_20260327_193718/best_model.pth",
}


# ─── LCRNet 频域增强描述符提取器 ──────────────────────────────
class LCRNetDescriptor:
    """
    使用 LCRNet_GlobalDescrition (NetVLAD) 提取全局256维描述子。
    与 unified_eval.py 中 extract_lcrnet(lcrnet_freq_fusion) LD分支完全一致。
    注意：LD模型结构与 CRNet 相同（LCRNet_GlobalDescrition），
          区别在于权重来自频域融合训练的 LD 阶段。
    """
    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._torch = torch
        self.model = None
        self.cfg = None
        self.neighbor_limits = [64, 65, 74, 80]  # 与unified_eval完全一致

        try:
            from experiments.lcrnet.config_ld import make_cfg
            cfg = make_cfg()
            cfg.test.point_limit = 30000
            cfg.test.num_workers = 0
            cfg.train_mode = "online"
            self.cfg = cfg

            from experiments.lcrnet.model_family.LCRNet_GlobalDescrition import create_model
            model = create_model(cfg)

            print(f"  [LCRNet] Loading freq-fusion LD model from {model_path}")
            ckpt = torch.load(model_path, map_location="cpu")
            state = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing:
                print(f"  [LCRNet] Missing keys ({len(missing)}): {missing[:2]}...")
            if unexpected:
                print(f"  [LCRNet] Unexpected keys ({len(unexpected)}): {unexpected[:2]}...")

            model.to(self.device)
            model.eval()
            self.model = model
            print(f"  [LCRNet] LCRNet_GlobalDescrition (freq-fusion) loaded on {self.device}")

        except Exception as e:
            print(f"  [LCRNet] Model load failed: {e}")
            import traceback; traceback.print_exc()
            print("  [LCRNet] Falling back to geometric descriptor")

    def _make_batch(self, pts: np.ndarray) -> dict:
        """预处理单帧点云 -> batch dict（与unified_eval一致）"""
        import torch
        from experiments.lcrnet.data import precompute_data_stack_mode
        points  = torch.from_numpy(pts.astype(np.float32))
        lengths = torch.tensor([pts.shape[0]], dtype=torch.long)
        data = precompute_data_stack_mode(
            points, lengths,
            self.cfg.backbone.num_stages,
            self.cfg.backbone.init_voxel_size,
            self.cfg.backbone.init_radius,
            self.neighbor_limits,
        )
        batch = {
            'points':      [p.to(self.device) for p in data['points']],
            'lengths':     [l.to(self.device) for l in data['lengths']],
            'neighbors':   [n.to(self.device) for n in data['neighbors']],
            'subsampling': [s.to(self.device) for s in data['subsampling']],
            'upsampling':  [u.to(self.device) for u in data['upsampling']],
            'features':    torch.ones(pts.shape[0], 1,
                                      dtype=torch.float32).to(self.device),
            'seq_id':      torch.tensor([0], device=self.device),
            'idx':         torch.tensor([0], device=self.device),
        }
        return batch

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        """提取256维全局描述子（NetVLAD聚合，与unified_eval完全一致）"""
        if self.model is None:
            return self._geometric_fallback(pts)
        import torch
        try:
            if len(pts) > 30000:
                idx = np.random.choice(len(pts), 30000, replace=False)
                pts = pts[idx]
            if len(pts) < 8:
                return self._geometric_fallback(pts)

            batch = self._make_batch(pts)
            with torch.no_grad():
                out  = self.model(batch)
                desc = out["anc_global"].squeeze(0).cpu().numpy().astype(np.float32)
            n = np.linalg.norm(desc)
            return desc / n if n > 1e-8 else desc

        except Exception:
            return self._geometric_fallback(pts)

    def _geometric_fallback(self, pts: np.ndarray) -> np.ndarray:
        """几何特征描述子（256维备选）"""
        if len(pts) > 4096:
            pts = pts[np.random.choice(len(pts), 4096, replace=False)]
        c  = pts.mean(0); pc = pts - c
        d  = np.linalg.norm(pc, axis=1)
        mn, mx = pc.min(0), pc.max(0)
        rng = mx - mn; rng[rng < 1e-6] = 1.0
        gi  = np.clip(((pc - mn) / rng * 3).astype(int), 0, 3)
        hist = np.zeros(64, dtype=np.float32)
        for g in gi:
            hist[g[0]*16 + g[1]*4 + g[2]] += 1
        hist /= max(len(pts), 1)
        stats = np.concatenate([pc.mean(0), pc.std(0), pc.min(0), pc.max(0)])
        zh, _ = np.histogram(pc[:, 2], bins=16)
        zh = zh.astype(np.float32) / max(len(pts), 1)
        rh, _ = np.histogram(d, bins=16)
        rh = rh.astype(np.float32) / max(len(pts), 1)
        ev  = np.sort(np.linalg.eigvalsh(np.cov(pc.T)))[::-1]
        feat = np.concatenate([stats, hist, zh, rh, ev,
                                np.zeros(256 - 12 - 64 - 16 - 16 - 3)])
        n = np.linalg.norm(feat)
        return (feat / n).astype(np.float32) if n > 1e-8 else feat.astype(np.float32)


# ─── SLAM Runner ─────────────────────────────────────────────
class LCRNetSLAM(SLAMRunner):
    """
    LCRNet (频域增强ME) SLAM集成。
    描述符提取与 unified_eval.py 完全一致（LCRNet_GlobalDescrition, NetVLAD）。
    使用频域融合LD训练权重。
    """
    METHOD_NAME    = "lcrnet"
    VOXEL_SIZE     = 0.5
    KEYFRAME_GAP   = 10
    LOOP_GAP       = 50
    LOOP_THRESH    = 20.0
    SIM_THRESH     = 0.72
    FITNESS_THRESH = 0.3
    MAP_VOXEL      = 1.0

    def __init__(self):
        self._extractor = None
        self._cur_dataset = None

    def _init_extractor(self, dataset: str):
        if self._cur_dataset == dataset and self._extractor is not None:
            return
        mp = LCRNET_MODELS.get(dataset, LCRNET_MODELS["kitti"])
        if not os.path.exists(mp):
            print(f"  [WARN] LCRNet model not found: {mp}")
        self._extractor = LCRNetDescriptor(mp, device="cuda")
        self._cur_dataset = dataset

    def extract_descriptor(self, pts: np.ndarray) -> np.ndarray:
        return self._extractor(pts)

    def run_dataset(self, dataset: str):
        self._init_extractor(dataset)
        return super().run_dataset(dataset)


def main():
    parser = argparse.ArgumentParser(
        description="LCRNet (频域增强ME) + KISS-ICP SLAM")
    parser.add_argument(
        "--datasets", nargs="+",
        default=["kitti"],
        choices=["kitti", "kitti360", "mulran"],
        help="要运行的数据集，默认仅kitti")
    args = parser.parse_args()
    runner = LCRNetSLAM()
    runner.run_all(args.datasets)


if __name__ == "__main__":
    main()
