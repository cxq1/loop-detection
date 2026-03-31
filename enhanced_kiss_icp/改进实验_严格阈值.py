#!/usr/bin/env python3
"""
改进版SLAM实验 - 使用更严格的验证阈值

改进点:
1. 提高置信度阈值: 0.15 -> 0.30
2. 降低旋转误差阈值: 45° -> 25°
3. 添加平移误差限制: 50m
4. 增加回环检测间隔: 10 -> 20帧
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from slam_system.enhanced_slam import EnhancedKISSICP
from utils.data_loader import KITTIDataLoader
from utils.metrics import compute_ate, compute_rpe
from utils.visualization import save_trajectory
import numpy as np
import yaml
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # 数据路径
    data_root = Path("E:/KITTI_odometry/dataset")
    sequence = "05"
    
    # 加载数据
    logger.info(f"加载KITTI序列 {sequence}...")
    data_loader = KITTIDataLoader(data_root, sequence)
    
    # 创建SLAM系统 - 使用更严格的阈值
    logger.info("初始化增强版KISS-ICP (严格阈值)...")
    slam = EnhancedKISSICP(
        model_path="outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth",
        loop_detection_interval=20,  # 从10改为20
        min_loop_distance=100,  # 从50改为100
        confidence_threshold=0.30,  # 从0.15提高到0.30
        rotation_threshold=25.0,  # 从45°降到25°
        translation_threshold=50.0,  # 新增：平移误差限制
        enable_loop_closure=True,
        enable_pose_graph_optimization=True
    )
    
    # 处理所有帧
    logger.info("开始处理点云序列...")
    import time
    from tqdm import tqdm
    
    start_time = time.time()
    
    for i, (points, pose_gt) in enumerate(tqdm(data_loader, desc="处理进度")):
        slam.process_frame(points, pose_gt)
    
    end_time = time.time()
    processing_time = (end_time - start_time) / 60.0
    
    # 获取结果
    poses_est = slam.get_poses()
    poses_gt = data_loader.get_ground_truth()
    
    # 计算指标
    logger.info("计算评估指标...")
    ate = compute_ate(poses_gt, poses_est)
    rpe_trans, rpe_rot = compute_rpe(poses_gt, poses_est)
    
    # 统计信息
    stats = slam.get_statistics()
    
    # 保存结果
    output_dir = Path("enhanced_kiss_icp/results/improved_strict")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存轨迹
    save_trajectory(poses_est, output_dir / "trajectory_est.txt")
    save_trajectory(poses_gt, output_dir / "trajectory_gt.txt")
    
    # 保存评估结果
    results = {
        'sequence': sequence,
        'frames': len(poses_est),
        'ate': float(ate),
        'rpe_trans': float(rpe_trans),
        'rpe_rot': float(rpe_rot),
        'loops': stats['loop_closures'],
        'optimizations': stats['optimizations'],
        'time_minutes': processing_time,
        'settings': {
            'loop_detection_interval': 20,
            'min_loop_distance': 100,
            'confidence_threshold': 0.30,
            'rotation_threshold': 25.0,
            'translation_threshold': 50.0
        }
    }
    
    with open(output_dir / "results.yaml", 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    # 打印结果
    print("\n" + "="*80)
    print("改进版实验结果 (严格阈值)")
    print("="*80)
    print(f"ATE: {ate:.3f} m")
    print(f"RPE Trans: {rpe_trans:.3f} m")
    print(f"RPE Rot: {rpe_rot:.3f} deg")
    print(f"回环数: {stats['loop_closures']}")
    print(f"优化次数: {stats['optimizations']}")
    print(f"处理时间: {processing_time:.1f} 分钟")
    print(f"平均速度: {len(poses_est)/processing_time/60:.1f} fps")
    print("="*80)
    print(f"\n结果已保存到: {output_dir.absolute()}")
    print(f"查看结果: type {output_dir / 'results.yaml'}")
    
    # 对比baseline
    baseline_file = Path("enhanced_kiss_icp/results/baseline/results.yaml")
    if baseline_file.exists():
        with open(baseline_file) as f:
            baseline = yaml.safe_load(f)
        
        print("\n" + "="*80)
        print("与Baseline对比")
        print("="*80)
        print(f"ATE: {baseline['ate']:.3f} -> {ate:.3f} ({(ate/baseline['ate']-1)*100:+.1f}%)")
        print(f"RPE Trans: {baseline['rpe_trans']:.3f} -> {rpe_trans:.3f} ({(rpe_trans/baseline['rpe_trans']-1)*100:+.1f}%)")
        print(f"RPE Rot: {baseline['rpe_rot']:.3f} -> {rpe_rot:.3f} ({(rpe_rot/baseline['rpe_rot']-1)*100:+.1f}%)")
        print("="*80)

if __name__ == "__main__":
    main()
