#!/usr/bin/env python3
"""
SLAM完整对比实验 - 对比所有训练模型
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime

# 添加路径
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main')
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main/experiments/lcrnet')
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main')  # enhanced_kiss_icp在这里

print("="*80)
print("SLAM完整对比实验")
print("="*80)

# 实验配置
EXPERIMENTS = {
    "baseline": {
        "name": "Baseline (无回环检测)",
        "use_loop_closure": False,
        "model_path": None,
        "model_type": "none"
    },
    "kitti_baseline": {
        "name": "KITTI Baseline",
        "use_loop_closure": True,
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main/weights/best-model-mixed.tar",
        "model_type": "baseline"
    },
    "kitti_freq": {
        "name": "KITTI 频域融合",
        "use_loop_closure": True,
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth",
        "model_type": "freq_fusion"
    },
    "kitti360_baseline": {
        "name": "KITTI360 Baseline",
        "use_loop_closure": True,
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/baseline_kitti360_20260220_094947/checkpoint_epoch6.pth",
        "model_type": "baseline"
    },
    "kitti360_freq": {
        "name": "KITTI360 频域融合",
        "use_loop_closure": True,
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_kitti360_20260220_210805/checkpoint_epoch6.pth",
        "model_type": "freq_fusion"
    },
    "mulran_baseline": {
        "name": "MulRan Baseline",
        "use_loop_closure": True,
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/baseline_mulran_fast_20260222_095044/best_model.pth",
        "model_type": "baseline"
    },
    "mulran_freq": {
        "name": "MulRan 频域融合",
        "use_loop_closure": True,
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_mulran_fast_20260222_165605/best_model.pth",
        "model_type": "freq_fusion"
    }
}

# KITTI数据路径
KITTI_ROOT = "/mnt/e/keyan_project/datasets/Kitti"
SEQUENCE = "00"

# 输出目录
OUTPUT_ROOT = "/mnt/e/keyan_project/kiss-icp-main/results"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

def check_model_exists(model_path):
    """检查模型文件是否存在"""
    if model_path is None:
        return False
    return os.path.exists(model_path)

def run_experiment(exp_name, config):
    """运行单个实验"""
    print(f"\n{'='*80}")
    print(f"实验: {config['name']}")
    print(f"{'='*80}")
    
    # 检查模型
    if config['use_loop_closure']:
        if not check_model_exists(config['model_path']):
            print(f"  ✗ 模型文件不存在: {config['model_path']}")
            print(f"  跳过此实验")
            return None
        print(f"  ✓ 模型: {config['model_path']}")
    else:
        print(f"  ✓ 不使用回环检测")
    
    # 创建输出目录
    output_dir = os.path.join(OUTPUT_ROOT, exp_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # 运行SLAM
    print(f"\n  开始运行SLAM...")
    print(f"  数据集: KITTI Sequence {SEQUENCE}")
    print(f"  输出: {output_dir}")
    
    try:
        # 导入SLAM模块
        if config['use_loop_closure']:
            from enhanced_kiss_icp.slam_system.enhanced_slam import EnhancedSLAM
            from enhanced_kiss_icp.loop_closure.lcrnet_wrapper import LCRNetLoopDetector
            
            # 创建回环检测器
            # 根据模型类型选择正确的模型类
            if config['model_type'] == 'freq_fusion':
                from experiments.lcrnet.model_family.LCRNet_Matching_V3_Fixed import LCRNet_Matching_V3_Fixed as ModelClass
            else:
                from experiments.lcrnet.model_family.LCRNet_Matching import LCRNet_Matching as ModelClass
            
            loop_detector = LCRNetLoopDetector(
                model_path=config['model_path'],
                model_class=ModelClass,
                device='cuda'
            )
            
            # 创建SLAM系统
            slam = EnhancedSLAM(
                loop_detector=loop_detector,
                loop_closure_threshold=0.5,
                min_loop_interval=30
            )
        else:
            # 使用原始KISS-ICP (无回环检测)
            from kiss_icp.kiss_icp import KissICP
            slam = KissICP()
        
        # 加载KITTI数据
        from enhanced_kiss_icp.utils.data_loader import load_kitti_sequence
        poses_gt, timestamps, point_clouds = load_kitti_sequence(KITTI_ROOT, SEQUENCE)
        
        print(f"  ✓ 加载数据: {len(point_clouds)}帧")
        
        # 运行SLAM
        estimated_poses = []
        loop_closures = []
        
        from tqdm import tqdm
        for i, pc in enumerate(tqdm(point_clouds, desc="  处理")):
            # 处理当前帧
            if config['use_loop_closure']:
                pose, loop_info = slam.process_frame(pc, i)
                if loop_info is not None:
                    loop_closures.append(loop_info)
            else:
                pose = slam.process_frame(pc)
            
            estimated_poses.append(pose)
        
        estimated_poses = np.array(estimated_poses)
        
        # 计算评估指标
        from enhanced_kiss_icp.utils.metrics import compute_ate, compute_rpe
        
        ate = compute_ate(poses_gt, estimated_poses)
        rpe_trans, rpe_rot = compute_rpe(poses_gt, estimated_poses)
        
        # 保存结果
        results = {
            "experiment": exp_name,
            "name": config['name'],
            "model_path": config['model_path'],
            "use_loop_closure": config['use_loop_closure'],
            "num_frames": len(point_clouds),
            "num_loop_closures": len(loop_closures),
            "metrics": {
                "ATE": float(ate),
                "RPE_trans": float(rpe_trans),
                "RPE_rot": float(rpe_rot)
            },
            "timestamp": datetime.now().isoformat()
        }
        
        # 保存到JSON
        result_file = os.path.join(output_dir, "results.json")
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # 保存轨迹
        np.save(os.path.join(output_dir, "estimated_poses.npy"), estimated_poses)
        np.save(os.path.join(output_dir, "ground_truth.npy"), poses_gt)
        
        print(f"\n  结果:")
        print(f"    ATE: {ate:.3f}m")
        print(f"    RPE平移: {rpe_trans:.3f}m")
        print(f"    RPE旋转: {rpe_rot:.3f}°")
        if config['use_loop_closure']:
            print(f"    回环检测: {len(loop_closures)}次")
        print(f"  ✓ 结果已保存到: {output_dir}")
        
        return results
        
    except Exception as e:
        print(f"  ✗ 实验失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_comparison_report(all_results):
    """生成对比报告"""
    print(f"\n{'='*80}")
    print("对比报告")
    print(f"{'='*80}")
    
    if not all_results:
        print("  没有可用的结果")
        return
    
    print(f"\n实验对比:")
    print(f"  {'实验名称':<30} {'ATE (m)':<12} {'RPE平移 (m)':<15} {'RPE旋转 (°)':<15} {'回环数':<10}")
    print(f"  {'-'*85}")
    
    for result in all_results:
        if result is None:
            continue
        
        name = result['name']
        ate = result['metrics']['ATE']
        rpe_t = result['metrics']['RPE_trans']
        rpe_r = result['metrics']['RPE_rot']
        loops = result['num_loop_closures']
        
        print(f"  {name:<30} {ate:<12.3f} {rpe_t:<15.3f} {rpe_r:<15.3f} {loops:<10}")
    
    # 找出最佳结果
    valid_results = [r for r in all_results if r is not None]
    if valid_results:
        best_ate = min(valid_results, key=lambda x: x['metrics']['ATE'])
        print(f"\n  最佳ATE: {best_ate['name']} ({best_ate['metrics']['ATE']:.3f}m)")
    
    # 保存完整对比
    comparison_file = os.path.join(OUTPUT_ROOT, "comparison_report.json")
    with open(comparison_file, 'w') as f:
        json.dump({
            "experiments": all_results,
            "timestamp": datetime.now().isoformat()
        }, f, indent=2)
    
    print(f"\n  ✓ 完整报告已保存到: {comparison_file}")

def main():
    print(f"\n开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据集: KITTI Sequence {SEQUENCE}")
    print(f"输出目录: {OUTPUT_ROOT}")
    
    # 检查所有模型
    print(f"\n检查模型文件:")
    for exp_name, config in EXPERIMENTS.items():
        if config['use_loop_closure']:
            exists = check_model_exists(config['model_path'])
            status = "✓" if exists else "✗"
            print(f"  {status} {config['name']}: {config['model_path']}")
    
    # 运行所有实验
    all_results = []
    for exp_name, config in EXPERIMENTS.items():
        result = run_experiment(exp_name, config)
        all_results.append(result)
    
    # 生成对比报告
    generate_comparison_report(all_results)
    
    print(f"\n{'='*80}")
    print("所有实验完成！")
    print(f"{'='*80}")
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == '__main__':
    main()
