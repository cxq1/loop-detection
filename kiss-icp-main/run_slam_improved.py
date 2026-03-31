#!/usr/bin/env python3
"""
改进版SLAM对比实验 - 增加难度以产生对比度
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# 添加路径
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main')
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main/experiments/lcrnet')
sys.path.insert(0, '/mnt/e/keyan_project/LCR-Net-main')

print("="*80)
print("改进版SLAM对比实验 - 增加难度以产生对比度")
print("="*80)

# 实验配置
EXPERIMENTS = {
    "kitti_baseline": {
        "name": "KITTI Baseline",
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/LCR-Net-main/weights/best-model-mixed.tar",
    },
    "kitti_freq": {
        "name": "KITTI 频域融合",
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth",
    },
    "kitti360_baseline": {
        "name": "KITTI360 Baseline",
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/baseline_kitti360_20260220_094947/checkpoint_epoch6.pth",
    },
    "kitti360_freq": {
        "name": "KITTI360 频域融合",
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_kitti360_20260220_210805/checkpoint_epoch6.pth",
    },
    "mulran_baseline": {
        "name": "MulRan Baseline",
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/baseline_mulran_fast_20260222_095044/best_model.pth",
    },
    "mulran_freq": {
        "name": "MulRan 频域融合",
        "model_path": "/mnt/e/keyan_project/LCR-Net-main/outputs/freq_fusion_mulran_fast_20260222_165605/best_model.pth",
    }
}

# KITTI数据路径 - 使用Sequence 00（有回环）
KITTI_ROOT = "/mnt/e/keyan_project/datasets/Kitti"
SEQUENCE = "00"  # Seq 00有回环

# 输出目录
OUTPUT_ROOT = "/mnt/e/keyan_project/LCR-Net-main/kiss-icp-main/results_improved"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

def load_kitti_poses(sequence_path):
    """加载KITTI位姿真值"""
    pose_file = os.path.join(KITTI_ROOT, "poses", f"{SEQUENCE}.txt")
    
    poses = []
    with open(pose_file, 'r') as f:
        for line in f:
            values = [float(x) for x in line.strip().split()]
            pose = np.eye(4)
            pose[0:3, :] = np.array(values).reshape(3, 4)
            poses.append(pose)
    return np.array(poses)

def load_kitti_pointcloud(bin_file):
    """加载KITTI点云"""
    points = np.fromfile(bin_file, dtype=np.float32).reshape(-1, 4)
    return points[:, :3]

def evaluate_loop_detection_improved(model_wrapper, point_clouds, poses_gt, 
                                     loop_threshold=20.0,  # 20米
                                     similarity_threshold=0.80):  # 0.80
    """
    改进的回环检测评估 - 增加难度
    """
    print(f"\n  评估回环检测性能（改进版）...")
    print(f"  总帧数: {len(point_clouds)}")
    print(f"  回环阈值: {loop_threshold}m（更严格）")
    print(f"  相似度阈值: {similarity_threshold}（更严格）")
    
    # 提取所有描述子
    print(f"  提取描述子...")
    descriptors = []
    for i, pc in enumerate(tqdm(point_clouds, desc="  提取")):
        desc = model_wrapper.extract_descriptor(pc)
        descriptors.append(desc)
    descriptors = np.array(descriptors)
    
    # 计算真值回环（更严格的阈值）
    print(f"  计算真值回环...")
    true_loops = []
    for i in range(len(poses_gt)):
        for j in range(i + 50, len(poses_gt)):  # 增加到50帧间隔
            dist = np.linalg.norm(poses_gt[i][:3, 3] - poses_gt[j][:3, 3])
            if dist < loop_threshold:
                true_loops.append((i, j, dist))
    
    print(f"  真值回环数: {len(true_loops)}")
    
    # 评估检测性能
    print(f"  评估检测性能...")
    tp = 0  # True Positive
    fn = 0  # False Negative
    
    detected_loops = []
    
    # 对每个真值回环，检查是否能检测到
    for i, j, dist in tqdm(true_loops, desc="  检测"):
        desc_i = descriptors[i]
        desc_j = descriptors[j]
        similarity = np.dot(desc_i, desc_j) / (np.linalg.norm(desc_i) * np.linalg.norm(desc_j))
        
        if similarity > similarity_threshold:
            tp += 1
            detected_loops.append((i, j, similarity))
        else:
            fn += 1
    
    # 评估误检（False Positive）
    print(f"  评估误检...")
    fp = 0
    non_loops_checked = 0
    
    # 随机采样一些非回环对进行检查
    np.random.seed(42)
    num_non_loops_to_check = min(len(true_loops) * 2, 1000)  # 检查2倍数量的非回环
    
    for _ in tqdm(range(num_non_loops_to_check), desc="  误检"):
        i = np.random.randint(0, max(1, len(poses_gt) - 30))
        j = np.random.randint(i + 30, len(poses_gt))
        
        if j >= len(poses_gt):
            continue
            
        dist = np.linalg.norm(poses_gt[i][:3, 3] - poses_gt[j][:3, 3])
        
        # 如果距离大于阈值，这不是真实回环
        if dist > loop_threshold * 2:  # 距离大于2倍阈值
            desc_i = descriptors[i]
            desc_j = descriptors[j]
            similarity = np.dot(desc_i, desc_j) / (np.linalg.norm(desc_i) * np.linalg.norm(desc_j))
            
            non_loops_checked += 1
            if similarity > similarity_threshold:
                fp += 1  # 误检
    
    # 计算指标
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    results = {
        "total_frames": len(point_clouds),
        "true_loops": len(true_loops),
        "detected_loops": tp,
        "missed_loops": fn,
        "false_positives": fp,
        "non_loops_checked": non_loops_checked,
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "similarity_threshold": similarity_threshold,
        "loop_distance_threshold": loop_threshold
    }
    
    return results

def run_experiment(exp_name, config):
    """运行单个实验"""
    print(f"\n{'='*80}")
    print(f"实验: {config['name']}")
    print(f"{'='*80}")
    
    if not os.path.exists(config['model_path']):
        print(f"  ✗ 模型文件不存在")
        return None
    
    print(f"  ✓ 模型: {config['model_path']}")
    
    output_dir = os.path.join(OUTPUT_ROOT, exp_name)
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 加载模型
        print(f"\n  加载模型...")
        from enhanced_kiss_icp.loop_closure.lcrnet_wrapper import LCRNetWrapper
        
        model_wrapper = LCRNetWrapper(
            model_path=config['model_path'],
            device='cuda'
        )
        print(f"  ✓ 模型加载成功")
        
        # 加载KITTI数据
        print(f"\n  加载KITTI Sequence {SEQUENCE}数据...")
        sequence_path = os.path.join(KITTI_ROOT, "sequences", SEQUENCE)
        velodyne_path = os.path.join(sequence_path, "velodyne")
        
        # 加载位姿
        poses_gt = load_kitti_poses(sequence_path)
        
        # 加载点云
        max_frames = 500
        bin_files = sorted([f for f in os.listdir(velodyne_path) if f.endswith('.bin')])[:max_frames]
        
        point_clouds = []
        for bin_file in tqdm(bin_files, desc="  加载点云"):
            pc = load_kitti_pointcloud(os.path.join(velodyne_path, bin_file))
            point_clouds.append(pc)
        
        poses_gt = poses_gt[:len(point_clouds)]
        
        print(f"  ✓ 加载数据: {len(point_clouds)}帧")
        
        # 评估回环检测（改进版）
        results = evaluate_loop_detection_improved(model_wrapper, point_clouds, poses_gt)
        
        # 添加元数据
        results.update({
            "experiment": exp_name,
            "name": config['name'],
            "model_path": config['model_path'],
            "sequence": SEQUENCE,
            "timestamp": datetime.now().isoformat()
        })
        
        # 保存结果
        result_file = os.path.join(output_dir, "results.json")
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n  结果:")
        print(f"    真值回环: {results['true_loops']}")
        print(f"    检测到: {results['detected_loops']}")
        print(f"    漏检: {results['missed_loops']}")
        print(f"    误检: {results['false_positives']}")
        print(f"    Precision: {results['precision']:.3f}")
        print(f"    Recall: {results['recall']:.3f}")
        print(f"    F1-Score: {results['f1_score']:.3f}")
        print(f"  ✓ 结果已保存")
        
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
    print(f"  {'实验名称':<30} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'检测/真值':<15}")
    print(f"  {'-'*85}")
    
    for result in all_results:
        if result is None:
            continue
        
        name = result['name']
        precision = result['precision']
        recall = result['recall']
        f1 = result['f1_score']
        detected = result['detected_loops']
        true_loops = result['true_loops']
        
        print(f"  {name:<30} {precision:<12.3f} {recall:<12.3f} {f1:<12.3f} {detected}/{true_loops}")
    
    # 找出最佳结果
    valid_results = [r for r in all_results if r is not None]
    if valid_results:
        best_f1 = max(valid_results, key=lambda x: x['f1_score'])
        print(f"\n  最佳F1-Score: {best_f1['name']} ({best_f1['f1_score']:.3f})")
    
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
    print(f"参数设置: 相似度阈值0.80，回环阈值20m，间隔50帧")
    print(f"输出目录: {OUTPUT_ROOT}")
    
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
