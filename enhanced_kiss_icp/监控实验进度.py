"""监控SLAM实验进度"""
import time
from pathlib import Path
import yaml

output_dir = Path("results/full_experiment")

print("="*80)
print("监控SLAM实验进度")
print("="*80)

while True:
    # 检查结果文件
    results_file = output_dir / "results.yaml"
    trajectory_file = output_dir / "trajectory.npy"
    
    if results_file.exists():
        print("\n✓ 实验完成！")
        with open(results_file, 'r') as f:
            results = yaml.safe_load(f)
        
        print("\n" + "="*80)
        print("最终结果")
        print("="*80)
        print(f"序列: {results['sequence']}")
        print(f"帧数: {results['frames']}")
        print(f"ATE: {results['ate']:.3f} m")
        print(f"RPE Trans: {results['rpe_trans']:.3f} m")
        print(f"RPE Rot: {results['rpe_rot']:.3f} deg")
        print(f"回环数: {results['loops']}")
        print(f"优化次数: {results['optimizations']}")
        print(f"处理时间: {results['time_minutes']:.1f} 分钟")
        print("="*80)
        
        # 与baseline对比
        baseline_file = Path("results/baseline/results.yaml")
        if baseline_file.exists():
            with open(baseline_file, 'r') as f:
                baseline = yaml.safe_load(f)
            
            print("\n与Baseline对比:")
            print(f"  ATE: {baseline['ate']:.3f}m → {results['ate']:.3f}m ({(results['ate']/baseline['ate']-1)*100:+.1f}%)")
            print(f"  RPE Trans: {baseline['rpe_trans']:.3f}m → {results['rpe_trans']:.3f}m ({(results['rpe_trans']/baseline['rpe_trans']-1)*100:+.1f}%)")
            print(f"  RPE Rot: {baseline['rpe_rot']:.3f}° → {results['rpe_rot']:.3f}° ({(results['rpe_rot']/baseline['rpe_rot']-1)*100:+.1f}%)")
        
        break
    
    elif trajectory_file.exists():
        import numpy as np
        traj = np.load(trajectory_file)
        print(f"\r进度: {len(traj)}/2761 帧 ({len(traj)/2761*100:.1f}%)", end='', flush=True)
    else:
        print("\r等待实验开始...", end='', flush=True)
    
    time.sleep(5)
