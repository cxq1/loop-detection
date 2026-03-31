"""
完整对比实验
对比三种方法：
1. KISS-ICP (baseline, 无回环检测)
2. KISS-ICP + 原始LCR-Net
3. KISS-ICP + 频域融合LCR-Net (ours)
"""
import sys
import os
import argparse
import numpy as np
import yaml
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.run_kitti_slam import run_kitti_slam
from utils.metrics import compute_detailed_errors

def run_comparison_experiment(sequences, config_dir, output_dir):
    """
    运行完整对比实验
    
    Args:
        sequences: 序列列表 (如 ['05', '06', '07'])
        config_dir: 配置文件目录
        output_dir: 输出目录
    """
    print("=" * 80)
    print("完整对比实验")
    print("=" * 80)
    print(f"测试序列: {sequences}")
    print(f"配置目录: {config_dir}")
    print(f"输出目录: {output_dir}")
    print("=" * 80)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 三种配置
    configs = {
        'baseline': {
            'name': 'KISS-ICP (Baseline)',
            'config_file': 'slam_config_baseline.yaml',
            'description': '纯KISS-ICP，无回环检测'
        },
        'lcrnet': {
            'name': 'KISS-ICP + LCR-Net',
            'config_file': 'slam_config_lcrnet.yaml',
            'description': 'KISS-ICP + 原始LCR-Net回环检测'
        },
        'ours': {
            'name': 'KISS-ICP + Frequency Fusion',
            'config_file': 'slam_config.yaml',
            'description': 'KISS-ICP + 频域融合LCR-Net (我们的方法)'
        }
    }
    
    # 存储所有结果
    all_results = []
    
    # 对每个序列运行三种方法
    for sequence in sequences:
        print("\n" + "=" * 80)
        print(f"测试序列: {sequence}")
        print("=" * 80)
        
        for method_key, method_info in configs.items():
            print(f"\n{'='*80}")
            print(f"方法: {method_info['name']}")
            print(f"描述: {method_info['description']}")
            print(f"{'='*80}")
            
            # 配置文件路径
            config_path = Path(config_dir) / method_info['config_file']
            
            # 输出目录
            method_output_dir = output_dir / f"seq{sequence}" / method_key
            method_output_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                # 运行SLAM
                estimated_poses, stats = run_kitti_slam(
                    sequence, 
                    str(config_path), 
                    str(method_output_dir)
                )
                
                # 记录结果
                result = {
                    'sequence': sequence,
                    'method': method_info['name'],
                    'method_key': method_key,
                    **stats
                }
                
                # 如果有评估结果，加载
                results_file = method_output_dir / f"seq{sequence}_results.yaml"
                if results_file.exists():
                    with open(results_file, 'r') as f:
                        eval_results = yaml.safe_load(f)
                    result.update(eval_results)
                
                all_results.append(result)
                
                print(f"\n✓ {method_info['name']} 完成")
                
            except Exception as e:
                print(f"\n✗ {method_info['name']} 失败: {e}")
                continue
    
    # 生成对比报告
    print("\n" + "=" * 80)
    print("生成对比报告")
    print("=" * 80)
    
    # 转换为DataFrame
    df = pd.DataFrame(all_results)
    
    # 保存CSV
    csv_file = output_dir / "comparison_results.csv"
    df.to_csv(csv_file, index=False)
    print(f"✓ CSV结果已保存: {csv_file}")
    
    # 生成对比表格
    generate_comparison_table(df, output_dir)
    
    # 生成对比图表
    generate_comparison_plots(df, output_dir)
    
    print("\n" + "=" * 80)
    print("对比实验完成！")
    print("=" * 80)

def generate_comparison_table(df, output_dir):
    """生成对比表格"""
    print("\n生成对比表格...")
    
    # 按序列和方法分组
    metrics = ['ate', 'rpe_trans', 'rpe_rot', 'loops', 'avg_time_ms']
    
    # 创建Markdown表格
    md_file = output_dir / "comparison_table.md"
    with open(md_file, 'w') as f:
        f.write("# SLAM方法对比结果\n\n")
        
        for sequence in df['sequence'].unique():
            f.write(f"## 序列 {sequence}\n\n")
            f.write("| 方法 | ATE (m) | RPE Trans (m) | RPE Rot (deg) | 回环数 | 处理时间 (ms) |\n")
            f.write("|------|---------|---------------|---------------|--------|---------------|\n")
            
            seq_df = df[df['sequence'] == sequence]
            for _, row in seq_df.iterrows():
                f.write(f"| {row['method']} | ")
                f.write(f"{row.get('ate', 'N/A'):.3f} | ")
                f.write(f"{row.get('rpe_trans', 'N/A'):.3f} | ")
                f.write(f"{row.get('rpe_rot', 'N/A'):.3f} | ")
                f.write(f"{row.get('loops', 0)} | ")
                f.write(f"{row.get('avg_time_ms', 'N/A'):.2f} |\n")
            
            f.write("\n")
    
    print(f"✓ Markdown表格已保存: {md_file}")
    
    # 创建LaTeX表格
    latex_file = output_dir / "comparison_table.tex"
    with open(latex_file, 'w') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{SLAM方法对比结果}\n")
        f.write("\\begin{tabular}{lcccccc}\n")
        f.write("\\hline\n")
        f.write("序列 & 方法 & ATE (m) & RPE Trans (m) & RPE Rot (deg) & 回环数 & 时间 (ms) \\\\\n")
        f.write("\\hline\n")
        
        for sequence in df['sequence'].unique():
            seq_df = df[df['sequence'] == sequence]
            for idx, row in seq_df.iterrows():
                if idx == seq_df.index[0]:
                    f.write(f"{sequence} & ")
                else:
                    f.write(" & ")
                
                method_short = row['method_key'].upper()
                f.write(f"{method_short} & ")
                f.write(f"{row.get('ate', '-'):.3f} & ")
                f.write(f"{row.get('rpe_trans', '-'):.3f} & ")
                f.write(f"{row.get('rpe_rot', '-'):.3f} & ")
                f.write(f"{row.get('loops', 0)} & ")
                f.write(f"{row.get('avg_time_ms', '-'):.2f} \\\\\n")
            
            f.write("\\hline\n")
        
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"✓ LaTeX表格已保存: {latex_file}")

def generate_comparison_plots(df, output_dir):
    """生成对比图表"""
    print("\n生成对比图表...")
    
    # ATE对比
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    metrics = [
        ('ate', 'ATE (m)', 'Absolute Trajectory Error'),
        ('rpe_trans', 'RPE Trans (m)', 'Relative Pose Error (Translation)'),
        ('rpe_rot', 'RPE Rot (deg)', 'Relative Pose Error (Rotation)')
    ]
    
    for idx, (metric, ylabel, title) in enumerate(metrics):
        ax = axes[idx]
        
        # 按序列分组
        sequences = df['sequence'].unique()
        x = np.arange(len(sequences))
        width = 0.25
        
        methods = df['method'].unique()
        for i, method in enumerate(methods):
            values = []
            for seq in sequences:
                val = df[(df['sequence'] == seq) & (df['method'] == method)][metric].values
                values.append(val[0] if len(val) > 0 else 0)
            
            ax.bar(x + i * width, values, width, label=method)
        
        ax.set_xlabel('Sequence')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x + width)
        ax.set_xticklabels(sequences)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_dir / "comparison_metrics.png", dpi=300, bbox_inches='tight')
    print(f"✓ 对比图表已保存: comparison_metrics.png")
    
    # 改进百分比图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 计算相对于baseline的改进
    baseline_method = 'KISS-ICP (Baseline)'
    ours_method = 'KISS-ICP + Frequency Fusion'
    
    improvements = []
    for seq in df['sequence'].unique():
        baseline_ate = df[(df['sequence'] == seq) & (df['method'] == baseline_method)]['ate'].values
        ours_ate = df[(df['sequence'] == seq) & (df['method'] == ours_method)]['ate'].values
        
        if len(baseline_ate) > 0 and len(ours_ate) > 0:
            improvement = (baseline_ate[0] - ours_ate[0]) / baseline_ate[0] * 100
            improvements.append(improvement)
        else:
            improvements.append(0)
    
    sequences = df['sequence'].unique()
    ax.bar(sequences, improvements, color='green', alpha=0.7)
    ax.set_xlabel('Sequence')
    ax.set_ylabel('ATE Improvement (%)')
    ax.set_title('ATE Improvement vs Baseline')
    ax.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, v in enumerate(improvements):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    fig.savefig(output_dir / "improvement_percentage.png", dpi=300, bbox_inches='tight')
    print(f"✓ 改进百分比图已保存: improvement_percentage.png")

def main():
    parser = argparse.ArgumentParser(description="运行完整对比实验")
    parser.add_argument('--sequences', nargs='+', default=['05', '06', '07'], 
                       help='KITTI序列列表')
    parser.add_argument('--config_dir', type=str, default='config', 
                       help='配置文件目录')
    parser.add_argument('--output', type=str, default='results/comparison', 
                       help='输出目录')
    args = parser.parse_args()
    
    run_comparison_experiment(args.sequences, args.config_dir, args.output)

if __name__ == '__main__':
    main()
