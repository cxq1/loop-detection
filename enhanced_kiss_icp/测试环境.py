"""
测试SLAM环境是否正确配置
"""

import sys
from pathlib import Path

print("=" * 80)
print("SLAM环境测试")
print("=" * 80)
print()

# 测试1: Python版本
print("[1/8] 检查Python版本...")
print(f"  Python版本: {sys.version}")
if sys.version_info < (3, 8):
    print("  ✗ Python版本过低，需要3.8+")
    sys.exit(1)
else:
    print("  ✓ Python版本正常")
print()

# 测试2: 基础依赖
print("[2/8] 检查基础依赖...")
required_packages = {
    'numpy': 'NumPy',
    'scipy': 'SciPy',
    'torch': 'PyTorch',
    'yaml': 'PyYAML',
    'tqdm': 'tqdm',
    'matplotlib': 'Matplotlib',
    'pandas': 'Pandas'
}

missing_packages = []
for package, name in required_packages.items():
    try:
        __import__(package)
        print(f"  ✓ {name}")
    except ImportError:
        print(f"  ✗ {name} 未安装")
        missing_packages.append(name)

if missing_packages:
    print(f"\n  缺少依赖: {', '.join(missing_packages)}")
    print(f"  安装命令: pip install {' '.join(missing_packages.lower())}")
else:
    print("  ✓ 所有基础依赖已安装")
print()

# 测试3: Open3D
print("[3/8] 检查Open3D...")
try:
    import open3d as o3d
    print(f"  ✓ Open3D {o3d.__version__}")
except ImportError:
    print("  ✗ Open3D未安装")
    print("  安装命令: pip install open3d")
print()

# 测试4: KISS-ICP
print("[4/8] 检查KISS-ICP...")
try:
    import kiss_icp
    print(f"  ✓ KISS-ICP已安装")
except ImportError:
    print("  ✗ KISS-ICP未安装")
    print("  安装命令: pip install kiss-icp")
print()

# 测试5: g2o (可选)
print("[5/8] 检查g2o (可选)...")
try:
    import g2o
    print(f"  ✓ g2o已安装")
except ImportError:
    print("  ⚠ g2o未安装 (可选，用于位姿图优化)")
    print("  安装命令: pip install g2opy")
print()

# 测试6: 模型文件
print("[6/8] 检查模型文件...")
model_path = Path("../outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth")
if model_path.exists():
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"  ✓ 模型文件存在 ({size_mb:.1f} MB)")
    print(f"  路径: {model_path.absolute()}")
else:
    print(f"  ✗ 模型文件不存在")
    print(f"  预期路径: {model_path.absolute()}")
print()

# 测试7: KITTI数据集
print("[7/8] 检查KITTI数据集...")
kitti_root = Path("/mnt/e/keyan_project/datasets/Kitti")
if not kitti_root.exists():
    # Windows路径
    kitti_root = Path("E:/keyan_project/datasets/Kitti")

if kitti_root.exists():
    seq05 = kitti_root / "sequences" / "05"
    poses05 = kitti_root / "poses" / "05.txt"
    
    if seq05.exists() and poses05.exists():
        velodyne_files = list((seq05 / "velodyne").glob("*.bin"))
        print(f"  ✓ KITTI数据集存在")
        print(f"  序列05: {len(velodyne_files)} 帧")
    else:
        print(f"  ⚠ KITTI数据集不完整")
else:
    print(f"  ✗ KITTI数据集不存在")
    print(f"  预期路径: {kitti_root}")
print()

# 测试8: 模块导入
print("[8/8] 测试模块导入...")
try:
    sys.path.insert(0, str(Path(__file__).parent))
    
    from utils.data_loader import load_kitti_sequence
    print("  ✓ data_loader")
    
    from utils.metrics import compute_ate
    print("  ✓ metrics")
    
    from utils.visualization import plot_trajectories
    print("  ✓ visualization")
    
    from loop_closure.lcrnet_wrapper import LCRNetWrapper
    print("  ✓ lcrnet_wrapper")
    
    from loop_closure.detector import LoopDetector
    print("  ✓ detector")
    
    from pose_graph.optimizer import create_optimizer
    print("  ✓ optimizer")
    
    from slam_system.enhanced_slam import EnhancedKissICP
    print("  ✓ enhanced_slam")
    
    print("  ✓ 所有模块导入成功")
    
except Exception as e:
    print(f"  ✗ 模块导入失败: {e}")
    import traceback
    traceback.print_exc()

print()
print("=" * 80)
print("环境测试完成")
print("=" * 80)
print()

# 总结
print("总结:")
if not missing_packages:
    print("  ✓ 所有必需依赖已安装")
    print("  ✓ 可以运行SLAM实验")
    print()
    print("下一步:")
    print("  1. 运行单序列测试:")
    print("     python experiments/run_kitti_slam.py --sequence 05 --config config/slam_config.yaml --output results/seq05")
    print()
    print("  2. 或使用批处理脚本:")
    print("     运行SLAM实验.bat")
else:
    print("  ✗ 缺少必需依赖，请先安装")
    print(f"  pip install {' '.join(missing_packages.lower())}")
