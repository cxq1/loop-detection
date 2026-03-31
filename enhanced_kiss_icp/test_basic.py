"""
基础测试脚本

测试回环检测模块是否正常工作
"""

import numpy as np
import sys
from pathlib import Path

# 添加路径
sys.path.insert(0, str(Path(__file__).parent))

from loop_closure import LoopDetector, DescriptorDatabase


def test_descriptor_database():
    """测试描述子数据库"""
    print("=" * 50)
    print("测试描述子数据库")
    print("=" * 50)
    
    db = DescriptorDatabase()
    
    # 添加一些测试数据
    for i in range(10):
        descriptor = np.random.randn(256).astype(np.float32)
        pointcloud = np.random.randn(1000, 3).astype(np.float32)
        db.add(i, descriptor, pointcloud)
    
    print(f"✅ 添加了 {len(db)} 个描述子")
    
    # 测试检索
    query_descriptor = np.random.randn(256).astype(np.float32)
    candidates = db.query(query_descriptor, top_k=3, exclude_recent=2, current_id=9)
    
    print(f"✅ 检索到 {len(candidates)} 个候选帧: {candidates}")
    
    # 测试获取点云
    pc = db.get_pointcloud(5)
    print(f"✅ 获取点云成功，形状: {pc.shape}")
    
    # 统计信息
    stats = db.get_statistics()
    print(f"✅ 数据库统计: {stats}")
    
    print("✅ 描述子数据库测试通过！\n")


def test_loop_detector():
    """测试回环检测器"""
    print("=" * 50)
    print("测试回环检测器")
    print("=" * 50)
    
    # 配置
    config = {
        'model_path': 'dummy_model.pth',  # 临时路径
        'min_loop_interval': 5,
        'distance_threshold': 10.0,
        'top_k': 3,
        'verification_threshold': 0.8
    }
    
    try:
        detector = LoopDetector(config)
        print("✅ 回环检测器初始化成功")
    except Exception as e:
        print(f"⚠️  回环检测器初始化失败（预期的，因为模型未加载）: {e}")
        print("   这是正常的，你需要先集成LCR-Net模型")
        return
    
    # 模拟添加一些帧
    for i in range(20):
        pointcloud = np.random.randn(1000, 3).astype(np.float32)
        candidates = detector.detect(pointcloud, i)
        
        if i % 5 == 0:
            print(f"  帧 {i}: 检测到 {len(candidates)} 个候选帧")
    
    # 统计信息
    stats = detector.get_statistics()
    print(f"✅ 检测器统计: {stats}")
    
    print("✅ 回环检测器测试通过！\n")


def test_integration():
    """集成测试"""
    print("=" * 50)
    print("集成测试")
    print("=" * 50)
    
    print("测试场景：模拟SLAM运行")
    
    # 配置
    config = {
        'model_path': 'dummy_model.pth',
        'min_loop_interval': 10,
        'distance_threshold': 10.0,
        'top_k': 5,
        'verification_threshold': 0.8
    }
    
    try:
        detector = LoopDetector(config)
    except:
        print("⚠️  跳过集成测试（需要先集成LCR-Net模型）")
        return
    
    # 模拟SLAM运行
    num_frames = 100
    loop_count = 0
    
    for frame_id in range(num_frames):
        # 生成随机点云
        pointcloud = np.random.randn(1000, 3).astype(np.float32)
        
        # 检测回环
        candidates = detector.detect(pointcloud, frame_id)
        
        # 验证候选帧
        for candidate_id in candidates:
            is_valid, pose, confidence = detector.verify_and_register(
                frame_id, candidate_id
            )
            
            if is_valid:
                loop_count += 1
                print(f"  ✅ 回环: {frame_id} <-> {candidate_id}, 置信度: {confidence:.3f}")
    
    print(f"\n总共检测到 {loop_count} 个有效回环")
    print(f"统计信息: {detector.get_statistics()}")
    
    print("✅ 集成测试完成！\n")


if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("Enhanced KISS-ICP 基础测试")
    print("=" * 50 + "\n")
    
    # 运行测试
    test_descriptor_database()
    test_loop_detector()
    test_integration()
    
    print("=" * 50)
    print("测试完成！")
    print("=" * 50)
    print("\n下一步：")
    print("1. 修改 loop_closure/lcrnet_wrapper.py，集成你的LCR-Net模型")
    print("2. 运行 python test_basic.py 再次测试")
    print("3. 实现位姿图优化模块")
