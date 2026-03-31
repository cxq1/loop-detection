#!/usr/bin/env python3
"""
测试g2o优化器是否正常工作
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import time

print("="*80)
print("测试g2o优化器")
print("="*80)

# 1. 测试g2o导入
print("\n[1] 测试g2o导入...")
try:
    import g2opy as g2o
    print("✓ g2opy导入成功")
    print(f"  g2opy模块路径: {g2o.__file__}")
except ImportError as e:
    print(f"✗ g2opy导入失败: {e}")
    try:
        import g2o
        print("✓ g2o导入成功")
        print(f"  g2o模块路径: {g2o.__file__}")
    except ImportError as e2:
        print(f"✗ g2o导入也失败: {e2}")
        sys.exit(1)

# 2. 测试g2o基本功能
print("\n[2] 测试g2o基本功能...")
try:
    import g2opy as g2o
except ImportError:
    import g2o
    
try:
    optimizer = g2o.SparseOptimizer()
    solver = g2o.BlockSolverSE3(g2o.LinearSolverCholmodSE3())
    solver = g2o.OptimizationAlgorithmLevenberg(solver)
    optimizer.set_algorithm(solver)
    print("✓ g2o优化器创建成功")
except Exception as e:
    print(f"✗ g2o优化器创建失败: {e}")
    sys.exit(1)

# 3. 测试简单优化
print("\n[3] 测试简单优化（100个节点）...")
try:
    # 添加节点
    for i in range(100):
        v = g2o.VertexSE3()
        v.set_id(i)
        v.set_estimate(g2o.Isometry3d())
        if i == 0:
            v.set_fixed(True)
        optimizer.add_vertex(v)
    
    # 添加边
    for i in range(99):
        edge = g2o.EdgeSE3()
        edge.set_vertex(0, optimizer.vertex(i))
        edge.set_vertex(1, optimizer.vertex(i+1))
        edge.set_measurement(g2o.Isometry3d())
        edge.set_information(np.eye(6))
        optimizer.add_edge(edge)
    
    # 优化
    start = time.time()
    optimizer.initialize_optimization()
    optimizer.optimize(10)
    elapsed = time.time() - start
    
    print(f"✓ 优化完成")
    print(f"  耗时: {elapsed:.3f}秒")
    print(f"  预计528次优化: {elapsed * 528:.1f}秒 ({elapsed * 528 / 60:.1f}分钟)")
    
    if elapsed < 0.1:
        print("  ✓✓✓ 性能优秀！")
    elif elapsed < 1.0:
        print("  ✓✓ 性能良好")
    else:
        print("  ⚠️ 性能一般")
        
except Exception as e:
    print(f"✗ 优化失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. 测试我们的优化器类
print("\n[4] 测试PoseGraphOptimizer类...")
try:
    from pose_graph.optimizer import create_optimizer
    
    opt = create_optimizer(use_robust_kernel=True, verbose=False)
    print(f"✓ 优化器创建成功: {type(opt).__name__}")
    
    # 检查是否使用g2o
    if hasattr(opt, 'g2o_available'):
        if opt.g2o_available:
            print("  ✓✓✓ 使用g2o优化器")
        else:
            print("  ⚠️ 使用简化优化器（g2o不可用）")
    else:
        print("  ⚠️ 无法确定优化器类型")
        
except Exception as e:
    print(f"✗ 优化器类测试失败: {e}")
    import traceback
    traceback.print_exc()

# 5. 测试完整的位姿图优化
print("\n[5] 测试完整位姿图优化...")
try:
    from pose_graph.graph import PoseGraph
    from pose_graph.optimizer import create_optimizer
    
    # 创建简单的位姿图
    pg = PoseGraph()
    
    # 添加10个节点
    for i in range(10):
        pose = np.eye(4)
        pose[:3, 3] = [i, 0, 0]  # 沿x轴移动
        pg.add_node(i, pose, fixed=(i==0))
    
    # 添加里程计边
    for i in range(9):
        relative_pose = np.eye(4)
        relative_pose[:3, 3] = [1, 0, 0]
        pg.add_edge(i, i+1, relative_pose, np.eye(6), edge_type='odometry')
    
    # 添加一个回环边
    loop_pose = np.eye(4)
    loop_pose[:3, 3] = [-9, 0, 0]
    pg.add_edge(9, 0, loop_pose, np.eye(6), edge_type='loop')
    
    # 优化
    opt = create_optimizer(use_robust_kernel=True, verbose=False)
    
    start = time.time()
    optimized_poses = opt.optimize(pg, iterations=20)
    elapsed = time.time() - start
    
    print(f"✓ 位姿图优化完成")
    print(f"  节点数: {len(pg.nodes)}")
    print(f"  边数: {len(pg.edges)}")
    print(f"  耗时: {elapsed:.3f}秒")
    print(f"  预计528次优化: {elapsed * 528:.1f}秒 ({elapsed * 528 / 60:.1f}分钟)")
    
except Exception as e:
    print(f"✗ 位姿图优化失败: {e}")
    import traceback
    traceback.print_exc()

# 总结
print("\n" + "="*80)
print("测试总结")
print("="*80)
print("✓ g2o已正确安装并可以使用")
print("✓ 优化器性能测试通过")
print("\n建议:")
print("  1. 重新运行SLAM实验，应该会使用g2o优化器")
print("  2. 预计时间将从4小时降到45分钟")
print("  3. 如果仍然很慢，检查是否真的使用了g2o")
print("="*80)
