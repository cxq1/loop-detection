"""诊断wrapper预处理"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "LCR-Net-main"))

print("="*80)
print("诊断Wrapper预处理")
print("="*80)

try:
    from loop_closure.lcrnet_wrapper import LCRNetWrapper
    
    print("\n[1] 创建wrapper...")
    wrapper = LCRNetWrapper(
        model_path="E:/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth",
        device='cpu'
    )
    print("OK")
    
    print("\n[2] 生成测试点云...")
    test_pc = np.random.randn(100, 3).astype(np.float32) * 10
    print(f"点云形状: {test_pc.shape}, dtype: {test_pc.dtype}")
    
    print("\n[3] 测试voxel_downsample...")
    from loop_closure.lcrnet_wrapper import voxel_downsample
    pc_down = voxel_downsample(test_pc, 0.3)
    print(f"OK - 下采样后: {pc_down.shape}")
    
    print("\n[4] 转换为tensor...")
    pc_tensor = torch.from_numpy(pc_down).float()
    lengths = torch.tensor([len(pc_tensor)], dtype=torch.long)
    print(f"OK - pc_tensor: {pc_tensor.shape}, lengths: {lengths}")
    
    print("\n[5] 测试_precompute_data_stack_mode...")
    input_dict = wrapper._precompute_data_stack_mode(
        pc_tensor,
        lengths,
        num_stages=4,
        voxel_size=0.3,
        radius=wrapper.config.backbone.init_radius,
        neighbor_limits=wrapper.config.neighbor_limits
    )
    print(f"OK - keys: {list(input_dict.keys())}")
    print(f"  points列表长度: {len(input_dict['points'])}")
    print(f"  lengths列表长度: {len(input_dict['lengths'])}")
    
    print("\n[6] 测试完整_preprocess_single_pointcloud...")
    data_dict = wrapper._preprocess_single_pointcloud(test_pc)
    print(f"OK - data_dict keys: {list(data_dict.keys())}")
    
    print("\n" + "="*80)
    print("SUCCESS - Wrapper预处理正常!")
    print("="*80)
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
