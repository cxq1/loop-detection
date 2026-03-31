"""测试数据预处理是否正确"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "LCR-Net-main"))

print("="*80)
print("测试LCR-Net数据预处理")
print("="*80)

try:
    print("\n[1] 导入模块...")
    from loop_closure.lcrnet_wrapper import LCRNetWrapper
    print("OK")
    
    print("\n[2] 创建wrapper...")
    wrapper = LCRNetWrapper(
        model_path="E:/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth",
        device='cuda' if __name__ == '__main__' else 'cpu'
    )
    print("OK")
    
    print("\n[3] 生成测试点云...")
    test_pc = np.random.randn(200, 3).astype(np.float32) * 10
    print(f"点云形状: {test_pc.shape}")
    
    print("\n[4] 测试描述子提取...")
    descriptor = wrapper.extract_descriptor(test_pc)
    print(f"描述子形状: {descriptor.shape}")
    print(f"描述子类型: {descriptor.dtype}")
    
    if descriptor.shape[0] == 256:
        print("\n" + "="*80)
        print("SUCCESS - 数据预处理正常工作!")
        print("="*80)
    else:
        print(f"\nWARNING: 描述子维度不对: {descriptor.shape}")
        
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
