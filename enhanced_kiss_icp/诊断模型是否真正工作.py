"""诊断模型是否真正工作"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "LCR-Net-main"))

print("="*80)
print("诊断LCR-Net模型")
print("="*80)

try:
    from loop_closure.lcrnet_wrapper import LCRNetWrapper
    
    print("\n[1] 创建wrapper...")
    wrapper = LCRNetWrapper(
        model_path="E:/keyan_project/LCR-Net-main/outputs/freq_fusion_doc1_config_20260216_131352/best_model.pth",
        device='cpu'
    )
    print("OK")
    
    print("\n[2] 生成小测试点云...")
    test_pc = np.random.randn(50, 3).astype(np.float32) * 10
    print(f"点云形状: {test_pc.shape}")
    
    print("\n[3] 测试描述子提取（详细模式）...")
    
    # 手动调用预处理
    print("  [3.1] 预处理点云...")
    data_dict = wrapper._preprocess_single_pointcloud(test_pc)
    print(f"  OK - data_dict keys: {list(data_dict.keys())}")
    print(f"  points列表长度: {len(data_dict['points'])}")
    print(f"  lengths列表长度: {len(data_dict['lengths'])}")
    print(f"  neighbors列表长度: {len(data_dict['neighbors'])}")
    
    print("\n  [3.2] 运行模型...")
    with torch.no_grad():
        try:
            vote_dict, feats_list, pos_feats_c, anc_feats_c = wrapper.model.KeypointDetection(data_dict)
            print(f"  OK - KeypointDetection成功")
            print(f"  pos_feats_c shape: {pos_feats_c.shape}")
            
            descriptor = wrapper.model.GlobalDescritionHEAD(pos_feats_c)
            print(f"  OK - GlobalDescritionHEAD成功")
            print(f"  descriptor shape: {descriptor.shape}")
            
            descriptor_np = descriptor.squeeze(0).cpu().numpy().astype(np.float32)
            print(f"  最终描述子shape: {descriptor_np.shape}")
            
            print("\n" + "="*80)
            print("SUCCESS - 模型完全正常工作！")
            print("="*80)
            
        except Exception as e:
            print(f"\n  ERROR in model forward: {e}")
            import traceback
            traceback.print_exc()
            print("\n这就是为什么使用fallback的原因！")
    
except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
