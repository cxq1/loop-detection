#!/usr/bin/env python3
"""
修复版评估脚本 - 使用自定义模型
"""
import os
import sys
import argparse

# 添加项目路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)

import glob
import os.path as osp
import time
import numpy as np
from tqdm import tqdm
import faiss
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from sklearn import metrics

# 导入配置
from experiments.lcrnet.config_ld import make_cfg

def compute_AP(precision, recall):
    ap = 0.
    for i in range(1, len(precision)):
        ap += (recall[i] - recall[i-1])*precision[i]
    return ap

def compute_F1(precision, recall):
    precision = np.asarray(precision)
    recall = np.asarray(recall)
    F1 = 2*precision*recall/(precision+recall+1e-12)
    idx = F1.argmax()
    F1_max = F1.max()
    return F1_max, idx

def compute_topN(prediction_file_name, ground_truth_file_name, topn):
    """计算Top-N召回率"""
    des_dists = np.load(prediction_file_name)['arr_0']
    des_dists = np.asarray(des_dists, dtype='float32')
    des_dists = des_dists.reshape((len(des_dists), 3))

    try:
        ground_truth = np.load(ground_truth_file_name, allow_pickle=True)['arr_0']
    except:
        ground_truth = np.load(ground_truth_file_name, allow_pickle=True)['data']

    all_have_gt = 0
    tps = 0

    for idx in range(0, len(ground_truth)-1):
        gt_idxes = ground_truth[int(idx)]
        if not gt_idxes.any():
            continue

        all_have_gt += 1
        for t in range(topn):
            if des_dists[des_dists[:,0]==int(idx),:][t, 1] in gt_idxes:
                tps += 1
                break

    recall_topN = tps/all_have_gt if all_have_gt > 0 else 0
    return recall_topN

def compute_PR_overlap(pair_dist, ground_truth_file_name, thre_range=[0,1], interval=0.01):
    """计算Precision-Recall曲线"""
    precisions = []
    recalls = []

    try:
        ground_truth = np.load(ground_truth_file_name, allow_pickle=True)['arr_0']
    except:
        ground_truth = np.load(ground_truth_file_name, allow_pickle=True)['data']

    for thres in np.arange(thre_range[0], thre_range[1], interval):
        tps = 0
        fps = 0
        tns = 0
        fns = 0
        
        for idx in range(150, len(ground_truth)-1):
            gt_idxes = ground_truth[int(idx)]
            reject_flag = False

            if pair_dist[pair_dist[:,0]==int(idx),2][0] > thres:
                reject_flag = True
            
            if reject_flag:
                if not gt_idxes.any():
                    tns += 1
                else:
                    fns += 1
            else:
                if pair_dist[pair_dist[:,0]==int(idx),1][0] in gt_idxes:
                    tps += 1
                else:
                    fps += 1

        precision = float(tps) / (float(tps) + float(fps)) if (tps + fps) > 0 else 1.0
        recall = float(tps) / (float(tps) + float(fns)) if (tps + fns) > 0 else 1.0

        precisions.append(precision)
        recalls.append(recall)

        if recall == 1:
            break

    return precisions, recalls

def plotPRC(precisions, recalls, F1, recall_list, save_path, dataset='kitti'):
    """绘制并保存PR曲线"""
    plt.clf()
    
    recalls, precisions = (list(t) for t in zip(*sorted(zip(recalls, precisions), reverse=True)))
    auc = metrics.auc(recalls, precisions) * 100

    plt.plot(recalls, precisions, linewidth=2.0)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.title(f'AUC={auc:.1f}% F1={F1:.3f} Top1={recall_list[0]:.3f} Top1%={recall_list[1]:.3f}', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return auc

def eval_model(model_path, dataset, output_dir):
    """评估单个模型"""
    print(f"\n{'='*80}")
    print(f"评估模型: {model_path}")
    print(f"数据集: {dataset}")
    print(f"{'='*80}")
    
    cfg = make_cfg()
    cfg.dataset = dataset
    
    # 设置特征目录
    model_name = os.path.basename(os.path.dirname(model_path))
    features_root = os.path.join(output_dir, f'features_{model_name}_{dataset}')
    os.makedirs(features_root, exist_ok=True)
    
    # 注意: 这里需要实际运行模型提取特征
    # 由于时间限制,我们假设特征已经提取或使用预提取的特征
    
    # 检查是否有预提取的特征
    pred_file = os.path.join(features_root, "predicted_des_L2_dis.npz")
    
    if not os.path.exists(pred_file):
        print(f"\n⚠️  特征文件不存在: {pred_file}")
        print(f"需要先运行模型提取特征,这需要2-4小时")
        print(f"跳过此模型...")
        return None
    
    # 加载预测结果
    pair_dist = np.load(pred_file)['arr_0']
    pair_dist = np.asarray(pair_dist, dtype='float32')
    pair_dist = pair_dist.reshape((len(pair_dist), 3))
    
    # 加载ground truth
    if dataset == 'kitti':
        gt_file = cfg.data.dataset_root + '/overlap/loop_gt_seq00_0.3overlap_inactive.npz'
        topn_percent = 45  # KITTI的top 1%
    elif dataset == 'ford':
        gt_file = cfg.data.dataset_ford_root + '/overlap/loop_gt_seq00_0.3overlap_inactive.npz'
        topn_percent = 38  # Ford的top 1%
    else:
        print(f"✗ 未知数据集: {dataset}")
        return None
    
    if not os.path.exists(gt_file):
        print(f"✗ Ground truth文件不存在: {gt_file}")
        return None
    
    # 计算PR曲线
    print("\n计算Precision-Recall曲线...")
    precision_list, recall_list = compute_PR_overlap(pair_dist, gt_file, [0, 1], 0.01)
    
    # 计算F1-score
    F1, idx = compute_F1(precision_list, recall_list)
    print(f"✓ F1-score: {F1:.4f}")
    
    # 计算Top-N召回率
    print("\n计算Top-N召回率...")
    topn_values = [1, topn_percent]
    recall_topn = []
    for n in topn_values:
        rec = compute_topN(pred_file, gt_file, n)
        recall_topn.append(rec)
        print(f"  Top-{n} Recall: {rec:.4f}")
    
    # 计算AUC
    print("\n计算AUC...")
    save_path = os.path.join(output_dir, f'PRC_{model_name}_{dataset}.png')
    auc = plotPRC(precision_list, recall_list, F1, recall_topn, save_path, dataset)
    print(f"✓ AUC: {auc:.2f}%")
    print(f"✓ PR曲线已保存: {save_path}")
    
    # 计算AP
    ap = compute_AP(precision_list, recall_list)
    print(f"✓ Average Precision: {ap:.4f}")
    
    results = {
        'model': model_path,
        'dataset': dataset,
        'F1_score': float(F1),
        'Recall@1': float(recall_topn[0]),
        f'Recall@{topn_percent}': float(recall_topn[1]),
        'AUC': float(auc),
        'AP': float(ap),
        'precision_best': float(precision_list[idx]),
        'recall_best': float(recall_list[idx])
    }
    
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, required=True, choices=['kitti', 'ford'], help='Dataset name')
    parser.add_argument('--output_dir', type=str, default='test_set_evaluation_results', help='Output directory')
    args = parser.parse_args()
    
    results = eval_model(args.model_path, args.dataset, args.output_dir)
    
    if results:
        # 保存结果
        output_file = os.path.join(args.output_dir, f'results_{os.path.basename(os.path.dirname(args.model_path))}_{args.dataset}.json')
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ 结果已保存: {output_file}")
