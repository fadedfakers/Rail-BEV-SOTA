import argparse
import mmcv
from mmcv import Config
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import sys, os

sys.path.insert(0, os.path.abspath('.'))
import models, data

def plot_box_bev(ax, center, dim, yaw, color, label):
    x, y = center[0], center[1]
    w, l = dim[0], dim[1]
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    # 算好相对于中心的四个角
    corners = np.array([[-l/2, -w/2], [l/2, -w/2], [l/2, w/2], [-l/2, w/2]])
    rotated_corners = np.dot(corners, R.T) + np.array([x, y])
    
    # [核心修复1] 强行把 X 和 Y 换位，让框和竖直的铁轨点云完美贴合！
    plot_corners = np.stack([rotated_corners[:, 1], rotated_corners[:, 0]], axis=-1)
    
    poly = patches.Polygon(plot_corners, fill=False, edgecolor=color, linewidth=2)
    ax.add_patch(poly)
    ax.text(y, x, label, color=color, fontsize=10, fontweight='bold', ha='center', va='center')

def main():
    parser = argparse.ArgumentParser(description='Visualize BEV Detection Results')
    parser.add_argument('--config', help='config file path', default='configs/osdar23_phase3_boost_obstacle.py')
    parser.add_argument('--checkpoint', help='checkpoint file path', default='work_dirs/osdar23_phase3_boost_obstacle/latest.pth')
    args = parser.parse_args()

    print(f"🎨 正在初始化可视化引擎... Config: {args.config}")
    cfg = Config.fromfile(args.config)
    
    # 兼容性修复：如果是 sosdar (Phase 1)，可能没有 val set，用 train set 代替
    if cfg.data.get('val') is None:
        print("⚠️ Warning: No validation set found in config. Using training set for visualization.")
        dataset = build_dataset(cfg.data.train)
    else:
        dataset = build_dataset(cfg.data.val)
        
    data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=1, dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    print(f"📥 Loading Checkpoint: {args.checkpoint}")
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    
    model.CLASSES = getattr(dataset, 'CLASSES', ['car', 'pedestrian', 'obstacle'])
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.eval()

    print("📸 正在全自动搜索包含【障碍物 (Obs)】的高分预测帧...")
    target_outputs = None
    target_points = None
    
    for i, data_batch in enumerate(data_loader):
        with torch.no_grad():
            outputs = model(return_loss=False, rescale=True, **data_batch)
        
        res = outputs[0]
        if isinstance(res, dict) and 'pts_bbox' in res: pred = res['pts_bbox']
        elif isinstance(res, list): pred = res[0]
        else: pred = res
        
        labels = pred['labels_3d'].cpu().numpy()
        scores = pred['scores_3d'].cpu().numpy()
        
        # 找置信度大于 0.1 且 类别是 2 (obstacle) 的帧！
        mask = (scores > 0.1) & (labels == 2)
        if mask.sum() > 0:
            print(f"🎯 找到了！第 {i} 帧包含 {mask.sum()} 个障碍物预测！")
            target_outputs = pred
            target_points = data_batch['points'][0].data[0][0].cpu().numpy()
            break
            
    if target_outputs is None:
        print("❌ 验证集没有找到高分障碍物。")
        return

    scores = target_outputs['scores_3d'].cpu().numpy()
    labels = target_outputs['labels_3d'].cpu().numpy()
    boxes = target_outputs['boxes_3d'].tensor.cpu().numpy()

    fig, ax = plt.subplots(figsize=(12, 24))
    ax.set_facecolor('black')
    
    # [核心修复2] 把前向视野扩大到 250 米，保证远处的障碍物不被截断！
    mask = (target_points[:, 0] > -20) & (target_points[:, 0] < 250) & (target_points[:, 1] > -40) & (target_points[:, 1] < 40)
    pts_filtered = target_points[mask]
    ax.scatter(pts_filtered[:, 1], pts_filtered[:, 0], s=0.1, c='white', alpha=0.5)

    colors = {0: 'red', 1: 'lime', 2: 'yellow'} 
    class_names = ['Car', 'Ped', 'Obs']
    
    print(f"🎯 正在渲染预测框...")
    drawn = 0
    for i in range(len(scores)):
        if scores[i] > 0.1:
            cls_id = labels[i]
            plot_box_bev(ax, boxes[i, :2], boxes[i, 3:5], boxes[i, 6], colors[cls_id], class_names[cls_id])
            drawn += 1
            
    ax.set_xlim(-40, 40)
    ax.set_ylim(-20, 250)
    ax.set_aspect('equal')
    plt.title(f"Rail-BEV-SOTA Prediction (Rendered {drawn} boxes)")
    
    plt.savefig('demo_prediction.png', dpi=300, bbox_inches='tight')
    print("✅ 渲染完成！图片已保存为 'demo_prediction.png'")

if __name__ == '__main__':
    main()
