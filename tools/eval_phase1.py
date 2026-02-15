import argparse
import sys
import os
import os.path as osp

# [FIX] Path Fix
project_root = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import mmcv
import torch
import numpy as np
import cv2
from tqdm import tqdm
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.core.bbox import LiDARInstance3DBoxes

def render_rail_bev(polys, pc_range, canvas_size=(640, 640), thickness=3):
    H, W = canvas_size[0], canvas_size[1]
    mask = np.zeros((H, W), dtype=np.uint8)
    x_min, y_min = pc_range[0], pc_range[1]
    x_max, y_max = pc_range[3], pc_range[4]
    
    valid_polys = []
    
    if isinstance(polys, torch.Tensor):
        polys = polys.cpu().numpy()
        
    if isinstance(polys, list):
        for p in polys:
            if isinstance(p, torch.Tensor): p = p.cpu().numpy()
            if isinstance(p, np.ndarray):
                if p.ndim == 2 and p.shape[0] > 1: valid_polys.append(p)
                elif p.ndim == 1 and p.shape[0] > 3: valid_polys.append(p.reshape(-1, 3))
    elif isinstance(polys, np.ndarray):
        if polys.ndim == 3:
            for i in range(polys.shape[0]): valid_polys.append(polys[i])
        elif polys.ndim == 2:
            valid_polys.append(polys)
            
    for poly in valid_polys:
        if len(poly) < 2: continue
        pts_img = []
        for pt in poly:
            nx = (pt[0] - x_min) / (x_max - x_min)
            ny = (pt[1] - y_min) / (y_max - y_min)
            if nx < 0 or nx > 1 or ny < 0 or ny > 1: continue
            px = int(ny * W)
            py = int((1 - nx) * H)
            pts_img.append([px, py])
            
        if len(pts_img) > 1:
            pts_img = np.array(pts_img, dtype=np.int32)
            cv2.polylines(mask, [pts_img], isClosed=False, color=1, thickness=thickness)
    return mask

def main():
    parser = argparse.ArgumentParser(description='Evaluate Phase 1 Geometry')
    parser.add_argument('config', help='config file path')
    parser.add_argument('checkpoint', help='checkpoint file path')
    parser.add_argument('--thickness', type=int, default=5, help='Rasterization thickness')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    if hasattr(cfg.data.test, 'test_mode'): cfg.data.test.test_mode = True 

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=1, dist=False, shuffle=False)
    
    model = build_model(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=[0])
    model.eval()
    
    pc_range = cfg.point_cloud_range
    bev_h, bev_w = cfg.grid_size[0], cfg.grid_size[1] 
    canvas_size = (bev_h, bev_w)
    
    print(f"🚀 [Step 3] Start Evaluation (Thickness={args.thickness})...")
    
    seg_tp, seg_fp, seg_fn = 0, 0, 0
    
    debug_cnt = 0 # [Debug Counter]

    prog_bar = tqdm(total=len(dataset))
    for i, data in enumerate(data_loader):
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)[0]
        
        if isinstance(result, dict) and 'bev_seg_mask' in result:
             pred_polys = result['bev_seg_mask']
        elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict) and 'bev_seg_mask' in result[0]:
             pred_polys = result[0]['bev_seg_mask']
        else:
             pred_polys = None

        # [Debug Probe] 检查前 3 帧
        if debug_cnt < 3:
            print(f"\n🔍 [Debug Frame {i}]")
            if pred_polys is None:
                print("   ❌ Preds: None (Model output missing 'bev_seg_mask')")
            else:
                shape_info = pred_polys.shape if hasattr(pred_polys, 'shape') else f"List len={len(pred_polys)}"
                print(f"   ✅ Preds Found: {shape_info}")
                # 打印第一个点的坐标看看是不是全0或者飞出天际
                if hasattr(pred_polys, 'flatten'):
                    print(f"   First Point: {pred_polys.flatten()[:3]}")

        gt_info = dataset.get_ann_info(i)
        gt_polys = gt_info.get('gt_poly_3d', [])
        if hasattr(gt_polys, 'data'): gt_polys = gt_polys.data 

        if debug_cnt < 3:
             print(f"   ✅ GT Found: {len(gt_polys)} polys")
             debug_cnt += 1

        # 核心逻辑
        mask_pred = render_rail_bev(pred_polys, pc_range, canvas_size, thickness=args.thickness)
        mask_gt = render_rail_bev(gt_polys, pc_range, canvas_size, thickness=args.thickness)
        
        intersection = np.logical_and(mask_pred, mask_gt).sum()
        seg_tp += intersection
        seg_fp += (mask_pred.sum() - intersection)
        seg_fn += (mask_gt.sum() - intersection)
        
        prog_bar.update(1)
        
    prog_bar.close()

    iou = seg_tp / (seg_tp + seg_fp + seg_fn + 1e-6)
    
    print("\n" + "="*50)
    print("📊 PHASE 1 GEOMETRY EVALUATION REPORT")
    print("="*50)
    print(f" Model: {os.path.basename(args.checkpoint)}")
    print(f" Grid Size: {canvas_size}")
    print("-" * 50)
    print(f" ✅ Rail BEV mIoU: {iou * 100:.2f}%")
    print("="*50)

if __name__ == '__main__':
    main()