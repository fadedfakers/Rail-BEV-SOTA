# tools/test.py
import os
import sys
import os.path as osp

# [CRITICAL] 路径修复 & 防崩溃
project_root = osp.join(osp.dirname(osp.abspath(__file__)), '..')
sys.path.insert(0, project_root)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import argparse
import mmcv
import torch
import cv2
import numpy as np
from collections import deque
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.core.bbox import LiDARInstance3DBoxes

# ==============================================================================
# SOTARefinery V7: Soft-Landing & Density Boost
# ==============================================================================
class SOTARefinery:
    def __init__(self, 
                 pc_range=[0, -44.8, -5, 204.8, 44.8, 10], 
                 voxel_size=[0.4, 0.4, 0.2], 
                 bev_size=(224, 512), 
                 obstacle_class_idx=2,
                 debug_mode=False): 
        
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.bev_size = bev_size
        self.target_class_idx = obstacle_class_idx
        self.debug_mode = debug_mode
        self.history_queue = deque(maxlen=4) 
        
        self.stats = {"total": 0, "decayed": 0, "boosted_time": 0, "boosted_dens": 0}
        print(f"🔧 [SOTARefinery V7 - Soft-Landing & Density] initialized.")

    def check_is_safe(self, box, mask):
        x, y, z, dx, dy, dz, rot = box[:7]
        c = np.cos(rot); s = np.sin(rot)
        rot_mat = np.array([[c, -s], [s, c]])
        corners_local = np.array([[dx/2, dy/2], [dx/2, -dy/2], [-dx/2, -dy/2], [-dx/2, dy/2]])
        corners_global = (corners_local @ rot_mat.T) + np.array([x, y])
        points = np.vstack([np.array([x, y]), corners_global])
        
        cols = ((points[:, 0] - self.pc_range[0]) / self.voxel_size[0]).astype(int)
        rows = ((points[:, 1] - self.pc_range[1]) / self.voxel_size[1]).astype(int)
        H, W = self.bev_size
        
        for i in range(len(points)):
            c_idx, r = cols[i], rows[i]
            if 0 <= c_idx < W and 0 <= r < H:
                if mask[r, c_idx] > 0.5: return True
        return False

    def process_frame(self, result_dict):
        if 'boxes_3d' not in result_dict: return result_dict

        pred_boxes = result_dict['boxes_3d'].tensor.cpu().numpy()
        pred_scores = result_dict['scores_3d'].cpu().numpy()
        pred_labels = result_dict['labels_3d'].cpu().numpy()
        
        rail_mask = None
        if 'bev_seg_mask' in result_dict and result_dict['bev_seg_mask'] is not None:
            rail_mask = result_dict['bev_seg_mask'] 
            if rail_mask.shape == (512, 224): rail_mask = rail_mask.T 
            # [策略1] 7x7 中型膨胀 (~1.2m)
            kernel = np.ones((7, 7), np.uint8)
            rail_mask = cv2.dilate(rail_mask.astype(np.uint8), kernel, iterations=1)

        new_scores = pred_scores.copy()
        obs_indices = np.where(pred_labels == self.target_class_idx)[0]

        # --- 策略2: 柔性惩罚 (Soft Penalty) ---
        if rail_mask is not None:
            for i in obs_indices:
                self.stats["total"] += 1
                is_safe = self.check_is_safe(pred_boxes[i], rail_mask)
                if not is_safe:
                    # 关键修改：只降分，不杀头！
                    # x0.2 意味着 0.5 的置信度变成 0.1，依然保留在列表中
                    new_scores[i] *= 0.2 
                    self.stats["decayed"] += 1

        # --- 策略3: 密度聚类加分 (Density Boost) ---
        # 如果一个障碍物周围 3米内有其他障碍物，说明不是噪点
        if len(obs_indices) > 1:
            obs_centers = pred_boxes[obs_indices, :2]
            for idx_in_obs, global_idx in enumerate(obs_indices):
                # 计算到其他所有障碍物的距离
                dists = np.linalg.norm(obs_centers - obs_centers[idx_in_obs], axis=1)
                # 排除自己 (dist=0)
                dists = dists[dists > 0.01]
                
                if len(dists) > 0:
                    min_dist = np.min(dists)
                    if min_dist < 3.0: # 3米内有同伴
                        # 抱团取暖，加分！
                        new_scores[global_idx] += 0.15
                        new_scores[global_idx] = min(new_scores[global_idx], 1.0)
                        self.stats["boosted_dens"] += 1

        # --- 策略4: 时序增强 (Temporal) ---
        if len(self.history_queue) > 0:
            last_boxes = self.history_queue[-1]['boxes']
            if len(last_boxes) > 0:
                for i in obs_indices:
                    # 只增强还有点分数的
                    if new_scores[i] > 0.05:
                        center = pred_boxes[i, :2]
                        dists = np.linalg.norm(last_boxes[:, :2] - center, axis=1)
                        if len(dists) > 0 and np.min(dists) < 2.0:
                            new_scores[i] += 0.3
                            new_scores[i] = min(new_scores[i], 1.0)
                            self.stats["boosted_time"] += 1

        self.history_queue.append({'boxes': pred_boxes, 'scores': new_scores})
        
        if self.stats["total"] > 0 and self.stats["total"] % 2000 == 0:
            print(f"📊 [Refinery V7] Processed: {self.stats['total']} | "
                  f"📉 Decayed: {self.stats['decayed']} | "
                  f"🔥 Time-Boost: {self.stats['boosted_time']} | "
                  f"👯 Dens-Boost: {self.stats['boosted_dens']}")

        device = result_dict['boxes_3d'].device
        result_dict['scores_3d'] = torch.from_numpy(new_scores).to(device)
        return result_dict

# ==============================================================================
# Main
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description='Debug Test Script')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--eval', type=str, nargs='+', help='eval metrics')
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if hasattr(cfg.data.test, 'test_mode'): cfg.data.test.test_mode = True

    print("🔍 [Step 1] Initializing dataset...")
    dataset = build_dataset(cfg.data.test)
    
    print("🛠️ [FIX] Harmonizing GT Coordinates (Origin=0.5, 0.5, 0.5)...")
    for i in range(len(dataset.data_infos)):
        info = dataset.data_infos[i]
        if 'annos' not in info: info['annos'] = {}
        annos = info['annos']
        gt_bboxes = annos.get('gt_bboxes_3d', [])
        if not isinstance(gt_bboxes, np.ndarray): gt_bboxes = np.array(gt_bboxes)
        
        if len(gt_bboxes) > 0:
            if gt_bboxes.shape[1] > 7: gt_bboxes = gt_bboxes[:, :7]
            gt_instance = LiDARInstance3DBoxes(gt_bboxes, box_dim=7, origin=(0.5, 0.5, 0.5))
            annos['gt_bboxes_3d'] = gt_instance
            annos['gt_boxes_upright_depth'] = gt_bboxes
        else:
            annos['gt_num'] = 0
        if 'gt_labels_3d' in annos: annos['class'] = annos['gt_labels_3d']
        else: annos['class'] = np.zeros(0, dtype=int)

    data_loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=1, dist=False, shuffle=False)
    
    print("🔍 [Step 2] Building model & Loading Checkpoint...")
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    print("🔧 [SOTA] Initializing Refinery V7...")
    refinery = SOTARefinery(
        pc_range=[0, -44.8, -5, 204.8, 44.8, 10], 
        voxel_size=[0.4, 0.4, 0.2], 
        bev_size=(224, 512),
        obstacle_class_idx=2
    )
    
    print("🚀 [Step 3] Starting Inference Loop (V7 Mode)...")
    results = []
    prog_bar = mmcv.ProgressBar(len(dataset))
    
    for i, data in enumerate(data_loader):
        with torch.no_grad():
            batch_result = model(return_loss=False, rescale=True, **data)
            result = batch_result[0] if isinstance(batch_result, list) else batch_result
            
            # Refine
            result = refinery.process_frame(result)
            
            # Reconstruct
            if 'boxes_3d' in result:
                boxes = result['boxes_3d']
                scores = result['scores_3d'].cpu()
                labels = result['labels_3d'].cpu()
                
                if hasattr(boxes, 'tensor'):
                    if boxes.tensor.shape[1] > 7:
                        new_tensor = boxes.tensor[:, :7].cpu().clone()
                        result['boxes_3d'] = LiDARInstance3DBoxes(new_tensor, box_dim=7, origin=(0.5, 0.5, 0.5))
                    else:
                        result['boxes_3d'] = boxes.to('cpu')
                elif isinstance(boxes, torch.Tensor):
                    if boxes.shape[1] > 7: boxes = boxes[:, :7]
                    result['boxes_3d'] = LiDARInstance3DBoxes(boxes.cpu(), box_dim=7, origin=(0.5, 0.5, 0.5))

                result['scores_3d'] = scores
                result['labels_3d'] = labels
            
            results.append(result)
        prog_bar.update()

    print("\n✅ [Step 4] Inference done. Starting Evaluation...")
    if args.eval: dataset.evaluate(results, metric=args.eval)

if __name__ == '__main__':
    main()