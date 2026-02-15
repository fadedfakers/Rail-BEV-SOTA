# tools/sota_refinery.py

import numpy as np
import torch
import cv2 
from collections import deque

class SOTARefinery:
    def __init__(self, 
                 pc_range=[0, -44.8, -5, 204.8, 44.8, 10], 
                 voxel_size=[0.4, 0.4, 0.2], 
                 bev_size=(224, 512), # H, W
                 obstacle_class_idx=2,
                 debug_mode=False): 
        
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.bev_size = bev_size
        self.target_class_idx = obstacle_class_idx
        self.debug_mode = debug_mode
        self.history_queue = deque(maxlen=4) 
        
        self.stats = {"total": 0, "killed": 0, "boosted": 0}

        print(f"🔧 [SOTARefinery V6 - Wide Safety Zone] initialized.")

    def check_is_safe(self, box, mask):
        """
        检查 Box 是否接触到了安全区 (Mask)
        """
        x, y, z, dx, dy, dz, rot = box[:7]
        c = np.cos(rot); s = np.sin(rot)
        rot_mat = np.array([[c, -s], [s, c]])
        corners_local = np.array([[dx/2, dy/2], [dx/2, -dy/2], [-dx/2, -dy/2], [-dx/2, dy/2]])
        corners_global = (corners_local @ rot_mat.T) + np.array([x, y])
        points = np.vstack([np.array([x, y]), corners_global]) # 中心 + 4角
        
        cols = ((points[:, 0] - self.pc_range[0]) / self.voxel_size[0]).astype(int)
        rows = ((points[:, 1] - self.pc_range[1]) / self.voxel_size[1]).astype(int)
        
        H, W = self.bev_size
        
        # 只要有一个点在 Mask=1 的区域内，就视为安全
        for i in range(len(points)):
            c_idx, r = cols[i], rows[i]
            if 0 <= c_idx < W and 0 <= r < H:
                if mask[r, c_idx] > 0.5:
                    return True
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
            
            # [核心策略] 超大膨胀 (Safety Zone)
            # 9x9 kernel ~ 1.5m buffer
            # 宁可放过一千(背景)，不可错杀一个(障碍物)
            kernel = np.ones((9, 9), np.uint8)
            rail_mask = cv2.dilate(rail_mask.astype(np.uint8), kernel, iterations=1)

        if self.debug_mode: return result_dict

        new_scores = pred_scores.copy()
        
        # --- 策略: 安全区过滤 ---
        if rail_mask is not None:
            for i in range(len(pred_boxes)):
                if pred_labels[i] == self.target_class_idx:
                    self.stats["total"] += 1
                    
                    is_safe = self.check_is_safe(pred_boxes[i], rail_mask)
                    
                    if not is_safe:
                        # 不在安全区，直接杀
                        new_scores[i] *= 0.0
                        self.stats["killed"] += 1
                    # 在安全区，完全保留原分 (不打折)

        # --- 策略: 强力时序增强 ---
        if len(self.history_queue) > 0:
            last_boxes = self.history_queue[-1]['boxes']
            if len(last_boxes) > 0:
                for i in range(len(pred_boxes)):
                    if pred_labels[i] == self.target_class_idx:
                        # 只要还没死透，就给机会
                        if new_scores[i] > 0.0:
                            center = pred_boxes[i, :2]
                            dists = np.linalg.norm(last_boxes[:, :2] - center, axis=1)
                            if len(dists) > 0 and np.min(dists) < 2.0:
                                # 强力回血
                                new_scores[i] += 0.4
                                new_scores[i] = min(new_scores[i], 1.0)
                                self.stats["boosted"] += 1

        self.history_queue.append({'boxes': pred_boxes, 'scores': new_scores})
        
        if self.stats["total"] > 0 and self.stats["total"] % 2000 == 0:
            print(f"📊 [Refinery V6] Processed: {self.stats['total']} | "
                  f"💀 Killed (Off-Zone): {self.stats['killed']} | "
                  f"🔥 Boosted: {self.stats['boosted']}")

        device = result_dict['boxes_3d'].device
        result_dict['scores_3d'] = torch.from_numpy(new_scores).to(device)
        return result_dict