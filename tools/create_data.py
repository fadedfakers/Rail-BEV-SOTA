
import pickle
import os
import json
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

def find_file_by_prefix(file_list, prefix):
    for f in file_list:
        if f.startswith(prefix): return f
    return None

def parse_openlabel_objects(frame_objects, global_type_map):
    """
    frame_objects: 帧内的物体字典 {uuid: data}
    global_type_map: 全局 UUID -> 类别名 映射
    """
    gt_bboxes_3d = []
    gt_labels_3d = []
    gt_polys_3d = [] # Add list for polygons
    
    # 类别映射表 (OSDaR23 原始标签 -> 我们的训练 ID)
    CLASS_MAP = {
        'road_vehicle': 0, 'road vehicle': 0, 'car': 0, 'truck': 0, 'van': 0, 'bus': 0,
        'person': 1, 'pedestrian': 1, 'human': 1, 'bicycle': 1,
        'obstacle': 2, 'train': 2, 'wagons': 2, 'animal': 2, 'buffer_stop': 2, 'buffer stop': 2
    }

    for uuid, obj_data in frame_objects.items():
        # 1. 从全局映射中找类别
        raw_type = global_type_map.get(uuid, "unknown").lower()
        
        # Parse Polygons (Rails)
        if 'rail' in raw_type or 'poly' in raw_type:
            obj_info = obj_data.get('object_data', {})
            poly_list = obj_info.get('poly3d', [])
            if isinstance(poly_list, list):
                for p in poly_list:
                    val = p.get('val', [])
                    if len(val) > 0:
                        # Reshape to Nx3 if flat
                        val_np = np.array(val, dtype=np.float32)
                        if val_np.ndim == 1:
                            val_np = val_np.reshape(-1, 3)
                        gt_polys_3d.append(val_np)
            continue

        label = CLASS_MAP.get(raw_type, -1)
        if label == -1: continue 

        # 2. 提取 Cuboid (3D 框)
        obj_info = obj_data.get('object_data', {})
        cuboid = obj_info.get('cuboid', {})
        
        # 处理可能的列表格式
        if isinstance(cuboid, list):
            if len(cuboid) > 0: cuboid = cuboid[0]
            else: continue
            
        val = cuboid.get('val', None)
        if val is None or len(val) < 10: continue

        try:
            # OpenLabel: [x, y, z, qx, qy, qz, qw, l, w, h]
            x, y, z = float(val[0]), float(val[1]), float(val[2])
            qx, qy, qz, qw = float(val[3]), float(val[4]), float(val[5]), float(val[6])
            l, w, h = float(val[7]), float(val[8]), float(val[9])
            
            # 转换旋转
            rot = R.from_quat([qx, qy, qz, qw])
            yaw = rot.as_euler('zyx')[0]
            
            if l <= 0 or w <= 0 or h <= 0: continue
            
            gt_bboxes_3d.append([x, y, z, l, w, h, yaw])
            gt_labels_3d.append(label)
        except:
            continue

    if not gt_bboxes_3d:
        return np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.int64), gt_polys_3d
    return np.array(gt_bboxes_3d, dtype=np.float32), np.array(gt_labels_3d, dtype=np.int64), gt_polys_3d

def create_osdar_infos(root_path, out_dir):
    print(f"🔄 Processing OSDaR23 data from {root_path}...")
    root_path = os.path.abspath(root_path)
    if not os.path.exists(root_path):
        print(f"❌ OSDaR root path does not exist: {root_path}")
        return

    all_scenes = sorted([d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))])
    
    infos_train, infos_val = [], []
    total_stats = {0: 0, 1: 0, 2: 0}

    for scene_id in tqdm(all_scenes, desc="Processing OSDaR Scenes"):
        scene_dir = os.path.join(root_path, scene_id)
        json_path = os.path.join(scene_dir, f"{scene_id}_labels.json")
        if not os.path.exists(json_path):
            candidates = list(Path(scene_dir).glob("*.json"))
            if not candidates: continue
            json_path = str(candidates[0])

        lidar_dir = os.path.join(scene_dir, "lidar")
        if not os.path.exists(lidar_dir): lidar_dir = os.path.join(scene_dir, "points")
        if not os.path.exists(lidar_dir): continue

        pcd_all = sorted([f for f in os.listdir(lidar_dir) if not f.startswith('.')])
        
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
        except: continue

        # --- 核心改进：提取全局 UUID -> Type 映射 ---
        ol = data.get('openlabel', data)
        global_objs = ol.get('objects', {})
        uuid_to_type = {uuid: info.get('type', 'unknown') for uuid, info in global_objs.items()}
        
        frames = ol.get('frames', {})
        sorted_fids = sorted(frames.keys(), key=lambda x: int(x) if x.isdigit() else x)
        is_train = (hash(scene_id) % 10) < 8 

        for fid in sorted_fids:
            # 查找对应的点云文件
            pcd_f = find_file_by_prefix(pcd_all, f"{int(fid):03d}_") or find_file_by_prefix(pcd_all, f"{fid}_")
            if not pcd_f: continue

            # 解析标注 (传入全局映射表)
            gt_bboxes, gt_labels, gt_polys = parse_openlabel_objects(frames[fid].get('objects', {}), uuid_to_type)
            
            for l in gt_labels: total_stats[l] += 1

            info = {
                'sample_idx': fid,
                'scene_id': scene_id,
                'lidar_path': os.path.relpath(os.path.join(lidar_dir, pcd_f), out_dir),
                'annos': {
                    'gt_bboxes_3d': gt_bboxes,
                    'gt_labels_3d': gt_labels,
                    'gt_poly_3d': gt_polys 
                }
            }
            if is_train: infos_train.append(info)
            else: infos_val.append(info)
    
    print(f"\n✅ OSDaR Processing Complete! Stats:")
    print(f"🚗 Vehicles (Class 0): {total_stats[0]}")
    print(f"🚶 Pedestrians (Class 1): {total_stats[1]}")
    print(f"🚧 Obstacles (Class 2): {total_stats[2]}")
    
    with open(os.path.join(out_dir, 'osdar23_infos_train.pkl'), 'wb') as f:
        pickle.dump(infos_train, f)
    with open(os.path.join(out_dir, 'osdar23_infos_val.pkl'), 'wb') as f:
        pickle.dump(infos_val, f)

def create_sosdar_infos(root_path, out_dir):
    print(f"🔄 Processing SOSDaR24 data from {root_path}...")
    root_path = os.path.abspath(root_path)
    if not os.path.exists(root_path):
        print(f"❌ SOSDaR root path does not exist: {root_path}")
        return

    infos_train = []
    total_stats = {0: 0, 1: 0, 2: 0}

    # Find all subdirectories (scenes)
    # Filter out non-directories and files starting with '.'
    scenes = sorted([d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d)) and not d.startswith('.')])
    
    if not scenes:
        print(f"⚠️  No scenes found in {root_path}. Please check directory structure.")
        return

    for scene_id in tqdm(scenes, desc="Processing SOSDaR Scenes"):
        scene_dir = os.path.join(root_path, scene_id)
        # Find json file: {scene_id}.json or just any .json
        json_candidates = list(Path(scene_dir).glob("*.json"))
        if not json_candidates:
            # Try appending .json to scene_id
            json_path = os.path.join(scene_dir, f"{scene_id}.json")
            if not os.path.exists(json_path): continue
        else:
            json_path = str(json_candidates[0])
            
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
        except Exception as e:
            print(f"⚠️  Failed to load {json_path}: {e}")
            continue

        ol = data.get('openlabel', data)
        global_objs = ol.get('objects', {})
        uuid_to_type = {uuid: info.get('type', 'unknown') for uuid, info in global_objs.items()}
        
        frames = ol.get('frames', {})
        # Sort frames by index (keys are strings "0", "1"...)
        sorted_fids = sorted(frames.keys(), key=lambda x: int(x) if x.isdigit() else x)
        
        for fid in sorted_fids:
            frame_data = frames[fid]
            frame_props = frame_data.get('frame_properties', {})
            streams = frame_props.get('streams', {})
            
            # Try to get pandar64 uri
            lidar_uri = None
            if 'pandar64' in streams:
                lidar_uri = streams['pandar64'].get('stream_properties', {}).get('uri', None)
            
            # If not found, try other keys or generic 'lidar'
            if not lidar_uri:
                for s_key in streams:
                    if 'lidar' in s_key.lower() or 'pandar' in s_key.lower():
                        lidar_uri = streams[s_key].get('stream_properties', {}).get('uri', None)
                        if lidar_uri: break
            
            if not lidar_uri:
                # Fallback: try to construct filename from fid or timestamp if available
                # But uri is best. If missing, skip.
                continue
                
            # Construct full path
            # uri is usually relative to json or scene dir. e.g. "streams/pandar64/..."
            lidar_path_abs = os.path.join(scene_dir, lidar_uri)
            if not os.path.exists(lidar_path_abs):
                # Try relative to root? No, usually relative to scene dir.
                # Maybe uri starts with /?
                if lidar_uri.startswith('/'):
                    lidar_path_abs = lidar_uri
                
                if not os.path.exists(lidar_path_abs):
                    continue

            # Parse annotations
            gt_bboxes, gt_labels, gt_polys = parse_openlabel_objects(frame_data.get('objects', {}), uuid_to_type)
            
            for l in gt_labels: total_stats[l] += 1
            
            info = {
                'sample_idx': fid,
                'scene_id': scene_id,
                'lidar_path': os.path.relpath(lidar_path_abs, out_dir), # Store relative path for portability
                'annos': {
                    'gt_bboxes_3d': gt_bboxes,
                    'gt_labels_3d': gt_labels,
                    'gt_poly_3d': gt_polys # Poly lines if any (rail)
                }
            }
            infos_train.append(info)

    print(f"\n✅ SOSDaR Processing Complete! Stats:")
    print(f"🚗 Vehicles (Class 0): {total_stats[0]}")
    print(f"🚶 Pedestrians (Class 1): {total_stats[1]}")
    print(f"🚧 Obstacles (Class 2): {total_stats[2]}")
    print(f"Total Frames: {len(infos_train)}")

    with open(os.path.join(out_dir, 'sosdar24_infos_train.pkl'), 'wb') as f:
        pickle.dump(infos_train, f)
    # Assuming all SOSDaR is for pre-training (Phase 1), so no val split usually?
    # Or just dump same to val if needed, or empty.
    # User said Phase 1 is Geometric Pre-training. Usually uses all data.
    with open(os.path.join(out_dir, 'sosdar24_infos_val.pkl'), 'wb') as f:
        pickle.dump(infos_train, f) # Use all for val too if needed, or empty list.


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--osdar-root', required=True, help='Path to OSDaR23 dataset root')
    parser.add_argument('--sosdar-root', required=True, help='Path to SOSDaR24 dataset root')
    args = parser.parse_args()
    
    create_osdar_infos(args.osdar_root, args.osdar_root)
    create_sosdar_infos(args.sosdar_root, args.sosdar_root)
