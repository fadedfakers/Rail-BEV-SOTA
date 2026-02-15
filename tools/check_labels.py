import argparse
import os
import json
from pathlib import Path
from tqdm import tqdm
from collections import Counter

def check_labels(root_path):
    root_path = os.path.abspath(root_path)
    print(f"🕵️‍♂️ 正在扫描标签 (修正层级版): {root_path}")
    
    json_files = sorted(list(Path(root_path).rglob("*labels.json")))
    type_counter = Counter()
    
    for json_file in tqdm(json_files, desc="Scanning"):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            frames = data.get('openlabel', {}).get('frames', {})
            if not frames: frames = data.get('frames', {})
            
            for fid, frame_data in frames.items():
                objects = frame_data.get('objects', {})
                for obj_id, obj_data in objects.items():
                    # --- 核心修正：直接从 obj_data 获取 type ---
                    raw_type = obj_data.get('type', 'NO_TYPE_IN_ROOT')
                    # 如果根部没有，再试一下 object_data (双保险)
                    if raw_type == 'NO_TYPE_IN_ROOT':
                        raw_type = obj_data.get('object_data', {}).get('type', 'STILL_NO_TYPE')
                    
                    type_counter[raw_type] += 1
        except Exception:
            continue

    print("\n" + "="*40)
    print("📊 原始标签频率统计")
    print("="*40)
    for label, count in type_counter.most_common(50):
        print(f"{label:<25} : {count}")
    print("="*40)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    check_labels(args.root)
