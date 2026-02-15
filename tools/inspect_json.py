import json
import os
from pathlib import Path

def inspect(root_path):
    json_files = list(Path(root_path).rglob("*labels.json"))
    if not json_files:
        print("❌ 未找到 JSON 文件")
        return

    target = json_files[0]
    print(f"🧐 正在解剖文件: {target.name}")
    
    with open(target, 'r') as f:
        data = json.load(f)
    
    ol = data.get('openlabel', data)
    
    # 1. 检查全局对象定义 (可能是这里)
    global_objs = ol.get('objects', {})
    print("\n[1] 全局 'objects' 字典前两个 Key 内容:")
    for i, (k, v) in enumerate(global_objs.items()):
        if i >= 2: break
        print(f"UUID: {k} -> 内容: {v}")

    # 2. 检查帧内的对象结构
    frames = ol.get('frames', {})
    if frames:
        first_fid = list(frames.keys())[0]
        frame_objs = frames[first_fid].get('objects', {})
        if frame_objs:
            first_uuid = list(frame_objs.keys())[0]
            print(f"\n[2] 帧 {first_fid} 内第一个物体 ({first_uuid}) 的完整结构:")
            print(json.dumps(frame_objs[first_uuid], indent=2))

if __name__ == '__main__':
    inspect('/root/autodl-tmp/FOD/data')
