import pickle
import copy
import os

print("🚧 正在执行线下类平衡重采样 (Offline Class Balancing)...")

with open('data/osdar23/osdar23_infos_train.pkl', 'rb') as f:
    infos = pickle.load(f)

new_infos = []
obstacle_count = 0

for info in infos:
    new_infos.append(info)
    annos = info.get('annos', {})
    labels = annos.get('gt_labels_3d', [])
    
    # 类别 2 是 Obstacle
    if 2 in labels:
        obstacle_count += 1
        # 暴力复制 10 遍，强行拉高障碍物在每个 Epoch 里的出场率
        for _ in range(10):
            new_infos.append(copy.deepcopy(info))

print(f"📊 原始训练集帧数: {len(infos)}")
print(f"🎯 包含障碍物的帧数: {obstacle_count}")
print(f"📈 加料后的训练集帧数: {len(new_infos)}")

with open('data/osdar23/osdar23_infos_train_balanced.pkl', 'wb') as f:
    pickle.dump(new_infos, f)

print("✅ 'osdar23_infos_train_balanced.pkl' 生成完毕！")
