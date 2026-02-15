_base_ = ['./osdar23_phase2_finetune.py']

# ==========================================================
# [Phase 3 High-Res]: 真实域长尾突破 (0.16m 高清)
# ==========================================================

# 1. 继承 Phase 2 的权重
load_from = 'work_dirs/osdar23_phase2_finetune/latest.pth'

# 2. 使用平衡数据集 (Boost Obstacle)
data = dict(
    train=dict(
        ann_file='data/osdar23/osdar23_infos_train_balanced.pkl'
    )
)

# 3. 优化器配置 (保守学习率)
optimizer = dict(type='AdamW', lr=0.00002, weight_decay=0.01)

# 4. 训练周期
runner = dict(max_epochs=6)

# 5. 工作目录
work_dir = 'work_dirs/osdar23_phase3_highres'

# ==========================================================
# [Fix] 显式定义 0.16m Voxel Parameters (High-Res Mode)
# ==========================================================
voxel_size = [0.16, 0.16, 8.0]
out_size_factor = 2
point_cloud_range = [-102.4, -102.4, -5.0, 102.4, 102.4, 3.0]

model = dict(
    voxel_layer=dict(
        _delete_=True,
        max_num_points=10, 
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size, 
        max_voxels=(30000, 40000)
    ),
    voxel_encoder=dict(
        _delete_=True,
        type='PillarFeatureNet',
        in_channels=4,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range
    ),
    bbox_head=dict(
        bbox_coder=dict(
            voxel_size=voxel_size[:2],
            out_size_factor=out_size_factor,
            pc_range=point_cloud_range[:2]
        )
    ),
    train_cfg=dict(
        pts=dict(
            voxel_size=voxel_size,
            out_size_factor=out_size_factor,
            point_cloud_range=point_cloud_range
        )
    ),
    test_cfg=dict(
        pts=dict(
            voxel_size=voxel_size[:2],
            out_size_factor=out_size_factor,
            pc_range=point_cloud_range[:2]
        )
    )
)
