_base_ = ['./osdar23_phase2_finetune.py']

# ==========================================================
# [Phase 3 Boost Obstacle]: 效率模式 (0.4m)
# ==========================================================

# 1. 继承 Phase 2 的权重
load_from = 'work_dirs/osdar23_phase2_finetune/latest.pth'

# 2. 使用平衡数据集
data = dict(
    train=dict(
        ann_file='data/osdar23/osdar23_infos_train_balanced.pkl'
    )
)

# 3. 优化器配置
optimizer = dict(type='AdamW', lr=0.00002, weight_decay=0.01)

# 4. 训练周期
runner = dict(max_epochs=6)

# ==========================================================
# [Fix] 强制回滚到 0.4m PointPillars (Efficiency Mode)
# ==========================================================
voxel_size = [0.4, 0.4, 0.2]
point_cloud_range = [-102.4, -102.4, -5.0, 102.4, 102.4, 3.0]
grid_size = [512, 512, 40]

model = dict(
    # 1. 回滚 Voxel Layer
    voxel_layer=dict(
        _delete_=True,
        max_num_points=32,
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        max_voxels=(16000, 40000)
    ),
    # 2. 回滚 Voxel Encoder (PillarFeatureNet)
    voxel_encoder=dict(
        _delete_=True,
        type='PillarFeatureNet',
        in_channels=4,
        feat_channels=[64],
        with_distance=False,
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range
    ),
    # 3. 回滚 Middle Encoder (PointPillarsScatter)
    middle_encoder=dict(
        _delete_=True,
        type='PointPillarsScatter',
        in_channels=64,
        output_shape=[512, 512]
    ),
    # 4. 更新检测头参数
    bbox_head=dict(
        bbox_coder=dict(
            voxel_size=voxel_size[:2],
            out_size_factor=2, # Stride 2
            pc_range=point_cloud_range[:2]
        )
    ),
    # 5. 更新 Train/Test CFG
    train_cfg=dict(
        pts=dict(
            grid_size=grid_size,
            voxel_size=voxel_size,
            out_size_factor=2,
            point_cloud_range=point_cloud_range,
            code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] # 8 weights for 8 channels (no vel)
        )
    ),
    test_cfg=dict(
        pts=dict(
            grid_size=grid_size,
            voxel_size=voxel_size,
            out_size_factor=2,
            point_cloud_range=point_cloud_range[:2],
            pc_range=point_cloud_range[:2]
        )
    )
)
