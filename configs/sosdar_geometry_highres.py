_base_ = ['./sosdar_geometry.py']

# ==========================================================
# [High-Res Strategy] 
# Target: Voxel Size 0.16m (Matches Rail-PillarNet SOTA)
# Fix: Force delete 'common_heads' to remove Velocity
# ==========================================================

# 1. 定义高分辨率体素参数
voxel_size = [0.16, 0.16, 0.2] 
point_cloud_range = [-51.2, -51.2, -5, 51.2, 51.2, 3]
grid_size = [640, 640, 40]

model = dict(
    type='RailFusionNet',
    
    # [核心] 1. 替换体素化层
    voxel_layer=dict(
        _delete_=True, 
        max_num_points=10, 
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        max_voxels=(90000, 120000)
    ),

    # [核心] 2. 替换为 VoxelEncoder
    voxel_encoder=dict(
        _delete_=True,
        type='HardSimpleVFE',
        num_features=4,
    ),

    # [核心] 3. 替换为 SparseEncoder
    middle_encoder=dict(
        _delete_=True,
        type='SparseEncoder',
        in_channels=4,
        sparse_shape=[40, 640, 640], 
        output_channels=128,
        order=('conv', 'norm', 'act'),
        encoder_channels=((16, 16, 32), (32, 32, 64), (64, 64, 128), (128, 128)),
        encoder_paddings=((0, 0, 1), (0, 0, 1), (0, 0, [0, 1, 1]), (0, 0)),
        block_type='basicblock'
    ),

    # [核心] 4. 调整 Backbone
    backbone=dict(
        in_channels=128, 
        _delete_=True,
        type='SECOND',
        out_channels=[64, 128, 256],
        layer_nums=[5, 5, 5],
        layer_strides=[1, 2, 2],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)
    ),

    # [核心] 5. 调整 Neck
    pts_neck=dict(
        in_channels=[64, 128, 256],
        out_channels=[128, 128, 128],
        upsample_strides=[1, 2, 4]
    ),

    # Phase 1 锁定策略
    neck=dict(
        type='TemporalFusion',
        frames_num=1,
        fusion_method='identity'
    ),
    
    # [关键修复] 
    bbox_head=dict(
        # ⚠️ 必须加 _delete_=True，否则会合并 Base 中的 vel，导致维度为 10
        common_heads=dict(
            _delete_=True, 
            reg=(2, 2), 
            height=(1, 2), 
            dim=(3, 2), 
            rot=(2, 2)
            # 彻底移除了 vel
        ),
        bbox_coder=dict(
            pc_range=point_cloud_range[:2],  
            voxel_size=voxel_size[:2],       
            out_size_factor=8,
            code_size=7 
        ),
        loss_cls=dict(loss_weight=0.0),
        loss_bbox=dict(loss_weight=0.0)
    ),
    
    # 同步 Range
    rail_head=dict(
        pc_range=point_cloud_range
    ),

    train_cfg=dict(
        pts=dict(
            grid_size=grid_size,
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
            out_size_factor=8,
            # 确保 code_weights 是 8 维
            code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        )
    ),
    
    test_cfg=dict(
        pts=dict(
            voxel_size=voxel_size[:2],
            pc_range=point_cloud_range[:2],
            out_size_factor=8
        )
    )
)

dataset_type = 'SOSDaRDataset'
data = dict(
    train=dict(type=dataset_type),
    val=dict(type=dataset_type),
    test=dict(type=dataset_type)
)
