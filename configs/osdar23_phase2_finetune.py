_base_ = ['./sosdar_geometry_highres.py']

custom_imports = dict(imports=['data.osdar23_adapter', 'data.sosdar_adapter'], allow_failed_imports=False)
load_from = 'work_dirs/osdar23_phase2_finetune/latest.pth'

class_names = ['car', 'pedestrian', 'obstacle']
point_cloud_range = [-102.4, -102.4, -5.0, 102.4, 102.4, 3.0]
voxel_size = [0.16, 0.16, 8.0] 
out_size_factor = 2

model = dict(
    type='RailFusionNet',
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
    middle_encoder=dict(
        _delete_=True,
        type='PointPillarsScatter',
        in_channels=64,
        output_shape=[1280, 1280]
    ),
    backbone=dict(
        _delete_=True,
        type='SECOND',
        in_channels=64, 
        out_channels=[64, 128, 256], 
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2], 
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)
    ),
    pts_neck=dict(
        _delete_=True,
        type='SECONDFPN',
        in_channels=[64, 128, 256], 
        upsample_strides=[1, 2, 4], 
        out_channels=[128, 128, 128],
        norm_cfg=dict(type='BN', eps=1e-3, momentum=0.01),
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True
    ),
    neck=dict(
        type='TemporalFusion',
        frames_num=4,           
        fusion_method='cat',    
        in_channels=384,        
        out_channels=384        
    ),
    bbox_head=dict(
        _delete_=True,
        type='RailCenterHead', 
        in_channels=384, 
        tasks=[
            dict(num_class=1, class_names=['car']),
            dict(num_class=1, class_names=['pedestrian']),
            dict(num_class=1, class_names=['obstacle']),
        ],
        common_heads=dict(reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2)),
        share_conv_channel=64,
        bbox_coder=dict(
            type='CenterPointBBoxCoder', code_size=7,
            pc_range=point_cloud_range,
            post_center_range=[-112.4, -112.4, -10.0, 112.4, 112.4, 10.0],
            max_num=500,
            score_threshold=0.01,
            out_size_factor=out_size_factor,
            voxel_size=[0.16, 0.16]
        ),
        loss_cls=dict(type='GaussianFocalLoss', reduction='mean', loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', reduction='mean', loss_weight=2.0), 
        norm_bbox=True
    ),
    train_cfg=dict(
        _delete_=True,
        grid_size=[1280, 1280, 1],
        voxel_size=voxel_size,
        out_size_factor=out_size_factor,
        dense_reg=1,
        gaussian_overlap=0.1,
        max_objs=500,
        min_radius=2,
        point_cloud_range=point_cloud_range,
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] 
    ),
    test_cfg=dict(
        _delete_=True,
        post_center_limit_range=[-112.4, -112.4, -10.0, 112.4, 112.4, 10.0],
        max_per_img=500,
        score_threshold=0.01,
        out_size_factor=out_size_factor,
        voxel_size=[0.16, 0.16],
        nms_type='rotate',
        pre_max_size=1000,
        post_max_size=100,
        nms_thr=0.2
    ),
    rail_head=dict()
)

# [关键修复] 定义用于评估的 test_pipeline
train_pipeline = [
    dict(type='LoadSOSDaRPCD', load_dim=4, use_dim=4),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'])
]

test_pipeline = [
    dict(type='LoadSOSDaRPCD', load_dim=4, use_dim=4),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect3D', keys=['points'])
        ])
]

data = dict(
    samples_per_gpu=1, 
    workers_per_gpu=4, 
    train=dict(
        type='OSDaR23Dataset', data_root='data/osdar23/', ann_file='data/osdar23/osdar23_infos_train.pkl',
        pipeline=train_pipeline, classes=class_names
    ),
    # 把空列表替换成 test_pipeline
    val=dict(type='OSDaR23Dataset', data_root='data/osdar23/', ann_file='data/osdar23/osdar23_infos_val.pkl', pipeline=test_pipeline, classes=class_names, test_mode=True),
    test=dict(type='OSDaR23Dataset', data_root='data/osdar23/', ann_file='data/osdar23/osdar23_infos_val.pkl', pipeline=test_pipeline, classes=class_names, test_mode=True)
)

optimizer = dict(type='AdamW', lr=0.00025, weight_decay=0.01) 
runner = dict(max_epochs=24)
