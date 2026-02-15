import os
import sys
# 把当前目录加入环境变量，解决 ModuleNotFoundError: No module named 'data'
sys.path.insert(0, os.path.abspath('.'))

import argparse
import mmcv
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.utils import import_modules_from_strings
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmcv.runner import load_checkpoint

# 强行触发注册表
import models
import data

def main():
    parser = argparse.ArgumentParser(description='Evaluate Rail-BEV-SOTA Performance')
    parser.add_argument('--config', default='configs/osdar23_phase3_boost_obstacle.py')
    parser.add_argument('--checkpoint', default='work_dirs/osdar23_phase3_boost_obstacle/latest.pth')
    # 补上缺失的 eval_options 参数
    parser.add_argument('--eval-options', nargs='+', action='append', help='custom options')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    
    if cfg.get('custom_imports', None):
        import_modules_from_strings(**cfg['custom_imports'])
    
    # 构建验证集
    dataset = build_dataset(cfg.data.val)
    data_loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=4,
        dist=False, shuffle=False
    )

    # 构建模型并加载权重
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    
    # 防越界兜底
    model.CLASSES = getattr(dataset, 'CLASSES', ['car', 'pedestrian', 'obstacle'])
    model = MMDataParallel(model, device_ids=[0])

    print("\n🚂 正在验证集上进行推理...")
    outputs = single_gpu_test(model, data_loader)
    
    print("\n📊 评估完成！正在生成指标...")
    kwargs = {} if args.eval_options is None else args.eval_options
    eval_kwargs = cfg.get('evaluation', {}).copy()
    for key in ['interval', 'tmpdir', 'start', 'gpu_collect', 'save_best', 'rule']:
        eval_kwargs.pop(key, None)
    eval_kwargs.update(dict(metric='mAP', **kwargs))
    
    # 打印最终性能
    metric_dict = dataset.evaluate(outputs, **eval_kwargs)
    print("\n" + "="*40)
    print("🏆 最终测试结果")
    print("="*40)
    for k, v in metric_dict.items():
        print(f"{k}: {v}")

if __name__ == '__main__':
    main()
