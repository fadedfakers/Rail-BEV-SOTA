
import sys
import os
sys.path.append(os.getcwd())
from mmcv import Config
cfg = Config.fromfile('configs/sosdar_geometry_debug.py')
print(f"Root train_cfg: {cfg.get('train_cfg') is not None}")
print(f"Model train_cfg: {cfg.model.get('train_cfg') is not None}")
