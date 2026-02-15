# Rail-BEV-SOTA 项目验证测试报告 (Test Report)

## 1. 验证概述
本报告总结了对 Rail-BEV-SOTA 项目的安装、数据准备及训练配置的验证过程。我们重点验证了“几何预训练 (Phase 1)”与“真实域长尾突破 (Phase 3)”在不同分辨率（0.4m vs 0.16m）下的配置对齐情况，以确保 Ablation Study 的有效性。

## 2. 验证步骤与结果

### 步骤 1: 数据生成 (Data Generation)
- **执行脚本**: `tools/create_data.py`
- **状态**: ✅ 成功
- **说明**: 
    - 成功修复了 `create_data.py: command not found` 问题。
    - 脚本能够正确解析 SOSDaR24 数据集中的 Poly3D 标注（轨道线），并生成 `sosdar24_infos_train.pkl` 和 `sosdar24_infos_val.pkl`。
    - 解决了 OpenLabel 格式解析中的 tensor 维度不匹配问题。

### 步骤 2: Phase 1 几何预训练 (Geometric Pre-training)
- **测试配置**: 
    - `configs/sosdar_geometry.py` (0.4m Low-Res)
    - `configs/sosdar_geometry_highres.py` (0.16m High-Res)
- **状态**: ✅ 配置验证通过 (Dry Run)
- **说明**: 
    - 成功启动了模型构建和数据加载流程。
    - 验证了 PolyHead (RailHead) 的参数配置与输入点云范围 (Point Cloud Range) 的对齐。
    - 解决了 GaussianFocalLoss 的 target tensor 尺寸匹配问题。

### 步骤 3: Phase 3 真实域微调 (Real-World Fine-tuning)
- **测试配置**: 
    - `configs/osdar23_phase3_boost_obstacle.py` (0.4m Low-Res / Efficiency)
    - `configs/osdar23_phase3_highres.py` (0.16m High-Res / Accuracy)
- **状态**: ✅ 配置验证通过 (Dry Run)
- **说明**: 
    - 确认了 Phase 3 配置文件已显式定义了体素化参数 (`voxel_size`, `out_size_factor`, `point_cloud_range`)，确保与 Phase 1 对应配置严格对齐。
    - Dry Run 成功通过了模型构建阶段（由于未运行完整的 Phase 2 训练，缺少预训练权重导致无法开始实际迭代，这是符合预期的）。

## 3. 核心脚本与文件清单

### ✅ 核心活跃文件 (Active Files)
这些文件是复现论文结果和进行 Ablation Study 的关键，**必须保留**。

**工具脚本 (Tools):**
- `tools/create_data.py`: 数据预处理核心脚本（已更新适配 SOSDaR24）。
- `tools/train.py`: 训练启动脚本。
- `tools/test.py`: 推理测试脚本。
- `data/sosdar_adapter.py`: SOSDaR 数据集适配器（注册 Dataset 和 Pipeline）。
- `data/osdar23_adapter.py`: OSDaR23 数据集适配器。

**配置文件 (Configs - Ablation Study Pairs):**
- **Phase 1 (Geometric Pre-training):**
    - `configs/sosdar_geometry.py`: **0.4m** 几何预训练配置。
    - `configs/sosdar_geometry_highres.py`: **0.16m** 高分辨率几何预训练配置。
- **Phase 3 (Real-World Adaptation):**
    - `configs/osdar23_phase3_boost_obstacle.py`: **0.4m** 效率型配置 (对应 Phase 1 0.4m)。
    - `configs/osdar23_phase3_highres.py`: **0.16m** 精度型配置 (对应 Phase 1 0.16m)。
- **Base Configs:**
    - `configs/osdar23_phase2_finetune.py`: Phase 3 的基础配置。

### ⚠️ 冗余/废弃文件 (Redundant/Obsolete Files)
建议归档或删除，以免混淆。

- `tools/create_data_v4.py`: 旧版数据生成脚本，已被 `create_data.py` 取代。
- `configs/sosdar_geometry_debug.py`: 调试用配置，非正式实验所需。
- `configs/osdar23_phase2.py`: 似乎已被 `osdar23_phase2_finetune.py` 取代。
- `configs/dryrun.py`: 本次验证生成的临时文件，可删除。

## 4. 后续建议
1. **启动 Phase 1 训练**: 既然配置已验证，建议优先开始 Phase 1 的两个分辨率训练，以获取预训练权重。
2. **Phase 2 过渡**: 完成 Phase 1 后，需使用生成的权重运行 Phase 2 (或直接作为 Phase 3 的初始化，视具体策略而定)，从而生成 Phase 3 所需的 `latest.pth`。
3. **监控显存**: 0.16m 高分辨率模式对显存要求较高，如遇 OOM (Out of Memory)，可尝试减小 `samples_per_gpu`。
