# Rail-BEV-SOTA: 高效率与高精度轨道入侵检测系统

本项目实现了一个SOTA (State-of-the-Art) 的鸟瞰图 (BEV) 轨道入侵检测系统。该系统旨在平衡**实时效率** (0.4m 分辨率) 和 **高精度检测** (0.16m 分辨率)，专为长距离铁轨和小障碍物检测优化。

## 🌟 核心生态 (Ablation Study Ready)

为了支持论文中的“效率 vs 精度”对比实验 (Ablation Study Trick 4)，本项目维护了两套独立的配置生态。

### 1. Phase 1: 几何预训练 (Geometry-Aware)
专注于利用 SOSDaR 仿真数据集学习点云的几何特征。

| 分辨率 | 配置文件 | 描述 |
| :--- | :--- | :--- |
| **0.4m (低分辨率)** | `configs/sosdar_geometry.py` | 高效基准。推理速度快，适合实时部署。 |
| **0.16m (高分辨率)** | `configs/sosdar_geometry_highres.py` | 高精度模式。捕捉微小障碍物的细粒度特征。 |

### 2. Phase 3: 长尾突破 (真实域适配)
专注于利用 OSDaR23 真实数据集处理长尾数据分布（如稀有障碍物）。

| 分辨率 | 配置文件 | 描述 |
| :--- | :--- | :--- |
| **0.4m (均衡版)** | `configs/osdar23_phase3_boost_obstacle.py` | **推荐部署版本。** 针对障碍物检测进行了微调，平衡了速度与精度。 |
| **0.16m (高精度)** | `configs/osdar23_phase3_highres.py` | **SOTA 精度版本。** 精度对齐 Rail-PillarNet SOTA。 |

> **注意:** 为了保证 Ablation Study 的公平性，每个分辨率档位内的体素化参数 (`voxel_size`, `out_size_factor`, `point_cloud_range`) 已严格对齐。

---

## 🛠️ 环境安装

本项目运行在 `rail` 虚拟环境中。

```bash
conda activate rail
```

---

## 🚀 使用指南 (分步操作)

### 步骤 0: 数据生成 (Data Generation)

在训练之前，必须生成数据集索引文件 (`.pkl`)。脚本已更新，支持同时处理 SOSDaR24 和 OSDaR23。

```bash
# 为两个数据集生成 info 文件
python tools/create_data.py \
    --osdar-root /root/autodl-tmp/FOD/data \
    --sosdar-root /root/autodl-tmp/FOD/SOSDaR24
```

**输出产物:**
- `data/osdar23/osdar23_infos_train.pkl`
- `data/osdar23/osdar23_infos_val.pkl`
- `/root/autodl-tmp/FOD/SOSDaR24/sosdar24_infos_train.pkl`
- `/root/autodl-tmp/FOD/SOSDaR24/sosdar24_infos_val.pkl`

### 步骤 1: Phase 1 几何预训练 (Geometric Pre-training)

在仿真数据上训练模型以学习轨道几何特征。根据需求选择分辨率：

```bash
# 选项 A: 训练 0.4m 低分辨率模型 (效率优先)
python tools/train.py configs/sosdar_geometry.py --work-dir work_dirs/sosdar_geometry

# 选项 B: 训练 0.16m 高分辨率模型 (精度优先)
python tools/train.py configs/sosdar_geometry_highres.py --work-dir work_dirs/sosdar_geometry_highres
```

### 步骤 2: Phase 3 真实域微调 (Real-world Fine-tuning)

使用 Phase 1 (或 Phase 2) 的权重在真实数据上进行微调。

```bash
# 选项 A: 训练 0.4m 均衡模型 (效率优先)
python tools/train.py configs/osdar23_phase3_boost_obstacle.py \
    --work-dir work_dirs/osdar23_phase3_boost_obstacle \
    --load-from work_dirs/sosdar_geometry/latest.pth  # 可选: 加载 Phase 1 权重

# 选项 B: 训练 0.16m 高精度模型 (精度优先)
python tools/train.py configs/osdar23_phase3_highres.py \
    --work-dir work_dirs/osdar23_phase3_highres \
    --load-from work_dirs/sosdar_geometry_highres/latest.pth # 可选: 加载 Phase 1 权重
```

### 步骤 3: 评估 (Evaluation)

在验证集上评估模型并计算 mAP (mean Average Precision)。

```bash
# 示例: 评估 Phase 3 0.4m 模型
python tools/test.py \
    configs/osdar23_phase3_boost_obstacle.py \
    work_dirs/osdar23_phase3_boost_obstacle/latest.pth \
    --eval bbox
```

### 步骤 4: 可视化 (Visualization)

项目包含专用的 BEV 可视化工具，可自动搜索包含障碍物 (`Obs`) 的帧，并渲染带有轨道对齐的边界框。

```bash
# 可视化 Phase 3 0.4m 模型 (自动搜索障碍物)
python tools/visualize_bev.py \
    --config configs/osdar23_phase3_boost_obstacle.py \
    --checkpoint work_dirs/osdar23_phase3_boost_obstacle/latest.pth
```

---

## 📂 核心文件与脚本

- **`tools/create_data.py`**: **[已更新]** 数据处理核心脚本。负责解析 Poly3D 和生成数据集索引。
- **`tools/train.py`**: 训练主脚本 (包含死锁修复)。
- **`tools/test.py`**: 评估脚本。
- **`data/sosdar_adapter.py`**: SOSDaR 数据集适配器 (注册 `SOSDaRDataset`)。
- **`data/osdar23_adapter.py`**: OSDaR23 数据集适配器 (注册 `OSDaR23Dataset`)。

## ⚠️ 重要提示

1.  **测试报告**: 关于验证过程的详细日志和冗余文件列表，请参阅 `TEST_REPORT.md`。
2.  **Autodl 修复**:
    *   配置文件中 `workers_per_gpu` 设置为 `0`，以防止在 Autodl 实例上发生 DataLoader 死锁。
    *   `tools/train.py` 中已设置 `OMP_NUM_THREADS=1`。
