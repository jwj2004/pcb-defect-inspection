# 项目4：PCB 智能视觉质检与缺陷分析系统

面向 PCB 外观缺陷检测与质量复核：基于 Mask R-CNN 对短路、开路、缺孔、毛刺、杂铜及鼠咬六类缺陷做定位与实例分割，结合模板配准与面积统计完成 OK/NG 与缺陷分级。

> 对应简历「项目4：PCB 智能视觉质检与缺陷分析系统（2025.04—2025.08）」  
> 本目录为 `PCB_dect` 的联接；权重：`outputs/checkpoints/maskrcnn_pcb_best.pth`。

面向 SMT 产线 PCB-AOI 自动质检：对 **短路 / 开路 / 缺孔 / 毛刺 / 杂铜 / 鼠咬** 完成定位与像素级分割，统计缺陷面积并输出 OK/NG，打通「上传 → 预处理配准 → 推理 → 判定 → 入库 → 预览/报表」全链路。

> 数据集：`VOCdevkit/VOC2007`（PKU-Market-PCB，693 张）。原生 VOC 仅有检测框，训练阶段在框内生成椭圆伪掩码以监督 Mask 分支。

## 技术栈

Python · PyTorch · Mask R-CNN（ResNet50-FPN）· OpenCV · FastAPI · MySQL/SQLite · Docker

## 目录结构

```
PCB_dect/
├── VOCdevkit/              # 数据集
├── configs/config.py       # 类别、阈值、路径
├── dataset/                # VOC 解析、Dataset、划分
├── models/mask_rcnn.py     # Mask R-CNN 构建
├── preprocess/             # 去噪增强 + 模板透视配准
├── train/train.py          # 训练
├── inference/              # 推理、量化、可视化
├── backend/app.py          # FastAPI 服务
├── frontend/               # Web 预览与记录查询
├── templates_pcb/          # 标准板模板（配准用）
├── docker-compose.yml
└── requirements.txt
```

## 快速开始

### 1. 安装依赖

```bash
cd PCB_dect
pip install -r requirements.txt
# GPU 建议按官方指引单独安装匹配 CUDA 的 torch/torchvision
```

### 2. 划分数据集

```bash
set PYTHONPATH=%cd%
python dataset/split_dataset.py
```

### 3. （可选）准备配准模板

```bash
python scripts/prepare_template.py --board 01
```

### 4. 训练 Mask R-CNN

```bash
python train/train.py --epochs 30 --batch-size 2
# 权重输出：outputs/checkpoints/maskrcnn_pcb_best.pth
```

或双击 `start_train.bat`。

### 5. 启动 Web 质检服务

默认使用 **SQLite**（无需 MySQL）：

```bash
set PYTHONPATH=%cd%
set PCB_DB_DIALECT=sqlite
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

浏览器打开：http://127.0.0.1:8000

命令行单图推理：

```bash
python scripts/infer_demo.py VOCdevkit/VOC2007/JPEGImages/01_short_01.jpg
```

## 核心能力对照

| 亮点 | 实现位置 |
|------|----------|
| RPN + ROIAlign 两阶段实例分割 | `models/mask_rcnn.py` |
| 灰度/高斯去噪 + CLAHE | `preprocess/enhance.py` |
| ORB + 透视变换模板配准 | `preprocess/align.py` |
| 掩码面积量化 + 阈值 NG/严重等级 | `inference/quantify.py` |
| FastAPI 推理入库 + CSV 导出 | `backend/app.py` |
| Docker 一键部署 | `Dockerfile` / `docker-compose.yml` |

## 缺陷类别

| 英文 | 中文 |
|------|------|
| short | 短路 |
| open_circuit | 开路 |
| missing_hole | 缺孔 |
| spur | 毛刺 |
| spurious_copper | 杂铜 |
| mouse_bite | 鼠咬 |

面积阈值可在 `configs/config.py` → `INFERENCE["area_thresholds"]` 调整。

## MySQL / Docker

```bash
docker compose up -d --build
```

服务：

- API/Web：http://localhost:8000  
- MySQL：`localhost:3306`，库 `pcb_aoi`，用户 `pcb` / `pcb123456`

本地连 MySQL 时：

```bash
set PCB_DB_DIALECT=mysql
set MYSQL_HOST=127.0.0.1
set MYSQL_USER=pcb
set MYSQL_PASSWORD=pcb123456
set MYSQL_DATABASE=pcb_aoi
```

## API 摘要

- `GET /api/health` — 模型与环境状态  
- `POST /api/inspect` — 上传图像质检（multipart）  
- `GET /api/records` — 分页查询  
- `GET /api/export/csv` — 报表导出  

## 说明

1. **务必先训练**再评估效果；未找到 `maskrcnn_pcb_best.pth` 时服务仍可启动，但检测结果不可靠。  
2. 高分辨率 PCB（约 3000×1500）训练占显存较大，可减小 `--batch-size` 或在 `TRAIN` 中调低 `image_min_size`。  
3. 模板配准需要 `templates_pcb/` 下存在对应板号模板；无模板时自动跳过配准。
