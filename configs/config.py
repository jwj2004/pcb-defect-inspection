"""全局配置：类别、路径、训练与质检阈值。"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
VOC_ROOT = ROOT_DIR / "VOCdevkit" / "VOC2007"
ANNOTATIONS_DIR = VOC_ROOT / "Annotations"
IMAGES_DIR = VOC_ROOT / "JPEGImages"
IMAGESETS_DIR = VOC_ROOT / "ImageSets" / "Main"

OUTPUT_DIR = ROOT_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
RESULT_DIR = OUTPUT_DIR / "results"
REPORT_DIR = OUTPUT_DIR / "reports"
UPLOAD_DIR = ROOT_DIR / "uploads"
TEMPLATE_DIR = ROOT_DIR / "templates_pcb"

for _d in (
    CHECKPOINT_DIR,
    RESULT_DIR,
    REPORT_DIR,
    UPLOAD_DIR,
    TEMPLATE_DIR,
    IMAGESETS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 缺陷类别（PKU-Market-PCB 六类；简历中五类对应 short/open/missing_hole/spur/spurious_copper，
# mouse_bite 为数据集原生类别一并保留）
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "background",
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]

CLASS_CN = {
    "missing_hole": "缺孔",
    "mouse_bite": "鼠咬",
    "open_circuit": "开路",
    "short": "短路",
    "spur": "毛刺",
    "spurious_copper": "杂铜",
}

NUM_CLASSES = len(CLASS_NAMES)  # 含 background

# 可视化颜色 BGR
CLASS_COLORS = {
    "missing_hole": (0, 165, 255),
    "mouse_bite": (0, 255, 255),
    "open_circuit": (0, 0, 255),
    "short": (255, 0, 0),
    "spur": (255, 0, 255),
    "spurious_copper": (0, 255, 0),
}

# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
TRAIN = {
    "epochs": 30,
    "batch_size": 2,
    "lr": 5e-4,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "num_workers": 2,
    "print_freq": 20,
    "val_interval": 1,
    "save_best": True,
    "image_min_size": 800,
    "image_max_size": 1333,
    "score_thresh": 0.5,
    "seed": 42,
    "train_ratio": 0.8,
}

DEFAULT_WEIGHTS = CHECKPOINT_DIR / "maskrcnn_pcb_best.pth"

# ---------------------------------------------------------------------------
# 推理 / 质检判定
# ---------------------------------------------------------------------------
INFERENCE = {
    "score_thresh": 0.5,
    "mask_thresh": 0.5,
    # 缺陷像素面积阈值：超过则判定 NG（可按产线调整）
    "area_thresholds": {
        "missing_hole": 80,
        "mouse_bite": 60,
        "open_circuit": 50,
        "short": 50,
        "spur": 40,
        "spurious_copper": 60,
    },
    # 严重等级：按面积分 mild / medium / severe
    "severity_levels": {
        "mild": 1.0,      # <= 1x 阈值
        "medium": 2.0,    # <= 2x 阈值
        # > 2x → severe
    },
}

# ---------------------------------------------------------------------------
# 数据库 / 服务
# ---------------------------------------------------------------------------
DB = {
    # sqlite（本地快速演示）或 mysql
    "dialect": os.getenv("PCB_DB_DIALECT", "sqlite"),
    "sqlite_path": str(ROOT_DIR / "pcb_inspection.db"),
    "mysql_host": os.getenv("MYSQL_HOST", "127.0.0.1"),
    "mysql_port": int(os.getenv("MYSQL_PORT", "3306")),
    "mysql_user": os.getenv("MYSQL_USER", "pcb"),
    "mysql_password": os.getenv("MYSQL_PASSWORD", "pcb123456"),
    "mysql_database": os.getenv("MYSQL_DATABASE", "pcb_aoi"),
}

API = {
    "host": "0.0.0.0",
    "port": int(os.getenv("PCB_API_PORT", "8000")),
    "title": "PCB 缺陷实例检测系统",
}
