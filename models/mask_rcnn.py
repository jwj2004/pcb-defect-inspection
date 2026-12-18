"""Mask R-CNN (ResNet50-FPN) 构建与权重加载。"""

from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from configs.config import NUM_CLASSES, TRAIN


def get_model(num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """两阶段实例分割：RPN 候选框 + ROIAlign + 框/类别/掩码头。"""
    try:
        if pretrained:
            model = maskrcnn_resnet50_fpn(weights="DEFAULT")
        else:
            # 显式关闭 backbone 权重，避免无意下载 ImageNet 预训练
            model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    except TypeError:
        # 兼容旧版 torchvision
        model = maskrcnn_resnet50_fpn(pretrained=pretrained)

    # 分类头
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # 掩码头
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, num_classes
    )

    # 更利于微小缺陷：略降低 RPN / ROI 分数阈值由推理侧控制
    model.transform.min_size = (TRAIN["image_min_size"],)
    model.transform.max_size = TRAIN["image_max_size"]
    return model


def load_weights(model, weights_path: str | Path, map_location="cpu"):
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"权重不存在: {path}")
    ckpt = torch.load(str(path), map_location=map_location)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    meta = {k: v for k, v in ckpt.items() if k != "model"} if isinstance(ckpt, dict) else {}
    return model, meta


def save_checkpoint(model, path: str | Path, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(), **meta}
    torch.save(payload, str(path))
