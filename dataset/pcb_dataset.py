"""PKU-Market-PCB → Mask R-CNN 数据集。

VOC 仅有检测框，训练时用椭圆掩码近似像素级标注，满足实例分割监督。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from configs.config import CLASS_NAMES, IMAGES_DIR, ANNOTATIONS_DIR
from dataset.voc_parser import parse_voc_xml
from utils.io_utils import imread_unicode


def _ellipse_mask(h: int, w: int, bbox: list[int]) -> np.ndarray:
    """在 bbox 内绘制填充椭圆作为伪掩码。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    xmin, ymin, xmax, ymax = bbox
    xmin, ymin = max(0, xmin), max(0, ymin)
    xmax, ymax = min(w - 1, xmax), min(h - 1, ymax)
    if xmax <= xmin or ymax <= ymin:
        return mask
    cx = (xmin + xmax) // 2
    cy = (ymin + ymax) // 2
    ax = max(1, (xmax - xmin) // 2)
    ay = max(1, (ymax - ymin) // 2)
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)
    return mask


class PCBDataset(Dataset):
    """返回 (image_tensor[C,H,W] float0-1, target_dict)。"""

    def __init__(
        self,
        ids: list[str],
        images_dir: Path | str = IMAGES_DIR,
        ann_dir: Path | str = ANNOTATIONS_DIR,
        transforms: Callable | None = None,
        train: bool = True,
    ):
        self.ids = list(ids)
        self.images_dir = Path(images_dir)
        self.ann_dir = Path(ann_dir)
        self.transforms = transforms
        self.train = train
        self.class_to_idx = {n: i for i, n in enumerate(CLASS_NAMES)}

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        image_id = self.ids[index]
        xml_path = self.ann_dir / f"{image_id}.xml"
        ann = parse_voc_xml(xml_path)

        img_path = self.images_dir / ann["filename"]
        if not img_path.exists():
            img_path = self.images_dir / f"{image_id}.jpg"
        image = imread_unicode(img_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        boxes, labels, masks = [], [], []
        for obj in ann["objects"]:
            name = obj["name"]
            if name not in self.class_to_idx or name == "background":
                continue
            bbox = obj["bbox"]
            # 裁剪到图像范围
            xmin = max(0, min(w - 1, bbox[0]))
            ymin = max(0, min(h - 1, bbox[1]))
            xmax = max(0, min(w, bbox[2]))
            ymax = max(0, min(h, bbox[3]))
            if xmax <= xmin or ymax <= ymin:
                continue
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.class_to_idx[name])
            masks.append(_ellipse_mask(h, w, [xmin, ymin, xmax, ymax]))

        if self.train and self.transforms is not None:
            image, boxes, masks = self.transforms(image, boxes, masks)

        image_t = torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            masks_t = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8)
            area = (boxes_t[:, 3] - boxes_t[:, 1]) * (boxes_t[:, 2] - boxes_t[:, 0])
            iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            masks_t = torch.zeros((0, h, w), dtype=torch.uint8)
            area = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "masks": masks_t,
            "image_id": torch.tensor([index]),
            "area": area,
            "iscrowd": iscrowd,
        }
        return image_t, target


class PCBAugment:
    """轻量增强：水平翻转 + 亮度抖动，同步变换框与掩码。"""

    def __init__(self, hflip_prob: float = 0.5, brightness: float = 0.15):
        self.hflip_prob = hflip_prob
        self.brightness = brightness

    def __call__(self, image, boxes, masks):
        h, w = image.shape[:2]
        boxes = [list(b) for b in boxes]
        masks = [m.copy() for m in masks]

        if random.random() < self.hflip_prob and boxes:
            image = image[:, ::-1, :].copy()
            new_boxes, new_masks = [], []
            for b, m in zip(boxes, masks):
                xmin, ymin, xmax, ymax = b
                new_boxes.append([w - xmax, ymin, w - xmin, ymax])
                new_masks.append(m[:, ::-1].copy())
            boxes, masks = new_boxes, new_masks

        if self.brightness > 0:
            delta = 1.0 + random.uniform(-self.brightness, self.brightness)
            image = np.clip(image.astype(np.float32) * delta, 0, 255).astype(np.uint8)

        return image, boxes, masks


def collate_fn(batch):
    return tuple(zip(*batch))
