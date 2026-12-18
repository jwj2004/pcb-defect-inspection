"""推理封装：预处理 → Mask R-CNN → 量化 → 可视化。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.config import CLASS_NAMES, DEFAULT_WEIGHTS, INFERENCE
from inference.quantify import quantify_defects
from inference.visualize import draw_detections, draw_summary_banner
from models.mask_rcnn import get_model, load_weights
from preprocess.align import prepare_for_inference


class PCBPredictor:
    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | None = None,
        score_thresh: float | None = None,
        mask_thresh: float | None = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.score_thresh = score_thresh or INFERENCE["score_thresh"]
        self.mask_thresh = mask_thresh or INFERENCE["mask_thresh"]
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        self.model = get_model(pretrained=False)
        self.ready = False
        self.meta: dict[str, Any] = {}
        self._try_load()

    def _try_load(self):
        if self.weights_path.exists():
            self.model, self.meta = load_weights(
                self.model, self.weights_path, map_location=self.device
            )
            self.ready = True
        else:
            # 无微调权重时仅保留网络结构，便于先打通上传/入库链路；检测结果不可用
            print(
                f"[warn] 未找到微调权重 {self.weights_path}，"
                "当前为随机初始化，请先运行 train/train.py。"
            )
            self.ready = False
        self.model.to(self.device)
        self.model.eval()

    def reload(self, weights_path: str | Path | None = None):
        if weights_path:
            self.weights_path = Path(weights_path)
        self._try_load()

    @torch.no_grad()
    def _forward(self, image_bgr: np.ndarray) -> list[dict[str, Any]]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.as_tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0
        tensor = tensor.to(self.device)
        outputs = self.model([tensor])[0]

        h, w = image_bgr.shape[:2]
        boxes = outputs["boxes"].cpu().numpy()
        scores = outputs["scores"].cpu().numpy()
        labels = outputs["labels"].cpu().numpy()
        masks = outputs["masks"].cpu().numpy()  # [N,1,H,W]

        dets = []
        for i in range(len(scores)):
            if scores[i] < self.score_thresh:
                continue
            label_idx = int(labels[i])
            if label_idx <= 0 or label_idx >= len(CLASS_NAMES):
                continue
            label = CLASS_NAMES[label_idx]
            mask = masks[i, 0] > self.mask_thresh
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            area_px = float(mask.sum())
            if area_px <= 0:
                # 退化为框面积
                x1, y1, x2, y2 = boxes[i]
                area_px = float(max(0, x2 - x1) * max(0, y2 - y1))
            dets.append(
                {
                    "label": label,
                    "score": float(scores[i]),
                    "box": [float(v) for v in boxes[i]],
                    "area_px": area_px,
                    "mask": mask,
                }
            )
        return dets

    def predict(
        self,
        image_bgr: np.ndarray,
        filename: str | None = None,
        enable_align: bool = True,
        enable_enhance: bool = True,
        template_path: str | None = None,
    ) -> dict[str, Any]:
        processed, prep_info = prepare_for_inference(
            image_bgr,
            enable_align=enable_align,
            enable_enhance=enable_enhance,
            filename=filename,
            template_path=template_path,
        )
        raw_dets = self._forward(processed)
        summary = quantify_defects(raw_dets)

        # 可视化前去掉体积过大的 mask 字段副本
        vis_items = []
        for d in summary["defects"]:
            vis_items.append(d)
        annotated = draw_detections(processed, vis_items)
        annotated = draw_summary_banner(
            annotated,
            summary["judgment"],
            summary["total_defects"],
            summary["total_area_px"],
        )

        # API/入库用精简缺陷列表（不含 ndarray mask）
        slim_defects = []
        for d in summary["defects"]:
            slim_defects.append(
                {
                    "label": d["label"],
                    "label_cn": d["label_cn"],
                    "score": round(d["score"], 4),
                    "box": [round(x, 1) for x in d["box"]],
                    "area_px": int(d["area_px"]),
                    "area_threshold": d["area_threshold"],
                    "severity": d["severity"],
                    "is_ng": d["is_ng"],
                }
            )

        return {
            "judgment": summary["judgment"],
            "total_defects": summary["total_defects"],
            "total_area_px": int(summary["total_area_px"]),
            "per_class": summary["per_class"],
            "defects": slim_defects,
            "ng_reasons": summary["ng_reasons"],
            "preprocess": prep_info,
            "model_ready": self.ready,
            "weights": str(self.weights_path) if self.weights_path.exists() else None,
            "image_processed": processed,
            "image_annotated": annotated,
        }


_predictor: PCBPredictor | None = None


def get_predictor(weights_path: str | Path | None = None) -> PCBPredictor:
    global _predictor
    if _predictor is None:
        _predictor = PCBPredictor(weights_path=weights_path)
    elif weights_path and Path(weights_path) != _predictor.weights_path:
        _predictor.reload(weights_path)
    return _predictor
