"""检测结果可视化：框 + 半透明掩码 + 中文标签。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from configs.config import CLASS_CN, CLASS_COLORS


def _put_label(img: np.ndarray, text: str, org: tuple[int, int], color):
    x, y = org
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.55, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 4), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_detections(
    image_bgr: np.ndarray,
    defects: list[dict[str, Any]],
    alpha: float = 0.45,
) -> np.ndarray:
    canvas = image_bgr.copy()
    overlay = image_bgr.copy()

    for det in defects:
        label = det["label"]
        color = CLASS_COLORS.get(label, (0, 255, 0))
        box = det.get("box")
        mask = det.get("mask")

        if mask is not None:
            m = mask.astype(bool)
            if m.shape[:2] == overlay.shape[:2]:
                overlay[m] = (
                    overlay[m].astype(np.float32) * (1 - alpha)
                    + np.array(color, dtype=np.float32) * alpha
                ).astype(np.uint8)

        if box is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cn = CLASS_CN.get(label, label)
            score = det.get("score", 0)
            area = int(det.get("area_px", 0))
            text = f"{cn} {score:.2f} A={area}"
            _put_label(canvas, text, (x1, max(18, y1)), color)

    # 掩码叠到带框图上
    if defects:
        mask_any = np.zeros(canvas.shape[:2], dtype=bool)
        for det in defects:
            m = det.get("mask")
            if m is not None and m.shape[:2] == canvas.shape[:2]:
                mask_any |= m.astype(bool)
        blended = canvas.copy()
        blended[mask_any] = overlay[mask_any]
        # 保留框线：把矩形再画一遍更清晰
        for det in defects:
            box = det.get("box")
            if box is None:
                continue
            color = CLASS_COLORS.get(det["label"], (0, 255, 0))
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(blended, (x1, y1), (x2, y2), color, 2)
        return blended
    return canvas


def draw_summary_banner(image_bgr: np.ndarray, judgment: str, total: int, total_area: float) -> np.ndarray:
    out = image_bgr.copy()
    color = (0, 0, 220) if judgment == "NG" else (0, 180, 0)
    text = f"{judgment} | defects={total} | area={int(total_area)}px"
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (30, 30, 30), -1)
    cv2.putText(out, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return out
