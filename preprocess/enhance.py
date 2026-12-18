"""图像预处理：灰度化辅助、高斯去噪、对比度增强。"""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.ndim == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def gaussian_denoise(image: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(image, (k, k), sigma)


def clahe_enhance(gray: np.ndarray, clip: float = 2.0) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return clahe.apply(gray)


def preprocess_pipeline(
    image_bgr: np.ndarray,
    denoise: bool = True,
    enhance: bool = True,
) -> np.ndarray:
    """返回仍为 BGR 的预处理结果（去噪 + 可选亮度均衡），供配准/推理使用。"""
    out = image_bgr.copy()
    if denoise:
        out = gaussian_denoise(out)
    if enhance:
        # 在 LAB 的 L 通道做 CLAHE，保留颜色信息
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = clahe_enhance(l)
        out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return out
