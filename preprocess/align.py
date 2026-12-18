"""标准 PCB 模板透视变换配准，校正倾斜/偏移。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from configs.config import TEMPLATE_DIR
from preprocess.enhance import to_gray, gaussian_denoise
from utils.io_utils import imread_unicode


def _orb_match(
    src_gray: np.ndarray,
    tpl_gray: np.ndarray,
    max_features: int = 5000,
    keep_ratio: float = 0.2,
):
    orb = cv2.ORB_create(nfeatures=max_features)
    kp1, des1 = orb.detectAndCompute(src_gray, None)
    kp2, des2 = orb.detectAndCompute(tpl_gray, None)
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return None, None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    good = sorted(good, key=lambda x: x.distance)
    keep = max(10, int(len(good) * keep_ratio))
    good = good[:keep]
    if len(good) < 4:
        return None, None

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    return src_pts, dst_pts


def find_template(board_id: str | None = None) -> Path | None:
    """优先匹配 board 前缀模板，否则取 templates_pcb 下第一张图。"""
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    candidates = []
    if board_id:
        for ext in ("*.jpg", "*.png", "*.jpeg", "*.bmp"):
            candidates.extend(TEMPLATE_DIR.glob(f"{board_id}*{ext[1:]}"))
            candidates.extend(TEMPLATE_DIR.glob(f"*_{board_id}_*{ext[1:]}"))
    if not candidates:
        for ext in ("*.jpg", "*.png", "*.jpeg", "*.bmp"):
            candidates.extend(TEMPLATE_DIR.glob(ext))
    return candidates[0] if candidates else None


def infer_board_id(filename: str | None) -> str | None:
    """从 01_missing_hole_01.jpg 一类文件名解析板号前缀。"""
    if not filename:
        return None
    stem = Path(filename).stem
    parts = stem.split("_")
    if parts and parts[0].isdigit():
        return parts[0]
    return None


def align_to_template(
    image_bgr: np.ndarray,
    template_bgr: np.ndarray | None = None,
    template_path: str | Path | None = None,
    board_id: str | None = None,
) -> tuple[np.ndarray, dict]:
    """
    将待检图透视变换到模板坐标系。
    无模板或匹配失败时返回原图，并在 meta 中标记 skipped。
    """
    meta = {"aligned": False, "method": None, "inliers": 0, "template": None}

    if template_bgr is None:
        path = Path(template_path) if template_path else find_template(board_id)
        if path is None or not path.exists():
            meta["reason"] = "no_template"
            return image_bgr, meta
        template_bgr = imread_unicode(path)
        if template_bgr is None:
            meta["reason"] = "template_read_fail"
            return image_bgr, meta
        meta["template"] = str(path)

    src_gray = gaussian_denoise(to_gray(image_bgr))
    tpl_gray = gaussian_denoise(to_gray(template_bgr))

    src_pts, dst_pts = _orb_match(src_gray, tpl_gray)
    if src_pts is None:
        meta["reason"] = "match_fail"
        return image_bgr, meta

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        meta["reason"] = "homography_fail"
        return image_bgr, meta

    th, tw = template_bgr.shape[:2]
    warped = cv2.warpPerspective(image_bgr, H, (tw, th))
    inliers = int(mask.sum()) if mask is not None else 0
    meta.update({"aligned": True, "method": "orb_homography", "inliers": inliers})
    return warped, meta


def prepare_for_inference(
    image_bgr: np.ndarray,
    enable_align: bool = True,
    enable_enhance: bool = True,
    filename: str | None = None,
    template_path: str | Path | None = None,
) -> tuple[np.ndarray, dict]:
    """预处理 + 可选模板配准。"""
    from preprocess.enhance import preprocess_pipeline

    info = {"preprocess": True, "align": {}}
    processed = preprocess_pipeline(image_bgr, denoise=True, enhance=enable_enhance)
    if enable_align:
        board_id = infer_board_id(filename)
        processed, align_meta = align_to_template(
            processed,
            template_path=template_path,
            board_id=board_id,
        )
        info["align"] = align_meta
    return processed, info
