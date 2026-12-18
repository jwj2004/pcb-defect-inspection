"""缺陷量化与 NG 判定。"""

from __future__ import annotations

from typing import Any

from configs.config import CLASS_CN, CLASS_NAMES, INFERENCE


def _severity(area: float, threshold: float) -> str:
    levels = INFERENCE["severity_levels"]
    if area <= threshold * levels["mild"]:
        return "mild"
    if area <= threshold * levels["medium"]:
        return "medium"
    return "severe"


def quantify_defects(
    detections: list[dict[str, Any]],
    area_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    detections: [{label, score, box, area_px, mask_optional...}, ...]
    返回汇总统计与 OK/NG 判定。
    """
    thresholds = area_thresholds or INFERENCE["area_thresholds"]
    per_class: dict[str, dict[str, Any]] = {}
    items = []
    ng_reasons = []

    for det in detections:
        label = det["label"]
        area = float(det.get("area_px", 0))
        thr = float(thresholds.get(label, 50))
        sev = _severity(area, thr)
        is_ng = area >= thr
        item = {
            **det,
            "label_cn": CLASS_CN.get(label, label),
            "area_threshold": thr,
            "severity": sev,
            "is_ng": is_ng,
        }
        items.append(item)

        bucket = per_class.setdefault(
            label,
            {
                "label": label,
                "label_cn": CLASS_CN.get(label, label),
                "count": 0,
                "total_area": 0.0,
                "max_area": 0.0,
                "ng_count": 0,
            },
        )
        bucket["count"] += 1
        bucket["total_area"] += area
        bucket["max_area"] = max(bucket["max_area"], area)
        if is_ng:
            bucket["ng_count"] += 1
            ng_reasons.append(
                f"{CLASS_CN.get(label, label)}面积{int(area)}≥阈值{int(thr)}({sev})"
            )

    total_count = len(items)
    total_area = sum(i["area_px"] for i in items)
    judgment = "NG" if any(i["is_ng"] for i in items) else ("OK" if total_count == 0 else "OK")
    # 有缺陷但面积均未达阈值：仍标为 OK_WITH_MINOR，业务上可按需改为 NG
    if total_count > 0 and judgment == "OK":
        judgment = "OK"

    return {
        "judgment": judgment,
        "total_defects": total_count,
        "total_area_px": float(total_area),
        "per_class": list(per_class.values()),
        "defects": items,
        "ng_reasons": ng_reasons,
        "class_order": [c for c in CLASS_NAMES if c != "background"],
    }
