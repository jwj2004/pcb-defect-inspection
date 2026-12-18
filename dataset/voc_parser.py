"""解析 VOC 风格 PCB 标注 XML。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def parse_voc_xml(xml_path: str | Path) -> dict[str, Any]:
    """返回 {filename, width, height, objects:[{name, bbox}]}。"""
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    filename = root.findtext("filename", default="")
    size = root.find("size")
    width = int(size.findtext("width", "0")) if size is not None else 0
    height = int(size.findtext("height", "0")) if size is not None else 0

    objects = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        if box is None or not name:
            continue
        xmin = int(float(box.findtext("xmin", "0")))
        ymin = int(float(box.findtext("ymin", "0")))
        xmax = int(float(box.findtext("xmax", "0")))
        ymax = int(float(box.findtext("ymax", "0")))
        if xmax <= xmin or ymax <= ymin:
            continue
        objects.append(
            {
                "name": name,
                "bbox": [xmin, ymin, xmax, ymax],
            }
        )

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "objects": objects,
    }
