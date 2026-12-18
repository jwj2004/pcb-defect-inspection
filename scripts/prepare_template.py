"""从数据集抽取一块标准板作为配准模板。

用法:
  python scripts/prepare_template.py --board 01
会将 JPEGImages 中 01_ 开头的第一张图复制到 templates_pcb/01_template.jpg
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.config import IMAGES_DIR, TEMPLATE_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", type=str, default="01", help="板号前缀，如 01")
    args = parser.parse_args()

    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    candidates = sorted(IMAGES_DIR.glob(f"{args.board}_*.jpg"))
    if not candidates:
        raise SystemExit(f"未找到 {args.board}_*.jpg")
    src = candidates[0]
    dst = TEMPLATE_DIR / f"{args.board}_template.jpg"
    shutil.copy2(src, dst)
    print(f"模板已就绪: {dst} (from {src.name})")


if __name__ == "__main__":
    main()
