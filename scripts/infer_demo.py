"""命令行单图推理演示。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.config import RESULT_DIR
from inference.predictor import PCBPredictor
from utils.io_utils import imread_unicode, imwrite_unicode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=str, help="待检 PCB 图像路径")
    parser.add_argument("--weights", type=str, default="")
    parser.add_argument("--no-align", action="store_true")
    parser.add_argument("--score", type=float, default=0.5)
    args = parser.parse_args()

    image = imread_unicode(args.image)
    if image is None:
        raise SystemExit(f"无法读取: {args.image}")

    predictor = PCBPredictor(weights_path=args.weights or None)
    predictor.score_thresh = args.score
    result = predictor.predict(
        image,
        filename=Path(args.image).name,
        enable_align=not args.no_align,
    )

    out = RESULT_DIR / f"{Path(args.image).stem}_pred.jpg"
    imwrite_unicode(out, result["image_annotated"])

    printable = {
        k: result[k]
        for k in (
            "judgment",
            "total_defects",
            "total_area_px",
            "per_class",
            "defects",
            "ng_reasons",
            "model_ready",
            "preprocess",
        )
    }
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    print(f"标注图: {out}")


if __name__ == "__main__":
    main()
