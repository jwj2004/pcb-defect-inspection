"""简单验证：在 val 集上统计检出数量（需已训练权重）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.config import CLASS_NAMES, DEFAULT_WEIGHTS, INFERENCE
from dataset.pcb_dataset import PCBDataset, collate_fn
from dataset.split_dataset import load_split
from models.mask_rcnn import get_model, load_weights


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--score", type=float, default=INFERENCE["score_thresh"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(pretrained=False)
    model, _ = load_weights(model, args.weights, map_location=device)
    model.to(device).eval()

    val_ids = load_split("val")
    loader = DataLoader(PCBDataset(val_ids, train=False), batch_size=1, collate_fn=collate_fn)

    total_gt, total_pred = 0, 0
    per_class = {n: {"gt": 0, "pred": 0} for n in CLASS_NAMES if n != "background"}

    for images, targets in tqdm(loader, desc="eval"):
        images = [img.to(device) for img in images]
        out = model(images)[0]
        gt_labels = targets[0]["labels"].tolist()
        total_gt += len(gt_labels)
        for lb in gt_labels:
            name = CLASS_NAMES[int(lb)]
            per_class[name]["gt"] += 1

        keep = out["scores"] >= args.score
        pred_labels = out["labels"][keep].tolist()
        total_pred += len(pred_labels)
        for lb in pred_labels:
            idx = int(lb)
            if 0 < idx < len(CLASS_NAMES):
                per_class[CLASS_NAMES[idx]]["pred"] += 1

    print(f"GT instances: {total_gt} | Pred@{args.score}: {total_pred}")
    for name, st in per_class.items():
        print(f"  {name:18s} gt={st['gt']:4d} pred={st['pred']:4d}")


if __name__ == "__main__":
    main()
