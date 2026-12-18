"""按比例划分 train/val，写入 ImageSets/Main。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from configs.config import ANNOTATIONS_DIR, IMAGESETS_DIR, TRAIN


def list_ids(ann_dir: Path) -> list[str]:
    return sorted(p.stem for p in ann_dir.glob("*.xml"))


def split_and_write(
    train_ratio: float = TRAIN["train_ratio"],
    seed: int = TRAIN["seed"],
) -> tuple[list[str], list[str]]:
    ids = list_ids(ANNOTATIONS_DIR)
    if not ids:
        raise RuntimeError(f"未找到标注: {ANNOTATIONS_DIR}")

    rng = random.Random(seed)
    ids = ids[:]
    rng.shuffle(ids)
    n_train = max(1, int(len(ids) * train_ratio))
    train_ids = sorted(ids[:n_train])
    val_ids = sorted(ids[n_train:]) or train_ids[-max(1, len(train_ids) // 5) :]

    IMAGESETS_DIR.mkdir(parents=True, exist_ok=True)
    (IMAGESETS_DIR / "train.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (IMAGESETS_DIR / "val.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")
    (IMAGESETS_DIR / "trainval.txt").write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
    print(f"总计 {len(ids)} | train {len(train_ids)} | val {len(val_ids)}")
    print(f"已写入 {IMAGESETS_DIR}")
    return train_ids, val_ids


def load_split(name: str = "train") -> list[str]:
    path = IMAGESETS_DIR / f"{name}.txt"
    if not path.exists():
        split_and_write()
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines


def main():
    parser = argparse.ArgumentParser(description="划分 PCB 训练集/验证集")
    parser.add_argument("--ratio", type=float, default=TRAIN["train_ratio"])
    parser.add_argument("--seed", type=int, default=TRAIN["seed"])
    args = parser.parse_args()
    split_and_write(train_ratio=args.ratio, seed=args.seed)


if __name__ == "__main__":
    main()
