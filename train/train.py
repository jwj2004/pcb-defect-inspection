"""Mask R-CNN 训练入口。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# 保证以脚本方式运行时可找到项目根
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.config import CHECKPOINT_DIR, TRAIN
from dataset.pcb_dataset import PCBAugment, PCBDataset, collate_fn
from dataset.split_dataset import load_split, split_and_write
from models.mask_rcnn import get_model, save_checkpoint


def train_one_epoch(model, optimizer, loader, device, epoch, print_freq):
    model.train()
    total_loss = 0.0
    n = 0
    t0 = time.time()
    for i, (images, targets) in enumerate(loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        if not torch.isfinite(losses):
            print(f"[warn] non-finite loss at epoch {epoch} iter {i}: {loss_dict}")
            optimizer.zero_grad()
            continue

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += float(losses.item())
        n += 1
        if (i + 1) % print_freq == 0:
            avg = total_loss / max(n, 1)
            print(
                f"Epoch [{epoch}] Iter [{i+1}/{len(loader)}] "
                f"loss={avg:.4f} | "
                + " ".join(f"{k}={float(v):.3f}" for k, v in loss_dict.items())
            )
    elapsed = time.time() - t0
    return total_loss / max(n, 1), elapsed


@torch.no_grad()
def evaluate_loss(model, loader, device):
    """用 train 模式前向统计验证集 loss（detection 无标准 eval loss API）。"""
    model.train()
    total, n = 0.0, 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        if torch.isfinite(losses):
            total += float(losses.item())
            n += 1
    model.eval()
    return total / max(n, 1)


def main():
    parser = argparse.ArgumentParser(description="训练 PCB Mask R-CNN")
    parser.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAIN["batch_size"])
    parser.add_argument("--lr", type=float, default=TRAIN["lr"])
    parser.add_argument("--workers", type=int, default=TRAIN["num_workers"])
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    split_and_write()
    train_ids = load_split("train")
    val_ids = load_split("val")

    train_set = PCBDataset(train_ids, transforms=PCBAugment(), train=True)
    val_set = PCBDataset(val_ids, transforms=None, train=False)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=max(0, args.workers // 2),
        collate_fn=collate_fn,
    )

    model = get_model(pretrained=not args.no_pretrained)
    model.to(device)

    start_epoch = 1
    best_val = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
        start_epoch = int(ckpt.get("epoch", 0)) + 1 if isinstance(ckpt, dict) else 1
        best_val = float(ckpt.get("val_loss", best_val)) if isinstance(ckpt, dict) else best_val
        print(f"Resumed from {args.resume}, start_epoch={start_epoch}")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=args.lr,
        momentum=TRAIN["momentum"],
        weight_decay=TRAIN["weight_decay"],
    )
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    last_path = CHECKPOINT_DIR / "maskrcnn_pcb_last.pth"
    best_path = CHECKPOINT_DIR / "maskrcnn_pcb_best.pth"

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, elapsed = train_one_epoch(
            model, optimizer, train_loader, device, epoch, TRAIN["print_freq"]
        )
        val_loss = evaluate_loss(model, val_loader, device)
        lr_scheduler.step()
        print(
            f"==> Epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} time={elapsed:.1f}s "
            f"lr={optimizer.param_groups[0]['lr']:.6f}"
        )

        save_checkpoint(
            model,
            last_path,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
        )
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                model,
                best_path,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
            )
            print(f"  [*] best updated → {best_path}")

    print("训练完成。")
    print(f"best: {best_path} (val_loss={best_val:.4f})")


if __name__ == "__main__":
    main()
