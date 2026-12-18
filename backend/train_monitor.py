"""轻量训练监控服务（不加载模型，不占 GPU）。

默认端口 8001。读取训练日志 / 终端输出，解析 epoch、loss、checkpoint。
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.config import CHECKPOINT_DIR, OUTPUT_DIR

FRONTEND_DIR = ROOT / "frontend"
PROGRESS_JSON = OUTPUT_DIR / "train_progress.json"
TRAIN_LOG = OUTPUT_DIR / "train.log"

# Cursor agent 终端目录（当前这次训练日志所在处）
TERMINALS_DIR = Path(r"C:\Users\86133\.cursor\projects\e-materials\terminals")

ITER_RE = re.compile(
    r"Epoch\s*\[(\d+)\]\s*Iter\s*\[(\d+)/(\d+)\]\s*loss=([\d.]+)"
)
EPOCH_RE = re.compile(
    r"==>\s*Epoch\s+(\d+)/(\d+)\s+train_loss=([\d.]+)\s+val_loss=([\d.]+)"
)
BEST_RE = re.compile(r"best updated", re.I)
DONE_RE = re.compile(r"训练完成")
DEVICE_RE = re.compile(r"Device:\s*(\S+)")
SPLIT_RE = re.compile(r"train\s+(\d+)\s*\|\s*val\s+(\d+)")

app = FastAPI(title="PCB 训练监控", version="1.0.0")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def _find_terminal_log() -> Path | None:
    if not TERMINALS_DIR.exists():
        return None
    candidates = []
    for p in TERMINALS_DIR.glob("*.txt"):
        try:
            head = p.read_text(encoding="utf-8", errors="ignore")[:4000]
        except Exception:
            continue
        if "train\\train.py" in head or "train/train.py" in head or "train.py --epochs" in head:
            running = "status: running" in head.lower() or "status: running" in head
            candidates.append((p.stat().st_mtime, running, p))
    if not candidates:
        return None
    # 优先 running，再按修改时间
    candidates.sort(key=lambda x: (x[1], x[0]), reverse=True)
    return candidates[0][2]


def _parse_log(text: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # 跳过元数据头
    body_lines = []
    past_header = False
    for ln in lines:
        if ln.startswith("---") and not past_header:
            continue
        if ln.startswith("pid:") or ln.startswith("cwd:") or ln.startswith("command:"):
            continue
        if ln.startswith("title:") or ln.startswith("status:") or ln.startswith("started_at:"):
            continue
        if ln.startswith("running_for_ms:") or ln.startswith("exit_code:") or ln.startswith("elapsed_ms:"):
            continue
        if ln.startswith("ended_at:"):
            continue
        body_lines.append(ln)

    iters = []
    epochs = []
    device = None
    train_n = val_n = None
    best_hits = 0
    done = False

    for ln in body_lines:
        m = DEVICE_RE.search(ln)
        if m:
            device = m.group(1)
        m = SPLIT_RE.search(ln)
        if m:
            train_n, val_n = int(m.group(1)), int(m.group(2))
        m = ITER_RE.search(ln)
        if m:
            iters.append(
                {
                    "epoch": int(m.group(1)),
                    "iter": int(m.group(2)),
                    "iters_per_epoch": int(m.group(3)),
                    "loss": float(m.group(4)),
                    "raw": ln,
                }
            )
        m = EPOCH_RE.search(ln)
        if m:
            epochs.append(
                {
                    "epoch": int(m.group(1)),
                    "total_epochs": int(m.group(2)),
                    "train_loss": float(m.group(3)),
                    "val_loss": float(m.group(4)),
                    "raw": ln,
                }
            )
        if BEST_RE.search(ln):
            best_hits += 1
        if DONE_RE.search(ln):
            done = True

    latest_iter = iters[-1] if iters else None
    latest_epoch = epochs[-1] if epochs else None
    total_epochs = latest_epoch["total_epochs"] if latest_epoch else 30
    if latest_iter:
        epoch = latest_iter["epoch"]
        it = latest_iter["iter"]
        ip = latest_iter["iters_per_epoch"]
        # 整体进度：已完成 epoch + 当前 epoch 内比例
        overall = ((epoch - 1) + it / max(ip, 1)) / max(total_epochs, 1)
        percent = round(min(100.0, overall * 100), 2)
    elif latest_epoch:
        percent = round(latest_epoch["epoch"] / max(latest_epoch["total_epochs"], 1) * 100, 2)
        epoch = latest_epoch["epoch"]
        it = ip = None
    else:
        percent = 0.0
        epoch = it = ip = None

    loss_series = [{"step": i, "epoch": x["epoch"], "iter": x["iter"], "loss": x["loss"]} for i, x in enumerate(iters)]
    epoch_series = [
        {"epoch": x["epoch"], "train_loss": x["train_loss"], "val_loss": x["val_loss"]} for x in epochs
    ]

    return {
        "device": device,
        "train_size": train_n,
        "val_size": val_n,
        "epoch": epoch,
        "iter": it,
        "iters_per_epoch": ip,
        "total_epochs": total_epochs,
        "percent": percent,
        "latest_loss": latest_iter["loss"] if latest_iter else None,
        "latest_train_loss": latest_epoch["train_loss"] if latest_epoch else None,
        "latest_val_loss": latest_epoch["val_loss"] if latest_epoch else None,
        "best_updates": best_hits,
        "done": done,
        "loss_series": loss_series[-200:],
        "epoch_series": epoch_series,
        "recent_logs": body_lines[-40:],
    }


def _checkpoint_info() -> dict:
    best = CHECKPOINT_DIR / "maskrcnn_pcb_best.pth"
    last = CHECKPOINT_DIR / "maskrcnn_pcb_last.pth"
    info = {}
    for name, path in (("best", best), ("last", last)):
        if path.exists() and path.stat().st_size > 0:
            info[name] = {
                "path": str(path),
                "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
                "mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
            }
        else:
            info[name] = None
    return info


@app.get("/api/train/status")
def train_status():
    # 1) 优先 progress.json（训练脚本写出）
    # 2) outputs/train.log
    # 3) Cursor 终端日志
    source = None
    text = ""
    running_hint = False

    if PROGRESS_JSON.exists():
        try:
            data = json.loads(PROGRESS_JSON.read_text(encoding="utf-8"))
            data["source"] = str(PROGRESS_JSON)
            data["checkpoints"] = _checkpoint_info()
            data["updated_at"] = datetime.now().isoformat(timespec="seconds")
            return data
        except Exception:
            pass

    if TRAIN_LOG.exists() and TRAIN_LOG.stat().st_size > 0:
        source = str(TRAIN_LOG)
        text = _read_text(TRAIN_LOG)
    else:
        term = _find_terminal_log()
        if term:
            source = str(term)
            text = _read_text(term)
            running_hint = "status: running" in text.lower()

    parsed = _parse_log(text)
    parsed.update(
        {
            "source": source,
            "running": running_hint or (not parsed["done"] and parsed["latest_loss"] is not None),
            "checkpoints": _checkpoint_info(),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    return parsed


@app.get("/")
@app.get("/train")
@app.get("/train.html")
def train_page():
    page = FRONTEND_DIR / "train.html"
    if not page.exists():
        return {"detail": "train.html missing"}
    return FileResponse(page)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def run():
    import uvicorn

    port = int(os.getenv("PCB_TRAIN_PORT", "8001"))
    uvicorn.run("backend.train_monitor:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    run()
