"""FastAPI：图像上传、推理、质检判定、记录查询与报表导出。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import database as db
from configs.config import API, CLASS_CN, CLASS_NAMES, RESULT_DIR, UPLOAD_DIR
from inference.predictor import get_predictor
from utils.io_utils import imwrite_unicode

FRONTEND_DIR = ROOT / "frontend"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

db.init_db()
app = FastAPI(title=API["title"], version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_image(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(status_code=400, detail="图片内容为空")
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法解析图片，请上传 jpg/png")
    return image


def _imwrite(path: Path, image: np.ndarray) -> None:
    if not imwrite_unicode(path, image):
        raise HTTPException(status_code=500, detail="图片编码失败")


def _record_to_dict(rec) -> dict:
    return {
        "id": rec.id,
        "filename": rec.filename,
        "original_path": rec.original_path,
        "annotated_path": rec.annotated_path,
        "judgment": rec.judgment,
        "total_defects": rec.total_defects,
        "total_area_px": rec.total_area_px,
        "defects": json.loads(rec.defect_json or "[]"),
        "metrics": json.loads(rec.metrics_json or "{}"),
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
        "original_url": f"/files/uploads/{Path(rec.original_path).name}",
        "annotated_url": (
            f"/files/results/{Path(rec.annotated_path).name}"
            if rec.annotated_path
            else None
        ),
    }


@app.get("/api/health")
def health():
    predictor = get_predictor()
    return {
        "status": "ok",
        "model_ready": predictor.ready,
        "weights": str(predictor.weights_path) if predictor.weights_path.exists() else None,
        "device": str(predictor.device),
        "classes": [c for c in CLASS_NAMES if c != "background"],
        "class_cn": CLASS_CN,
    }


@app.post("/api/inspect")
async def inspect(
    file: UploadFile = File(...),
    enable_align: bool = Form(True),
    enable_enhance: bool = Form(True),
    score_thresh: float = Form(0.5),
):
    raw = await file.read()
    image = _decode_image(raw)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = Path(file.filename or "pcb.jpg").name
    stem = Path(safe_name).stem

    original_name = f"{stem}_{stamp}_raw.jpg"
    annotated_name = f"{stem}_{stamp}_ann.jpg"
    original_path = UPLOAD_DIR / original_name
    annotated_path = RESULT_DIR / annotated_name
    _imwrite(original_path, image)

    predictor = get_predictor()
    predictor.score_thresh = score_thresh
    result = predictor.predict(
        image,
        filename=safe_name,
        enable_align=enable_align,
        enable_enhance=enable_enhance,
    )
    _imwrite(annotated_path, result["image_annotated"])

    metrics = {
        "per_class": result["per_class"],
        "ng_reasons": result["ng_reasons"],
        "preprocess": result["preprocess"],
        "model_ready": result["model_ready"],
        "score_thresh": score_thresh,
    }
    rec = db.save_record(
        filename=safe_name,
        original_path=str(original_path),
        annotated_path=str(annotated_path),
        judgment=result["judgment"],
        total_defects=result["total_defects"],
        total_area_px=result["total_area_px"],
        defects=result["defects"],
        metrics=metrics,
    )

    payload = _record_to_dict(rec)
    payload["warning"] = None
    if not result["model_ready"]:
        payload["warning"] = "尚未加载微调权重，请先运行 train/train.py 训练模型"
    return payload


@app.get("/api/records")
def records(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    judgment: str | None = Query(None),
):
    total, rows = db.list_records(limit=limit, offset=offset, judgment=judgment)
    return {"total": total, "items": [_record_to_dict(r) for r in rows]}


@app.get("/api/records/{record_id}")
def record_detail(record_id: int):
    rec = db.get_record(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="记录不存在")
    return _record_to_dict(rec)


@app.delete("/api/records/{record_id}")
def record_delete(record_id: int):
    ok = db.delete_record(record_id)
    if not ok:
        raise HTTPException(status_code=404, detail="记录不存在")
    return {"ok": True}


@app.get("/api/export/csv")
def export_csv():
    content = db.export_records_csv()
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=pcb_inspection_report.csv"},
    )


@app.get("/files/uploads/{name}")
def serve_upload(name: str):
    path = UPLOAD_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(path)


@app.get("/files/results/{name}")
def serve_result(name: str):
    path = RESULT_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(path)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def run():
    import uvicorn

    uvicorn.run("backend.app:app", host=API["host"], port=API["port"], reload=False)


if __name__ == "__main__":
    run()
