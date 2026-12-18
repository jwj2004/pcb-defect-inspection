"""检测记录入库：支持 SQLite / MySQL。"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    desc,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from configs.config import DB

Base = declarative_base()


class InspectionRecord(Base):
    __tablename__ = "inspection_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    original_path = Column(String(512), nullable=False)
    annotated_path = Column(String(512), nullable=True)
    judgment = Column(String(32), nullable=False, index=True)
    total_defects = Column(Integer, default=0)
    total_area_px = Column(Float, default=0.0)
    defect_json = Column(Text)  # 缺陷明细 JSON
    metrics_json = Column(Text)  # 各类统计 / 预处理信息
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


def _database_url() -> str:
    if DB["dialect"] == "mysql":
        return (
            f"mysql+pymysql://{DB['mysql_user']}:{DB['mysql_password']}"
            f"@{DB['mysql_host']}:{DB['mysql_port']}/{DB['mysql_database']}?charset=utf8mb4"
        )
    return f"sqlite:///{DB['sqlite_path']}"


engine = create_engine(
    _database_url(),
    echo=False,
    future=True,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db():
    Base.metadata.create_all(bind=engine)


def save_record(
    filename: str,
    original_path: str,
    annotated_path: str,
    judgment: str,
    total_defects: int,
    total_area_px: float,
    defects: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> InspectionRecord:
    session = SessionLocal()
    try:
        rec = InspectionRecord(
            filename=filename,
            original_path=original_path,
            annotated_path=annotated_path,
            judgment=judgment,
            total_defects=total_defects,
            total_area_px=total_area_px,
            defect_json=json.dumps(defects, ensure_ascii=False),
            metrics_json=json.dumps(metrics, ensure_ascii=False),
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)
        return rec
    finally:
        session.close()


def list_records(limit: int = 50, offset: int = 0, judgment: str | None = None):
    session = SessionLocal()
    try:
        q = session.query(InspectionRecord).order_by(desc(InspectionRecord.id))
        if judgment:
            q = q.filter(InspectionRecord.judgment == judgment)
        total = q.count()
        rows = q.offset(offset).limit(limit).all()
        return total, rows
    finally:
        session.close()


def get_record(record_id: int) -> InspectionRecord | None:
    session = SessionLocal()
    try:
        return session.get(InspectionRecord, record_id)
    finally:
        session.close()


def delete_record(record_id: int) -> bool:
    session = SessionLocal()
    try:
        rec = session.get(InspectionRecord, record_id)
        if not rec:
            return False
        session.delete(rec)
        session.commit()
        return True
    finally:
        session.close()


def export_records_csv() -> str:
    import csv
    import io

    session = SessionLocal()
    try:
        rows = session.query(InspectionRecord).order_by(InspectionRecord.id).all()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "filename",
                "judgment",
                "total_defects",
                "total_area_px",
                "created_at",
                "defects",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.id,
                    r.filename,
                    r.judgment,
                    r.total_defects,
                    r.total_area_px,
                    r.created_at.isoformat() if r.created_at else "",
                    r.defect_json,
                ]
            )
        return buf.getvalue()
    finally:
        session.close()
