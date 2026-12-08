"""SQLAlchemy logging layer for Sugarcane v2 (PostgreSQL in Docker/AWS, SQLite locally)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "sugarcane_v2.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB.as_posix()}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class InferenceLog(Base):
    __tablename__ = "sugarcane_inference_logs"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(200), nullable=False)
    predicted_class = Column(String(40), nullable=False)
    confidence = Column(Float, nullable=False)
    model_mode = Column(String(60), nullable=False)
    latency_ms = Column(Float, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


def init_db() -> None:
    DEFAULT_DB.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
