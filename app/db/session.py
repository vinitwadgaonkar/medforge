from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

_ENGINE = None
_SESSIONMAKER = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        settings = get_settings()
        if not settings.database_url:
            raise RuntimeError("DATABASE_URL is required for DB mode")
        _ENGINE = create_engine(
            settings.database_url,
            pool_pre_ping=True,
        )
    return _ENGINE


def get_sessionmaker():
    global _SESSIONMAKER
    if _SESSIONMAKER is None:
        _SESSIONMAKER = sessionmaker(bind=get_engine(), class_=Session, expire_on_commit=False)
    return _SESSIONMAKER


def get_db() -> Generator[Session, None, None]:
    SessionLocal = get_sessionmaker()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

