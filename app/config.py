from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEDFORGE_", case_sensitive=False)

    app_title: str = "MedForge"
    log_level: str = "INFO"

    storage_mode: Literal["db", "memory"] = Field(
        default="db", validation_alias=AliasChoices("MEDFORGE_STORAGE_MODE", "STORAGE_MODE")
    )
    database_url: str | None = Field(
        default=None, validation_alias=AliasChoices("DATABASE_URL", "MEDFORGE_DATABASE_URL")
    )

    cpic_pdf_url: str = (
        "https://files.cpicpgx.org/data/guideline/publication/clopidogrel/2022/35034351.pdf"
    )
    cpic_pdf_path: str = "docs/cpic_clopidogrel_cyp2c19_2022.pdf"

    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ddi_model: str = "jialicheng/ddi_biobert"

    openai_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "MEDFORGE_OPENAI_API_KEY")
    )
    openai_model: str = Field(default="gpt-4o-mini", validation_alias=AliasChoices("MEDFORGE_OPENAI_MODEL", "OPENAI_MODEL"))
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("MEDFORGE_OPENAI_BASE_URL", "OPENAI_BASE_URL"),
    )


def get_settings() -> Settings:
    # Auto-load local .env so users don't need to export vars each run.
    # This is a local dev convenience; Docker/CI can still use real env vars.
    try:
        from dotenv import load_dotenv  # type: ignore

        root = Path(__file__).resolve().parents[1]  # medforge/
        load_dotenv(root / ".env", override=False)
    except Exception:
        pass

    s = Settings()  # type: ignore[call-arg]
    # Belt-and-suspenders: some launchers don't propagate env aliases reliably.
    # If OPENAI_API_KEY is present, default to OpenAI wording layer automatically.
    if not s.openai_api_key:
        s.openai_api_key = (os.getenv("OPENAI_API_KEY") or os.getenv("MEDFORGE_OPENAI_API_KEY") or "").strip() or None
    if not s.openai_model:
        s.openai_model = (os.getenv("OPENAI_MODEL") or os.getenv("MEDFORGE_OPENAI_MODEL") or "gpt-4o-mini").strip()
    if not s.openai_base_url:
        s.openai_base_url = (os.getenv("OPENAI_BASE_URL") or os.getenv("MEDFORGE_OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
    return s

