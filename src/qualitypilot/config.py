"""Environment-backed application settings."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    """Resolve relative paths from the repository root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'qualitypilot.db'}")
UPLOAD_DIR = project_path(os.getenv("UPLOAD_DIR", "uploads"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "8"))
DEFAULT_REFERENCE_IMAGE = project_path(
    os.getenv("DEFAULT_REFERENCE_IMAGE", "data/samples/reference_component.png")
)
MANUAL_DIR = PROJECT_ROOT / "data" / "quality_manual"
