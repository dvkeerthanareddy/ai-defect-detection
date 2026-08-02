"""Web application settings.

Secrets come from the environment. The session secret has a development default
so the app runs out of the box, but it is refused in production mode — a signed
cookie is only as good as the key that signs it.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

# Repository root — this file lives at <root>/web/config.py
ROOT = Path(__file__).resolve().parent.parent

DEV_SECRET = "dev-only-insecure-secret-change-me"


@dataclass
class Settings:
    """Runtime configuration, assembled from environment variables."""

    app_name: str = "FerroScan"
    app_tagline: str = "AI Surface Inspection for Iron & Steel"
    company_name: str = "FerroScan Industrial Systems"

    environment: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    secret_key: str = field(
        default_factory=lambda: os.getenv("SECRET_KEY", DEV_SECRET)
    )
    session_cookie: str = "ferroscan_session"
    session_max_age: int = 60 * 60 * 8  # an 8-hour shift

    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{ROOT / 'web' / 'data' / 'ferroscan.db'}"
        )
    )

    # Uploaded and annotated images live outside the repo tree in git terms
    # (web/data is gitignored) but are served back through an authenticated route.
    upload_dir: Path = ROOT / "web" / "data" / "uploads"
    annotated_dir: Path = ROOT / "web" / "data" / "annotated"

    max_upload_bytes: int = 25 * 1024 * 1024  # 25 MB per image
    max_batch_files: int = 100

    # Every still-image format Pillow can decode on a normal install. The
    # extension list is only used for the file picker and a friendly early
    # error — acceptance is ultimately decided by decoding the bytes, so a
    # correctly-named file that is not an image is still rejected, and an
    # oddly-named file that *is* an image is still accepted.
    allowed_extensions: tuple = (
        ".jpg", ".jpeg", ".jpe", ".jfif",
        ".png", ".bmp", ".dib",
        ".tif", ".tiff",
        ".webp", ".gif",
        ".ppm", ".pgm", ".pbm", ".pnm",
        ".tga", ".ico", ".jp2", ".j2k",
        ".heic", ".heif", ".avif",
    )

    @property
    def is_production(self) -> bool:
        return self.environment.lower() in {"production", "prod"}

    def validate(self) -> None:
        """Fail fast on an insecure production configuration."""
        if self.is_production and self.secret_key == DEV_SECRET:
            raise RuntimeError(
                "SECRET_KEY must be set to a random value when APP_ENV=production.\n"
                f"Generate one with: python -c \"import secrets; "
                f"print(secrets.token_urlsafe(32))\"\n"
                f"Example: {secrets.token_urlsafe(32)}"
            )

    def ensure_directories(self) -> None:
        for directory in (self.upload_dir, self.annotated_dir):
            directory.mkdir(parents=True, exist_ok=True)
        # SQLite needs its parent directory to exist before the first connection.
        if self.database_url.startswith("sqlite:///"):
            Path(self.database_url.removeprefix("sqlite:///")).parent.mkdir(
                parents=True, exist_ok=True
            )


settings = Settings()
