from __future__ import annotations

import os
from pathlib import Path


class Settings:
    app_name: str = "Dysgraphia FastAPI"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"

    # If not set, defaults to Fastapi-Project/models
    model_root: Path = Path(os.getenv("MODEL_ROOT", Path(__file__).resolve().parents[2] / "models"))

    # comma-separated origins for production, e.g. https://app.com,https://admin.app.com
    cors_origins_raw: str = os.getenv("CORS_ORIGINS", "*")

    request_timeout_seconds: int = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "20"))

    @property
    def cors_origins(self) -> list[str]:
        if self.cors_origins_raw.strip() == "*":
            return ["*"]
        return [item.strip() for item in self.cors_origins_raw.split(",") if item.strip()]


settings = Settings()
