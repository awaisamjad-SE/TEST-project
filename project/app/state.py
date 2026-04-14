from __future__ import annotations

from app.core.config import settings
from app.services.inference import ModelManager

model_manager = ModelManager(model_root=settings.model_root)
