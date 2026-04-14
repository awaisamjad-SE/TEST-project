from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, HttpUrl


class Language(str, Enum):
    en = "en"
    ur = "ur"


class Level(str, Enum):
    word = "word"
    sentence = "sentence"


class ModelKey(str, Enum):
    word_en = "word_en"
    sentence_en = "sentence_en"
    word_ur = "word_ur"
    sentence_ur = "sentence_ur"


class PredictBySelectionRequest(BaseModel):
    imageUrl: HttpUrl
    language: Language
    level: Level


class PredictByModelRequest(BaseModel):
    imageUrl: HttpUrl


class PredictResponse(BaseModel):
    prediction: str
    probability: float = Field(ge=0.0, le=1.0)
    confidence_percent: float = Field(ge=0.0, le=100.0)
    model_key: ModelKey


class HealthResponse(BaseModel):
    status: str
    model_root: str
    loaded_models: list[ModelKey]
    unavailable_models: dict[ModelKey, str]


class AvailableModelsResponse(BaseModel):
    available: list[ModelKey]
    unavailable: dict[ModelKey, str]
