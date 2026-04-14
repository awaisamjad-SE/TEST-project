from __future__ import annotations

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import settings
from app.schemas.predict import (
    AvailableModelsResponse,
    HealthResponse,
    Language,
    Level,
    ModelKey,
    PredictByModelRequest,
    PredictBySelectionRequest,
    PredictResponse,
)
from app.services.image_io import ImageDownloadError, download_image_from_url
from app.services.inference import NOT_TEXT_IMAGE_MESSAGE, InferenceError, map_probability_to_label
from app.state import model_manager

router = APIRouter(tags=["prediction"])


def _infer(model_key: ModelKey, image_url: str) -> PredictResponse:
    try:
        image = download_image_from_url(image_url, timeout_seconds=settings.request_timeout_seconds)
        screening = model_manager.screen(image)
        if screening.get("is_irrelevant"):
            raise HTTPException(status_code=400, detail=NOT_TEXT_IMAGE_MESSAGE)
        probability = model_manager.predict(image=image, model_key=model_key)
    except ImageDownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InferenceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return PredictResponse(
        prediction=map_probability_to_label(probability),
        probability=round(probability, 4),
        confidence_percent=round(probability * 100.0, 2),
        model_key=model_key,
    )


def _infer_from_image_array(model_key: ModelKey, image: np.ndarray) -> PredictResponse:
    try:
        screening = model_manager.screen(image)
        if screening.get("is_irrelevant"):
            raise HTTPException(status_code=400, detail=NOT_TEXT_IMAGE_MESSAGE)
        probability = model_manager.predict(image=image, model_key=model_key)
    except InferenceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return PredictResponse(
        prediction=map_probability_to_label(probability),
        probability=round(probability, 4),
        confidence_percent=round(probability * 100.0, 2),
        model_key=model_key,
    )


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_root=str(settings.model_root),
        loaded_models=model_manager.available_models(),
        unavailable_models=model_manager.unavailable_models(),
    )


@router.get("/models", response_model=AvailableModelsResponse)
def models() -> AvailableModelsResponse:
    return AvailableModelsResponse(
        available=model_manager.available_models(),
        unavailable=model_manager.unavailable_models(),
    )


@router.post("/predict", response_model=PredictResponse)
def predict_by_selection(request: PredictBySelectionRequest) -> PredictResponse:
    model_key = ModelKey(f"{request.level.value}_{request.language.value}")
    return _infer(model_key=model_key, image_url=str(request.imageUrl))


@router.post("/predict/upload", response_model=PredictResponse)
async def predict_by_upload(
    image: UploadFile = File(...),
    language: str = Form(...),
    level: str = Form(...),
) -> PredictResponse:
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")

    content = await image.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable image")

    try:
        parsed_language = Language(language.lower())
        parsed_level = Level(level.lower())
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid language/level. Use language in {en, ur} and level in {word, sentence}",
        ) from exc

    model_key = ModelKey(f"{parsed_level.value}_{parsed_language.value}")
    return _infer_from_image_array(model_key=model_key, image=decoded)


@router.post("/predict/word/en", response_model=PredictResponse)
def predict_word_en(request: PredictByModelRequest) -> PredictResponse:
    return _infer(model_key=ModelKey.word_en, image_url=str(request.imageUrl))


@router.post("/predict/sentence/en", response_model=PredictResponse)
def predict_sentence_en(request: PredictByModelRequest) -> PredictResponse:
    return _infer(model_key=ModelKey.sentence_en, image_url=str(request.imageUrl))


@router.post("/predict/word/ur", response_model=PredictResponse)
def predict_word_ur(request: PredictByModelRequest) -> PredictResponse:
    return _infer(model_key=ModelKey.word_ur, image_url=str(request.imageUrl))


@router.post("/predict/sentence/ur", response_model=PredictResponse)
def predict_sentence_ur(request: PredictByModelRequest) -> PredictResponse:
    return _infer(model_key=ModelKey.sentence_ur, image_url=str(request.imageUrl))
