from fastapi import APIRouter

from app.api.routes.predict import router as predict_router
# from app.api.routes.analysis import router as analysis_router  # if exists

api_router = APIRouter()

api_router.include_router(predict_router)
# api_router.include_router(analysis_router)