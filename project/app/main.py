from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from mangum import Mangum

# Project A
from app.core.env import is_serverless
from app.api.routes import api_router

# Project B
from app.core.config import settings
from app.state import model_manager


# =========================
# LIFESPAN (MERGED LOGIC)
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    if is_serverless():
        print("🚀 Running in AWS Lambda (Serverless mode)")
    else:
        print("💻 Running locally")

    # ---- Project B: preload ML models ----
    try:
        print("📦 Preloading ML models...")
        model_manager.preload_all()
        print("✅ Models loaded successfully")
    except Exception as e:
        print(f"⚠️ Model loading failed: {e}")

    yield

    print("🛑 Application shutting down")


# =========================
# FASTAPI APP
# =========================
app = FastAPI(
    title=settings.app_name if hasattr(settings, "app_name") else "Early Write API",
    description="Unified FastAPI (CI/CD + ML Models)",
    version=settings.app_version if hasattr(settings, "app_version") else "1.0.0",
    lifespan=lifespan,
)

# =========================
# CORS (from Project B)
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# ROUTES (MERGED)
# =========================

# Project A routes
app.include_router(api_router, prefix="/api")

# Project B routes
from app.api.routes.predict import router as predict_router
app.include_router(predict_router, prefix=settings.api_prefix)


# =========================
# ROOT ENDPOINT
# =========================
@app.get("/")
def root():
    return {
        "message": "Unified FastAPI Service Running",
        "docs": "/docs",
        "health": "/health",
        "mode": "serverless" if is_serverless() else "local"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "serverless": is_serverless()
    }


# =========================
# AWS LAMBDA HANDLER
# =========================
handler = Mangum(app)