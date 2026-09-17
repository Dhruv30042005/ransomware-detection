"""
FastAPI application entrypoint for AI-Assisted Pre-Encryption Ransomware Detection.
Provides REST APIs for real-time file/process monitoring, threat classification, and SOC dashboards.
"""

from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from config.config import MODEL_PATH, settings
from database.database import init_db
from backend.api.routes_demo import router as demo_router
from backend.api.routes_events import router as events_router
from backend.api.routes_monitor import router as monitor_router
from backend.services.system_manager import system_manager
from ml.train_model import train_and_evaluate
from monitoring.demo_generator import prepare_test_environment

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ransomware_defense.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management."""
    logger.info("Initializing Pre-Encryption Ransomware Detection backend...")
    init_db()
    prepare_test_environment(settings.monitored_directory)

    # Check and initialize ML model if not already trained
    if not MODEL_PATH.exists():
        logger.info("Trained model artifact not found. Training initial demonstration model...")
        try:
            train_and_evaluate()
        except Exception as e:
            logger.error(f"Failed to auto-train demonstration model: {e}")

    # Start monitoring on the default safe test directory
    logger.info(f"Starting file & detection monitoring on: {settings.monitored_directory}")
    system_manager.start_monitoring(settings.monitored_directory)

    yield

    logger.info("Shutting down Pre-Encryption Ransomware Detection backend...")
    system_manager.stop_monitoring()


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "Defensive cybersecurity API that detects ransomware activity BEFORE large-scale file encryption. "
        "Monitors file-system burst velocity, process behavior, extracts sliding-window behavioral features, "
        "and classifies activity using a calibrated Random Forest machine learning model."
    ),
    lifespan=lifespan
)

# Enable CORS for Streamlit and cross-origin dashboard components
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(monitor_router)
app.include_router(events_router)
app.include_router(demo_router)


@app.get("/", include_in_schema=False)
def root():
    """Redirect root to OpenAPI Swagger documentation."""
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False
    )
