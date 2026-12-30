"""
FastAPI application entrypoint for AI-Assisted Pre-Encryption Ransomware Detection.
Integrates Bi-LSTM temporal sequence detection with the Random Forest baseline.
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
from backend.api.routes_models import router as models_router
from backend.api.routes_monitor import router as monitor_router
from backend.services.system_manager import system_manager
from ml.train_model import train_and_evaluate
from monitoring.demo_generator import prepare_test_environment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ransomware_defense.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing Pre-Encryption Ransomware Detection backend...")
    init_db()
    prepare_test_environment(settings.monitored_directory)

    if not MODEL_PATH.exists():
        logger.info("Random Forest artifact not found. Training initial baseline model...")
        try:
            train_and_evaluate()
        except Exception as e:
            logger.error(f"Failed to auto-train baseline RF model: {e}")

    lstm_status = system_manager.detection_engine.lstm_predictor.get_status()
    logger.info(
        f"ML Status -> RF: {'READY' if system_manager.detection_engine.predictor.model is not None else 'MISSING'} | "
        f"Bi-LSTM: {'READY' if lstm_status['available'] else 'UNAVAILABLE (' + str(lstm_status['load_error']) + ')'} | "
        f"Active mode: {system_manager.detection_engine.active_model}"
    )

    logger.info(f"Starting file & detection monitoring on: {settings.monitored_directory}")
    system_manager.start_monitoring(settings.monitored_directory)

    yield

    logger.info("Shutting down Pre-Encryption Ransomware Detection backend...")
    system_manager.stop_monitoring()


app = FastAPI(
    title=settings.app_name,
    version="2.0.0",
    description=(
        "Defensive cybersecurity API for AI-assisted pre-encryption ransomware detection. "
        "Combines Watchdog file monitoring, psutil process telemetry, a macOS-native 10-feature "
        "Bi-LSTM temporal sequence classifier, and a Random Forest baseline classifier."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(monitor_router)
app.include_router(events_router)
app.include_router(models_router)
app.include_router(demo_router)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host=settings.api_host, port=settings.api_port, reload=False)
