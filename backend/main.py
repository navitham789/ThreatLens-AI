
import os
from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml_models.threat_detector import ThreatDetector

from backend.database import (
    initialize_database,
    save_detection,
    get_alerts,
    get_statistics,
    check_database_connection
)


# ==========================================================
# THREATLENS AI - FASTAPI BACKEND
# ==========================================================


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nStarting ThreatLens AI backend...")

    initialize_database()

    app.state.detector = ThreatDetector()

    print("ThreatLens AI backend is ready!")

    yield

    print("ThreatLens AI backend shutting down.")


app = FastAPI(
    title="ThreatLens AI",
    description="AI-powered Network Intrusion Detection System",
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================================
# CORS CONFIGURATION
# ==========================================================

APP_ENV = os.getenv("APP_ENV", "development").lower()

allowed_origins = []

# Allow localhost only during development.
if APP_ENV != "production":
    allowed_origins.extend([
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ])

# Add authorised frontend URLs through environment variables.
# Multiple origins can be separated by commas.
# Example:
# FRONTEND_ORIGINS=https://your-app.vercel.app,https://www.yourdomain.com

configured_origins = os.getenv("FRONTEND_ORIGINS", "")

if configured_origins:
    extra_origins = [
        origin.strip().rstrip("/")
        for origin in configured_origins.split(",")
        if origin.strip()
    ]

    allowed_origins.extend(extra_origins)

# Remove duplicate origins.
allowed_origins = list(dict.fromkeys(allowed_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================================
# REQUEST VALIDATION
# ==========================================================

class PredictRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    features: dict[str, float] | None = None

    records: list[dict[str, float]] | None = Field(
        default=None,
        min_length=1,
        max_length=100
    )

    @model_validator(mode="after")
    def validate_request_format(self):

        if (self.features is None) == (self.records is None):
            raise ValueError(
                "Provide either 'features' for one record "
                "or 'records' for multiple records."
            )

        return self


# ==========================================================
# ROOT ENDPOINT
# ==========================================================

@app.get("/")
def home():

    return {
        "project": "ThreatLens AI",
        "tagline": "See Every Threat. Secure Every Connection.",
        "message": "ThreatLens AI backend is running!",
        "status": "online"
    }


# ==========================================================
# HEALTH CHECK
# ==========================================================

@app.get("/health")
def health_check():

    detector = getattr(app.state, "detector", None)

    detector_loaded = (
        detector is not None
        and detector.is_ready
    )

    database_connected = check_database_connection()

    return {
        "backend": "online",
        "database": (
            "connected" if database_connected else "disconnected"
        ),
        "ml_models": (
            "loaded" if detector_loaded else "not ready"
        ),
        "healthy": detector_loaded and database_connected
    }


# ==========================================================
# NETWORK TRAFFIC PREDICTION
# ==========================================================

@app.post("/predict")
def predict_traffic(request: PredictRequest):

    try:

        traffic_records = (
            [request.features]
            if request.features is not None
            else request.records
        )

        if not traffic_records:
            raise ValueError("No traffic records provided.")

        traffic = pd.DataFrame(traffic_records)

        results = app.state.detector.predict(traffic)

        detections = []

        for _, row in results.iterrows():

            result = row.to_dict()

            saved_record = save_detection(result)

            detections.append({
                "detection_id": saved_record["id"],
                "timestamp": saved_record["timestamp"],
                "detection": result
            })

        return {
            "success": True,
            "total_records": len(detections),
            "detections": detections
        }

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error."
        )


# ==========================================================
# ALERT HISTORY
# ==========================================================

@app.get("/alerts")
def alerts(
    limit: int = Query(default=50, ge=1, le=500)
):

    records = get_alerts(limit)

    return {
        "total_alerts": len(records),
        "alerts": records
    }


# ==========================================================
# DASHBOARD STATISTICS
# ==========================================================

@app.get("/stats")
def statistics():

    return get_statistics()


# ==========================================================
# APPLICATION INFORMATION
# ==========================================================

@app.get("/about")
def about():

    return {
        "project": "ThreatLens AI",
        "version": "1.0.0",
        "models": [
            "Random Forest",
            "Isolation Forest"
        ],
        "input_features": 70,
        "maximum_batch_size": 100,
        "detection_statuses": [
            "ATTACK_DETECTED",
            "ANOMALY_REVIEW",
            "BENIGN"
        ]
    }
