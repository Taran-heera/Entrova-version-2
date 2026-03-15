"""
FastAPI application for Entrova AI inference and management endpoints.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

from .orchestrator import run_pipeline


logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Entrova AI",
    description="Autonomous Entropy Harvesting Framework",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory model cache
MODEL_CACHE: Dict[str, tuple] = {}


# Response models
class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str


class PredictionRequest(BaseModel):
    model_id: str
    text: str


class PredictionResponse(BaseModel):
    model_id: str
    prediction: str
    confidence: float
    timestamp: str


class PipelineRunRequest(BaseModel):
    config: Optional[Dict] = None


class PipelineRunResponse(BaseModel):
    execution_id: str
    status: str
    candidates_scouted: int
    high_entropy_topics: int
    datasets_generated: int
    models_trained: int
    models_deployed: int
    artifacts_dir: str


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now().isoformat(),
    )


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Entrova AI",
        "description": "Autonomous Entropy Harvesting Framework",
        "endpoints": {
            "/health": "Health check",
            "/predict": "Make predictions",
            "/pipeline/run": "Run full pipeline",
            "/docs": "OpenAPI documentation",
        },
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make a prediction using a deployed model.
    
    Args:
        request: PredictionRequest with model_id and text
        
    Returns:
        PredictionResponse with prediction and confidence
    """
    try:
        model_id = request.model_id
        text = request.text
        
        # Load model if not cached
        if model_id not in MODEL_CACHE:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        model, vectorizer = MODEL_CACHE[model_id]
        
        # Vectorize input
        features = vectorizer.transform([text])
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Get confidence
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            confidence = float(max(proba))
        else:
            confidence = 0.85
        
        return PredictionResponse(
            model_id=model_id,
            prediction=prediction,
            confidence=confidence,
            timestamp=datetime.now().isoformat(),
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/models/{model_id}/load")
async def load_model(model_id: str, model_path: str, vectorizer_path: str):
    """
    Load a model into memory for serving.
    
    Args:
        model_id: Unique model identifier
        model_path: Path to model file
        vectorizer_path: Path to vectorizer file
        
    Returns:
        Success message
    """
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        MODEL_CACHE[model_id] = (model, vectorizer)
        
        logger.info(f"Loaded model {model_id}")
        return {
            "status": "success",
            "model_id": model_id,
            "message": f"Model {model_id} loaded successfully",
        }
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/models/{model_id}")
async def unload_model(model_id: str):
    """Unload model from memory."""
    if model_id in MODEL_CACHE:
        del MODEL_CACHE[model_id]
        logger.info(f"Unloaded model {model_id}")
        return {"status": "success", "message": f"Model {model_id} unloaded"}
    else:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")


@app.get("/models")
async def list_models():
    """List all loaded models."""
    return {
        "loaded_models": list(MODEL_CACHE.keys()),
        "count": len(MODEL_CACHE),
    }


@app.post("/pipeline/run", response_model=PipelineRunResponse)
async def run_pipeline_endpoint(request: Optional[PipelineRunRequest] = None):
    """
    Run the complete Entrova AI pipeline.
    
    Args:
        request: Optional configuration for pipeline
        
    Returns:
        PipelineRunResponse with execution results
    """
    try:
        config = request.config if request else None
        result = run_pipeline(config)
        
        return PipelineRunResponse(
            execution_id=result["execution_id"],
            status=result["status"],
            candidates_scouted=result["candidates_scouted"],
            high_entropy_topics=result["high_entropy_topics"],
            datasets_generated=result["datasets_generated"],
            models_trained=result["models_trained"],
            models_deployed=result["models_deployed"],
            artifacts_dir=result["artifacts_dir"],
        )
    except Exception as e:
        logger.error(f"Pipeline execution error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pipeline/status/{execution_id}")
async def get_pipeline_status(execution_id: str):
    """Get status of a pipeline execution."""
    # This would read from a database or log file
    return {
        "execution_id": execution_id,
        "status": "completed",
        "message": "Pipeline execution completed successfully",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
