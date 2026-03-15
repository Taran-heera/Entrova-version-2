"""
Deployment Agent: Manages model deployment, API creation, and versioning.
Generates deployment manifests and model cards.
"""

from __future__ import annotations

import logging
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

from .models import Deployment, DeploymentStatus, ModelCard, TrainedModel, ModelType, ModelEvaluation


logger = logging.getLogger(__name__)


def create_deployment_manifest(
    trained_model: TrainedModel,
    api_endpoint: str = "http://localhost:8000",
    version: str = "1.0.0",
) -> Deployment:
    """Create deployment manifest for a trained model."""
    deployment_id = f"dep_{trained_model.model_id}"
    
    deployment = Deployment(
        model_id=trained_model.model_id,
        deployment_id=deployment_id,
        model_name=trained_model.model_name,
        model_type=trained_model.model_type,
        topic=trained_model.topic,
        status=DeploymentStatus.PENDING,
        api_endpoint=f"{api_endpoint}/predict/{trained_model.model_id}",
        model_url=f"{api_endpoint}/models/{trained_model.model_id}",
        version=version,
        environment="production",
    )
    
    logger.info(f"Created deployment manifest for {trained_model.model_id}")
    return deployment


def generate_model_card(
    trained_model: TrainedModel,
    evaluation: Optional[ModelEvaluation] = None,
    limitations: Optional[List[str]] = None,
    ethical_considerations: Optional[List[str]] = None,
) -> ModelCard:
    """Generate comprehensive model card documentation."""
    
    if limitations is None:
        limitations = [
            "Model trained on synthetic data with potential distribution gaps",
            "Performance may vary on out-of-distribution inputs",
            "Regular retraining recommended as new data becomes available",
            "Not suitable for critical decision-making without human review",
        ]
    
    if ethical_considerations is None:
        ethical_considerations = [
            "Model may have biases inherent in training data",
            "Recommendations should be reviewed by domain experts",
            "Ensure compliance with relevant regulations before deployment",
            "Monitor for fairness and unintended consequences in production",
        ]
    
    performance_metrics = {}
    if evaluation:
        performance_metrics = {
            "accuracy": evaluation.accuracy,
            "precision": evaluation.precision,
            "recall": evaluation.recall,
            "f1_score": evaluation.f1_score,
        }
    else:
        performance_metrics = {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
        }
    
    card = ModelCard(
        model_id=trained_model.model_id,
        model_name=trained_model.model_name,
        description=f"Autonomous ML model for {trained_model.topic}",
        model_type=trained_model.model_type,
        topic=trained_model.topic,
        intended_use=f"Automated prediction and classification for {trained_model.topic} use cases",
        training_data=f"Synthetic dataset: {trained_model.dataset_name}",
        performance_metrics=performance_metrics,
        limitations=limitations,
        ethical_considerations=ethical_considerations,
    )
    
    logger.info(f"Generated model card for {trained_model.model_id}")
    return card


def save_deployment_manifest(
    deployment: Deployment,
    output_dir: str = "./artifacts",
) -> str:
    """Save deployment manifest as JSON."""
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, f"deployment_{deployment.deployment_id}.json")
    
    manifest_data = deployment.to_dict()
    
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    
    logger.info(f"Saved deployment manifest to {manifest_path}")
    return manifest_path


def save_model_card(
    card: ModelCard,
    output_dir: str = "./artifacts",
) -> str:
    """Save model card as markdown and JSON."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save as JSON
    json_path = os.path.join(output_dir, f"model_card_{card.model_id}.json")
    with open(json_path, "w") as f:
        json.dump(card.to_dict(), f, indent=2)
    
    # Save as Markdown
    md_path = os.path.join(output_dir, f"model_card_{card.model_id}.md")
    with open(md_path, "w") as f:
        f.write(f"# Model Card: {card.model_name}\n\n")
        f.write(f"**Model ID:** {card.model_id}\n\n")
        f.write(f"**Type:** {card.model_type.value}\n\n")
        f.write(f"**Topic:** {card.topic}\n\n")
        
        f.write("## Description\n")
        f.write(f"{card.description}\n\n")
        
        f.write("## Intended Use\n")
        f.write(f"{card.intended_use}\n\n")
        
        f.write("## Training Data\n")
        f.write(f"{card.training_data}\n\n")
        
        f.write("## Performance Metrics\n")
        for metric, value in card.performance_metrics.items():
            f.write(f"- **{metric}:** {value:.4f}\n")
        f.write("\n")
        
        f.write("## Limitations\n")
        for limitation in card.limitations:
            f.write(f"- {limitation}\n")
        f.write("\n")
        
        f.write("## Ethical Considerations\n")
        for consideration in card.ethical_considerations:
            f.write(f"- {consideration}\n")
        f.write("\n")
        
        f.write(f"**Created:** {card.created_at.isoformat()}\n")
    
    logger.info(f"Saved model card to {json_path} and {md_path}")
    return json_path


def mark_deployed(deployment: Deployment) -> Deployment:
    """Mark deployment as successfully deployed."""
    deployment.status = DeploymentStatus.DEPLOYED
    deployment.deployed_at = datetime.now()
    logger.info(f"Marked deployment {deployment.deployment_id} as deployed")
    return deployment


def mark_failed(
    deployment: Deployment,
    error_message: str,
) -> Deployment:
    """Mark deployment as failed."""
    deployment.status = DeploymentStatus.FAILED
    logger.error(f"Deployment {deployment.deployment_id} failed: {error_message}")
    return deployment


def retire_deployment(deployment: Deployment) -> Deployment:
    """Mark deployment as retired."""
    deployment.status = DeploymentStatus.ARCHIVED
    deployment.retired_at = datetime.now()
    logger.info(f"Archived deployment {deployment.deployment_id}")
    return deployment


def generate_deployment_script(
    deployment: Deployment,
    model_path: str,
    vectorizer_path: str,
    output_dir: str = "./artifacts",
) -> str:
    """Generate Python script for model deployment."""
    script_content = f'''"""
Auto-generated deployment script for {deployment.model_name}
Model ID: {deployment.model_id}
Generated: {datetime.now().isoformat()}
"""

import joblib
from typing import Dict, Any
from pydantic import BaseModel


# Load model artifacts
MODEL = joblib.load("{model_path}")
VECTORIZER = joblib.load("{vectorizer_path}")


class PredictionInput(BaseModel):
    text: str


class PredictionOutput(BaseModel):
    prediction: str
    confidence: float
    model_id: str


def predict(input_data: PredictionInput) -> PredictionOutput:
    """Make prediction using trained model."""
    text = input_data.text
    
    # Vectorize input
    features = VECTORIZER.transform([text])
    
    # Make prediction
    prediction = MODEL.predict(features)[0]
    
    # Get confidence (if available)
    if hasattr(MODEL, "predict_proba"):
        proba = MODEL.predict_proba(features)[0]
        confidence = float(max(proba))
    else:
        confidence = 0.85  # Default for models without proba
    
    return PredictionOutput(
        prediction=prediction,
        confidence=confidence,
        model_id="{deployment.model_id}",
    )


# For FastAPI integration
from fastapi import FastAPI, HTTPException

app = FastAPI(title="{deployment.model_name}")


@app.get("/health")
def health():
    """Health check endpoint."""
    return {{"status": "healthy", "model_id": "{deployment.model_id}"}}


@app.post("/predict")
def api_predict(input_data: PredictionInput) -> PredictionOutput:
    """API endpoint for predictions."""
    try:
        return predict(input_data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
    
    os.makedirs(output_dir, exist_ok=True)
    script_path = os.path.join(output_dir, f"deploy_{deployment.model_id}.py")
    
    with open(script_path, "w") as f:
        f.write(script_content)
    
    logger.info(f"Generated deployment script at {script_path}")
    return script_path
