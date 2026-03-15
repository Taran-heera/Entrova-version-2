"""
Core data models for Entrova AI framework.
Defines structures for candidates, scoring, synthesis, training, and deployment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional, List, Dict


class ModelType(str, Enum):
    """Supported model types for training."""
    TEXT_CLASSIFICATION = "text_classification"
    TOPIC_PREDICTION = "topic_prediction"
    ANOMALY_DETECTION = "anomaly_detection"
    SENTIMENT_ANALYSIS = "sentiment_analysis"


class DeploymentStatus(str, Enum):
    """Status of deployment."""
    PENDING = "pending"
    DEPLOYED = "deployed"
    FAILED = "failed"
    ARCHIVED = "archived"


@dataclass
class NicheCandidate:
    """Discovered data niche candidate."""
    source_url: str
    topic: str
    description: str
    content: str
    discovered_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "source_url": self.source_url,
            "topic": self.topic,
            "description": self.description,
            "content": self.content,
            "discovered_at": self.discovered_at.isoformat(),
        }


@dataclass
class ScoredCandidate:
    """Ranked candidate with entropy score."""
    candidate: NicheCandidate
    entropy_score: float  # 0-1
    novelty_score: float
    sparsity_score: float
    uncertainty_score: float
    information_gap_score: float  # Combined score
    rank: int
    
    def to_dict(self) -> dict:
        return {
            "candidate": self.candidate.to_dict(),
            "entropy_score": self.entropy_score,
            "novelty_score": self.novelty_score,
            "sparsity_score": self.sparsity_score,
            "uncertainty_score": self.uncertainty_score,
            "information_gap_score": self.information_gap_score,
            "rank": self.rank,
        }


@dataclass
class SyntheticDataset:
    """Generated synthetic dataset."""
    name: str
    description: str
    topic: str
    model_type: ModelType
    samples: List[Dict[str, Any]]  # List of {text, label, confidence}
    size: int
    generated_at: datetime = field(default_factory=datetime.now)
    source_candidate: Optional[NicheCandidate] = None
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "topic": self.topic,
            "model_type": self.model_type.value,
            "samples_count": len(self.samples),
            "size": self.size,
            "generated_at": self.generated_at.isoformat(),
            "samples": self.samples[:10],  # First 10 as preview
        }


@dataclass
class TrainedModel:
    """Trained ML model metadata."""
    model_id: str
    model_name: str
    model_type: ModelType
    topic: str
    dataset_name: str
    parameters: Dict[str, Any]
    model_path: str
    tokenizer_path: Optional[str]
    vectorizer_path: Optional[str]
    trained_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "model_type": self.model_type.value,
            "topic": self.topic,
            "dataset_name": self.dataset_name,
            "parameters": self.parameters,
            "trained_at": self.trained_at.isoformat(),
        }


@dataclass
class ModelEvaluation:
    """Model evaluation metrics."""
    model_id: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc_score: Optional[float] = None
    loss: Optional[float] = None
    confidence_mean: float = 0.0
    confidence_std: float = 0.0
    evaluated_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "auc_score": self.auc_score,
            "loss": self.loss,
            "confidence_mean": self.confidence_mean,
            "confidence_std": self.confidence_std,
            "evaluated_at": self.evaluated_at.isoformat(),
        }


@dataclass
class EconomicScore:
    """Economic viability assessment."""
    model_id: str
    search_trend_score: float  # 0-1: How often searched
    github_activity_score: float  # 0-1: GitHub interest
    novelty_score: float  # 0-1: How novel
    api_demand_score: float  # 0-1: Potential API demand
    total_economic_score: float  # 0-1: Overall viability
    deployment_priority: int  # 1-10: Priority level
    estimated_market_potential: str  # "low", "medium", "high"
    computed_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "search_trend_score": self.search_trend_score,
            "github_activity_score": self.github_activity_score,
            "novelty_score": self.novelty_score,
            "api_demand_score": self.api_demand_score,
            "total_economic_score": self.total_economic_score,
            "deployment_priority": self.deployment_priority,
            "estimated_market_potential": self.estimated_market_potential,
            "computed_at": self.computed_at.isoformat(),
        }


@dataclass
class Deployment:
    """Deployment manifest."""
    model_id: str
    deployment_id: str
    model_name: str
    model_type: ModelType
    topic: str
    status: DeploymentStatus
    api_endpoint: Optional[str] = None
    model_url: Optional[str] = None
    version: str = "1.0.0"
    environment: str = "production"
    deployed_at: Optional[datetime] = None
    retired_at: Optional[datetime] = None
    
    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "deployment_id": self.deployment_id,
            "model_name": self.model_name,
            "model_type": self.model_type.value,
            "topic": self.topic,
            "status": self.status.value,
            "api_endpoint": self.api_endpoint,
            "model_url": self.model_url,
            "version": self.version,
            "environment": self.environment,
            "deployed_at": self.deployed_at.isoformat() if self.deployed_at else None,
        }


@dataclass
class PipelineExecutionLog:
    """Log of a complete pipeline execution."""
    execution_id: str
    started_at: datetime
    ended_at: Optional[datetime] = None
    status: str = "in_progress"  # in_progress, completed, failed
    candidates_scouted: int = 0
    high_entropy_topics: int = 0
    datasets_generated: int = 0
    models_trained: int = 0
    models_deployed: int = 0
    errors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "execution_id": self.execution_id,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "status": self.status,
            "candidates_scouted": self.candidates_scouted,
            "high_entropy_topics": self.high_entropy_topics,
            "datasets_generated": self.datasets_generated,
            "models_trained": self.models_trained,
            "models_deployed": self.models_deployed,
            "errors": self.errors,
        }


@dataclass
class ModelCard:
    """Model card for documentation."""
    model_id: str
    model_name: str
    description: str
    model_type: ModelType
    topic: str
    intended_use: str
    training_data: str
    performance_metrics: Dict[str, float]
    limitations: List[str]
    ethical_considerations: List[str]
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "description": self.description,
            "model_type": self.model_type.value,
            "topic": self.topic,
            "intended_use": self.intended_use,
            "training_data": self.training_data,
            "performance_metrics": self.performance_metrics,
            "limitations": self.limitations,
            "ethical_considerations": self.ethical_considerations,
            "created_at": self.created_at.isoformat(),
        }
