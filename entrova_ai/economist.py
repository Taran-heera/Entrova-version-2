"""
Economist Agent: Estimates economic potential and deployment ROI for trained models.
Allocates compute resources based on predicted value and market potential.
"""

from __future__ import annotations

import logging
import hashlib
from typing import List, Dict, Optional, Any

from .models import EconomicScore, ModelEvaluation, TrainedModel


logger = logging.getLogger(__name__)


def _deterministic_score(text: str, salt: str, seed: int = 42) -> float:
    """Generate deterministic score from text for reproducibility."""
    digest = hashlib.sha256(f"{text}-{salt}-{seed}".encode()).hexdigest()
    return float(int(digest[:8], 16)) / 0xFFFFFFFF


def estimate_search_trend_score(topic: str) -> float:
    """
    Estimate search trend score based on topic characteristics.
    Simulates Google Trends-like analysis.
    """
    # Topics with certain keywords get higher trend scores
    high_trend_keywords = ["ai", "ml", "disease", "anomaly", "security", "healthcare"]
    low_trend_keywords = ["niche", "hyperlocal", "fragmented"]
    
    score = 0.5  # Base score
    topic_lower = topic.lower()
    
    for keyword in high_trend_keywords:
        if keyword in topic_lower:
            score += 0.15
    
    for keyword in low_trend_keywords:
        if keyword in topic_lower:
            score -= 0.10
    
    # Add deterministic variation
    score += 0.1 * _deterministic_score(topic, "trend")
    return max(0.1, min(1.0, score))


def estimate_github_activity_score(topic: str) -> float:
    """Estimate GitHub activity and community interest."""
    # Topics with active communities get higher scores
    active_keywords = ["optimization", "detection", "classification", "prediction", "learning"]
    niche_keywords = ["hyperlocal", "underrepresented", "fragmented"]
    
    score = 0.4  # Base score
    topic_lower = topic.lower()
    
    for keyword in active_keywords:
        if keyword in topic_lower:
            score += 0.12
    
    for keyword in niche_keywords:
        if keyword in topic_lower:
            score -= 0.08
    
    # Add deterministic variation
    score += 0.1 * _deterministic_score(topic, "github")
    return max(0.1, min(1.0, score))


def estimate_api_demand_score(
    topic: str,
    evaluation: Optional[ModelEvaluation] = None,
) -> float:
    """
    Estimate API demand based on topic and model performance.
    BaaS (Backend-as-a-Service) potential.
    """
    # Topics with practical applications get higher demand
    practical_keywords = ["detection", "classification", "prediction", "analysis", "optimization"]
    research_keywords = ["novel", "experimental", "proof"]
    
    score = 0.3  # Base score
    topic_lower = topic.lower()
    
    for keyword in practical_keywords:
        if keyword in topic_lower:
            score += 0.15
    
    for keyword in research_keywords:
        if keyword in topic_lower:
            score -= 0.10
    
    # Boost if model performance is good
    if evaluation and evaluation.f1_score > 0.85:
        score += 0.15
    
    score += 0.1 * _deterministic_score(topic, "demand")
    return max(0.1, min(1.0, score))


def estimate_novelty_score(
    topic: str,
    sparsity_score: float = 0.5,
) -> float:
    """
    Estimate how novel/unique the topic is in the market.
    Higher novelty = less competition.
    """
    # Niche topics have higher novelty
    niche_score = sparsity_score  # Reuse entropy sparsity
    
    # Adjust based on topic characteristics
    common_keywords = ["classification", "prediction", "detection"]
    novel_keywords = ["hyperlocal", "underrepresented", "emerging"]
    
    topic_lower = topic.lower()
    novelty = 0.5
    
    for keyword in novel_keywords:
        if keyword in topic_lower:
            novelty += 0.15
    
    for keyword in common_keywords:
        if keyword in topic_lower:
            novelty -= 0.10
    
    return max(0.1, min(1.0, niche_score * 0.5 + novelty * 0.5))


def calculate_economic_score(
    trained_model: TrainedModel,
    evaluation: Optional[ModelEvaluation] = None,
    entropy_sparsity: float = 0.6,
    weights: Optional[Dict[str, float]] = None,
) -> EconomicScore:
    """
    Calculate comprehensive economic viability score.
    
    Args:
        trained_model: TrainedModel to evaluate
        evaluation: ModelEvaluation if available
        entropy_sparsity: Sparsity score from entropy analysis
        weights: Component weights
        
    Returns:
        EconomicScore with deployment recommendation
    """
    if weights is None:
        weights = {
            "search_trend": 0.20,
            "github_activity": 0.15,
            "novelty": 0.25,
            "api_demand": 0.40,
        }
    
    # Calculate component scores
    search_trend = estimate_search_trend_score(trained_model.topic)
    github_activity = estimate_github_activity_score(trained_model.topic)
    novelty = estimate_novelty_score(trained_model.topic, entropy_sparsity)
    api_demand = estimate_api_demand_score(trained_model.topic, evaluation)
    
    # Combine with weights
    total_economic_score = (
        weights["search_trend"] * search_trend +
        weights["github_activity"] * github_activity +
        weights["novelty"] * novelty +
        weights["api_demand"] * api_demand
    )
    
    # Determine deployment priority (1-10)
    deployment_priority = max(1, min(10, int(total_economic_score * 10)))
    
    # Determine market potential
    if total_economic_score >= 0.7:
        market_potential = "high"
    elif total_economic_score >= 0.5:
        market_potential = "medium"
    else:
        market_potential = "low"
    
    score = EconomicScore(
        model_id=trained_model.model_id,
        search_trend_score=search_trend,
        github_activity_score=github_activity,
        novelty_score=novelty,
        api_demand_score=api_demand,
        total_economic_score=total_economic_score,
        deployment_priority=deployment_priority,
        estimated_market_potential=market_potential,
    )
    
    logger.info(
        f"Economic score for {trained_model.model_id}: {total_economic_score:.2f} "
        f"({market_potential} market potential, priority {deployment_priority})"
    )
    
    return score


def allocate_resources(
    economic_scores: List[EconomicScore],
    total_budget: float = 100.0,
) -> Dict[str, float]:
    """
    Allocate compute resources based on economic scores.
    
    Args:
        economic_scores: List of EconomicScore objects
        total_budget: Total compute budget to allocate
        
    Returns:
        Dict mapping model_id to allocated budget
    """
    if not economic_scores:
        return {}
    
    # Sort by priority
    sorted_scores = sorted(
        economic_scores,
        key=lambda x: x.total_economic_score,
        reverse=True,
    )
    
    # Allocate budget proportionally
    allocation = {}
    total_score = sum(s.total_economic_score for s in sorted_scores)
    
    if total_score > 0:
        for score in sorted_scores:
            allocation[score.model_id] = (score.total_economic_score / total_score) * total_budget
    
    logger.info(f"Allocated compute budget: {allocation}")
    return allocation


def estimate_deployment_cost(
    trained_model: TrainedModel,
    monthly_requests: int = 10000,
) -> Dict[str, float]:
    """Estimate deployment and operational costs."""
    # Simplified cost estimation
    model_size_mb = 5  # Typical model size
    inference_cost_per_1k = 0.01  # Cost per 1000 inferences
    
    return {
        "storage_monthly": 0.50,
        "inference_cost": (monthly_requests / 1000.0) * inference_cost_per_1k,
        "monitoring": 2.0,
        "total_monthly": 0.50 + ((monthly_requests / 1000.0) * inference_cost_per_1k) + 2.0,
    }
