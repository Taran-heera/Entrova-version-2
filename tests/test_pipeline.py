"""Tests for Entrova AI pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from entrova_ai.orchestrator import run_pipeline, EntropyOrchestrator
from entrova_ai.config import load_config, get_default_config


def test_pipeline_generates_artifacts():
    """Test that full pipeline executes and generates all expected artifacts."""
    result = run_pipeline("configs/default.yaml")
    
    assert result["project_name"] == "Entrova AI"
    assert result["status"] == "completed"
    assert "execution_id" in result
    
    artifacts_dir = Path(result["artifacts_dir"])
    
    # Check key artifacts exist
    expected_files = [
        "entropy_ranked_candidates.csv",
        "synthetic_dataset.csv",
        "metrics.json",
        "deployment_manifest.json",
        "model.joblib",
        "vectorizer.joblib",
        "allocation_decisions.csv",
        "model_card.md",
    ]
    
    for file_name in expected_files:
        artifact_path = artifacts_dir / file_name
        assert artifact_path.exists(), f"Missing artifact: {file_name}"


def test_orchestrator_initialization():
    """Test EntropyOrchestrator can be initialized."""
    config = get_default_config()
    config["artifacts_dir"] = "artifacts"
    orchestrator = EntropyOrchestrator(config=config)
    
    assert orchestrator is not None
    assert orchestrator.artifacts_dir == "artifacts"


def test_orchestrator_execution_log():
    """Test pipeline creates execution log with timestamp."""
    config = get_default_config()
    orchestrator = EntropyOrchestrator(config=config)
    
    result = orchestrator.run_full_pipeline()
    
    assert "execution_log" in result
    assert result["execution_log"]["timestamp"] is not None
    assert result["execution_log"]["stages"] is not None


def test_config_loading():
    """Test configuration loading from file."""
    config = load_config("configs/default.yaml")
    
    assert config is not None
    assert "scout" in config
    assert "entropy" in config
    assert "synthesizer" in config
    assert "trainer" in config


def test_default_config():
    """Test default configuration generation."""
    config = get_default_config()
    
    required_keys = [
        "project_name",
        "scout",
        "entropy",
        "synthesizer",
        "trainer",
        "evaluator",
        "economist",
        "deployment",
    ]
    
    for key in required_keys:
        assert key in config, f"Missing config key: {key}"


@pytest.mark.parametrize("top_k", [1, 3, 5])
def test_entropy_configuration_variants(top_k):
    """Test pipeline with different entropy top-k configurations."""
    config = get_default_config()
    config["entropy"]["top_k"] = top_k
    
    orchestrator = EntropyOrchestrator(config=config)
    result = orchestrator.run_full_pipeline()
    
    # Should have at most top_k entropy candidates
    assert result["entropy_count"] <= top_k
