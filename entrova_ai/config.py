"""
Configuration management for Entrova AI.
"""

import json
import os
from typing import Dict, Any
import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge override into base config."""
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML or JSON file with validation."""
    if not os.path.exists(config_path):
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"Config file not found: {config_path}")
        logger.warning(f"Using default configuration")
        return get_default_config()
    
    try:
        with open(config_path, "r") as f:
            if config_path.endswith(".yaml") or config_path.endswith(".yml"):
                config = yaml.safe_load(f)
            elif config_path.endswith(".json"):
                config = json.load(f)
            else:
                raise ValueError(f"Unsupported config format: {config_path}")
        
        if config is None:
            return get_default_config()
        
        # Merge with defaults to fill missing values
        defaults = get_default_config()
        return _deep_merge(defaults, config)
    
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"Error loading config: {e}")
        logger.info("Using default configuration")
        return get_default_config()
    
    return config or {}


def get_default_config() -> Dict[str, Any]:
    """Get default configuration with optimization parameters."""
    return {
        "project_name": "Entrova AI - Optimization Phase",
        "artifacts_dir": "./artifacts",
        "execution": {
            "dry_run": False,
            "verbose": True,
            "checkpoint_enabled": True,
        },
        "scout": {
            "max_candidates": 20,
            "timeout_seconds": 10,
            "include_fallback": True,
            "retry_on_failure": True,
            "retry_count": 3,
        },
        "entropy": {
            "top_k": 5,
            "weights": {
                "novelty": 0.35,
                "sparsity": 0.40,
                "uncertainty": 0.25,
            },
            "min_entropy_threshold": 0.3,
        },
        "synthesizer": {
            "samples_per_dataset": 100,
            "noise_level": 0.25,  # 0-1, controls realism
            "confidence_threshold": 0.65,  # Labels with lower confidence are ambiguous
            "class_imbalance_ratio": 0.3,  # Minority/majority class ratio
            "enable_augmentation": True,
            "augmentation_methods": ["typos", "case_variation", "abbreviation"],
        },
        "trainer": {
            "algorithm": "naive_bayes",
            "max_features": 5000,
            "test_split": 0.2,
            "random_state": 42,
        },
        "evaluator": {
            "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc"],
            "cross_validation_folds": 5,
        },
        "economist": {
            "deployment_threshold": 0.5,
            "market_analysis_enabled": True,
        },
        "deployment": {
            "api_host": "0.0.0.0",
            "api_port": 8000,
            "enable_monitoring": True,
            "enable_versioning": True,
        },
        "optimization": {
            "enable_caching": True,
            "enable_parallelization": False,  # Safe default
            "max_workers": 4,
        },
    }


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """Save configuration to file."""
    os.makedirs(os.path.dirname(config_path) or ".", exist_ok=True)
    
    with open(config_path, "w") as f:
        if config_path.endswith(".yaml") or config_path.endswith(".yml"):
            yaml.dump(config, f, default_flow_style=False)
        elif config_path.endswith(".json"):
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported config format: {config_path}")
