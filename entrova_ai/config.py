"""
Configuration management for Entrova AI.
"""

import json
import os
from typing import Dict, Any
import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML or JSON file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        if config_path.endswith(".yaml") or config_path.endswith(".yml"):
            config = yaml.safe_load(f)
        elif config_path.endswith(".json"):
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported config format: {config_path}")
    
    return config or {}


def get_default_config() -> Dict[str, Any]:
    """Get default configuration."""
    return {
        "project_name": "Entrova AI",
        "artifacts_dir": "./artifacts",
        "scout": {
            "max_candidates": 20,
            "timeout_seconds": 10,
            "include_fallback": True,
        },
        "entropy": {
            "top_k": 5,
            "weights": {
                "novelty": 0.35,
                "sparsity": 0.40,
                "uncertainty": 0.25,
            },
        },
        "synthesizer": {
            "samples_per_dataset": 100,
        },
        "trainer": {
            "algorithm": "naive_bayes",
            "max_features": 5000,
        },
        "economist": {
            "deployment_threshold": 0.5,
        },
        "deployment": {
            "api_host": "0.0.0.0",
            "api_port": 8000,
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
