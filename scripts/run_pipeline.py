#!/usr/bin/env python3
"""CLI runner for Entrova AI autonomous entropy harvesting pipeline."""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from entrova_ai import EntropyOrchestrator
from entrova_ai.config import load_config, get_default_config


def setup_logging(log_file: str = "entrova_pipeline.log"):
    """Configure logging for the pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


def main():
    """Main entry point for pipeline execution."""
    parser = argparse.ArgumentParser(
        description="Entrova AI - Autonomous Entropy Harvesting Pipeline Runner"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file (YAML or JSON)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Output directory for pipeline artifacts",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate pipeline without executing agents",
    )

    args = parser.parse_args()

    # Setup logging
    logger = setup_logging()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("=" * 80)
    logger.info("Entrova AI - Autonomous Entropy Harvesting Pipeline")
    logger.info("=" * 80)

    try:
        # Load configuration
        logger.info(f"Loading configuration from: {args.config}")
        try:
            config = load_config(args.config)
        except FileNotFoundError:
            logger.warning(f"Configuration file not found: {args.config}")
            logger.info("Using default configuration")
            config = get_default_config()

        # Update output directory in config
        config["artifacts_dir"] = args.output_dir

        # Create output directory
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {output_path.absolute()}")

        # Initialize orchestrator
        logger.info("Initializing Entropy Orchestrator...")
        orchestrator = EntropyOrchestrator(config=config)

        # Run full pipeline
        logger.info("Starting full pipeline execution...")
        result = orchestrator.run_full_pipeline()

        # Log results
        logger.info("=" * 80)
        logger.info("Pipeline Execution Complete")
        logger.info("=" * 80)
        logger.info(f"Execution ID: {result['execution_id']}")
        logger.info(f"Status: {result['status']}")
        logger.info(f"Candidates discovered: {result.get('candidates_scouted', 0)}")
        logger.info(f"High-entropy candidates: {result.get('high_entropy_topics', 0)}")
        logger.info(f"Synthetic datasets: {result.get('datasets_generated', 0)}")
        logger.info(f"Models trained: {result.get('models_trained', 0)}")
        logger.info(f"Deployments created: {result.get('models_deployed', 0)}")
        logger.info(f"Artifacts directory: {result['artifacts_dir']}")

        # Save results to file
        results_file = Path(args.output_dir) / "pipeline_results.json"
        with open(results_file, "w") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info(f"Results saved to: {results_file}")

        # Print summary
        print("\n" + "=" * 80)
        print("PIPELINE SUMMARY")
        print("=" * 80)
        print(f"✓ Execution ID: {result['execution_id']}")
        print(f"✓ Status: {result['status']}")
        print(f"✓ Candidates: {result.get('candidates_scouted', 0)}")
        print(f"✓ High-entropy: {result.get('high_entropy_topics', 0)}")
        print(f"✓ Datasets: {result.get('datasets_generated', 0)}")
        print(f"✓ Models: {result.get('models_trained', 0)}")
        print(f"✓ Deployments: {result.get('models_deployed', 0)}")
        print(f"✓ Artifacts: {results_file}")
        print("=" * 80 + "\n")

        return 0

    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}", exc_info=True)
        print(f"\n❌ Error: {e}\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
