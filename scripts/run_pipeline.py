#!/usr/bin/env python3
"""
Entrova AI Pipeline Runner - Optimization Phase.

Complete execution of the 7-stage pipeline with optimizations:
1. Enhanced synthetic data generation (realistic noise)
2. Configuration validation
3. Error handling and recovery
4. Comprehensive logging
5. Execution tracking
"""

import argparse
import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from entrova_ai.orchestrator import PipelineOrchestrator


def setup_logging(verbose: bool = False):
    """Configure logging."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=log_level,
        format='[%(asctime)s] %(levelname)-8s %(name)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    
    return logging.getLogger(__name__)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Entrova AI Pipeline Runner - Optimization Phase",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline with default config
  python run_pipeline.py
  
  # Run with custom config
  python run_pipeline.py --config configs/custom.yaml
  
  # Dry run (validate without executing)
  python run_pipeline.py --dry-run
  
  # Verbose logging
  python run_pipeline.py --verbose
        """,
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file (YAML or JSON)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate pipeline without executing stages",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default="artifacts",
        help="Directory for storing artifacts (default: artifacts)",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.verbose)
    
    logger.info("=" * 80)
    logger.info("ENTROVA AI - OPTIMIZATION PHASE")
    logger.info("=" * 80)
    logger.info(f"Python version: {sys.version.split()[0]}")
    logger.info(f"Project root: {project_root}")
    
    if args.config:
        logger.info(f"Config file: {args.config}")
    else:
        logger.info("Config: Using defaults")
    
    if args.dry_run:
        logger.info("Mode: DRY RUN (validation only)")
    
    logger.info("=" * 80 + "\n")
    
    try:
        # Initialize orchestrator
        orchestrator = PipelineOrchestrator(config_path=args.config)
        
        # Run pipeline
        result = orchestrator.run_full_pipeline(dry_run=args.dry_run)
        
        # Print results
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info(f"Execution ID: {result['execution_id']}")
        logger.info(f"Status: {result['status']}")
        logger.info(f"Duration: {result['duration_seconds']:.2f} seconds")
        logger.info(f"Artifacts: {result['artifacts_dir']}")
        logger.info("=" * 80 + "\n")
        
        return 0
        
    except Exception as e:
        logger.error(f"\nPipeline execution failed: {e}", exc_info=True)
        logger.error("=" * 80)
        return 1


if __name__ == "__main__":
    sys.exit(main())
