#!/usr/bin/env python3
"""
User Dataset Pipeline Runner - Train Models on Your Data

Complete workflow:
1. Load your dataset (CSV, Excel, JSON from file or URL)
2. Analyze data quality
3. Prepare features & labels
4. Train multiple models
5. Evaluate on test set
6. Save best model for deployment

Usage:
    # With all parameters
    python run_user_pipeline.py \\
        --source "path/to/data.csv" \\
        --text-column "text_field" \\
        --label-column "category"
    
    # With URL
    python run_user_pipeline.py \\
        --source "https://raw.githubusercontent.com/.../data.csv" \\
        --text-column "description" \\
        --label-column "class"
    
    # Interactive mode
    python run_user_pipeline.py --interactive
"""

import argparse
import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from entrova_ai.user_dataset_pipeline import UserDatasetPipeline


def setup_logging(verbose: bool = False):
    """Configure logging."""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=log_level,
        format='[%(asctime)s] %(levelname)-8s %(name)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    
    return logging.getLogger(__name__)


def interactive_mode():
    """Interactive mode for easy dataset upload and model training."""
    print("\n" + "=" * 80)
    print("ENTROVA AI - USER DATASET PIPELINE (Interactive Mode)")
    print("=" * 80 + "\n")
    
    # Get source
    print("Step 1: Load Dataset")
    print("-" * 40)
    print("Options:")
    print("  1. Upload CSV/Excel file (enter full path)")
    print("  2. Paste URL (e.g., https://raw.githubusercontent.com/...)")
    choice = input("\nChoose option (1 or 2): ").strip()
    
    if choice == "1":
        source = input("Enter file path: ").strip()
        source_type = "file"
    elif choice == "2":
        source = input("Enter URL: ").strip()
        source_type = "url"
    else:
        print("Invalid choice")
        return
    
    print("\nStep 2: Identify Columns")
    print("-" * 40)
    text_column = input("Text/Feature column name (e.g., 'text', 'description'): ").strip()
    label_column = input("Label/Target column name (e.g., 'label', 'category'): ").strip()
    
    test_size = input("Test set size (0.1-0.5, default 0.2): ").strip()
    test_size = float(test_size) if test_size else 0.2
    
    print("\nStep 3: Running Pipeline")
    print("-" * 40)
    
    # Run pipeline
    pipeline = UserDatasetPipeline()
    result = pipeline.run_complete_pipeline(
        source=source,
        text_column=text_column,
        label_column=label_column,
        source_type=source_type,
        test_size=test_size,
    )
    
    # Display results
    if result.get("status") == "success":
        print("\n✅ PIPELINE COMPLETED SUCCESSFULLY\n")
        
        evals = result.get("evaluations", {})
        if evals:
            print("Model Performance:")
            for model_name, metrics in evals.items():
                if "f1_score" in metrics:
                    print(f"  {model_name}:")
                    print(f"    F1-Score: {metrics['f1_score']:.4f}")
                    print(f"    Accuracy: {metrics['accuracy']:.4f}")
                    print(f"    Precision: {metrics['precision']:.4f}")
                    print(f"    Recall: {metrics['recall']:.4f}")
        
        print(f"\nResults saved to: {result['artifacts_saved']}")
    else:
        print(f"\n❌ PIPELINE FAILED: {result.get('error')}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Train ML models on your own dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode - step by step
  python run_user_pipeline.py --interactive
  
  # With all options specified
  python run_user_pipeline.py \\
    --source "data.csv" \\
    --text-column "text" \\
    --label-column "label"
  
  # From URL
  python run_user_pipeline.py \\
    --source "https://raw.githubusercontent.com/.../iris.csv" \\
    --text-column "species" \\
    --label-column "class" \\
    --verbose
        """,
    )
    
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode - step-by-step prompts",
    )
    parser.add_argument(
        "--source",
        type=str,
        help="Dataset source (file path or URL)",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        help="Column name with text/features",
    )
    parser.add_argument(
        "--label-column",
        type=str,
        help="Column name with labels/target",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set proportion (default: 0.2)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default="artifacts",
        help="Directory for saving models and results",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.verbose)
    
    # Interactive mode
    if args.interactive:
        interactive_mode()
        return 0
    
    # Command-line mode
    if not all([args.source, args.text_column, args.label_column]):
        print("Error: --source, --text-column, and --label-column are required")
        print("       OR use --interactive for step-by-step prompts\n")
        parser.print_help()
        return 1
    
    logger.info("=" * 80)
    logger.info("ENTROVA AI - USER DATASET PIPELINE (CLI Mode)")
    logger.info("=" * 80)
    logger.info(f"Source: {args.source}")
    logger.info(f"Text Column: {args.text_column}")
    logger.info(f"Label Column: {args.label_column}")
    logger.info(f"Test Size: {args.test_size}")
    logger.info("=" * 80 + "\n")
    
    try:
        # Run pipeline
        pipeline = UserDatasetPipeline(artifacts_dir=args.artifacts_dir)
        result = pipeline.run_complete_pipeline(
            source=args.source,
            text_column=args.text_column,
            label_column=args.label_column,
            source_type="auto",
            test_size=args.test_size,
        )
        
        if result.get("status") != "success":
            logger.error(f"Pipeline failed: {result}")
            return 1
        
        # Print results
        logger.info("\n✅ PIPELINE COMPLETED SUCCESSFULLY\n")
        
        evals = result.get("evaluations", {})
        if evals:
            logger.info("Model Performance:")
            for model_name, metrics in evals.items():
                if "f1_score" in metrics:
                    logger.info(f"  {model_name}:")
                    logger.info(f"    F1-Score: {metrics['f1_score']:.4f}")
                    logger.info(f"    Accuracy: {metrics['accuracy']:.4f}")
                    logger.info(f"    Precision: {metrics['precision']:.4f}")
                    logger.info(f"    Recall: {metrics['recall']:.4f}")
                    if metrics.get('roc_auc'):
                        logger.info(f"    ROC-AUC: {metrics['roc_auc']:.4f}")
        
        logger.info(f"Results saved to: {result['artifacts_saved']}")
        
        return 0
    
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
