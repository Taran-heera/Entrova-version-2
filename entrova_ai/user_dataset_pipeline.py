"""
User-Focused Dataset Pipeline - Optimized

Complete workflow for user-provided datasets:
1. Load dataset (file/URL)
2. Analyze data quality
3. Prepare & split data
4. Train models
5. Evaluate on real data
6. Deploy with monitoring
"""

from __future__ import annotations

import logging
import json
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import scipy.sparse as sp
import joblib

from .dataset_loader import DatasetLoader
from .data_quality import DataQualityAnalyzer
from .dataset_entropy import DatasetEntropyAnalyzer
from .synthetic_data_generator import SyntheticDataGenerator
from .models import TrainedModel, ModelEvaluation, ModelType

logger = logging.getLogger(__name__)


class UserDatasetPipeline:
    """
    Complete pipeline for training models on user-provided datasets.
    
    Workflow:
    1. Load user dataset (file/URL)
    2. Validate & analyze quality
    3. Auto-detect problem type (classification, etc.)
    4. Prepare features & labels
    5. Train multiple models
    6. Evaluate on test set
    7. Save best model
    """
    
    def __init__(self, artifacts_dir: str = "./artifacts"):
        self.loader = DatasetLoader()
        self.quality_analyzer = DataQualityAnalyzer()
        self.entropy_analyzer = DatasetEntropyAnalyzer()
        self.synthetic_generator = SyntheticDataGenerator()
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        self.execution_id = datetime.now().strftime("%Y%m%d_%H%M%S_dataset")
        self.dataset_df = None
        self.train_df = None
        self.test_df = None
        self.vectorizer = None
        self.models = {}
        self.evaluations = {}
        self.entropy_analysis = None
        self.synthetic_data_report = None
        
        logger.info(f"User Dataset Pipeline initialized: {self.execution_id}")
    
    def load_dataset(self, source: str, source_type: str = "auto") -> Dict[str, Any]:
        """
        Load user dataset from file or URL.
        
        Args:
            source: File path or URL
            source_type: 'file', 'url', or 'auto'
        
        Returns:
            Status and metadata
        """
        logger.info(f"Loading dataset from {source_type}: {source}")
        
        df, metadata = self.loader.load_from_source(source, source_type)
        
        if df is None:
            logger.error(f"Failed to load dataset: {metadata.get('error')}")
            return {"status": "failed", "error": metadata.get("error")}
        
        self.dataset_df = df
        
        logger.info(f"Dataset loaded successfully:")
        logger.info(f"  Rows: {len(df)}")
        logger.info(f"  Columns: {len(df.columns)}")
        logger.info(f"  Columns: {list(df.columns)}")
        
        return {
            "status": "success",
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "metadata": metadata,
        }
    
    def analyze_quality(self) -> Dict[str, Any]:
        """
        Analyze data quality (missing values, outliers, imbalance).
        
        Returns:
            Quality report
        """
        if self.dataset_df is None:
            return {"status": "failed", "error": "No dataset loaded"}
        
        logger.info("Analyzing data quality...")
        
        report = {
            "rows": len(self.dataset_df),
            "columns": len(self.dataset_df.columns),
            "memory_usage_mb": round(self.dataset_df.memory_usage(deep=True).sum() / 1024**2, 2),
            "missing_values": self.dataset_df.isnull().sum().to_dict(),
            "duplicate_rows": self.dataset_df.duplicated().sum(),
            "data_types": self.dataset_df.dtypes.astype(str).to_dict(),
            "numerical_columns": self.dataset_df.select_dtypes(include=[np.number]).columns.tolist(),
            "categorical_columns": self.dataset_df.select_dtypes(include=['object']).columns.tolist(),
            "text_columns": [],  # Columns with text data (>20 char avg)
        }
        
        # Identify text columns
        for col in report["categorical_columns"]:
            if col != report["categorical_columns"][-1]:  # Skip likely target column
                avg_len = self.dataset_df[col].astype(str).str.len().mean()
                if avg_len > 20:
                    report["text_columns"].append(col)
        
        logger.info(f"Data Quality Report:")
        logger.info(f"  Rows: {report['rows']}")
        logger.info(f"  Columns: {report['columns']}")
        logger.info(f"  Missing: {sum(report['missing_values'].values())} cells")
        logger.info(f"  Duplicates: {report['duplicate_rows']} rows")
        logger.info(f"  Memory: {report['memory_usage_mb']}MB")
        
        return {"status": "success", "report": report}
    
    def analyze_entropy(self, text_column: str = None, label_column: str = None) -> Dict[str, Any]:
        """
        Analyze dataset entropy to measure diversity and uniqueness.
        
        Helps users decide if dataset is valuable before training.
        High entropy = diverse data (good!)
        Low entropy = homogeneous data (maybe not ideal)
        
        Args:
            text_column: Optional text column for analysis
            label_column: Optional label column for balance analysis
        
        Returns:
            Entropy analysis with uniqueness score and recommendation
        """
        if self.dataset_df is None:
            return {"status": "failed", "error": "No dataset loaded"}
        
        logger.info("Analyzing dataset entropy & uniqueness...")
        
        entropy_analysis = self.entropy_analyzer.analyze_dataset(
            self.dataset_df,
            text_column=text_column,
            label_column=label_column
        )
        
        logger.info(f"Entropy Analysis Complete:")
        logger.info(f"  Uniqueness Score: {entropy_analysis['overall_uniqueness_score']:.1f}/100")
        logger.info(f"  Recommendation: {entropy_analysis['recommendation']}")
        logger.info(f"  Avg Feature Entropy: {entropy_analysis['avg_feature_entropy']:.4f}")
        
        return {"status": "success", "entropy_analysis": entropy_analysis}
    
    def generate_synthetic_data(
        self,
        text_column: str = None,
        label_column: str = None,
        target_entropy: float = 70.0,
    ) -> Dict[str, Any]:
        """
        Generate synthetic data to augment dataset and improve entropy.
        
        Useful when entropy score is low (< 60).
        
        Args:
            text_column: Optional text column
            label_column: Optional label column
            target_entropy: Target entropy score (0-100)
        
        Returns:
            Report with augmentation results
        """
        if self.dataset_df is None:
            return {"status": "failed", "error": "No dataset loaded"}
        
        logger.info("=" * 80)
        logger.info("SYNTHETIC DATA GENERATION - AUGMENTING LOW-ENTROPY DATASET")
        logger.info("=" * 80)
        
        original_size = len(self.dataset_df)
        
        # Generate synthetic data to reach target entropy
        augmented_df, report = self.synthetic_generator.generate_augmented_dataset_smart(
            self.dataset_df,
            text_column=text_column,
            label_column=label_column,
            target_entropy=target_entropy,
        )
        
        # Update dataset
        self.dataset_df = augmented_df
        
        logger.info(f"\nSynthetic Data Generation Complete:")
        logger.info(f"  Original size: {original_size}")
        logger.info(f"  Augmented size: {len(augmented_df)}")
        logger.info(f"  New samples added: {len(augmented_df) - original_size}")
        logger.info(f"  Original entropy: {report.get('original_entropy', 'N/A'):.1f}")
        logger.info(f"  Final entropy: {report.get('final_entropy', 'N/A'):.1f}")
        logger.info(f"  Improvement: +{report.get('entropy_improved', 0):.1f}")
        logger.info(f"  {report.get('recommendation', '')}")
        
        self.synthetic_data_report = report
        
        return {"status": "success", "report": report}
    
    def prepare_data(
        self,
        text_column: str,
        label_column: str,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """
        Prepare dataset for training.
        
        Args:
            text_column: Column name with text/features
            label_column: Column name with labels/target
            test_size: Test set proportion (0.1-0.5)
            random_state: For reproducibility
        
        Returns:
            Preparation status and statistics
        """
        if self.dataset_df is None:
            return {"status": "failed", "error": "No dataset loaded"}
        
        logger.info(f"Preparing data: feature='{text_column}', label='{label_column}'")
        
        # Validate columns exist
        if text_column not in self.dataset_df.columns:
            return {"status": "failed", "error": f"Column '{text_column}' not found"}
        if label_column not in self.dataset_df.columns:
            return {"status": "failed", "error": f"Column '{label_column}' not found"}
        
        # Remove rows with missing values in key columns
        df_clean = self.dataset_df[[text_column, label_column]].dropna()
        removed = len(self.dataset_df) - len(df_clean)
        
        logger.info(f"Removed {removed} rows with missing values")
        
        # Detect data type
        is_numeric = pd.api.types.is_numeric_dtype(df_clean[text_column])
        self.is_numeric_feature = is_numeric
        
        logger.info(f"Feature type: {'numeric' if is_numeric else 'text'}")
        
        # Split into train and test
        self.train_df, self.test_df = train_test_split(
            df_clean,
            test_size=test_size,
            random_state=random_state,
            stratify=df_clean[label_column] if df_clean[label_column].nunique() > 1 else None,
        )
        
        if is_numeric:
            # For numeric data, use StandardScaler
            self.scaler = StandardScaler()
            X_train_values = self.train_df[[text_column]].values
            X_test_values = self.test_df[[text_column]].values
            
            X_train = self.scaler.fit_transform(X_train_values)
            X_test = self.scaler.transform(X_test_values)
            
            # Convert to sparse format for consistency
            X_train = sp.csr_matrix(X_train)
            X_test = sp.csr_matrix(X_test)
        else:
            # For text data, use TF-IDF
            self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', min_df=1)
            try:
                X_train = self.vectorizer.fit_transform(self.train_df[text_column].astype(str))
                X_test = self.vectorizer.transform(self.test_df[text_column].astype(str))
            except ValueError as e:
                logger.warning(f"TF-IDF failed (likely too many stop words): {e}")
                # Fallback: use simple bag of words without stop words
                self.vectorizer = TfidfVectorizer(max_features=5000, min_df=1)
                X_train = self.vectorizer.fit_transform(self.train_df[text_column].astype(str))
                X_test = self.vectorizer.transform(self.test_df[text_column].astype(str))
        
        y_train = self.train_df[label_column]
        y_test = self.test_df[label_column]
        
        # Store for training
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.text_column = text_column
        self.label_column = label_column
        
        logger.info(f"Data prepared:")
        logger.info(f"  Train: {len(self.train_df)} samples")
        logger.info(f"  Test: {len(self.test_df)} samples")
        logger.info(f"  Features: {X_train.shape[1]} dimensions")
        logger.info(f"  Classes: {y_train.nunique()}")
        
        return {
            "status": "success",
            "train_samples": len(self.train_df),
            "test_samples": len(self.test_df),
            "features": X_train.shape[1],
            "classes": y_train.nunique(),
            "feature_type": "numeric" if is_numeric else "text",
            "class_distribution_train": y_train.value_counts().to_dict(),
            "class_distribution_test": y_test.value_counts().to_dict(),
        }
    
    def train_models(self) -> Dict[str, Any]:
        """
        Train multiple models on the prepared dataset.
        
        Returns:
            Training results
        """
        if self.X_train is None:
            return {"status": "failed", "error": "Data not prepared. Call prepare_data() first."}
        
        logger.info("Training models...")
        
        models_trained = []
        is_numeric = self.is_numeric_feature if hasattr(self, 'is_numeric_feature') else False
        
        if not is_numeric:
            # === Text Features ===
            
            # Model 1: Naive Bayes (for text/count data)
            logger.info("  Training Naive Bayes (text)...")
            try:
                nb_model = MultinomialNB()
                nb_model.fit(self.X_train, self.y_train)
                self.models['naive_bayes'] = nb_model
                models_trained.append('naive_bayes')
            except Exception as e:
                logger.warning(f"Naive Bayes failed: {e}")
        
        else:
            # === Numeric Features ===
            
            # Model 1: Gaussian Naive Bayes (for numeric data)
            logger.info("  Training Gaussian Naive Bayes...")
            try:
                gnb_model = GaussianNB()
                gnb_model.fit(self.X_train.toarray() if hasattr(self.X_train, 'toarray') else self.X_train, self.y_train)
                self.models['gaussian_nb'] = gnb_model
                models_trained.append('gaussian_nb')
            except Exception as e:
                logger.warning(f"Gaussian Naive Bayes failed: {e}")
        
        # Model 2: Random Forest (works for both)
        logger.info("  Training Random Forest...")
        try:
            # Convert sparse to dense if needed
            X_train_dense = self.X_train.toarray() if hasattr(self.X_train, 'toarray') else self.X_train
            
            # For very high dimensions, use feature selection
            if X_train_dense.shape[1] > 1000:
                from sklearn.feature_selection import SelectKBest, f_classif
                selector = SelectKBest(f_classif, k=min(500, X_train_dense.shape[1]))
                X_train_reduced = selector.fit_transform(X_train_dense, self.y_train)
                X_test_dense = self.X_test.toarray() if hasattr(self.X_test, 'toarray') else self.X_test
                X_test_reduced = selector.transform(X_test_dense)
                
                rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
                rf_model.fit(X_train_reduced, self.y_train)
                self.models['random_forest'] = {'model': rf_model, 'selector': selector, 'type': 'forest_with_selector'}
            else:
                rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
                rf_model.fit(X_train_dense, self.y_train)
                self.models['random_forest'] = {'model': rf_model, 'type': 'forest'}
            
            models_trained.append('random_forest')
        except Exception as e:
            logger.warning(f"Random Forest training failed: {e}")
        
        # Model 3: SVM (for numeric data with smaller datasets)
        n_samples = self.X_train.shape[0] if hasattr(self.X_train, 'shape') else len(self.X_train)
        if is_numeric and n_samples < 5000:
            logger.info("  Training SVM...")
            try:
                X_train_dense = self.X_train.toarray() if hasattr(self.X_train, 'toarray') else self.X_train
                svm_model = SVC(kernel='rbf', probability=True, random_state=42)
                svm_model.fit(X_train_dense, self.y_train)
                self.models['svm'] = svm_model
                models_trained.append('svm')
            except Exception as e:
                logger.warning(f"SVM training failed: {e}")
        
        logger.info(f"Trained {len(models_trained)} models: {models_trained}")
        
        return {
            "status": "success",
            "models_trained": models_trained,
            "count": len(models_trained),
            "feature_type": "numeric" if is_numeric else "text",
        }
    
    def evaluate_models(self) -> Dict[str, Any]:
        """
        Evaluate trained models on test set.
        
        Returns:
            Evaluation results per model
        """
        if not self.models:
            return {"status": "failed", "error": "No models trained. Call train_models() first."}
        
        logger.info("Evaluating models on test set...")
        
        evaluations = {}
        X_test_dense = self.X_test.toarray() if hasattr(self.X_test, 'toarray') else self.X_test
        
        for model_name, model in self.models.items():
            logger.info(f"  Evaluating {model_name}...")
            
            try:
                # Handle Random Forest with selector or plain model
                if isinstance(model, dict):
                    if 'selector' in model:
                        X_test_reduced = model['selector'].transform(X_test_dense)
                        y_pred = model['model'].predict(X_test_reduced)
                        y_pred_proba = model['model'].predict_proba(X_test_reduced)
                    elif 'type' in model and model['type'] == 'forest':
                        y_pred = model['model'].predict(X_test_dense)
                        y_pred_proba = model['model'].predict_proba(X_test_dense)
                    else:
                        y_pred = model['model'].predict(X_test_dense)
                        try:
                            y_pred_proba = model['model'].predict_proba(X_test_dense)
                        except:
                            y_pred_proba = None
                else:
                    # Simple model (GaussianNB, SVM, MultinomialNB for text)
                    try:
                        y_pred = model.predict(X_test_dense if hasattr(model, 'predict') and not hasattr(model, 'sparse_input') else self.X_test)
                        try:
                            y_pred_proba = model.predict_proba(X_test_dense if hasattr(model, 'predict') and not hasattr(model, 'sparse_input') else self.X_test)
                        except:
                            # Try with sparse data for MultinomialNB
                            try:
                                y_pred_proba = model.predict_proba(self.X_test)
                            except:
                                y_pred_proba = None
                    except:
                        # MultinomialNB requires sparse data
                        y_pred = model.predict(self.X_test)
                        try:
                            y_pred_proba = model.predict_proba(self.X_test)
                        except:
                            y_pred_proba = None
                
                # Calculate metrics
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, zero_division=0, average='weighted')
                recall = recall_score(self.y_test, y_pred, zero_division=0, average='weighted')
                f1 = f1_score(self.y_test, y_pred, zero_division=0, average='weighted')
                
                # ROC-AUC for binary classification only
                roc_auc = None
                if len(np.unique(self.y_test)) == 2 and y_pred_proba is not None:
                    try:
                        roc_auc = roc_auc_score(self.y_test, y_pred_proba[:, 1])
                    except:
                        pass
                
                evaluation = {
                    "model": model_name,
                    "accuracy": round(accuracy, 4),
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1_score": round(f1, 4),
                    "roc_auc": round(roc_auc, 4) if roc_auc else None,
                    "train_samples": len(self.train_df),
                    "test_samples": len(self.test_df),
                }
                
                evaluations[model_name] = evaluation
                
                logger.info(f"    F1-Score: {f1:.4f}, Accuracy: {accuracy:.4f}")
            
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {e}")
                evaluations[model_name] = {"error": str(e)}
        
        self.evaluations = evaluations
        
        # Find best model
        valid_evals = {k: v for k, v in evaluations.items() if 'f1_score' in v}
        best_model = max(valid_evals.items(), key=lambda x: x[1]['f1_score'])[0] if valid_evals else None
        
        return {
            "status": "success",
            "evaluations": evaluations,
            "best_model": best_model,
        }
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Generate complete pipeline summary.
        
        Returns:
            Summary with all results
        """
        return {
            "execution_id": self.execution_id,
            "timestamp": datetime.now().isoformat(),
            "dataset": {
                "rows": len(self.dataset_df) if self.dataset_df is not None else 0,
                "columns": len(self.dataset_df.columns) if self.dataset_df is not None else 0,
            },
            "entropy": getattr(self, 'entropy_analysis', None),
            "synthetic_data": getattr(self, 'synthetic_data_report', None),
            "data_preparation": {
                "train_samples": len(self.train_df) if self.train_df is not None else 0,
                "test_samples": len(self.test_df) if self.test_df is not None else 0,
                "text_column": self.text_column if hasattr(self, 'text_column') else None,
                "label_column": self.label_column if hasattr(self, 'label_column') else None,
            },
            "models_trained": list(self.models.keys()),
            "evaluations": self.evaluations,
            "artifacts_saved": str(self.artifacts_dir),
        }
    
    def save_results(self) -> Dict[str, Any]:
        """
        Save all models and results to artifacts directory.
        
        Returns:
            List of saved files
        """
        logger.info("Saving artifacts...")
        
        saved_files = []
        
        # Save best model
        if self.models:
            for name, model in self.models.items():
                path = self.artifacts_dir / f"model_{name}.joblib"
                joblib.dump(model, path)
                saved_files.append(str(path))
                logger.info(f"  Saved: {path}")
        
        # Save vectorizer
        if self.vectorizer:
            path = self.artifacts_dir / "vectorizer.joblib"
            joblib.dump(self.vectorizer, path)
            saved_files.append(str(path))
            logger.info(f"  Saved: {path}")
        
        # Save evaluations
        path = self.artifacts_dir / "user_dataset_evaluations.json"
        with open(path, 'w') as f:
            json.dump(self.evaluations, f, indent=2)
        saved_files.append(str(path))
        logger.info(f"  Saved: {path}")
        
        # Save summary
        summary = self.get_summary()
        path = self.artifacts_dir / "user_dataset_summary.json"
        with open(path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        saved_files.append(str(path))
        logger.info(f"  Saved: {path}")
        
        return {"status": "success", "files_saved": saved_files}
    
    def run_complete_pipeline(
        self,
        source: str,
        text_column: str,
        label_column: str,
        source_type: str = "auto",
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Run complete pipeline in one command.
        
        Args:
            source: File path or URL
            text_column: Text/feature column name
            label_column: Label/target column name
            source_type: 'file', 'url', or 'auto'
            test_size: Test set proportion
        
        Returns:
            Complete results
        """
        logger.info("=" * 80)
        logger.info("USER DATASET PIPELINE - COMPLETE WORKFLOW")
        logger.info("=" * 80)
        
        # Stage 1: Load
        result = self.load_dataset(source, source_type)
        if result["status"] != "success":
            return result
        
        # Stage 2: Analyze Quality
        self.analyze_quality()
        
        # Stage 2.5: Analyze Entropy (for decision making)
        entropy_result = self.analyze_entropy(text_column, label_column)
        if entropy_result.get("status") == "success":
            self.entropy_analysis = entropy_result["entropy_analysis"]
            
            # Auto-generate synthetic data if entropy is LOW
            entropy_score = self.entropy_analysis.get('overall_uniqueness_score', 0)
            if entropy_score < 60:  # FAIR or worse
                logger.info("\n⚠️  Low entropy detected! Generating synthetic data to improve diversity...")
                synthetic_result = self.generate_synthetic_data(text_column, label_column)
                if synthetic_result.get("status") == "success":
                    self.synthetic_data_report = synthetic_result["report"]
        
        # Stage 3: Prepare
        result = self.prepare_data(text_column, label_column, test_size)
        if result["status"] != "success":
            return result
        
        # Stage 4: Train
        self.train_models()
        
        # Stage 5: Evaluate
        self.evaluate_models()
        
        # Stage 6: Save
        self.save_results()
        
        # Summary
        summary = self.get_summary()
        summary["status"] = "success"
        
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Dataset: {summary['dataset']['rows']} rows × {summary['dataset']['columns']} columns")
        
        # Show entropy analysis if available
        if summary.get('entropy'):
            entropy = summary['entropy']
            logger.info(f"\n🎓 Dataset Uniqueness Score: {entropy['overall_uniqueness_score']:.1f}/100")
            logger.info(f"   {entropy['recommendation']}")
        
        # Show synthetic data augmentation if applied
        if summary.get('synthetic_data'):
            synthetic = summary['synthetic_data']
            logger.info(f"\n🔧 Synthetic Data Augmentation Applied:")
            logger.info(f"   Original: {synthetic['original_size']} samples → Augmented: {synthetic['augmented_size']} samples")
            logger.info(f"   Generated: {synthetic['total_synthetic_samples']} synthetic samples")
            logger.info(f"   Entropy improved: {synthetic['original_entropy']:.1f} → {synthetic['final_entropy']:.1f} (+{synthetic['entropy_improved']:.1f})")
            logger.info(f"   {synthetic['recommendation']}")
        
        logger.info(f"\nTraining: {summary['data_preparation']['train_samples']} samples")
        logger.info(f"Testing: {summary['data_preparation']['test_samples']} samples")
        logger.info(f"Models Trained: {len(summary['models_trained'])}")
        logger.info(f"Best F1-Score: {max([v.get('f1_score', 0) for v in self.evaluations.values() if isinstance(v, dict)]):.4f}")
        logger.info("=" * 80 + "\n")
        
        return summary
