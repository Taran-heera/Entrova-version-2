"""
Synthetic Data Generator

Generates synthetic samples to augment low-entropy datasets.
Helps users improve dataset diversity when entropy is low.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, List, Tuple
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import norm

logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """
    Generate synthetic data to augment low-entropy datasets.
    
    When a dataset has low entropy (< 60), this generator:
    - Analyzes feature distributions
    - Generates synthetic samples that follow the same distributions
    - Augments numeric features with statistical sampling
    - Creates synthetic text variations
    - Returns augmented dataset ready for training
    """
    
    def __init__(self):
        """Initialize synthetic data generator."""
        self.feature_stats = {}
        self.text_templates = {}
        self.label_distribution = {}
    
    def generate_augmented_dataset(
        self,
        df: pd.DataFrame,
        text_column: str = None,
        label_column: str = None,
        augmentation_factor: float = 0.5,  # Add 50% more data (0.5 = 50% more)
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generate synthetic data to augment the original dataset.
        
        Args:
            df: Original DataFrame
            text_column: Optional text column name
            label_column: Optional label column name
            augmentation_factor: Percentage of NEW samples to add (0.5 = 50% more)
        
        Returns:
            Tuple of (augmented_df, generation_report)
        """
        logger.info(f"Generating synthetic data (augmentation factor: {augmentation_factor})")
        
        original_size = len(df)
        n_synthetic = max(1, int(original_size * augmentation_factor))
        
        logger.info(f"  Original samples: {original_size}")
        logger.info(f"  Creating synthetic samples: {n_synthetic}")
        
        synthetic_rows = []
        
        # Generate synthetic rows
        for i in range(n_synthetic):
            synthetic_row = {}
            
            # Numeric features
            for col in df.select_dtypes(include=[np.number]).columns:
                if col != label_column:
                    synthetic_row[col] = self._generate_numeric_value(df, col)
            
            # Text features
            if text_column and text_column in df.columns:
                synthetic_row[text_column] = self._generate_text_value(df, text_column)
            
            # Label - sample from original distribution
            if label_column and label_column in df.columns:
                synthetic_row[label_column] = self._sample_label(df, label_column)
            
            # Non-numeric, non-text features
            for col in df.columns:
                if col not in synthetic_row:
                    if col not in df.select_dtypes(include=[np.number]).columns:
                        if col != text_column and col != label_column:
                            # Copy from random original row
                            synthetic_row[col] = df[col].sample(1).iloc[0]
            
            synthetic_rows.append(synthetic_row)
        
        # Create synthetic dataframe
        synthetic_df = pd.DataFrame(synthetic_rows)
        
        # Combine original + synthetic
        augmented_df = pd.concat([df, synthetic_df], ignore_index=True)
        
        report = {
            "original_size": original_size,
            "synthetic_samples": n_synthetic,
            "augmented_size": len(augmented_df),
            "augmentation_factor": augmentation_factor,
            "method": "Statistical Distribution Based",
            "features_augmented": list(df.columns),
        }
        
        logger.info(f"  Augmented dataset: {len(augmented_df)} samples ({len(augmented_df) - original_size} synthetic)")
        
        return augmented_df, report
    
    def _generate_numeric_value(self, df: pd.DataFrame, column: str) -> float:
        """
        Generate numeric value following original distribution.
        
        Uses normal distribution with original mean/std.
        """
        try:
            values = df[column].dropna()
            if len(values) < 2:
                return values.mean() if len(values) > 0 else 0.0
            
            mean = values.mean()
            std = values.std()
            
            # Generate from normal distribution
            synthetic_value = np.random.normal(mean, std if std > 0 else 1.0)
            
            # Clip to original range (prevent unrealistic values)
            min_val = values.min()
            max_val = values.max()
            synthetic_value = np.clip(synthetic_value, min_val, max_val)
            
            return float(synthetic_value)
        except Exception as e:
            logger.warning(f"Failed to generate numeric value for {column}: {e}")
            return df[column].mean()
    
    def _generate_text_value(self, df: pd.DataFrame, column: str) -> str:
        """
        Generate text value by sampling and augmenting original text.
        
        Simple approach: randomly select original text or create variations.
        """
        try:
            texts = df[column].dropna().astype(str).unique()
            
            if len(texts) == 0:
                return "synthetic"
            
            # 70% chance to use original text, 30% to create variation
            if np.random.random() < 0.7:
                # Use original text
                return np.random.choice(texts)
            else:
                # Create variation by combining words from different texts
                selected_text = np.random.choice(texts)
                words = selected_text.split()
                
                if len(words) > 1:
                    # Shuffle some words to create variation
                    shuffle_indices = np.random.choice(len(words), size=max(1, len(words) // 2), replace=False)
                    for idx in shuffle_indices:
                        if idx < len(words):
                            # Replace with word from another text
                            other_text = np.random.choice(texts)
                            other_words = other_text.split()
                            if other_words:
                                words[idx] = np.random.choice(other_words)
                    return " ".join(words)
                else:
                    return selected_text
        except Exception as e:
            logger.warning(f"Failed to generate text value for {column}: {e}")
            return "synthetic"
    
    def _sample_label(self, df: pd.DataFrame, label_column: str) -> Any:
        """
        Sample label following original distribution.
        
        Maintains class balance from original dataset.
        """
        try:
            labels = df[label_column].dropna()
            if len(labels) == 0:
                return np.nan
            
            # Sample proportional to class distribution
            return np.random.choice(labels)
        except Exception as e:
            logger.warning(f"Failed to sample label from {label_column}: {e}")
            return df[label_column].mode()[0] if len(df[label_column].mode()) > 0 else None
    
    def generate_augmented_dataset_smart(
        self,
        df: pd.DataFrame,
        text_column: str = None,
        label_column: str = None,
        target_entropy: float = 70.0,  # Target uniqueness score
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generate synthetic data until target entropy is reached.
        
        Args:
            df: Original DataFrame
            text_column: Optional text column
            label_column: Optional label column
            target_entropy: Target uniqueness score (0-100)
        
        Returns:
            Tuple of (augmented_df, generation_report)
        """
        from .dataset_entropy import DatasetEntropyAnalyzer
        
        analyzer = DatasetEntropyAnalyzer()
        
        # Calculate current entropy
        current_analysis = analyzer.analyze_dataset(df, text_column, label_column)
        current_entropy = current_analysis.get("overall_uniqueness_score", 0)
        
        if current_entropy >= target_entropy:
            logger.info(f"Dataset already at target entropy {current_entropy:.1f} >= {target_entropy}")
            return df, {"status": "already_good", "current_entropy": current_entropy}
        
        logger.info(f"Generating synthetic data to reach target entropy {target_entropy}")
        logger.info(f"  Current entropy: {current_entropy:.1f}")
        
        augmented_df = df.copy()
        total_synthetic = 0
        augmentation_factor = 0.25  # Start with 25% more
        
        # Iteratively augment until target reached (max 3 rounds)
        for round_num in range(3):
            augmented_df, report = self.generate_augmented_dataset(
                augmented_df,
                text_column=text_column,
                label_column=label_column,
                augmentation_factor=augmentation_factor,
            )
            total_synthetic += report["synthetic_samples"]
            
            # Re-analyze entropy
            new_analysis = analyzer.analyze_dataset(augmented_df, text_column, label_column)
            new_entropy = new_analysis.get("overall_uniqueness_score", 0)
            
            logger.info(f"  Round {round_num + 1}: {len(augmented_df)} samples, entropy: {new_entropy:.1f}")
            
            if new_entropy >= target_entropy:
                logger.info(f"✅ Target entropy reached: {new_entropy:.1f}")
                break
            
            # Increase augmentation factor for next round
            augmentation_factor += 0.25
        
        final_analysis = analyzer.analyze_dataset(augmented_df, text_column, label_column)
        final_entropy = final_analysis.get("overall_uniqueness_score", 0)
        
        final_report = {
            "status": "complete",
            "original_size": len(df),
            "augmented_size": len(augmented_df),
            "total_synthetic_samples": total_synthetic,
            "original_entropy": current_entropy,
            "final_entropy": final_entropy,
            "entropy_improved": final_entropy - current_entropy,
            "augmentation_rounds": round_num + 1,
            "recommendation": self._get_augmentation_recommendation(current_entropy, final_entropy),
        }
        
        return augmented_df, final_report
    
    def _get_augmentation_recommendation(self, original: float, final: float) -> str:
        """Get recommendation text based on augmentation results."""
        improvement = final - original
        
        if improvement >= 20:
            return "✅ Great improvement! Augmented dataset is now much more diverse."
        elif improvement >= 10:
            return "✅ Good improvement! Dataset diversity increased."
        elif improvement >= 0:
            return "⚠️ Slight improvement. Consider manual data collection too."
        else:
            return "⚠️ Unable to improve significantly. Consider different dataset."
