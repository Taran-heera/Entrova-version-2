"""
Dataset Entropy Analysis

Calculate information content & diversity metrics to help users
decide if a dataset is valuable/unique before training.

High entropy = diverse, good data
Low entropy = homogeneous, maybe not useful
"""

from __future__ import annotations

import logging
from typing import Dict, Any, List
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy

logger = logging.getLogger(__name__)


class DatasetEntropyAnalyzer:
    """
    Analyze dataset entropy to measure diversity and uniqueness.
    
    Helps users understand if their dataset is valuable before training:
    - Feature diversity (entropy per column)
    - Label distribution entropy (class balance)
    - Text diversity (unique words, vocabulary size)
    - Overall dataset uniqueness score
    """
    
    def __init__(self):
        """Initialize entropy analyzer."""
        pass
    
    def calculate_column_entropy(self, series: pd.Series) -> float:
        """
        Calculate Shannon entropy for a single column.
        
        Formula: H(X) = -Σ p(x) * log2(p(x))
        
        Args:
            series: pandas Series
        
        Returns:
            Entropy value (0 = no diversity, higher = more diverse)
        """
        # Remove NaN values
        values = series.dropna()
        
        if len(values) == 0:
            return 0.0
        
        # For numeric columns, discretize into bins
        if pd.api.types.is_numeric_dtype(values):
            # Create 10 bins for continuous data
            values = pd.cut(values, bins=10, labels=False)
        
        # Count occurrences
        value_counts = values.value_counts()
        
        # Calculate probabilities
        probabilities = value_counts / len(values)
        
        # Shannon entropy: H(X) = -Σ p(x) * log2(p(x))
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        
        return float(entropy)
    
    def calculate_label_entropy(self, labels: pd.Series) -> Dict[str, Any]:
        """
        Calculate entropy of label distribution.
        
        Measures class balance:
        - High entropy = balanced classes (good)
        - Low entropy = imbalanced classes (may need care)
        
        Args:
            labels: Target column
        
        Returns:
            Dict with entropy, distribution, imbalance ratio
        """
        value_counts = labels.value_counts()
        total = len(labels)
        
        # Probabilities for each class
        probabilities = value_counts / total
        
        # Entropy (Shannon)
        label_entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        
        # Normalized entropy (0-1 scale)
        n_classes = len(value_counts)
        max_entropy = np.log2(n_classes) if n_classes > 1 else 1
        normalized_entropy = label_entropy / max_entropy if max_entropy > 0 else 0
        
        # Imbalance ratio (max / min)
        imbalance_ratio = value_counts.max() / value_counts.min()
        
        return {
            "entropy": float(label_entropy),
            "normalized_entropy": float(normalized_entropy),
            "n_classes": int(n_classes),
            "class_distribution": value_counts.to_dict(),
            "imbalance_ratio": float(imbalance_ratio),
            "is_balanced": bool(imbalance_ratio < 1.5),  # <1.5 is relatively balanced
        }
    
    def calculate_text_entropy(self, text_series: pd.Series) -> Dict[str, Any]:
        """
        Calculate entropy for text column.
        
        Measures vocabulary diversity and text uniqueness.
        
        Args:
            text_series: Text column
        
        Returns:
            Dict with vocabulary entropy, unique ratio, etc.
        """
        # Convert to string and remove NaN
        texts = text_series.dropna().astype(str)
        
        if len(texts) == 0:
            return {"entropy": 0.0, "error": "No text data"}
        
        # Extract words (simple tokenization)
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)
        
        if not all_words:
            return {"entropy": 0.0, "error": "No words found"}
        
        # Word frequency
        word_counts = Counter(all_words)
        unique_words = len(word_counts)
        total_words = len(all_words)
        
        # Vocabulary richness (unique / total)
        vocab_richness = unique_words / total_words
        
        # Entropy of word distribution
        word_probabilities = np.array(list(word_counts.values())) / total_words
        text_entropy = -np.sum(word_probabilities * np.log2(word_probabilities + 1e-10))
        
        # Unique text ratio (how many unique documents)
        unique_texts = texts.nunique()
        unique_text_ratio = unique_texts / len(texts)
        
        return {
            "entropy": float(text_entropy),
            "vocabulary_size": int(unique_words),
            "vocab_richness": float(vocab_richness),
            "unique_texts": int(unique_texts),
            "unique_text_ratio": float(unique_text_ratio),
            "avg_words_per_row": float(total_words / len(texts)),
        }
    
    def calculate_feature_entropy(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate entropy for all features.
        
        Args:
            df: DataFrame
        
        Returns:
            Dict mapping column names to entropy values
        """
        entropies = {}
        
        for col in df.columns:
            try:
                entropies[col] = self.calculate_column_entropy(df[col])
            except Exception as e:
                logger.warning(f"Failed to calculate entropy for {col}: {e}")
                entropies[col] = 0.0
        
        return entropies
    
    def analyze_dataset(
        self,
        df: pd.DataFrame,
        text_column: str = None,
        label_column: str = None,
    ) -> Dict[str, Any]:
        """
        Complete entropy analysis of a dataset.
        
        Provides comprehensive diversity metrics to help users decide
        if the dataset is valuable before training.
        
        Args:
            df: DataFrame to analyze
            text_column: Optional text column name
            label_column: Optional label column name
        
        Returns:
            Complete entropy report
        """
        logger.info("Analyzing dataset entropy...")
        
        # Feature entropy
        feature_entropies = self.calculate_feature_entropy(df)
        avg_feature_entropy = np.mean(list(feature_entropies.values()))
        
        result = {
            "dataset_size": len(df),
            "n_features": len(df.columns),
            "feature_entropies": feature_entropies,
            "avg_feature_entropy": float(avg_feature_entropy),
        }
        
        # Label entropy
        if label_column and label_column in df.columns:
            label_entropy = self.calculate_label_entropy(df[label_column])
            result["label"] = {
                "column": label_column,
                **label_entropy,
            }
        
        # Text entropy
        if text_column and text_column in df.columns:
            text_entropy = self.calculate_text_entropy(df[text_column])
            result["text"] = {
                "column": text_column,
                **text_entropy,
            }
        
        # Overall dataset uniqueness score
        overall_score = self._calculate_uniqueness_score(result)
        result["overall_uniqueness_score"] = overall_score
        result["recommendation"] = self._get_recommendation(overall_score)
        
        return result
    
    def _calculate_uniqueness_score(self, analysis: Dict[str, Any]) -> float:
        """
        Calculate overall dataset uniqueness score (0-100).
        
        Based on:
        - Feature entropy (higher = more diverse)
        - Label balance (more balanced = better)
        - Text diversity (if text column)
        
        Args:
            analysis: Result from analyze_dataset()
        
        Returns:
            Score 0-100, where 100 = highly unique/diverse
        """
        scores = []
        
        # Feature entropy contribution (0-100)
        avg_entropy = analysis.get("avg_feature_entropy", 0)
        # Normalize: 0 entropy = 0, 5 entropy = 100
        feature_score = min(100, (avg_entropy / 5.0) * 100)
        scores.append(feature_score)
        
        # Label balance contribution (if exists)
        if "label" in analysis:
            label_data = analysis["label"]
            # Normalized entropy: 0 = imbalanced, 1 = balanced
            balance_score = label_data.get("normalized_entropy", 0) * 100
            scores.append(balance_score)
        
        # Text diversity contribution (if exists)
        if "text" in analysis:
            text_data = analysis["text"]
            # vocab_richness: 0-1, text_entropy: 0-?, unique_ratio: 0-1
            vocab_score = text_data.get("vocab_richness", 0) * 100
            unique_score = text_data.get("unique_text_ratio", 0) * 100
            scores.append(np.mean([vocab_score, unique_score]))
        
        # Average all scores
        overall_score = float(np.mean(scores)) if scores else 0.0
        
        return min(100.0, overall_score)
    
    def _get_recommendation(self, score: float) -> str:
        """
        Get recommendation based on uniqueness score.
        
        Args:
            score: Uniqueness score (0-100)
        
        Returns:
            Recommendation string
        """
        if score >= 80:
            return "✅ EXCELLENT - Highly diverse & unique dataset. Great for training!"
        elif score >= 60:
            return "✅ GOOD - Well-balanced dataset with decent diversity. Ready to train."
        elif score >= 40:
            return "⚠️  FAIR - Dataset has some diversity but may need data augmentation."
        elif score >= 20:
            return "⚠️  POOR - Low diversity. Consider collecting more varied data."
        else:
            return "❌ VERY POOR - Homogeneous dataset. May not produce good models."
    
    def print_entropy_report(self, analysis: Dict[str, Any]) -> None:
        """
        Print human-readable entropy report.
        
        Args:
            analysis: Result from analyze_dataset()
        """
        print("\n" + "=" * 80)
        print("DATASET ENTROPY ANALYSIS")
        print("=" * 80)
        
        print(f"\n📊 Dataset Size: {analysis['dataset_size']} rows × {analysis['n_features']} features")
        
        print(f"\n📈 Feature Entropy (How diverse are feature values?)")
        print(f"   Average Entropy: {analysis['avg_feature_entropy']:.4f}")
        print(f"   (0 = no diversity, 5+ = very diverse)")
        
        if analysis['avg_feature_entropy'] >= 4:
            print("   ✅ Features show good diversity")
        elif analysis['avg_feature_entropy'] >= 2:
            print("   ⚠️  Features show moderate diversity")
        else:
            print("   ❌ Features are homogeneous")
        
        print(f"\n   Per-feature breakdown:")
        for col, entropy in analysis['feature_entropies'].items():
            print(f"      {col}: {entropy:.4f}")
        
        if "label" in analysis:
            label = analysis["label"]
            print(f"\n🎯 Label/Target Distribution (Class balance?)")
            print(f"   Entropy: {label['entropy']:.4f}")
            print(f"   Normalized: {label['normalized_entropy']:.4f} (0=imbalanced, 1=balanced)")
            print(f"   Classes: {label['n_classes']}")
            print(f"   Imbalance Ratio: {label['imbalance_ratio']:.2f}x")
            print(f"   Distribution: {label['class_distribution']}")
            
            if label['is_balanced']:
                print(f"   ✅ Classes are well-balanced")
            else:
                print(f"   ⚠️  Classes are imbalanced (may affect model)")
        
        if "text" in analysis:
            text = analysis["text"]
            print(f"\n📝 Text Column Diversity ('{text['column']}')")
            print(f"   Entropy: {text['entropy']:.4f}")
            print(f"   Vocabulary Size: {text['vocabulary_size']} unique words")
            print(f"   Vocab Richness: {text['vocab_richness']:.4f} (0=repetitive, 1=varied)")
            print(f"   Unique Texts: {text['unique_texts']} / {analysis['dataset_size']}")
            print(f"   Unique Ratio: {text['unique_text_ratio']:.4f}")
            print(f"   Avg Words/Row: {text['avg_words_per_row']:.1f}")
        
        print(f"\n🎓 Overall Uniqueness Score: {analysis['overall_uniqueness_score']:.1f}/100")
        print(f"💡 Recommendation: {analysis['recommendation']}")
        
        print("\n" + "=" * 80 + "\n")


# Convenience function
def analyze_dataset_entropy(
    df: pd.DataFrame,
    text_column: str = None,
    label_column: str = None,
    print_report: bool = True,
) -> Dict[str, Any]:
    """
    Quick function to analyze dataset entropy.
    
    Args:
        df: DataFrame to analyze
        text_column: Optional text column name
        label_column: Optional label column name
        print_report: Print human-readable report
    
    Returns:
        Entropy analysis dictionary
    """
    analyzer = DatasetEntropyAnalyzer()
    analysis = analyzer.analyze_dataset(df, text_column, label_column)
    
    if print_report:
        analyzer.print_entropy_report(analysis)
    
    return analysis
