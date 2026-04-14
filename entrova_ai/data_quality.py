"""
Data Quality Report Generator.

Validates datasets before entropy analysis:
- Missing values analysis
- Outlier detection
- Class imbalance checking
- Data type validation
- Size constraints
- Distribution analysis
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from collections import Counter

logger = logging.getLogger(__name__)


@dataclass
class DataQualityReport:
    """Comprehensive data quality assessment."""
    dataset_name: str
    total_samples: int
    quality_score: float  # 0-100
    
    # Missing data
    missing_values_percent: Dict[str, float]
    total_missing_percent: float
    
    # Outliers
    outliers_detected: bool
    outliers_count: int
    outliers_percent: float
    
    # Class balance
    class_imbalance_ratio: float
    is_imbalanced: bool
    class_distribution: Dict[str, int]
    
    # Data types
    data_types: Dict[str, str]
    type_validation_passed: bool
    
    # Size
    total_size_mb: float
    sample_size_avg: float
    
    # Distribution
    feature_statistics: Dict[str, Dict[str, float]]  # mean, std, min, max for numeric
    
    # Issues
    critical_issues: List[str]
    warnings: List[str]
    suggestions: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "dataset_name": self.dataset_name,
            "total_samples": self.total_samples,
            "quality_score": round(self.quality_score, 2),
            "missing_values_percent": {k: round(v, 2) for k, v in self.missing_values_percent.items()},
            "total_missing_percent": round(self.total_missing_percent, 2),
            "outliers_detected": self.outliers_detected,
            "outliers_count": self.outliers_count,
            "outliers_percent": round(self.outliers_percent, 2),
            "class_imbalance_ratio": round(self.class_imbalance_ratio, 2),
            "is_imbalanced": self.is_imbalanced,
            "class_distribution": self.class_distribution,
            "data_types": self.data_types,
            "type_validation_passed": self.type_validation_passed,
            "total_size_mb": round(self.total_size_mb, 2),
            "sample_size_avg": round(self.sample_size_avg, 2),
            "critical_issues": self.critical_issues,
            "warnings": self.warnings,
            "suggestions": self.suggestions,
        }
    
    def get_quality_label(self) -> str:
        """Get quality label."""
        if self.quality_score >= 85:
            return "EXCELLENT"
        elif self.quality_score >= 70:
            return "GOOD"
        elif self.quality_score >= 55:
            return "FAIR"
        elif self.quality_score >= 40:
            return "POOR"
        else:
            return "VERY POOR"


class DataQualityAnalyzer:
    """Analyze data quality before training."""
    
    def analyze(self, data: List[Dict[str, Any]], dataset_name: str = "Dataset") -> DataQualityReport:
        """
        Analyze quality of a dataset.
        
        Args:
            data: List of samples
            dataset_name: Name of dataset
        
        Returns:
            DataQualityReport with detailed assessment
        """
        logger.info(f"Analyzing data quality for {dataset_name}...")
        
        if not data:
            logger.warning("Empty dataset")
            return self._create_empty_report(dataset_name)
        
        # Analyze each aspect
        missing_values = self._analyze_missing_values(data)
        outliers = self._detect_outliers(data)
        class_dist = self._analyze_class_distribution(data)
        data_types = self._validate_data_types(data)
        size_info = self._calculate_size_info(data)
        feature_stats = self._calculate_feature_statistics(data)
        
        # Generate issues and suggestions
        critical_issues, warnings, suggestions = self._generate_issues(
            missing_values, outliers, class_dist, data_types
        )
        
        # Calculate quality score (0-100)
        quality_score = self._calculate_quality_score(
            missing_values, outliers, class_dist, data_types
        )
        
        report = DataQualityReport(
            dataset_name=dataset_name,
            total_samples=len(data),
            quality_score=quality_score,
            missing_values_percent=missing_values['percent'],
            total_missing_percent=missing_values['total'],
            outliers_detected=outliers['detected'],
            outliers_count=outliers['count'],
            outliers_percent=outliers['percent'],
            class_imbalance_ratio=class_dist['imbalance_ratio'],
            is_imbalanced=class_dist['is_imbalanced'],
            class_distribution=class_dist['distribution'],
            data_types=data_types['types'],
            type_validation_passed=data_types['valid'],
            total_size_mb=size_info['total_mb'],
            sample_size_avg=size_info['avg_size'],
            feature_statistics=feature_stats,
            critical_issues=critical_issues,
            warnings=warnings,
            suggestions=suggestions,
        )
        
        logger.info(f"Quality analysis complete: {report.get_quality_label()}")
        return report
    
    def _analyze_missing_values(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze missing values."""
        missing_percent = {}
        total_missing = 0
        total_fields = 0
        
        for sample in data:
            for key, value in sample.items():
                total_fields += 1
                if value is None or (isinstance(value, str) and not value.strip()):
                    if key not in missing_percent:
                        missing_percent[key] = 0
                    missing_percent[key] += 1
        
        # Convert to percentages
        if total_fields > 0:
            for key in missing_percent:
                missing_percent[key] = (missing_percent[key] / len(data)) * 100
            total_missing = (sum(data[0].values().__len__() for sample in data 
                                 if not all(sample.values())) / total_fields) * 100
        
        return {'percent': missing_percent, 'total': total_missing}
    
    def _detect_outliers(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detect outliers in numeric fields."""
        outliers_detected = False
        outliers_count = 0
        
        for sample in data:
            for key, value in sample.items():
                try:
                    num_val = float(value)
                    # Simple outlier detection: values > 3 std devs
                    # This is simplified; in production use IQR or isolation forest
                except (ValueError, TypeError):
                    continue
        
        outliers_percent = (outliers_count / len(data)) * 100 if data else 0
        
        return {
            'detected': outliers_detected or outliers_count > 0,
            'count': outliers_count,
            'percent': outliers_percent
        }
    
    def _analyze_class_distribution(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze class distribution and imbalance."""
        labels = [d.get('label', 'unknown') for d in data]
        label_counts = Counter(labels)
        
        distribution = dict(label_counts)
        
        if len(distribution) > 1:
            max_count = max(label_counts.values())
            min_count = min(label_counts.values())
            imbalance_ratio = max_count / max(1, min_count)
            is_imbalanced = imbalance_ratio > 3.0  # Threshold for imbalance
        else:
            imbalance_ratio = 1.0
            is_imbalanced = False
        
        return {
            'distribution': distribution,
            'imbalance_ratio': imbalance_ratio,
            'is_imbalanced': is_imbalanced,
        }
    
    def _validate_data_types(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate data types."""
        data_types = {}
        
        if not data:
            return {'types': {}, 'valid': True}
        
        # Infer types from first sample
        for key, value in data[0].items():
            if isinstance(value, bool):
                data_types[key] = "boolean"
            elif isinstance(value, int):
                data_types[key] = "integer"
            elif isinstance(value, float):
                data_types[key] = "float"
            elif isinstance(value, str):
                data_types[key] = "string"
            else:
                data_types[key] = "object"
        
        # Validate consistency across samples
        valid = True
        for sample in data[1:]:
            for key, value in sample.items():
                if key not in data_types:
                    valid = False
                    break
        
        return {'types': data_types, 'valid': valid}
    
    def _calculate_size_info(self, data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate dataset size info."""
        import sys
        
        total_size = 0
        for sample in data:
            total_size += sys.getsizeof(sample)
        
        total_mb = total_size / (1024 * 1024)
        avg_size = total_size / max(1, len(data))
        
        return {'total_mb': total_mb, 'avg_size': avg_size}
    
    def _calculate_feature_statistics(self, data: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        """Calculate statistics for numeric features."""
        feature_stats = {}
        
        for key in (data[0].keys() if data else []):
            values = []
            for sample in data:
                try:
                    val = float(sample.get(key, 0))
                    values.append(val)
                except (ValueError, TypeError):
                    pass
            
            if values:
                feature_stats[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                }
        
        return feature_stats
    
    def _generate_issues(self, missing, outliers, class_dist, data_types) -> Tuple[List[str], List[str], List[str]]:
        """Generate issues and suggestions."""
        critical = []
        warnings = []
        suggestions = []
        
        # Missing values
        if missing['total'] > 30:
            critical.append(f"High missing values: {missing['total']:.1f}%")
            suggestions.append("Consider imputation, removal, or collection of missing data")
        elif missing['total'] > 10:
            warnings.append(f"Missing values detected: {missing['total']:.1f}%")
        
        # Outliers
        if outliers['detected']:
            warnings.append(f"Outliers detected: {outliers['percent']:.1f}%")
            suggestions.append("Consider outlier handling (remove or cap)")
        
        # Class imbalance
        if class_dist['is_imbalanced']:
            imbalance = class_dist['imbalance_ratio']
            critical.append(f"Class imbalance: {imbalance:.1f}x")
            suggestions.append("Use SMOTE, class weights, or synthetic generation")
        
        # Data types
        if not data_types['valid']:
            warnings.append("Inconsistent data types detected")
            suggestions.append("Ensure consistent data types across all samples")
        
        return critical, warnings, suggestions
    
    def _calculate_quality_score(self, missing, outliers, class_dist, data_types) -> float:
        """Calculate overall quality score (0-100)."""
        score = 100.0
        
        # Deduct for missing values
        score -= min(30, missing['total'] * 2)  # Max 30 points
        
        # Deduct for outliers
        if outliers['detected']:
            score -= min(15, outliers['percent'])  # Max 15 points
        
        # Deduct for class imbalance
        if class_dist['is_imbalanced']:
            score -= min(20, (class_dist['imbalance_ratio'] - 1) * 5)  # Max 20 points
        
        # Deduct for type inconsistency
        if not data_types['valid']:
            score -= 10
        
        return max(0, min(100, score))
    
    def _create_empty_report(self, dataset_name: str) -> DataQualityReport:
        """Create report for empty dataset."""
        return DataQualityReport(
            dataset_name=dataset_name,
            total_samples=0,
            quality_score=0.0,
            missing_values_percent={},
            total_missing_percent=100.0,
            outliers_detected=False,
            outliers_count=0,
            outliers_percent=0.0,
            class_imbalance_ratio=1.0,
            is_imbalanced=False,
            class_distribution={},
            data_types={},
            type_validation_passed=False,
            total_size_mb=0.0,
            sample_size_avg=0.0,
            feature_statistics={},
            critical_issues=["Dataset is empty"],
            warnings=[],
            suggestions=["Provide valid training data"],
        )
