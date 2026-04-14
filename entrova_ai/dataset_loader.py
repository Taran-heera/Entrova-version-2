"""
Simple Dataset Loader - No API Keys Required.

Supports:
- Local CSV/Excel/JSON file uploads
- Direct URLs to datasets
- No authentication required - works with any public URL
"""

from __future__ import annotations

import logging
import io
from typing import Optional, Tuple, Dict, Any
from pathlib import Path
import requests
import pandas as pd

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load datasets from files or URLs - no API keys needed."""
    
    def __init__(self):
        self.timeout = 30
        self.max_size_mb = 100
    
    def load_from_source(
        self,
        source: str,
        source_type: str = "auto"
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Load dataset from file or URL.
        
        Args:
            source: File path or URL
            source_type: 'file', 'url', or 'auto'
        
        Returns:
            Tuple of (DataFrame, metadata_dict)
        """
        logger.info(f"Loading dataset...")
        
        try:
            if source_type == "auto":
                source_type = "file" if str(source).startswith(('/', 'C:', '.')) or Path(str(source)).exists() else "url"
            
            if source_type == "file":
                return self._load_from_file(source)
            elif source_type == "url":
                return self._load_from_url(source)
            else:
                return None, {"error": f"Unknown source type: {source_type}"}
        
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return None, {"error": str(e)}
    
    def _load_from_file(self, filepath: str) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        """Load from local or uploaded file."""
        try:
            # Handle streamlit file uploads
            if hasattr(filepath, 'read'):
                file_obj = filepath
                filename = getattr(filepath, 'name', 'dataset')
            else:
                # Handle string paths
                path = Path(filepath)
                if not path.exists():
                    return None, {"error": f"File not found: {filepath}"}
                filename = str(filepath)
                file_obj = filepath
            
            # Determine file type
            if str(filename).endswith('.csv'):
                df = pd.read_csv(file_obj)
            elif str(filename).endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file_obj)
            elif str(filename).endswith('.json'):
                df = pd.read_json(file_obj)
            else:
                return None, {"error": "Unsupported file format"}
            
            metadata = {
                "source": "local_file",
                "filename": str(filename),
                "size_rows": len(df),
                "size_cols": len(df.columns),
                "columns": list(df.columns),
            }
            
            logger.info(f"Loaded {len(df)} rows from file")
            return df, metadata
        
        except Exception as e:
            logger.error(f"Error loading file: {e}")
            return None, {"error": str(e)}
    
    def _load_from_url(self, url: str) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        """Load from any public URL - works with GitHub, direct links, etc."""
        try:
            # Convert common URL formats to direct content links
            url = self._convert_url(url)
            
            logger.info(f"Downloading dataset...")
            
            # Add user-agent to avoid blocking
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, timeout=self.timeout, headers=headers)
            response.raise_for_status()
            
            # Check size
            size_mb = len(response.content) / (1024 * 1024)
            if size_mb > self.max_size_mb:
                return None, {"error": f"File too large: {size_mb:.2f}MB (max {self.max_size_mb}MB)"}
            
            # Parse based on filename or content type
            content_type = response.headers.get('content-type', '').lower()
            url_lower = url.lower()
            
            try:
                if 'csv' in url_lower or 'text/csv' in content_type:
                    df = pd.read_csv(io.StringIO(response.text))
                elif 'json' in url_lower or 'json' in content_type:
                    df = pd.read_json(io.StringIO(response.text))
                else:
                    # Try CSV first, then JSON
                    try:
                        df = pd.read_csv(io.StringIO(response.text))
                    except:
                        df = pd.read_json(io.StringIO(response.text))
            except Exception as parse_err:
                return None, {"error": f"Could not parse file: {str(parse_err)}"}
            
            metadata = {
                "source": "url",
                "size_mb": round(size_mb, 2),
                "size_rows": len(df),
                "size_cols": len(df.columns),
                "columns": list(df.columns),
            }
            
            logger.info(f"Loaded {len(df)} rows from URL")
            return df, metadata
        
        except requests.exceptions.ConnectionError:
            return None, {"error": "Connection failed - check URL and internet"}
        except requests.exceptions.Timeout:
            return None, {"error": "Request timeout - URL took too long"}
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                return None, {"error": "URL not found (404) - check the link"}
            elif e.response.status_code == 403:
                return None, {"error": "Access denied (403) - URL requires authentication"}
            else:
                return None, {"error": f"HTTP Error {e.response.status_code}"}
        except Exception as e:
            logger.error(f"Error loading from URL: {e}")
            return None, {"error": f"Error: {str(e)}"}
    
    def _convert_url(self, url: str) -> str:
        """Convert various URL formats to direct download links."""
        # GitHub blob URL to raw content
        if "github.com" in url and "/blob/" in url:
            url = url.replace("github.com", "raw.githubusercontent.com")
            url = url.replace("/blob/", "/")
        
        # Remove common URL parameters that might cause issues
        if "?" in url:
            url = url.split("?")[0]
        
        return url
    
    def validate_dataset(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate loaded dataset."""
        if df is None or len(df) == 0:
            return {"valid": False, "error": "Empty dataset"}
        
        validation = {
            "valid": True,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "duplicates": df.duplicated().sum(),
        }
        
        return validation


def format_dataset_source(source_type: str, source: str) -> str:
    """Format dataset source for display."""
    if source_type == "file":
        return f"Local: {Path(source).name}"
    else:
        return f"URL: {source[:60]}..."


def get_sample_datasets() -> Dict[str, str]:
    """Get sample dataset URLs - no authentication required."""
    return {
        "Iris (CSV)": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv",
        "Titanic (CSV)": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
        "Wine Quality (CSV)": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/wine_quality_red.csv",
        "Breast Cancer (CSV)": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/breast-cancer.csv",
        "Penguins (CSV)": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv",
    }
