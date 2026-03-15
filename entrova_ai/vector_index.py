"""
Vector Index: Manages embeddings and similarity search using FAISS or fallback.
"""

from __future__ import annotations

import logging
from typing import List, Dict, Optional
import numpy as np

try:
    import faiss
    HAS_FAISS = True
except (ImportError, Exception):
    HAS_FAISS = False

HAS_SENTENCE_TRANSFORMERS = False  # Lazy load to avoid import issues

logger = logging.getLogger(__name__)


class VectorIndex:
    """Vector database for similarity search."""
    
    def __init__(self, dimension: int = 768, use_faiss: bool = True):
        """Initialize vector index."""
        self.dimension = dimension
        self.use_faiss = use_faiss and HAS_FAISS
        self.embeddings = None
        self.index = None
        self.texts = []
        self.model = None
        
        if self.use_faiss:
            self.index = faiss.IndexFlatL2(dimension)
            logger.info("Using FAISS vector index")
        else:
            logger.info("Using numpy fallback vector index")
    
    def add_texts(self, texts: List[str], embeddings: Optional[np.ndarray] = None):
        """Add texts and embeddings to index."""
        if embeddings is None:
            embeddings = self._generate_embeddings(texts)
        
        embeddings = np.asarray(embeddings, dtype=np.float32)
        
        if self.use_faiss:
            self.index.add(embeddings)
        else:
            if self.embeddings is None:
                self.embeddings = embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, embeddings])
        
        self.texts.extend(texts)
        logger.info(f"Added {len(texts)} texts to vector index")
    
    def search(self, query_text: str, top_k: int = 5) -> List[Dict]:
        """Search for similar texts."""
        query_embedding = self._generate_embeddings([query_text])[0]
        query_embedding = np.asarray([query_embedding], dtype=np.float32)
        
        if self.use_faiss:
            distances, indices = self.index.search(query_embedding, top_k)
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx < len(self.texts):
                    results.append({
                        "rank": i + 1,
                        "text": self.texts[idx],
                        "distance": float(distance),
                        "similarity": 1 / (1 + float(distance)),
                    })
            return results
        else:
            if self.embeddings is None or len(self.embeddings) == 0:
                return []
            
            # Compute similarity using cosine
            similarities = self._cosine_similarity(query_embedding[0], self.embeddings)
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            
            results = []
            for rank, idx in enumerate(top_indices):
                results.append({
                    "rank": rank + 1,
                    "text": self.texts[idx],
                    "similarity": float(similarities[idx]),
                })
            return results
    
    def _generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts."""
        # Try to lazy-load SentenceTransformer on first use
        if self.model is None and not hasattr(self, '_tried_sentence_transformers'):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
                logger.info("SentenceTransformers model loaded successfully")
            except Exception as e:
                logger.debug(f"Error loading SentenceTransformers: {e}, will use TF-IDF fallback")
                self._tried_sentence_transformers = True
        
        # Use model if available
        if self.model is not None:
            try:
                embeddings = self.model.encode(texts, normalize_embeddings=True)
                return embeddings.astype(np.float32)
            except Exception as e:
                logger.warning(f"Error encoding with SentenceTransformers: {e}, using TF-IDF fallback")
        
        # Fallback: TF-IDF based embeddings
        return self._tf_idf_embeddings(texts)
    
    def _tf_idf_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate TF-IDF based embeddings as fallback."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        vectorizer = TfidfVectorizer(max_features=768, stop_words="english")
        embeddings = vectorizer.fit_transform(texts).toarray()
        
        # Pad to dimension
        if embeddings.shape[1] < self.dimension:
            padding = np.zeros((embeddings.shape[0], self.dimension - embeddings.shape[1]))
            embeddings = np.hstack([embeddings, padding])
        else:
            embeddings = embeddings[:, :self.dimension]
        
        return embeddings.astype(np.float32)
    
    @staticmethod
    def _cosine_similarity(query: np.ndarray, data: np.ndarray) -> np.ndarray:
        """Compute cosine similarity."""
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return np.zeros(len(data))
        
        query_normalized = query / query_norm
        data_norms = np.linalg.norm(data, axis=1, keepdims=True)
        data_normalized = data / (data_norms + 1e-8)
        
        similarities = np.dot(data_normalized, query_normalized)
        return similarities


def create_vector_index(
    texts: List[str],
    dimension: int = 768,
    use_faiss: bool = True,
) -> VectorIndex:
    """Create and populate vector index."""
    index = VectorIndex(dimension=dimension, use_faiss=use_faiss)
    if texts:
        index.add_texts(texts)
    return index
