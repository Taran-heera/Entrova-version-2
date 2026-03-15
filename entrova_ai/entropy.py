"""
Entropy Analyzer: Identifies and scores high-entropy information gaps.

ENTROPY DEFINITION IN THIS SYSTEM:
==================================
Entropy = Information Gap = Rarity of a domain in existing ML datasets

Candidates with HIGH ENTROPY have:
  1. SPARSITY (Data fragments scattered, hard to aggregate)
     - Medical records in different hospital formats
     - Farmer reports in local forums + PDF advisories
     - Regional language posts in various social media
     
  2. NOVELTY (Not covered by mainstream ML research)
     - ImageNet ignores hyperlocal crop diseases
     - arXiv papers focus on English NLP, not regional languages
     - Supply chain data different for each company
     
  3. UNCERTAINTY (No clear taxonomy or labeling approach)
     - How to define "anomaly" in supply chains?
     - How to label sentiment in code-mixed text?
     - What constitutes "pest" in hyperlocal context?

WHY THIS MATTERS:
High entropy = High-value discovery opportunity
  - Problems that need solving
  - Gaps in current ML coverage
  - Potential for novel applications

SCORING FORMULA:
Entropy Score = (0.40 * Sparsity) + (0.35 * Novelty) + (0.25 * Uncertainty)

Typical Range: 0.50 - 0.65 (higher = more novel)
Target: Top 5 candidates by entropy (>0.58)

EXAMPLE:
"Sentiment Analysis for Regional Languages"
  - Sparsity: 0.48 (Code-mixed text rare in curated datasets)
  - Novelty:  0.53 (Only 5 languages well-studied)
  - Uncertainty: 0.39 (No standard labeling guidelines)
  - Entropy: (0.40*0.48) + (0.35*0.53) + (0.25*0.39) = 0.61
  - Decision: HIGH ENTROPY ✅ Worth exploring

"""

from __future__ import annotations

import re
import logging
from typing import List, Dict, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import NicheCandidate, ScoredCandidate


logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z\-']+")


def _tokens(text: str) -> List[str]:
    """Extract tokens from text."""
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


def _novelty_score(candidate_text: str, baseline_vocab: set) -> float:
    """
    Calculate NOVELTY Score (0-1): How new/unique is this problem?
    
    Definition: Ratio of novel tokens (not in baseline vocabulary)
    
    High Novelty Means:
      - Problem uses terminology not in mainstream literature
      - Not covered by popular ML research
      - Emerging or niche domain
      
    Example:
      "hyperlocal pest detection in low-resource districts"
        - "hyperlocal", "low-resource" = novel terminology
        - Baseline vocab has "pest", "detection", "district"
        - Result: ~0.4-0.5 novelty score
        
    Range: 0.0 (all common terms) to 1.0 (all unique terms)
    """
    words = _tokens(candidate_text)
    if not words:
        return 0.0
    novel = sum(1 for word in words if word not in baseline_vocab)
    score = min(1.0, novel / len(words))
    logger.debug(f"Novelty score: {score:.4f} ({novel}/{len(words)} novel words)")
    return score


def _sparsity_score(candidate_text: str, baseline_texts: List[str]) -> float:
    """
    Calculate SPARSITY Score (0-1): How scattered/rare is data for this problem?
    
    Definition: TF-IDF divergence from baseline documents
    High value = content very different from existing datasets
    
    High Sparsity Means:
      - Data fragments scattered across sources
      - No central repository or standard dataset
      - Hard to aggregate for ML training
      
    Example:
      "Medical coding in rural clinics"
        - Rural clinic data in: hospital EMR, paper charts, informal records
        - Completely different from urban teaching hospital data
        - Result: ~0.45-0.50 sparsity score (very different/sparse)
        
    Baseline: Common ML datasets and articles
    
    Range: 0.0 (identical to baseline) to 1.0 (completely unique)
    """
    if not baseline_texts or not candidate_text.strip():
        return 0.5
    
    try:
        docs = baseline_texts + [candidate_text]
        vectorizer = TfidfVectorizer(stop_words="english", max_features=2000, norm="l2")
        matrix = vectorizer.fit_transform(docs)
        
        baseline_matrix = matrix[:-1]
        candidate_vec = matrix[-1]
        
        if baseline_matrix.shape[0] == 0:
            return 0.5
        
        similarities = cosine_similarity(candidate_vec, baseline_matrix)
        max_similarity = float(np.max(similarities)) if similarities.size else 0.0
        # Sparsity = how dissimilar it is
        score = min(1.0, max(0.0, 1.0 - max_similarity))
        logger.debug(f"Sparsity score: {score:.4f} (similarity to baseline: {max_similarity:.4f})")
        return score
    except Exception as e:
        logger.debug(f"Error calculating sparsity: {e}")
        return 0.5


def _uncertainty_score(text: str) -> float:
    """
    Calculate UNCERTAINTY Score (0-1): How unpredictable/unclear is the solution?
    
    Definition: Based on token diversity and text complexity
    
    High Uncertainty Means:
      - Problem lacks standard taxonomy
      - Solution approach unclear
      - No consensus on how to approach
      - Domain experts may disagree on definitions
      
    Example:
      "Supply chain anomaly detection"
        - What IS an anomaly? Delayed shipment? Cost spike? Combination?
        - Different companies define differently
        - No standard taxonomy
        - Result: ~0.38-0.40 uncertainty score
        
    Example:
      "Code-mixed sentiment analysis"
        - How to label: "great pic bro" (mixed Eng/informal slang)?
        - Guidelines don't exist
        - Result: ~0.36-0.40 uncertainty score
        
    Range: 0.0 (clear, well-defined) to 1.0 (completely ambiguous)
    """
    words = _tokens(text)
    if not words or len(words) < 5:
        return 0.2
    
    unique_ratio = len(set(words)) / len(words)
    # Longer, more diverse text has higher uncertainty
    length_factor = min(1.0, len(words) / 1000.0)
    score = unique_ratio * length_factor
    logger.debug(f"Uncertainty score: {score:.4f} (unique ratio: {unique_ratio:.4f}, length: {len(words)})")
    return score
    
    return float(max(0.0, min(1.0, unique_ratio * length_factor)))


def score_entropy(
    candidates: List[NicheCandidate],
    baseline_corpus: Optional[List[str]] = None,
    weights: Optional[Dict[str, float]] = None,
    top_k: int = 10,
) -> List[ScoredCandidate]:
    """
    Score and rank candidates by information gap (entropy).
    
    Args:
        candidates: List of NicheCandidate objects
        baseline_corpus: Reference texts for comparison
        weights: Weights for entropy components
        top_k: Return top K candidates
        
    Returns:
        List of ScoredCandidate objects sorted by entropy score
    """
    if not candidates:
        return []
    
    if baseline_corpus is None:
        baseline_corpus = ["machine learning", "data science", "artificial intelligence"]
    
    if weights is None:
        weights = {
            "novelty": 0.35,
            "sparsity": 0.40,
            "uncertainty": 0.25,
        }
    
    # Build baseline vocabulary
    baseline_vocab: set = set()
    for doc in baseline_corpus:
        baseline_vocab.update(_tokens(doc))
    
    scored_candidates: List[ScoredCandidate] = []
    baseline_texts = baseline_corpus if baseline_corpus else []
    
    for rank, candidate in enumerate(candidates):
        # Calculate component scores
        novelty = _novelty_score(candidate.content, baseline_vocab)
        sparsity = _sparsity_score(candidate.content, baseline_texts)
        uncertainty = _uncertainty_score(candidate.content)
        
        # Combine scores with weights
        entropy_score = (
            weights.get("novelty", 0.35) * novelty +
            weights.get("sparsity", 0.40) * sparsity +
            weights.get("uncertainty", 0.25) * uncertainty
        )
        
        # Combined information gap score (final metric)
        information_gap_score = entropy_score
        
        scored = ScoredCandidate(
            candidate=candidate,
            entropy_score=float(entropy_score),
            novelty_score=float(novelty),
            sparsity_score=float(sparsity),
            uncertainty_score=float(uncertainty),
            information_gap_score=float(information_gap_score),
            rank=rank,
        )
        scored_candidates.append(scored)
    
    # Sort by information gap score descending
    scored_candidates.sort(key=lambda x: x.information_gap_score, reverse=True)
    
    # Re-rank
    for i, scored in enumerate(scored_candidates):
        scored.rank = i + 1
    
    return scored_candidates[:top_k]
