"""
Scout Agent: Discovers high-entropy data niches from web sources.

DATA SOURCE DOCUMENTATION:
==========================
This agent aggregates candidates from multiple authoritative sources:

1. GITHUB - Trending Repositories
   Why: Active development indicates emerging tech, community validation, and real-world adoption
   Use: Filters by stars (>100) to ensure popularity; sorting by stargazers identifies momentum
   Value: Real problems being actively solved by developers

2. ArXiV - Academic Research Papers
   Why: Cutting-edge research papers represent frontier knowledge gaps and undiscovered niches
   Use: Searches recent submissions to capture emerging research trends
   Value: Identifies early-stage problems before they enter main discourse

3. Stack Overflow - Developer Discussions
   Why: Crowdsourced problem identification; high voting indicates common pain points
   Use: Filters by votes to find widely-encountered friction points
   Value: Represents real-world developer challenges with quantified interest

4. FALLBACK TOPICS - Curated Data Niches
   Why: Ensures reproducibility and covers domain-specific gaps not found in APIs
   Use: Represents low-data domains and underserved populations
   Value: Ensures system works even when APIs fail; covers socially-impactful gaps

RANDOMIZATION STRATEGY:
Topics are randomized to discover diverse niches across runs.
- Randomly samples from comprehensive topic pool (configurable)
- Explores different GitHub trending categories each run
- Prioritizes entropy (uncertainty) over just popularity
"""

from __future__ import annotations

import re
import random
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

import requests
from bs4 import BeautifulSoup

from .models import NicheCandidate


logger = logging.getLogger(__name__)


# Fallback topics for demonstration and testing
_FALLBACK_TOPICS = [
    {
        "source_url": "fallback://hyperlocal-pest-detection",
        "topic": "Hyperlocal Pest Detection in Low-Resource Districts",
        "description": "Farmers in district-level zones report pest outbreaks late. Data scattered in local forums, extension blogs, PDF advisories. Records are sparse.",
        "content": "Agricultural pest detection at hyperlocal scales faces data scarcity. Crop stages, pest species, and weather correlations remain poorly documented in underserved regions.",
    },
    {
        "source_url": "fallback://underrepresented-language-sentiment",
        "topic": "Sentiment Analysis for Underrepresented Regional Languages",
        "description": "Regional dialects and code-mixed posts lack sentiment labels. Poor reliability in local governance feedback and public services.",
        "content": "Language models focus on high-resource languages. Regional variants, code-mixed text, and local slang create gaps in sentiment analysis across diverse populations.",
    },
    {
        "source_url": "fallback://emerging-cyber-threats",
        "topic": "Emerging Exploit Discussion Mining",
        "description": "Early exploit indicators appear in fragmented sources. Creates uncertainty in threat categorization and delayed defensive action.",
        "content": "Cybersecurity intelligence is scattered across repositories, issue threads, and disclosure platforms. Early detection requires integration of fragmented threat signals.",
    },
    {
        "source_url": "fallback://supply-chain-anomaly",
        "topic": "Supply Chain Anomaly Detection",
        "description": "End-to-end supply chain data lacks real-time anomaly labels. Disruption detection remains reactive rather than predictive.",
        "content": "Global supply chains generate massive data but lack labeled anomalies. Predictive detection of disruptions could reduce business impact significantly.",
    },
    {
        "source_url": "fallback://medical-code-classification",
        "topic": "Medical Coding Automation for Rural Clinics",
        "description": "Rural healthcare systems lack resources for proper ICD coding. Automation could reduce administrative burden and improve billing accuracy.",
        "content": "Medical coding is bottleneck in rural clinics. Automated classification from clinical notes could enable better resource allocation in underserved regions.",
    },
]


def _tokenize(text: str) -> List[str]:
    """Extract tokens from text."""
    return re.findall(r"[A-Za-z][A-Za-z\-']+", text.lower())


def _extract_text_from_html(html: str, max_chars: int = 5000) -> str:
    """Extract readable text from HTML."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        # Remove scripts and styles
        for script in soup(["script", "style"]):
            script.decompose()
        title = soup.title.string if soup.title else ""
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "div", "h1", "h2", "h3"])]
        text = " ".join([title, *paragraphs]).strip()
        text = re.sub(r"\s+", " ", text)
        return text[:max_chars]
    except Exception as e:
        logger.debug(f"HTML extraction error: {e}")
        return ""


def _fetch_github_trending(topic: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Fetch trending GitHub repos for a topic."""
    results = []
    try:
        url = "https://api.github.com/search/repositories"
        params = {
            "q": f"{topic} stars:>100",
            "sort": "stars",
            "order": "desc",
            "per_page": max_results,
        }
        response = requests.get(url, params=params, timeout=5)
        if response.status_code == 200:
            data = response.json()
            for repo in data.get("items", []):
                results.append({
                    "source_url": repo["html_url"],
                    "topic": f"{topic} (GitHub)",
                    "description": repo.get("description", "No description"),
                    "content": f"Repository: {repo['name']}\nStars: {repo['stargazers_count']}\nLanguage: {repo.get('language', 'Unknown')}",
                })
    except Exception as e:
        logger.debug(f"GitHub API error for '{topic}': {e}")
    return results


def _fetch_arxiv_papers(topic: str, max_results: int = 2) -> List[Dict[str, str]]:
    """Fetch research papers from arXiv."""
    results = []
    try:
        url = "http://export.arxiv.org/api/query"
        params = {
            "search_query": f"all:{topic}",
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        response = requests.get(url, params=params, timeout=5)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, "xml")
            entries = soup.find_all("entry")
            for entry in entries[:max_results]:
                title = entry.find("title")
                summary = entry.find("summary")
                results.append({
                    "source_url": entry.find("id").text if entry.find("id") else "",
                    "topic": f"{topic} (arXiv)",
                    "description": title.text.strip() if title else topic,
                    "content": summary.text.strip() if summary else "",
                })
    except Exception as e:
        logger.debug(f"arXiv API error for '{topic}': {e}")
    return results


def _fetch_stack_overflow_discussions(topic: str, max_results: int = 2) -> List[Dict[str, str]]:
    """Fetch Stack Overflow discussions."""
    results = []
    try:
        url = "https://api.stackexchange.com/2.3/search"
        params = {
            "intitle": topic,
            "sort": "votes",
            "order": "desc",
            "pagesize": max_results,
            "site": "stackoverflow",
        }
        response = requests.get(url, params=params, timeout=5)
        if response.status_code == 200:
            data = response.json()
            for item in data.get("items", []):
                results.append({
                    "source_url": item["link"],
                    "topic": f"{topic} (StackOverflow)",
                    "description": item.get("title", topic),
                    "content": f"Score: {item['score']}, Tags: {', '.join(item.get('tags', []))}",
                })
    except Exception as e:
        logger.debug(f"Stack Overflow API error for '{topic}': {e}")
    return results


def scout_candidates(
    seed_topics: Optional[List[str]] = None,
    timeout_seconds: int = 10,
    max_candidates: int = 20,
    include_fallback: bool = True,
    randomize: bool = True,
) -> List[NicheCandidate]:
    """
    Scout for high-entropy data niches from diverse authoritative sources.
    
    Args:
        seed_topics: Initial topics to explore. If None, uses comprehensive seed pool.
        timeout_seconds: Request timeout for API calls (seconds)
        max_candidates: Maximum candidates to return
        include_fallback: Include fallback topics for reproducibility and robustness
        randomize: Randomly sample topics for diversity across runs
        
    Returns:
        List of discovered NicheCandidate objects ranked by entropy potential
        
    Data Flow:
    1. Input: seed_topics (or random sample from TOPIC_POOL if randomize=True)
    2. Fetch: GitHub repos, arXiv papers, Stack Overflow discussions
    3. Augment: Add fallback topics for edge cases and reproducibility
    4. Deduplicate: Remove duplicate topics
    5. Output: Unique candidates limited to max_candidates
    
    Example:
        >>> candidates = scout_candidates(randomize=True)  # Different topics each run
        >>> candidates = scout_candidates(randomize=False)  # Same topics each run
    """
    candidates = []
    
    # Comprehensive topic pool covering diverse knowledge domains
    TOPIC_POOL = [
        # Agriculture, Food Systems & Resource Management
        "crop anomaly detection",
        "precision agriculture optimization",
        "pest management systems",
        "food waste prediction",
        
        # Language, NLP & Linguistics
        "underrepresented language NLP",
        "code-mixed text analysis",
        "low-resource language models",
        "dialect sentiment analysis",
        
        # Supply Chain, Logistics & Manufacturing
        "supply chain optimization",
        "demand forecasting",
        "inventory management",
        "manufacturing defect detection",
        
        # Healthcare, Medicine & Public Health
        "medical coding automation",
        "diagnostic imaging analysis",
        "patient outcome prediction",
        "epidemiological modeling",
        
        # Security, Privacy & Threat Detection
        "cybersecurity threat detection",
        "vulnerability disclosure mining",
        "anomaly detection systems",
        "privacy-preserving machine learning",
        
        # Emerging Technologies
        "quantum computing applications",
        "blockchain distributed consensus",
        "edge computing optimization",
        "federated learning systems",
    ]
    
    if seed_topics is None:
        # Randomly select topics for diversity across runs
        if randomize:
            seed_topics = random.sample(TOPIC_POOL, k=random.randint(4, 8))
            logger.info(f"[SCOUT] Randomly selected {len(seed_topics)} topics: {seed_topics}")
        else:
            # Default deterministic topics (reproducible)
            seed_topics = [
                "crop anomaly detection",
                "underrepresented language NLP",
                "supply chain optimization",
                "medical coding automation",
                "cybersecurity threat detection",
            ]
            logger.info(f"[SCOUT] Using default seed topics (reproducible mode)")
    
    # Fetch from web sources
    for topic in seed_topics:
        try:
            # GitHub
            gh_results = _fetch_github_trending(topic, max_results=1)
            for result in gh_results:
                candidates.append(NicheCandidate(
                    source_url=result["source_url"],
                    topic=result["topic"],
                    description=result["description"],
                    content=result["content"],
                ))
            
            # arXiv
            arxiv_results = _fetch_arxiv_papers(topic, max_results=1)
            for result in arxiv_results:
                candidates.append(NicheCandidate(
                    source_url=result["source_url"],
                    topic=result["topic"],
                    description=result["description"],
                    content=result["content"],
                ))
            
            # Stack Overflow
            so_results = _fetch_stack_overflow_discussions(topic, max_results=1)
            for result in so_results:
                candidates.append(NicheCandidate(
                    source_url=result["source_url"],
                    topic=result["topic"],
                    description=result["description"],
                    content=result["content"],
                ))
                
        except Exception as e:
            logger.warning(f"Error scouting topic '{topic}': {e}")
    
    # Add fallback topics for diversity
    if include_fallback:
        for fallback in _FALLBACK_TOPICS:
            candidates.append(NicheCandidate(
                source_url=fallback["source_url"],
                topic=fallback["topic"],
                description=fallback["description"],
                content=fallback["content"],
            ))
    
    # Remove duplicates and limit
    seen = set()
    unique_candidates = []
    for c in candidates:
        if c.topic not in seen:
            seen.add(c.topic)
            unique_candidates.append(c)
    
    return unique_candidates[:max_candidates]


def scout_from_urls(
    urls: List[str],
    timeout_seconds: int = 10,
) -> List[NicheCandidate]:
    """Scout from specific URLs."""
    candidates = []
    for url in urls:
        try:
            response = requests.get(url, timeout=timeout_seconds)
            if response.status_code == 200:
                text = _extract_text_from_html(response.text)
                # Extract topic from URL or content
                topic = url.split("/")[-1].replace("-", " ").replace("_", " ")
                candidates.append(NicheCandidate(
                    source_url=url,
                    topic=topic,
                    description=text[:200],
                    content=text,
                ))
        except Exception as e:
            logger.warning(f"Error fetching {url}: {e}")
    
    return candidates
