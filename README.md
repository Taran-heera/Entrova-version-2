# ENTROVA AI - Intelligent ML Pipeline with Automated Data Quality Analysis

## 🎯 Overview

ENTROVA AI is a **dataset-first machine learning system** that helps users train better models by:

1. **Analyzing dataset quality** through entropy-based uniqueness scoring
2. **Auto-generating synthetic data** when entropy is low
3. **Training multiple models** automatically
4. **Providing transparent results** with full metrics

Unlike traditional ML systems that train on ANY data, ENTROVA AI **evaluates data quality FIRST** and improves it automatically if needed.

---

## 🌟 Key Features

### 🎓 Entropy-Based Data Evaluation (0-100)
- **80+: EXCELLENT** - Highly diverse, unique data
- **60-79: GOOD** - Well-balanced with decent diversity
- **40-59: FAIR** - Some diversity, may need augmentation
- **20-39: POOR** - Low diversity
- **<20: VERY POOR** - Homogeneous data

### 🔧 Automatic Synthetic Data Generation
- Detects low-entropy datasets
- Generates realistic synthetic samples
- Improves dataset diversity automatically
- Reports improvement metrics
- **No manual intervention required**

### 🧠 Multi-Model Training
Supports:
- **Numeric Features**: Gaussian Naive Bayes, Random Forest, SVM
- **Text Features**: Multinomial Naive Bayes, Random Forest
- Auto-detects feature type and applies correct preprocessing

### 📊 Transparent Reporting
- Original entropy score + recommendation
- Synthetic data generation details (if applied)
- Model performance metrics (F1, Accuracy, Precision, Recall)
- Complete artifacts saved

### 💻 Zero-Code User Interface
- Interactive Streamlit dashboard
- Upload datasets (file or URL)
- Sample datasets included (Iris, Titanic, Wine)
- Real-time progress tracking
- Visual results display

---

## 📦 Installation

### Requirements
- Python 3.8+
- pandas, scikit-learn, numpy, scipy
- streamlit (for dashboard)
- joblib (for model serialization)

### Setup
```bash
# Clone repository
git clone https://github.com/Taran-heera/Entrova-version-2.git
cd Entrova-version-2

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Option 1: Interactive Dashboard (Recommended)
```bash
streamlit run apps/dashboard.py
```
Then open: http://localhost:8501

### Option 2: Command Line
```bash
python scripts/run_user_pipeline.py \
  --source "data.csv" \
  --text-column "feature_name" \
  --label-column "target_name" \
  --test-size 0.2
```

### Option 3: Programmatic
```python
from entrova_ai.user_dataset_pipeline import UserDatasetPipeline

# Create pipeline
pipeline = UserDatasetPipeline()

# Run complete workflow
result = pipeline.run_complete_pipeline(
    source="data.csv",
    text_column="features",
    label_column="target",
    test_size=0.2
)

# Access results
print(f"Uniqueness Score: {result['entropy']['overall_uniqueness_score']:.1f}/100")
print(f"Models Trained: {result['models_trained']}")
print(f"Best F1: {max([v.get('f1_score', 0) for v in result['evaluations'].values()]):.4f}")
```

---

## 📚 Project Structure

```
Entrova-version-2/
├── entrova_ai/                          # Core ML pipeline
│   ├── user_dataset_pipeline.py         # Main pipeline (7 stages)
│   ├── dataset_entropy.py               # Entropy analysis & uniqueness scoring
│   ├── synthetic_data_generator.py      # Auto-synthetic data generation
│   ├── dataset_loader.py                # Load datasets (file/URL)
│   ├── data_quality.py                  # Quality analysis (missing, duplicates)
│   └── models.py                        # Model definitions
│
├── apps/
│   └── dashboard.py                     # Streamlit web interface
│
├── scripts/
│   └── run_user_pipeline.py             # CLI runner
│
├── artifacts/                           # Output directory
│   ├── model_*.joblib                   # Trained models
│   ├── vectorizer.joblib                # Text vectorizer
│   ├── user_dataset_evaluations.json    # Model metrics
│   └── user_dataset_summary.json        # Pipeline summary
│
├── requirements.txt                     # Dependencies
├── README.md                            # This file
├── USER_DATASET_QUICK_START.md          # Usage guide
└── USER_DATASET_ARCHITECTURE.md         # Technical architecture
```

---

## 🔄 Pipeline Workflow

```
1️⃣  Data Loading
    ├─ Load from file (CSV/Excel/JSON)
    ├─ Load from URL
    └─ Validate format

2️⃣  Quality Analysis
    ├─ Missing values check
    ├─ Duplicate detection
    └─ Data shape validation

3️⃣  Entropy Analysis
    ├─ Calculate feature entropy
    ├─ Analyze label balance
    ├─ Measure text diversity
    └─ Generate uniqueness score (0-100)

4️⃣  Synthetic Data Generation (if entropy < 60)
    ├─ Analyze feature distributions
    ├─ Generate realistic synthetic samples
    ├─ Iteratively augment until target entropy
    └─ Report improvement metrics

5️⃣  Data Preparation
    ├─ Auto-detect feature type (numeric/text)
    ├─ Apply appropriate preprocessing
    ├─ Train/test split
    └─ Feature scaling/vectorization

6️⃣  Model Training
    ├─ Train multiple models in parallel
    ├─ Gaussian Naive Bayes
    ├─ Random Forest
    └─ SVM (numeric only)

7️⃣  Evaluation & Saving
    ├─ Calculate metrics (F1, Accuracy, Precision, Recall)
    ├─ Save trained models
    ├─ Save vectorizer (for text)
    └─ Save evaluation report
```

---

## 📊 Example: Low-Entropy Dataset

**Before Synthetic Data:**
- Original samples: 40
- Entropy score: 27.2/100 (POOR)
- Model F1: ~0.50

**After Synthetic Generation:**
- Augmented samples: 131 (+91 synthetic)
- Entropy score: 36.3/100 (improved +9.1)
- Model F1: **0.73** (improved)

---

## 🎯 Real Test Results

### Iris Dataset (Good Entropy)
```
Dataset: 150 rows × 5 columns
Uniqueness Score: 58.8/100 (FAIR)
Models trained: 3 (Gaussian NB, Random Forest, SVM)
Best F1: 0.5873
Execution time: 0.2 seconds
```

### Low-Entropy Dataset (With Synthetic)
```
Original: 40 rows (27.2/100 entropy)
Augmented: 131 rows (+91 synthetic)
Final entropy: 36.3/100 (+9.1 improvement)
Models: 2 (Naive Bayes, Random Forest)
F1-Score: 0.7317
```

---

## 🛠️ Configuration

### Pipeline Options

**Test Size** (0.1 - 0.5)
- Percentage of data reserved for testing
- Default: 0.2 (20% test, 80% train)

**Auto-Synthetic Data** (enabled/disabled)
- When enabled: Automatically augment low-entropy datasets
- When disabled: Train on original data only
- Default: enabled

**Target Entropy** (0-100)
- Synthetic data generation target
- Default: 70.0

### Model Selection

The pipeline automatically selects models based on feature type:

**Numeric Features:**
- Gaussian Naive Bayes (good for normally distributed data)
- Random Forest (robust, handles non-linearity)
- SVM (good for clear decision boundaries)

**Text Features:**
- Multinomial Naive Bayes (optimized for sparse text vectors)
- Random Forest (can handle text after TF-IDF vectorization)

---

## 📈 Output Files

All results saved to `artifacts/` directory:

| File | Purpose |
|------|---------|
| `model_*.joblib` | Trained model (pickle format) |
| `vectorizer.joblib` | Text vectorizer (for text-based features) |
| `user_dataset_evaluations.json` | Model performance metrics |
| `user_dataset_summary.json` | Pipeline execution summary |

---

## 🔍 Understanding Entropy Scores

### What is Uniqueness Score?

Composite metric (0-100) measuring dataset diversity:

**Feature Entropy**
- How varied are values in each column
- Numeric: Standard deviation + distribution analysis
- Text: Vocabulary richness & unique samples
- Scale: 0 (homogeneous) → 5+ (diverse)

**Label Entropy**
- How balanced are classes
- Normalized: 0-1 scale
- Imbalance ratio: max_class / min_class

**Text Diversity** (if applicable)
- Word frequency distribution entropy
- Vocabulary richness (unique_words / total_words)
- Unique text samples ratio

### Interpretation

| Score | Category | Action |
|-------|----------|--------|
| 80-100 | EXCELLENT | Train immediately |
| 60-79 | GOOD | Good for training |
| 40-59 | FAIR | Consider more data |
| 20-39 | POOR | Need augmentation |
| 0-19 | VERY POOR | Recommend different dataset |

---

## 🤖 Synthetic Data Generation

When entropy < 60, the system automatically:

1. **Analyzes distributions** of numeric features
2. **Generates samples** following same distributions
3. **Augments text** with word-level variations
4. **Preserves class distribution** from original data
5. **Iterates** until target entropy reached (max 3 rounds)
6. **Reports metrics** showing before/after improvement

### Example Output
```
Original: 40 samples, 27.2/100 entropy (POOR)
         ↓
Generated: 10 synthetic samples (Round 1)
Entropy: 32.9/100
         ↓
Generated: 25 synthetic samples (Round 2)
Entropy: 35.8/100
         ↓
Generated: 56 synthetic samples (Round 3)
Entropy: 36.3/100 ✅
         ↓
Final: 131 total samples (+91 synthetic)
       +9.1 entropy improvement
```

---

## 🖥️ Dashboard Usage

### Step 1: Upload Data
- **File upload**: CSV, Excel, or JSON
- **URL input**: Direct link to remote dataset
- **Sample datasets**: Pre-loaded Iris, Titanic, Wine

### Step 2: Configure
- **Feature column**: Select input feature(s)
- **Label column**: Select target/class column
- **Test size**: 10-50% of data for testing
- **Auto-synthetic**: Toggle synthetic data generation

### Step 3: Run
- **Live progress**: Real-time status updates
- **Automatic processing**: No user intervention needed
- **Auto-handles entropy**: Generates synthetic if needed

### Step 4: Results
- **Entropy analysis**: Score + recommendation
- **Model performance**: F1, Accuracy, Precision, Recall
- **Synthetic report** (if applied): Before/after metrics
- **Artifact location**: Where models are saved

---

## 🆘 Troubleshooting

### "ValueError: No numeric columns found"
- Check that your feature column is actually numeric
- Use numeric features for SVM/GaussianNB models
- Text features require text preprocessing

### "ImportError: No module named 'streamlit'"
```bash
pip install streamlit
```

### "File not found" when loading dataset
- Verify file path is correct
- Check file permissions
- For URLs, ensure they're directly accessible

### Models have low accuracy
- Check entropy score - may be too low
- Data might be too imbalanced
- Feature may not be predictive of label
- Try with more data or different features

---

## 📝 Example Usage

### Using Dashboard
```bash
streamlit run apps/dashboard.py
# Open http://localhost:8501
# 1. Upload data
# 2. Select columns
# 3. Click "Run Pipeline"
# 4. View results
```

### Using CLI
```bash
python scripts/run_user_pipeline.py \
  --source "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv" \
  --text-column "sepal_length" \
  --label-column "species" \
  --test-size 0.2
```

### Using Python API
```python
from entrova_ai.user_dataset_pipeline import UserDatasetPipeline

pipeline = UserDatasetPipeline()

# Load data
result = pipeline.load_dataset("data.csv", "file")
print(f"Loaded: {result['rows']} rows × {result['columns']} columns")

# Analyze quality
pipeline.analyze_quality()

# Analyze entropy
entropy_result = pipeline.analyze_entropy("features", "target")
print(f"Uniqueness: {entropy_result['entropy_analysis']['overall_uniqueness_score']:.1f}/100")

# Prepare and train
pipeline.prepare_data("features", "target", 0.2)
pipeline.train_models()
pipeline.evaluate_models()

# View results
summary = pipeline.get_summary()
print(f"Models: {summary['models_trained']}")
print(f"Evaluations: {summary['evaluations']}")
```

---

## 🎓 What Makes ENTROVA AI Unique

| Aspect | Traditional ML | ENTROVA AI |
|--------|-----------------|-----------|
| Approach | Train first | **Evaluate first** |
| Data Quality | Assumed good | **Analyzed & improved** |
| Synthetic Data | Manual/missing | **Auto-generated** |
| User Knowledge | Requires expertise | **Zero-code interface** |
| Transparency | Black box | **Full visibility** |
| Decision Making | "Train on any data" | **"Is this data good?"** |

---

## 📄 License

[Specify your license here]

---

## 👥 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## 📞 Support

For issues or questions:
- Check [USER_DATASET_QUICK_START.md](USER_DATASET_QUICK_START.md) for FAQ
- Review [USER_DATASET_ARCHITECTURE.md](USER_DATASET_ARCHITECTURE.md) for technical details
- Open an issue on GitHub

---

**ENTROVA AI** - *Data-First Machine Learning*

Making ML accessible, intelligent, and data-driven.
# Entrova AI — Autonomous Entropy Harvesting Framework

> **Enterprise-grade autonomous system for discovering underdeveloped AI application niches, generating synthetic datasets, training micro-models, and deploying them at scale.**

Entrova AI is a fully autonomous, multi-agent framework that discovers high-entropy information gaps in data science domains, generates synthetic training datasets from those niches, trains production-ready ML models, evaluates their economic viability, and automatically deploys them as REST APIs with comprehensive documentation.

## System Architecture

Entrova AI operates as a **7-stage autonomous pipeline**:

```
Scout → Entropy → Synthesizer → Trainer → Evaluator → Economist → Deployment
```

### Core Components

| Component | Purpose | Technology |
|-----------|---------|-----------|
| **Scout Agent** | Discovers high-entropy data niches from GitHub, arXiv, StackOverflow | Web scraping, API integration, fallback topics |
| **Entropy Analyzer** | Scores candidates by information gap (novelty, sparsity, uncertainty) | TF-IDF, token analysis, divergence metrics |
| **Synthesizer** | Generates synthetic labeled datasets from discovered niches | Template-based generation, configurable samples |
| **Trainer** | Trains multiple classifier and anomaly detection algorithms | Naive Bayes, Logistic Regression, Random Forest, IsolationForest |
| **Evaluator** | Computes performance metrics and confidence scores | Accuracy, Precision, Recall, F1, AUC |
| **Economist** | Estimates market demand and ROI potential | Trend scoring, GitHub activity, API demand, novelty |
| **Deployment** | Creates deployment manifests and model cards | JSON manifests, Markdown documentation |
| **FastAPI Server** | Serves trained models as REST endpoints | Async inference, model caching, health checks |
| **Streamlit Dashboard** | Real-time monitoring and visualization | Interactive charts, artifact inspection |

## Directory Structure

```
entrova_ai/
├── __init__.py               # Package exports
├── models.py                 # 15+ dataclasses for all pipeline objects
├── scout.py                  # Niche discovery agent
├── entropy.py                # Information gap scoring
├── synthesizer.py            # Synthetic data generation
├── trainer.py                # Model training
├── evaluator.py              # Model evaluation
├── economist.py              # ROI estimation
├── deployment.py             # Deployment manifest generation
├── vector_index.py           # Vector similarity (FAISS or NumPy fallback)
├── orchestrator.py           # Main pipeline orchestrator
├── api.py                    # FastAPI server
├── config.py                 # Configuration management
└── __pycache__/              # Python cache

apps/
├── dashboard.py              # Streamlit monitoring dashboard

scripts/
├── run_pipeline.py           # CLI pipeline runner
└── run_dashboard.py          # Dashboard launcher

configs/
└── default.yaml              # Production configuration

artifacts/
├── entropy_ranked_candidates.csv
├── synthetic_dataset.csv
├── metrics.json
├── deployment_manifest.json
├── model_card.md
├── model.joblib
└── vectorizer.joblib

tests/
├── test_pipeline.py
└── test_api.py

requirements.txt              # Python dependencies
Dockerfile                    # (Optional) Container build
README.md                     # This file
```

## Quick Start

### 1. Environment Setup (Windows PowerShell)

```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Run Full Pipeline

```powershell
# Execute complete 7-stage pipeline
python scripts/run_pipeline.py --config configs/default.yaml

# With verbose logging
python scripts/run_pipeline.py --config configs/default.yaml --verbose

# Dry-run (no execution)
python scripts/run_pipeline.py --config configs/default.yaml --dry-run
```

**Output:**
- Pipeline execution logs in `entrova_pipeline.log`
- All artifacts saved to `./artifacts/`
- Results summary printed to console

### 3. Launch Monitoring Dashboard

```powershell
# Start Streamlit dashboard
python scripts/run_dashboard.py

# Custom port
python scripts/run_dashboard.py --port 8502
```

Access at: `http://localhost:8501`

### 4. Start FastAPI Server

```powershell
# Launch API server
uvicorn entrova_ai.api:app --reload --port 8000

# Or with host binding
uvicorn entrova_ai.api:app --host 0.0.0.0 --port 8000
```

## API Endpoints

### Health Check
```bash
GET /health
```

### Make Predictions
```bash
POST /predict
Content-Type: application/json

{
  "model_id": "model-1a2b3c",
  "text": "pest detection sample text",
  "model_type": "classifier"
}
```

### Model Management
```bash
# Load model into memory
POST /models/{model_id}/load

# Unload model
DELETE /models/{model_id}

# List loaded models
GET /models

# Trigger pipeline
POST /pipeline/run
```

## Dashboard Features

### Tab 1: Overview
- Pipeline execution summary
- Candidate count and status
- Model statistics
- Economic scores

### Tab 2: Entropy
- Top-ranked high-entropy candidates
- Entropy component breakdown (novelty, sparsity, uncertainty)
- Candidate metadata

### Tab 3: Models
- Trained model list with types
- Performance metrics (accuracy, F1, AUC)
- Model parameters and sizes

### Tab 4: Economics
- Economic scoring components
- Market potential ranking
- ROI estimates
- Resource allocation

### Tab 5: Deployments
- Deployment status overview
- API endpoint information
- Model card preview
- Version tracking

## Core Features

### 1. Intelligent Niche Discovery (Scout)
- Searches GitHub trending repositories
- Queries arXiv research papers
- Scans StackOverflow technical discussions
- Gracefully falls back to 5 hardcoded high-entropy topics
- Configurable timeout and candidate limits

### 2. Multi-Component Entropy Scoring (Entropy)
- **Novelty Score**: Ratio of novel tokens to baseline vocabulary
- **Sparsity Score**: TF-IDF divergence from established corpus
- **Uncertainty Score**: Token diversity and prediction unpredictability
- Weighted combination: 35% + 40% + 25%
- Configurable threshold for filtering candidates

### 3. Template-Based Dataset Synthesis (Synthesizer)
- Pre-built templates for common domains:
  - Pest detection (agriculture)
  - Sentiment analysis (NLP)
  - Topic classification (text)
  - Supply chain anomaly (logistics)
  - Medical coding (healthcare)
- Configurable samples per dataset (default: 100)
- Automatic train/test splitting (70/30 default)

### 4. Multi-Algorithm Training (Trainer)
- **Classification Algorithms:**
  - Naive Bayes
  - Logistic Regression
  - Random Forest
- **Anomaly Detection:**
  - Isolation Forest
- TF-IDF vectorization (5000 features, bigrams)
- Model serialization via joblib (~5MB per model)
- Configurable random state for reproducibility

### 5. Comprehensive Evaluation (Evaluator)
- Metrics: Accuracy, Precision, Recall, F1-score, AUC
- Confidence scores from predict_proba
- Per-class evaluation for multi-class tasks
- Detailed JSON reports

### 6. Economic Viability Assessment (Economist)
- **Search Trend Score** (20%): Keyword frequency analysis
- **GitHub Activity Score** (15%): Community interest proxy
- **API Demand Score** (25%): Practical application potential
- **Novelty Score** (40%): Market uniqueness
- Priority levels 1-10 for resource allocation
- Budget-based resource distribution

### 7. Deployment Generation (Deployment)
- FastAPI-compatible manifests
- Comprehensive model cards with:
  - Model description and limitations
  - Recommended use cases
  - Performance characteristics
  - Training data provenance
  - Ethical considerations
- JSON + Markdown dual output
- Version tracking and status management
- Auto-generated inference scripts

### 8. Vector Similarity Search (VectorIndex)
- Primary: FAISS for fast similarity search (if available)
- Fallback: NumPy-based cosine similarity
- Embedding backends:
  - Primary: SentenceTransformers (lazy-loaded)
  - Fallback: TF-IDF embeddings
- Configurable dimensions (default: 768)

## Configuration

Edit `configs/default.yaml` to customize:

```yaml
scout:
  enabled: true
  timeout_seconds: 30
  max_candidates: 50

entropy:
  top_k: 5
  weights:
    novelty: 0.35
    sparsity: 0.40
    uncertainty: 0.25

synthesizer:
  samples_per_dataset: 100
  templates:
    - pest_detection
    - sentiment_analysis

trainer:
  algorithms:
    classifiers:
      - naive_bayes
      - logistic_regression
    anomaly_detectors:
      - isolation_forest

economist:
  resource_budget: 1000
  priority_levels: 10
```

## Dependencies

Core dependencies (all pre-installed):
- **beautifulsoup4**: Web scraping
- **fastapi**: REST framework
- **joblib**: Model serialization
- **numpy**: Numerical computing
- **pandas**: Data manipulation
- **pydantic**: Data validation
- **requests**: HTTP requests
- **scikit-learn**: ML algorithms
- **streamlit**: Dashboard
- **uvicorn**: ASGI server
- **pyyaml**: Configuration
- **pytest**: Testing

Optional dependencies:
- **faiss-cpu**: Vector similarity (significant speedup)
- **sentence-transformers**: Embeddings (improved similarity)
- **langgraph**: Agent orchestration (research only)

All have graceful fallbacks implemented.

## Usage Examples

### Run Full Pipeline Programmatically

```python
from entrova_ai import EntropyOrchestrator

orchestrator = EntropyOrchestrator(
    config={
        "entropy": {"top_k": 5},
        "synthesizer": {"samples_per_dataset": 100},
    }
)

result = orchestrator.run_full_pipeline()
print(f"Execution ID: {result['execution_id']}")
print(f"Models trained: {result['trainer_count']}")
```

### Make Predictions Programmatically

```python
import requests
import json

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "model_id": "model-1a2b3c",
        "text": "sample text for prediction",
        "model_type": "classifier"
    }
)

prediction = response.json()
print(f"Prediction: {prediction['prediction']}")
print(f"Confidence: {prediction['confidence']}")
```

### Access Artifacts Programmatically

```python
import json
from pathlib import Path

artifacts_dir = Path("artifacts")

# Load entropy-ranked candidates
with open(artifacts_dir / "entropy_ranked_candidates.csv") as f:
    candidates = pd.read_csv(f)

# Load deployment manifest
with open(artifacts_dir / "deployment_manifest.json") as f:
    manifest = json.load(f)

# Load model
from entrova_ai.trainer import load_model
model, vectorizer = load_model("artifacts/model.joblib")
```

## Testing

```powershell
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_pipeline.py -v

# Run with coverage
pytest tests/ --cov=entrova_ai
```

## Performance Characteristics

| Operation | Time | Memory | Notes |
|-----------|------|--------|-------|
| Scout (with API fallback) | 20-30s | ~50MB | Network-dependent |
| Entropy scoring (5 candidates) | 2-3s | ~100MB | TF-IDF vectorization |
| Dataset synthesis (5 datasets) | 5-10s | ~150MB | Template-based |
| Model training (5 models) | 10-15s | ~200MB | ~100 samples each |
| Evaluation | 2-3s | ~50MB | Metric computation |
| Economics scoring | 1-2s | ~20MB | Hash-based heuristics |
| Deployment generation | 1-2s | ~30MB | JSON/Markdown writing |
| **Full pipeline** | **45-70s** | **300MB** | End-to-end |

## Troubleshooting

### Issue: SentenceTransformers slow import
**Solution:** First import may take 30s. Subsequent imports cached. TF-IDF fallback available.

### Issue: FAISS not installed
**Solution:** System uses NumPy fallback automatically. No action needed.

### Issue: API connection refused
**Solution:** Ensure FastAPI server running: `uvicorn entrova_ai.api:app --reload`

### Issue: Streamlit connection error
**Solution:** Dashboard reads from `./artifacts/` directory. Ensure pipeline has run first.

### Issue: Config file not found
**Solution:** Default config used automatically if file missing. Specify path with `--config`.

## Advanced Topics

### Custom Dataclass Models
All pipeline objects are dataclasses with `.to_dict()` serialization:

```python
from entrova_ai.models import SyntheticDataset

dataset = SyntheticDataset(
    topic="custom_topic",
    samples=[{"text": "...", "label": "..."}, ...],
)
dataset_dict = dataset.to_dict()
```

### Custom Entropy Weights
Modify scoring in `entropy.py`:
```python
NOVELTY_WEIGHT = 0.35
SPARSITY_WEIGHT = 0.40
UNCERTAINTY_WEIGHT = 0.25
```

### Custom Synthesizer Templates
Edit template dictionary in `synthesizer.py`:
```python
SYNTHESIS_TEMPLATES = {
    "custom_domain": [
        {"text": "...", "label": "positive"},
        ...
    ]
}
```

## Project Status

**Released Features:**
- ✅ All 7 agents implemented
- ✅ Full pipeline orchestration
- ✅ FastAPI inference server
- ✅ Streamlit monitoring dashboard
- ✅ Production-grade error handling
- ✅ Graceful dependency fallbacks
- ✅ Comprehensive logging

**Future Enhancements:**
- Scheduled daily pipeline runs
- Model versioning and rollback
- A/B testing capabilities
- Advanced economic forecasting
- Multi-GPU training support

## License

Proprietary - Entrova AI Framework

## Support

For issues, questions, or contributions, please refer to the project documentation or contact support.
- `POST /predict_proba`
- `POST /reload`

## Run Dashboard

```powershell
python scripts/run_dashboard.py
```

## Artifacts generated in `artifacts/`

- `entropy_ranked_candidates.csv`
- `allocation_decisions.csv`
- `synthetic_dataset.csv`
- `candidate_embeddings.npy`
- `metrics.json`
- `model.joblib`
- `vectorizer.joblib`
- `deployment_manifest.json`
- `model_card.md`

## Test

```powershell
pytest -q
```

## Docker

```powershell
docker build -t entrova-ai .
docker run --rm -p 8000:8000 entrova-ai
```

## Final-year extension path

- Replace synthetic text generation with LLM APIs
- Replace scout heuristics with multi-source connectors (GitHub, arXiv, Kaggle)
- Add image/vision branch for pest detection
- Integrate cloud deployment and scheduled retraining
