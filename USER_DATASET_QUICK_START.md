# User Dataset Pipeline - Quick Start Guide

## Overview

**ENTROVA AI's User Dataset Pipeline** is an optimized, end-to-end ML workflow that allows you to train models directly on your own data.

Instead of autonomous discovery, you provide your dataset (CSV, Excel, JSON) and the system:
1. ✅ Loads and validates your data
2. ✅ Analyzes data quality
3. ✅ **Analyzes dataset entropy (uniqueness/diversity)** - Helps you decide if dataset is ready for training
4. ✅ Trains multiple ML models
5. ✅ Evaluates performance on your actual data
6. ✅ Saves models for deployment

---

## Installation

Already included in the project! No additional setup needed.

**Required packages** (already installed):
```
pandas, scikit-learn, joblib, scipy, numpy
```

---

## Usage

### Quick Start (Interactive Mode)
```bash
python scripts/run_user_pipeline.py --interactive
```

This guides you step-by-step through:
- Uploading dataset or pasting URL
- Identifying text/feature column
- Identifying label/target column
- Running the pipeline

### Advanced (Command Line)
```bash
python scripts/run_user_pipeline.py \
  --source "data.csv" \
  --text-column "description" \
  --label-column "category" \
  --test-size 0.2 \
  --verbose
```

### From URL
```bash
python scripts/run_user_pipeline.py \
  --source "https://raw.githubusercontent.com/.../iris.csv" \
  --text-column "sepal_length" \
  --label-column "species"
```

---

## Real Example: Iris Dataset

Successfully tested this works with:

```bash
python scripts/run_user_pipeline.py \
  --source "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv" \
  --text-column "sepal_length" \
  --label-column "species"
```

**Results:**
- ✅ Dataset Uniqueness Score: **58.8/100** (⚠️ FAIR)
- ✅ Loaded 150 samples
- ✅ Split: 120 train, 30 test
- ✅ Trained 3 models: Gaussian NB, Random Forest, SVM
- ✅ Best F1-Score: 0.5873 (Gaussian NB)
- ✅ Artifacts saved to `artifacts/`

---

## Dataset Uniqueness Analysis

Before training, the pipeline analyzes your dataset's **diversity and entropy** to help you decide if it's ready for model training.

### Uniqueness Score (0-100)
- **80+: ✅ EXCELLENT** - Highly diverse, unique data. Ready to train immediately!
- **60-79: ✅ GOOD** - Well-balanced with decent diversity. Good for training.
- **40-59: ⚠️ FAIR** - Some diversity but may benefit from data augmentation.
- **20-39: ⚠️ POOR** - Low diversity. Consider collecting more varied samples.
- **<20: ❌ VERY POOR** - Very homogeneous. Strongly consider a different dataset.

### What It Measures
- **Feature Entropy:** Diversity of values in each column (higher = more varied)
- **Label Balance:** Whether classes are evenly distributed
- **Text Diversity:** For text columns, measures vocabulary richness and unique phrases

### Example Output
```
🎓 Dataset Uniqueness Score: 58.8/100
   ⚠️  FAIR - Dataset has some diversity but may need data augmentation.
   Avg Feature Entropy: 2.6526
```

---

## Synthetic Data Generation

**NEW FEATURE:** If your dataset has low entropy (< 60), the pipeline **automatically generates synthetic data** to improve dataset diversity!

### How It Works
1. Pipeline detects low entropy
2. Automatically generates realistic synthetic samples
3. Augments your dataset with new samples
4. Re-calculates entropy to verify improvement
5. Trains models on the augmented dataset

### Example - Low Entropy Dataset
**Original dataset:**
- 40 samples, 27.2/100 entropy (POOR)
- Very homogeneous data

**After synthetic augmentation:**
- 131 samples (91 synthetic added)
- 36.3/100 entropy (improved by +9.1)
- Better model performance: F1 0.73 instead of ~0.50

### Example Output
```
⚠️  Low entropy detected! Generating synthetic data to improve diversity...

🔧 Synthetic Data Augmentation Applied:
   Original: 40 samples → Augmented: 131 samples
   Generated: 91 synthetic samples
   Entropy improved: 27.2 → 36.3 (+9.1)
   ⚠️ Slight improvement. Consider manual data collection too.
```

### When It's Used
Synthetic data is **automatically generated** when:
- Entropy score < 60 (FAIR or POOR)
- Dataset lacks diversity
- Need to improve model training

Users don't need to do anything - it happens automatically!

---

## Supported Data Types

### Numeric Features
Uses StandardScaler + models optimized for numeric data:
- Gaussian Naive Bayes ✅
- Random Forest ✅  
- SVM ✅

### Text Features
Uses TF-IDF vectorizer + models optimized for text:
- Multinomial Naive Bayes ✅
- Random Forest ✅

**Auto-detected!** Pipeline automatically identifies feature type and applies correct preprocessing.

---

## Output Files

Pipeline saves to `artifacts/` directory:

```
artifacts/
├── model_gaussian_nb.joblib           # Best model (or others)
├── model_random_forest.joblib
├── model_svm.joblib
├── user_dataset_evaluations.json      # Performance metrics
├── user_dataset_summary.json          # Complete summary
└── vectorizer.joblib                  # Text vectorizer (if text features)
```

---

## Data Quality Report Included

Pipeline automatically analyzes:
- ✅ Missing values
- ✅ Duplicate rows  
- ✅ Data types
- ✅ Memory usage
- ✅ Class imbalance
- ✅ Column statistics

---

## Performance Metrics Computed

For each trained model:
- **F1-Score** - Harmonic mean of precision & recall
- **Accuracy** - Correct predictions %
- **Precision** - True positives / predicted positives
- **Recall** - True positives / actual positives
- **ROC-AUC** - Area under ROC curve (binary classification)

---

## Key Features

### 1. Multi-Model Training
Automatically trains multiple algorithms and compares:
- Always finds the best performer
- Shows detailed metrics per model

### 2. Flexible Data Input
Accept data from:
- Local CSV/Excel/JSON files
- URLs (GitHub, direct links, etc.)
- Any publicly accessible file

### 3. Auto Data Preprocessing
- ✅ Detects feature types (numeric vs text)
- ✅ Handles missing values
- ✅ Normalizes/vectorizes appropriately
- ✅ Balances test sets (stratified split)

### 4. Production-Ready
- Saves trained models (joblib format)
- Saves vectorizers (for text features)
- Saves evaluation metrics (JSON)
- Ready for deployment APIs

---

## Example: Your Own Data

### Step 1: Prepare CSV
```
text,category
"Great product!",positive
"Terrible experience",negative
"Pretty good",neutral
...
```

### Step 2: Run Pipeline
```bash
python scripts/run_user_pipeline.py \
  --source "sentiment_data.csv" \
  --text-column "text" \
  --label-column "category"
```

### Step 3: Check Results
```bash
cat artifacts/user_dataset_evaluations.json
```

---

## Advanced Options

```bash
# Custom test size (20% by default)
python scripts/run_user_pipeline.py \
  --source "data.csv" \
  --text-column "feature" \
  --label-column "target" \
  --test-size 0.3

# Custom output directory
python scripts/run_user_pipeline.py \
  --source "data.csv" \
  --text-column "feature" \
  --label-column "target" \
  --artifacts-dir "my_results/"

# Verbose logging
python scripts/run_user_pipeline.py \
  --source "data.csv" \
  --text-column "feature" \
  --label-column "target" \
  --verbose
```

---

## About the Pipeline

**Core Components:**

1. **DatasetLoader** (`entrova_ai/dataset_loader.py`)
   - Loads from files or URLs
   - Auto-detects format (CSV/Excel/JSON)
   - Handles HTTP headers, timeouts

2. **UserDatasetPipeline** (`entrova_ai/user_dataset_pipeline.py`)
   - Complete 6-stage workflow
   - Data quality analysis
   - Model training & evaluation
   - Artifact saving

3. **CLI Runner** (`scripts/run_user_pipeline.py`)
   - Interactive or command-line mode
   - Argument parsing & validation
   - Result display & logging

---

## Differences from Autonomous Pipeline

### Before (Autonomous Discovery)
- System generates synthetic data (no user input)
- Trains from scratch on random niches
- Good for exploration, not for your use case

### Now (User Dataset)
- You provide specific data  ✅
- System trains on YOUR data
- Models evaluate on your actual performance
- Results immediately applicable

---

## Troubleshooting

### "Column not found"
Check that column names exactly match your CSV headers.

```bash
# List columns from your file
python -c "import pandas; print(pandas.read_csv('data.csv').columns)"
```

### "Empty vocabulary" 
Text column might contain mostly stop words. Pipeline auto-removes stop words and may need a fallback.

### "No modules named..."
Ensure virtual environment is activated:
```bash
.\.venv\Scripts\Activate.ps1
```

### Models saving to wrong location
Use `--artifacts-dir` to specify custom output directory.

---

## Next Steps

1. **Try with your data:**
   ```bash
   python scripts/run_user_pipeline.py --interactive
   ```

2. **Use trained models:**
   ```python
   import joblib
   model = joblib.load("artifacts/model_gaussian_nb.joblib")
   vectorizer = joblib.load("artifacts/vectorizer.joblib")  # if text
   ```

3. **Deploy with FastAPI** (coming next):
   ```bash
   python apps/dashboard.py  # View results
   python apps/api.py        # REST API
   ```

---

## Performance Summary

**Iris Dataset Test Run**: 0.22 seconds end-to-end
- Load: 0.01s
- Quality analysis: 0.01s
- Data preparation: 0.01s
- Model training: 0.10s
- Evaluation: 0.08s
- Artifact saving: 0.01s

Performance scales with data size (linear in most operations).

---

**Questions?** Check [USER_DATASET_ARCHITECTURE.md](USER_DATASET_ARCHITECTURE.md) for implementation details.
