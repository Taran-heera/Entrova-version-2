# User Dataset Pipeline - Architecture & Implementation

## System Architecture

```
User Input (File/URL)
        ↓
[DatasetLoader]
        ↓
    ✅ Loaded Data (CSV/Excel/JSON)
        ↓
[DataQualityAnalyzer]
        ↓
    ✅ Data Validation Report
        ↓
[UserDatasetPipeline]
    ├─→ load_dataset()
    ├─→ analyze_quality()
    ├─→ prepare_data()
    │   ├─ Feature Type Detection (numeric vs text)
    │   ├─ Train/Test Split (stratified)
    │   ├─ Numeric: StandardScaler
    │   └─ Text: TF-IDF Vectorizer
    ├─→ train_models()
    │   ├─ GaussianNB (numeric) / MultinomialNB (text)
    │   ├─ RandomForest
    │   └─ SVM (numeric only)
    ├─→ evaluate_models()
    │   └─ Accuracy, Precision, Recall, F1, ROC-AUC
    ├─→ save_results()
    │   └─ joblib, JSON artifacts
    └─→ run_complete_pipeline()
        └─ Orchestrates all 6 stages
        ↓
    ✅ Trained Models + Metrics
        ↓
    artifacts/
    ├── model_*.joblib
    ├── vectorizer.joblib
    ├── user_dataset_evaluations.json
    └── user_dataset_summary.json
```

---

## Component Details

### 1. DatasetLoader (`entrova_ai/dataset_loader.py`)

**Purpose:** Load datasets from files or URLs

**Supported Formats:**
- CSV (`.csv`)
- Excel (`.xlsx`, `.xls`)
- JSON (`.json`)

**URL Support:**
- GitHub raw content (`github.com/raw/...`)
- Direct S3 URLs
- Any HTTPS file URL

**Key Methods:**
```python
load_from_source(source: str, source_type: str) -> Tuple[pd.DataFrame, Dict]
  # source_type: 'file', 'url', or 'auto'
  # Returns: (dataframe, metadata dict)

_load_from_file(file_path: str) -> Tuple[pd.DataFrame, Dict]
_load_from_url(url: str) -> Tuple[pd.DataFrame, Dict]
```

**Features:**
- Auto-format detection
- Size validation (100MB max)
- Timeout protection (30s)
- Error handling with fallbacks
- Metadata generation (rows, columns, size)

---

### 2. UserDatasetPipeline (`entrova_ai/user_dataset_pipeline.py`)

**Core Class:** `UserDatasetPipeline`

#### Stage 1: Load Dataset
```python
def load_dataset(source: str, source_type: str = "auto") -> Dict[str, Any]
```
- Validates source type
- Loads data via DatasetLoader
- Returns: rows, columns, column names, metadata

#### Stage 2: Analyze Quality
```python
def analyze_quality() -> Dict[str, Any]
```
- Missing values per column
- Duplicate rows count
- Data type detection
- Memory usage
- Text column identification (>20 char avg)
- Returns: complete quality report

#### Stage 3: Prepare Data
```python
def prepare_data(
    text_column: str,
    label_column: str,
    test_size: float = 0.2,
) -> Dict[str, Any]
```

**Feature Type Detection:**
```python
is_numeric = pd.api.types.is_numeric_dtype(df[text_column])
```

**For Numeric Features:**
- `StandardScaler` (normalize to mean=0, std=1)
- Convert to sparse CSR matrix for consistency
- Used by: GaussianNB, RandomForest, SVM

**For Text Features:**
- `TfidfVectorizer` (term frequency-inverse document frequency)
- max_features=5000
- Remove English stop words
- Sparse matrix format
- Used by: MultinomialNB, RandomForest

**Train/Test Split:**
- Stratified split (maintains class distribution)
- Size: 80% train, 20% test (configurable)
- Random seed: 42 (reproducibility)

#### Stage 4: Train Models
```python
def train_models() -> Dict[str, Any]
```

**For Numeric Features:**
1. **Gaussian Naive Bayes**
   - Assumes Gaussian (normal) distribution
   - Fast, good baseline
   - Works with: continuous numeric data

2. **Random Forest**
   - Ensemble of decision trees
   - Handles high-dimensional data well
   - Feature selection (SelectKBest) if >1000 features
   - max_depth=10 to prevent overfitting

3. **SVM (Support Vector Machine)**
   - Only for datasets <5000 samples (memory-efficient)
   - kernel='rbf' (non-linear boundaries)
   - Excellent for small-to-medium datasets

**For Text Features:**
1. **Multinomial Naive Bayes**
   - Designed for count data (text)
   - Fast, good with sparse features
   - Works well for text classification

2. **Random Forest**
   - Same as numeric variant
   - Works with sparse TF-IDF vectors
   - Good for text feature importance

#### Stage 5: Evaluate Models
```python
def evaluate_models() -> Dict[str, Any]
```

**Metrics Calculated:**
- **Accuracy:** (TP + TN) / (TP + TN + FP + FN)
- **Precision:** TP / (TP + FP) - "of positives predicted, how many correct?"
- **Recall:** TP / (TP + FN) - "of actual positives, how many found?"
- **F1-Score:** 2 × (Precision × Recall) / (Precision + Recall) - harmonic mean
- **ROC-AUC:** Area under Receiver Operating Characteristic curve (binary only)

**Best Model Selection:**
```python
best_model = max(evaluations.items(), 
                 key=lambda x: x[1]['f1_score'])
```

#### Stage 6: Save Artifacts
```python
def save_results() -> Dict[str, Any]
```

**Saved Files:**
- `model_<name>.joblib` - Trained model
- `vectorizer.joblib` - Text vectorizer (if applicable)  
- `user_dataset_evaluations.json` - All metrics
- `user_dataset_summary.json` - Complete execution summary

---

### 3. CLI Runner (`scripts/run_user_pipeline.py`)

**Two Modes:**

1. **Interactive Mode**
   ```bash
   python scripts/run_user_pipeline.py --interactive
   ```
   - Step-by-step prompts
   - User-friendly guidance
   - No command-line experience needed

2. **Command-Line Mode**
   ```bash
   python scripts/run_user_pipeline.py \
     --source "data.csv" \
     --text-column "feature" \
     --label-column "target"
   ```

**Arguments:**
```
--source          Path or URL to dataset (required)
--text-column     Feature column name (required)  
--label-column    Target/label column name (required)
--test-size       Test split proportion (0.2 default)
--artifacts-dir   Output directory (artifacts/ default)
--verbose         Enable debug logging
--interactive     Use interactive mode
```

**Logging Setup:**
- Timestamps: `[2026-04-14 08:58:56]`
- Levels: DEBUG (verbose), INFO, WARNING, ERROR
- Output: Console + structured messages

---

## Data Flow Example

### Input: Iris Dataset (CSV URL)
```
https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv
```

### Step-by-Step Execution

1. **Load**
   ```
   150 rows × 5 columns
   Columns: sepal_length, sepal_width, petal_length, petal_width, species
   ```

2. **Quality Check**
   ```
   Missing: 0 cells
   Duplicates: 1 row
   Memory: 0.01 MB
   ```

3. **Prepare (feature=sepal_length, target=species)**
   ```
   Feature type: NUMERIC
   Train: 120 samples
   Test: 30 samples
   Features: 1 dimension (after StandardScaler)
   Classes: 3 (setosa, versicolor, virginica)
   ```

4. **Train**
   ```
   ✅ Gaussian Naive Bayes
   ✅ Random Forest
   ✅ SVM
   ```

5. **Evaluate**
   ```
   Model              F1-Score  Accuracy  Precision  Recall
   gaussian_nb        0.5873    0.6000    0.5795     0.6000
   random_forest      0.5402    0.5667    0.5330     0.5667
   svm                0.5343    0.5333    0.5444     0.5333
   
   BEST: gaussian_nb (F1=0.5873)
   ```

6. **Save**
   ```
   artifacts/model_gaussian_nb.joblib
   artifacts/model_random_forest.joblib
   artifacts/model_svm.joblib
   artifacts/user_dataset_evaluations.json
   artifacts/user_dataset_summary.json
   ```

---

## Key Design Decisions

### 1. Auto Feature Type Detection
**Why:** Different algorithms work best for numeric vs text
- Numeric → Gaussian NB, SVM work naturally
- Text → Multinomial NB, TF-IDF vectorization work better

**How:**
```python
is_numeric = pd.api.types.is_numeric_dtype(df[column])
```

### 2. Stratified Train/Test Split
**Why:** Maintains class distribution in test set
```python
train_test_split(..., stratify=df[label_column])
```
- Important for imbalanced classification
- Ensures fair evaluation

### 3. F1-Score as Best Model Criteria
**Why:** Balances precision and recall
- Better than accuracy for imbalanced datasets
- Single number for easy model comparison

### 4. Sparse Matrix for Efficiency
**Why:** Save memory for text features
```python
X_train = sp.csr_matrix(...)  # Compressed Sparse Row
```
- TF-IDF naturally creates sparse vectors
- MultinomialNB works directly with sparse data
- Reduces memory by 90%+ for large vocabularies

### 5. Feature Selection for High Dimensions
**Why:** Prevent Random Forest memory issues
```python
if X_train.shape[1] > 1000:
    selector = SelectKBest(f_classif, k=500)
```
- Uses f-statistic to select best features
- Reduces dimensionality
- Speeds up training

### 6. Consistent Result Format
**Returns Dictionary:**
```python
{
    "execution_id": "20260414_085856_dataset",
    "timestamp": "2026-04-14T08:58:56.104736",
    "dataset": {"rows": 150, "columns": 5},
    "models_trained": ["gaussian_nb", "random_forest", "svm"],
    "evaluations": {...},
    "status": "success"
}
```
- Easy to parse for APIs
- Timestamp for audit trail
- Complete reproducibility

---

## Performance Characteristics

### Time Complexity
```
Load:           O(n)         - linear in rows
Quality:        O(n)         - single pass
Prepare:        O(n log m)   - sorting for split
Train:
  - NB:         O(n × f)     - linear
  - RF:         O(n × f × log n × t) - trees
  - SVM:        O(n² × f)    - quadratic
Evaluate:       O(test_size)
Total:          Dominated by model training
```

### Space Complexity
```
Data:           O(n × f)     - DataFrame storage
Sparse matrix:  O(nnz)       - Non-zero elements only
Models:         O(model_size)
Artifacts:      O(model_size + metadata)
```

### Actual Performance (Iris, 150 samples)
```
Total Time: 0.22 seconds
- Load:     0.01s ✅
- Quality:  0.01s ✅
- Prepare:  0.01s ✅
- Train:    0.10s ✅
- Evaluate: 0.08s ✅
- Save:     0.01s ✅
```

---

## Error Handling

### Graceful Degradation

1. **Missing Column**
   ```
   Error: "Column 'xyz' not found"
   → Suggests checking column names
   ```

2. **URL Not Found**
   ```
   Error: Connection timeout or 404
   → Try different URL or local file
   ```

3. **Data Type Mismatch**
   ```
   Error: "Negative values in MultinomialNB"
   → Feature detection handles automatically
   ```

4. **Model Training Failure**
   ```
   Try: Use alternative model (already trained others)
   → Reports which models succeeded
   ```

### Logging for Debugging
```bash
python scripts/run_user_pipeline.py ... --verbose
```
- DEBUG level logs for development
- Timestamps on all messages
- Model-by-model progress tracking

---

## Integration Points

### For Dashboard Integration
```python
from entrova_ai.user_dataset_pipeline import UserDatasetPipeline

pipeline = UserDatasetPipeline()
result = pipeline.run_complete_pipeline(
    source=user_file,
    text_column=column_name,
    label_column=label_name
)

# Display results
for model, metrics in result['evaluations'].items():
    print(f"{model}: F1={metrics['f1_score']:.4f}")
```

### For API Deployment
```python
# Load saved model
model = joblib.load("artifacts/model_gaussian_nb.joblib")

# For text data, also load vectorizer
vectorizer = joblib.load("artifacts/vectorizer.joblib")
X = vectorizer.transform(new_text)

# Make predictions
predictions = model.predict(X)
```

### For Batch Retraining
```python
# Pipeline is fully reproducible with same random_state
pipeline = UserDatasetPipeline()
pipeline.run_complete_pipeline(
    source="new_data.csv",
    text_column="feature",
    label_column="target"
)
# Overwrites old models with new training
```

---

## Future Enhancements

1. **Deep Learning Models**
   - BERT for text
   - Neural networks for numeric

2. **Hyperparameter Tuning**
   - GridSearchCV
   - RandomSearchCV

3. **Feature Engineering**
   - Polynomial features
   - Interaction terms
   - Feature scaling variants

4. **Ensemble Methods**
   - Stacking
   - Boosting (XGBoost, LightGBM)

5. **Cross-Validation**
   - K-fold validation
   - Time series aware splitting

6. **Model Explainability**
   - SHAP values
   - Feature importance plots
   - Decision boundaries

---

## Testing

**Example Test (Iris):**
```bash
python scripts/run_user_pipeline.py \
  --source "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv" \
  --text-column "sepal_length" \
  --label-column "species"
```

✅ Expected Output:
- 3 models trained
- Best F1: ~0.587
- 5 files saved to artifacts/

---

## References

### Algorithms Used
- **Gaussian Naive Bayes:** [scikit-learn docs](https://scikit-learn.org/stable/modules/naive_bayes.html#gaussian-naive-bayes)
- **Random Forest:** [scikit-learn docs](https://scikit-learn.org/stable/modules/ensemble.html#forests)
- **SVM:** [scikit-learn docs](https://scikit-learn.org/stable/modules/svm.html)
- **Multinomial NB:** [scikit-learn docs](https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes)

### Python Libraries
- **pandas:** Data manipulation
- **scikit-learn:** ML algorithms
- **joblib:** Model serialization
- **scipy.sparse:** Memory-efficient matrices
- **numpy:** Numerical computing
