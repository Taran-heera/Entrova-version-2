"""
ENTROVA AI - User Dataset Pipeline Dashboard

Complete web interface for users to:
1. Upload or paste dataset (CSV/Excel/JSON, file or URL)
2. Select feature and label columns
3. Configure pipeline options
4. Run complete ML pipeline
5. View results (entropy, synthetic data, model performance)
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import io
from pathlib import Path
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)-8s %(name)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Import pipeline
from entrova_ai.user_dataset_pipeline import UserDatasetPipeline
from entrova_ai.dataset_loader import DatasetLoader

# Page config
st.set_page_config(
    page_title="ENTROVA AI - ML Pipeline",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.5em;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5em;
    }
    .subtitle {
        font-size: 1.2em;
        color: #666;
        margin-bottom: 1em;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.25rem;
        padding: 1em;
        margin: 1em 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.25rem;
        padding: 1em;
        margin: 1em 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.25rem;
        padding: 1em;
        margin: 1em 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'dataset_df' not in st.session_state:
    st.session_state.dataset_df = None
if 'results' not in st.session_state:
    st.session_state.results = None
if 'current_step' not in st.session_state:
    st.session_state.current_step = "upload"


def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<div class="main-title">🚀 ENTROVA AI - ML Pipeline Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Upload your data, get intelligent ML models with automatic dataset quality analysis</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Pipeline Workflow")
        
        step = st.radio(
            "Select Step:",
            ["📤 Upload Data", "🔍 Configure", "⚙️ Run Pipeline", "📊 Results"],
            index={"upload": 0, "configure": 1, "run": 2, "results": 3}.get(st.session_state.current_step, 0)
        )
        
        step_map = {
            "📤 Upload Data": "upload",
            "🔍 Configure": "configure",
            "⚙️ Run Pipeline": "run",
            "📊 Results": "results",
        }
        st.session_state.current_step = step_map.get(step, "upload")
        
        st.markdown("---")
        st.markdown("""
        ### 📖 How to Use
        1. **Upload Data** - Provide CSV/Excel/JSON or URL
        2. **Configure** - Select feature & label columns
        3. **Run** - Pipeline auto-analyzes entropy & generates synthetic data if needed
        4. **Results** - View everything!
        """)
    
    # Main content
    if st.session_state.current_step == "upload":
        render_upload_step()
    elif st.session_state.current_step == "configure":
        render_configure_step()
    elif st.session_state.current_step == "run":
        render_run_step()
    elif st.session_state.current_step == "results":
        render_results_step()


def render_upload_step():
    """Step 1: Dataset upload."""
    st.header("📤 Step 1: Upload Your Dataset")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Option A: Upload File")
        uploaded_file = st.file_uploader(
            "Choose CSV, Excel, or JSON file",
            type=["csv", "xlsx", "xls", "json"],
            help="Maximum file size: 200MB"
        )
        
        if uploaded_file:
            # Load file
            try:
                if uploaded_file.type == "application/json":
                    data = json.load(uploaded_file)
                    df = pd.DataFrame(data)
                elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
                    df = pd.read_excel(uploaded_file)
                elif uploaded_file.type == "application/vnd.ms-excel":
                    df = pd.read_excel(uploaded_file)
                else:  # CSV
                    df = pd.read_csv(uploaded_file)
                
                st.session_state.dataset_df = df
                st.success(f"✅ Loaded {len(df)} rows × {len(df.columns)} columns")
                
                # Show preview
                st.subheader("Dataset Preview")
                st.dataframe(df.head(10), use_container_width=True)
                
                # Show stats
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Rows", len(df))
                col_b.metric("Columns", len(df.columns))
                col_c.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
                
            except Exception as e:
                st.error(f"❌ Failed to load file: {e}")
    
    with col2:
        st.subheader("Option B: Use URL")
        dataset_url = st.text_input(
            "Paste CSV/Excel/JSON URL",
            placeholder="https://example.com/data.csv",
            help="Direct URL to dataset"
        )
        
        if st.button("📥 Load from URL", icon="🔗"):
            try:
                loader = DatasetLoader()
                df, metadata = loader.load_from_source(dataset_url, "url")
                
                if df is not None:
                    st.session_state.dataset_df = df
                    st.success(f"✅ Loaded {len(df)} rows × {len(df.columns)} columns")
                    
                    # Show preview
                    st.subheader("Dataset Preview")
                    st.dataframe(df.head(10), use_container_width=True)
                    
                    # Show stats
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Rows", len(df))
                    col_b.metric("Columns", len(df.columns))
                    col_c.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
                else:
                    st.error(f"❌ Failed to load from URL: {metadata.get('error')}")
            except Exception as e:
                st.error(f"❌ Error: {e}")
    
    # Sample datasets
    st.markdown("---")
    st.subheader("💾 Sample Datasets")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Load Iris Dataset", key="iris"):
            loader = DatasetLoader()
            df, _ = loader.load_from_source(
                "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv",
                "url"
            )
            st.session_state.dataset_df = df
            st.success("✅ Iris dataset loaded!")
            st.rerun()
    
    with col2:
        if st.button("Load Titanic Dataset", key="titanic"):
            loader = DatasetLoader()
            df, _ = loader.load_from_source(
                "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv",
                "url"
            )
            st.session_state.dataset_df = df
            st.success("✅ Titanic dataset loaded!")
            st.rerun()
    
    with col3:
        if st.button("Load Wine Dataset", key="wine"):
            loader = DatasetLoader()
            df, _ = loader.load_from_source(
                "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/wine.csv",
                "url"
            )
            st.session_state.dataset_df = df
            st.success("✅ Wine dataset loaded!")
            st.rerun()
    
    # Next button
    if st.session_state.dataset_df is not None:
        st.markdown("---")
        if st.button("▶️ Next: Configure Pipeline", use_container_width=True, type="primary"):
            st.session_state.current_step = "configure"
            st.rerun()


def render_configure_step():
    """Step 2: Configure pipeline."""
    st.header("🔍 Step 2: Configure Pipeline")
    
    if st.session_state.dataset_df is None:
        st.warning("⚠️ Please upload a dataset first!")
        if st.button("Go to Upload"):
            st.session_state.current_step = "upload"
            st.rerun()
        return
    
    df = st.session_state.dataset_df
    columns = list(df.columns)
    
    st.subheader("Column Selection")
    col1, col2 = st.columns(2)
    
    with col1:
        text_column = st.selectbox(
            "Select Feature/Text Column",
            options=[None] + columns,
            index=0,
            help="Column with features (numeric or text)"
        )
    
    with col2:
        label_column = st.selectbox(
            "Select Label/Target Column",
            options=[None] + columns,
            index=0,
            help="Column with target/class labels"
        )
    
    # Store in session
    st.session_state.text_column = text_column
    st.session_state.label_column = label_column
    
    st.markdown("---")
    st.subheader("Pipeline Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider(
            "Test Set Size",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Percentage of data to use for testing"
        )
    
    with col2:
        auto_synthetic = st.checkbox(
            "Auto-Generate Synthetic Data",
            value=True,
            help="Automatically generate synthetic data if entropy is low"
        )
    
    st.session_state.test_size = test_size
    st.session_state.auto_synthetic = auto_synthetic
    
    # Information
    st.markdown("---")
    st.info("""
    ℹ️ **What happens next:**
    1. **Entropy Analysis** - Dataset diversity will be analyzed
    2. **Auto-Synthetic Data** - If entropy < 60, synthetic data will be generated
    3. **Model Training** - Multiple models will be trained
    4. **Evaluation** - Models will be tested on unseen data
    """)
    
    # Navigation buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Back to Upload"):
            st.session_state.current_step = "upload"
            st.rerun()
    
    with col2:
        if text_column and label_column:
            if st.button("▶️ Run Pipeline", use_container_width=True, type="primary"):
                st.session_state.current_step = "run"
                st.rerun()
        else:
            st.warning("⚠️ Please select both feature and label columns")


def render_run_step():
    """Step 3: Run pipeline."""
    st.header("⚙️ Step 3: Running Pipeline")
    
    if st.session_state.dataset_df is None:
        st.error("❌ No dataset loaded!")
        if st.button("Go to Upload"):
            st.session_state.current_step = "upload"
            st.rerun()
        return
    
    if not st.session_state.text_column or not st.session_state.label_column:
        st.error("❌ Please configure columns first!")
        if st.button("Go to Configure"):
            st.session_state.current_step = "configure"
            st.rerun()
        return
    
    # Create progress tracking
    progress_placeholder = st.empty()
    status_placeholder = st.empty()
    
    with status_placeholder.container():
        st.info("🔄 Starting pipeline execution...")
    
    try:
        # Create pipeline
        pipeline = UserDatasetPipeline()
        st.session_state.pipeline = pipeline
        
        # Run pipeline
        with progress_placeholder.container():
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Save dataset to temp file for processing
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
                st.session_state.dataset_df.to_csv(f.name, index=False)
                temp_path = f.name
            
            try:
                # Step 1: Load (10%)
                status_text.text("📥 Loading dataset...")
                progress_bar.progress(10)
                
                # Load dataset
                result = pipeline.load_dataset(temp_path, "file")
                
                # Step 2: Analyze quality (20%)
                status_text.text("🔍 Analyzing data quality...")
                progress_bar.progress(20)
                pipeline.analyze_quality()
                
                # Step 3: Analyze entropy (30%)
                status_text.text("🎓 Analyzing entropy & uniqueness...")
                progress_bar.progress(30)
                entropy_result = pipeline.analyze_entropy(
                    st.session_state.text_column,
                    st.session_state.label_column
                )
                
                if entropy_result.get("status") == "success":
                    pipeline.entropy_analysis = entropy_result["entropy_analysis"]
                
                # Step 4: Maybe generate synthetic (50%)
                entropy_score = pipeline.entropy_analysis.get('overall_uniqueness_score', 0) if pipeline.entropy_analysis else 100
                if entropy_score < 60 and st.session_state.auto_synthetic:
                    status_text.text("🔧 Generating synthetic data to improve dataset diversity...")
                    progress_bar.progress(50)
                    
                    synthetic_result = pipeline.generate_synthetic_data(
                        st.session_state.text_column,
                        st.session_state.label_column
                    )
                    if synthetic_result.get("status") == "success":
                        pipeline.synthetic_data_report = synthetic_result["report"]
                else:
                    progress_bar.progress(50)
                
                # Step 5: Prepare data (60%)
                status_text.text("📊 Preparing data...")
                progress_bar.progress(60)
                pipeline.prepare_data(
                    st.session_state.text_column,
                    st.session_state.label_column,
                    st.session_state.test_size
                )
                
                # Step 6: Train models (80%)
                status_text.text("🧠 Training models...")
                progress_bar.progress(80)
                pipeline.train_models()
                
                # Step 7: Evaluate (95%)
                status_text.text("📈 Evaluating models...")
                progress_bar.progress(95)
                pipeline.evaluate_models()
                
                # Step 8: Save (100%)
                status_text.text("💾 Saving results...")
                progress_bar.progress(100)
                pipeline.save_results()
                
                # Get results
                st.session_state.results = pipeline.get_summary()
                st.session_state.results["status"] = "success"
                
                # Success message
                with status_placeholder.container():
                    st.success("✅ Pipeline completed successfully!")
                
                # Move to results
                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("📊 View Results", use_container_width=True, type="primary"):
                        st.session_state.current_step = "results"
                        st.rerun()
                
                with col2:
                    if st.button("🔄 Run Again", use_container_width=True):
                        st.session_state.current_step = "configure"
                        st.rerun()
            
            finally:
                # Clean up temp file
                Path(temp_path).unlink(missing_ok=True)
    
    except Exception as e:
        st.error(f"❌ Pipeline execution failed: {e}")
        logger.error(f"Pipeline error: {e}", exc_info=True)
        
        if st.button("⬅️ Back"):
            st.session_state.current_step = "configure"
            st.rerun()


def render_results_step():
    """Step 4: Display results."""
    st.header("📊 Step 4: Results")
    
    if st.session_state.results is None:
        st.warning("⚠️ No results yet. Please run the pipeline first.")
        if st.button("Go to Configure"):
            st.session_state.current_step = "configure"
            st.rerun()
        return
    
    results = st.session_state.results
    
    # Data Summary
    st.subheader("📈 Dataset Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", results['dataset']['rows'])
    col2.metric("Columns", results['dataset']['columns'])
    col3.metric("Features Used", f"{results['data_preparation']['text_column']} → {results['data_preparation']['label_column']}")
    
    st.markdown("---")
    
    # Entropy Analysis
    if results.get('entropy'):
        st.subheader("🎓 Entropy Analysis")
        entropy = results['entropy']
        
        col1, col2 = st.columns(2)
        
        with col1:
            entropy_score = entropy['overall_uniqueness_score']
            
            # Color code based on score
            if entropy_score >= 80:
                st.metric("Uniqueness Score", f"{entropy_score:.1f}/100", "✅ EXCELLENT", delta_color="off")
            elif entropy_score >= 60:
                st.metric("Uniqueness Score", f"{entropy_score:.1f}/100", "✅ GOOD", delta_color="off")
            elif entropy_score >= 40:
                st.metric("Uniqueness Score", f"{entropy_score:.1f}/100", "⚠️ FAIR", delta_color="off")
            else:
                st.metric("Uniqueness Score", f"{entropy_score:.1f}/100", "⚠️ POOR", delta_color="off")
        
        with col2:
            st.info(f"**Recommendation:** {entropy['recommendation']}")
        
        # Feature details
        with st.expander("📊 Detailed Entropy Metrics"):
            st.write(f"**Average Feature Entropy:** {entropy['avg_feature_entropy']:.4f}")
            
            feature_dict = entropy.get('feature_entropies', {})
            if feature_dict:
                st.write("**Feature-wise Entropy:**")
                for feat, ent in feature_dict.items():
                    st.write(f"  - {feat}: {ent:.4f}")
    
    st.markdown("---")
    
    # Synthetic Data Report
    if results.get('synthetic_data'):
        st.subheader("🔧 Synthetic Data Augmentation")
        synthetic = results['synthetic_data']
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Original Size", synthetic['original_size'])
        col2.metric("Augmented Size", synthetic['augmented_size'])
        col3.metric("Synthetic Added", synthetic['total_synthetic_samples'])
        col4.metric("Size Factor", f"{synthetic['augmented_size'] / synthetic['original_size']:.2f}x")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Original Entropy", f"{synthetic['original_entropy']:.1f}/100")
        with col2:
            st.metric("Final Entropy", f"{synthetic['final_entropy']:.1f}/100 (+{synthetic['entropy_improved']:.1f})")
        
        st.info(f"**Result:** {synthetic['recommendation']}")
    
    st.markdown("---")
    
    # Model Performance
    st.subheader("🧠 Model Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Train/Test Split:**")
        col_a, col_b = st.columns(2)
        col_a.metric("Training Samples", results['data_preparation']['train_samples'])
        col_b.metric("Test Samples", results['data_preparation']['test_samples'])
    
    with col2:
        st.write("**Models Trained:**")
        st.write(", ".join(results['models_trained']))
    
    # Model metrics table
    st.write("**Model Evaluation Metrics:**")
    eval_data = []
    for model_name, metrics in results.get('evaluations', {}).items():
        if isinstance(metrics, dict):
            eval_data.append({
                "Model": model_name,
                "F1-Score": f"{metrics.get('f1_score', 0):.4f}",
                "Accuracy": f"{metrics.get('accuracy', 0):.4f}",
                "Precision": f"{metrics.get('precision', 0):.4f}",
                "Recall": f"{metrics.get('recall', 0):.4f}",
            })
    
    if eval_data:
        eval_df = pd.DataFrame(eval_data)
        st.dataframe(eval_df, use_container_width=True)
    
    st.markdown("---")
    
    # Artifacts
    st.subheader("💾 Saved Artifacts")
    st.info(f"""
    All results saved to: `{results['artifacts_saved']}/`
    
    - ✅ Trained models (.joblib)
    - ✅ Model evaluations (.json)
    - ✅ Pipeline summary (.json)
    - ✅ Vectorizer (for text features)
    """)
    
    st.markdown("---")
    
    # Navigation
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("⬅️ Back to Configure"):
            st.session_state.current_step = "configure"
            st.rerun()
    
    with col2:
        if st.button("🔄 Run Again"):
            st.session_state.current_step = "configure"
            st.rerun()
    
    with col3:
        if st.button("📤 New Dataset"):
            st.session_state.current_step = "upload"
            st.session_state.dataset_df = None
            st.session_state.results = None
            st.rerun()


if __name__ == "__main__":
    main()
