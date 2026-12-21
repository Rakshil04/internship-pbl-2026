"""Streamlit Web Application — Plant Disease Detection System.

22-Day AI/ML Internship Capstone Project.
Technologies: Python, Pandas, NumPy, Scikit-learn, TensorFlow/Keras,
              Matplotlib, Seaborn, Plotly, Streamlit, IBM Bob / Google Antigravity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    BASE_DIR,
    BASELINE_METRICS_PATH,
    CLASS_NAMES_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DATASET_CSV,
    DL_METRICS_PATH,
    DL_MODEL_PATH,
    FIGURES_DIR,
    MODEL_COMPARISON_PATH,
    SAMPLE_IMAGES_DIR,
    TRAINING_HISTORY_PATH,
)
from src.disease_info import get_disease_info
from src.eda_plots import (
    plotly_class_distribution,
    plotly_history_breakdown,
    plotly_leaf_health_breakdown,
    plotly_model_comparison,
    plotly_rgb_box,
    plotly_top_predictions,
    plotly_training_curves,
)
from src.history import append_prediction, clear_history, load_history
from src.predict import PlantDiseasePredictor

# ---------------------------------------------------------------------------
# Page Setup & Botanical Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Plant Disease Detection System",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1280px;
    }
    .hero-card {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 65%, #40916C 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(27, 67, 50, 0.14);
    }
    .hero-card h1 {
        color: #FFFFFF;
        margin: 0 0 0.3rem 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    .hero-card p {
        color: #D8F3DC;
        margin: 0;
        font-size: 0.98rem;
    }
    .status-healthy {
        background: #E8F5E9;
        border-left: 6px solid #2E7D32;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 0.9rem;
    }
    .status-diseased {
        background: #FDF0EC;
        border-left: 6px solid #C65D2B;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 0.9rem;
    }
    .status-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
        color: #1B2E1E;
    }
    .status-meta {
        font-size: 0.92rem;
        color: #415544;
        margin: 0;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #D5E5D7;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #4E6A52;
        margin-bottom: 0.2rem;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #1B4332;
    }
    .info-box {
        background: #F1F8F2;
        border: 1px solid #D5E5D7;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        font-size: 0.92rem;
        color: #243A28;
    }
    div[data-testid="stSidebar"] {
        background-color: #EEF5EF;
        border-right: 1px solid #D2E3D4;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.35rem;
        background: #D8F3DC;
        color: #1B4332;
    }
    .badge-warn {
        background: #FADBD0;
        color: #8D3214;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Deep Learning model...")
def load_predictor() -> Optional[PlantDiseasePredictor]:
    if not DL_MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        return None
    return PlantDiseasePredictor(DL_MODEL_PATH, CLASS_NAMES_PATH)


def load_json_if_exists(path: Path) -> Optional[dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def list_sample_images() -> dict[str, Path]:
    if not SAMPLE_IMAGES_DIR.exists():
        return {}
    mapping = {}
    for p in sorted(SAMPLE_IMAGES_DIR.glob("*.jpg")):
        cls_name = p.stem.replace("sample_", "")
        label = str(get_disease_info(cls_name)["display_name"])
        mapping[label] = p
    return mapping


def render_metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌿 LeafGuard AI")
    st.caption("Plant Disease Detection System\n22-Day AI/ML Internship Project")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Detect Disease",
            "Dataset & EDA",
            "Model Evaluation",
            "Prediction History",
            "22-Day Internship Plan",
        ],
        index=0,
    )

    st.divider()
    dl_metrics = load_json_if_exists(DL_METRICS_PATH)
    if dl_metrics:
        st.markdown("**Active DL Model**")
        st.write(f"`{dl_metrics.get('model_name', 'Keras Model')}`")
        st.write(f"Test Accuracy: **{dl_metrics.get('accuracy', 0) * 100:.1f}%**")
        st.write(f"Classes: **{dl_metrics.get('num_classes', '-')}**")
    else:
        st.warning("Model not trained yet.\nRun `python run_pipeline.py`")

    st.divider()
    st.markdown("**Tech Stack**")
    st.caption("Python · Pandas · NumPy · Scikit-learn · TensorFlow/Keras · Matplotlib · Seaborn · Plotly · Streamlit")


# ---------------------------------------------------------------------------
# Page 1: Detect Disease (Upload + Inference + Grad-CAM + Recommendations)
# ---------------------------------------------------------------------------
def page_detect_disease() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>🌿 Plant Disease Detection System</h1>
            <p>Upload a plant leaf image to detect possible diseases with Deep Learning (TensorFlow / Keras),
            inspect Grad-CAM visual explanations, and receive actionable agronomic guidance.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    predictor = load_predictor()
    if predictor is None:
        st.error(
            "No trained Deep Learning model was found at `models/plant_disease_model.keras`."
        )
        st.info(
            "Run the one-command end-to-end pipeline in your terminal first:\n\n"
            "```bash\npython run_pipeline.py\n```\n"
            "This generates sample leaf images (if `data/raw/` is empty), builds stratified splits, "
            "trains Scikit-learn baselines, trains the Keras Deep Learning model, and exports evaluation plots."
        )
        return

    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        st.subheader("1. Provide a Leaf Image")
        source = st.radio(
            "Image source",
            ["Upload Leaf Image", "Use Sample Test Leaf"],
            horizontal=True,
            label_visibility="collapsed",
        )

        selected_image: Optional[Image.Image] = None
        image_name = "uploaded_leaf.jpg"

        if source == "Upload Leaf Image":
            uploaded = st.file_uploader(
                "Upload a clear plant leaf photo (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
            )
            if uploaded is not None:
                selected_image = Image.open(uploaded).convert("RGB")
                image_name = uploaded.name
        else:
            samples = list_sample_images()
            if samples:
                chosen_label = st.selectbox("Choose a curated sample leaf", list(samples.keys()))
                sample_path = samples[chosen_label]
                selected_image = Image.open(sample_path).convert("RGB")
                image_name = sample_path.name
            else:
                st.info("No sample images found. Run `python -m src.generate_sample_data` to create them.")

        with st.expander("Inference & Explainability Options", expanded=False):
            show_gradcam = st.checkbox("Generate Grad-CAM heatmap overlay", value=True)
            gradcam_alpha = st.slider("Heatmap opacity", min_value=0.2, max_value=0.75, value=0.44, step=0.04)
            top_k = st.slider("Top-K classes to display", min_value=3, max_value=min(8, len(predictor.class_names)), value=min(5, len(predictor.class_names)))
            save_to_log = st.checkbox("Log prediction to history CSV", value=True)

        if selected_image is not None:
            st.image(selected_image, caption=f"Input Image: {image_name} ({selected_image.size[0]}×{selected_image.size[1]})", use_container_width=True)
            analyze_clicked = st.button("🔍 Detect Plant Disease", type="primary", use_container_width=True)
        else:
            analyze_clicked = False
            st.markdown(
                """
                <div class="info-box">
                    <strong>Tips for best results:</strong><br/>
                    • Center a single leaf against a clean, evenly lit background.<br/>
                    • Avoid harsh shadows, extreme blur, or heavy glare.<br/>
                    • Or switch to <em>Use Sample Test Leaf</em> to test the pipeline immediately.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        st.subheader("2. Prediction Results")
        if selected_image is None:
            st.info("Upload or select a plant leaf image on the left, then click **Detect Plant Disease**.")
            return

        # Cache result per image+settings so slider changes update smoothly without re-logging duplicates
        cache_key = f"{image_name}_{selected_image.size}_{show_gradcam}_{gradcam_alpha:.2f}_{top_k}"
        if analyze_clicked or st.session_state.get("last_cache_key") != cache_key:
            with st.spinner("Running Deep Learning inference & Grad-CAM explainability..."):
                result = predictor.predict(
                    selected_image,
                    top_k=top_k,
                    generate_gradcam=show_gradcam,
                    gradcam_alpha=gradcam_alpha,
                )
            st.session_state["last_result"] = result
            st.session_state["last_cache_key"] = cache_key
            st.session_state["last_image_name"] = image_name

            if save_to_log and (analyze_clicked or st.session_state.get("last_logged_key") != cache_key):
                append_prediction(
                    image_name,
                    {
                        "class_name": result.class_name,
                        "display_name": result.display_name,
                        "crop": result.crop,
                        "condition": result.condition,
                        "status": result.status,
                        "severity": result.severity,
                        "confidence": result.confidence,
                        "health_metrics": result.health_metrics,
                        "model_name": result.model_name,
                    },
                )
                st.session_state["last_logged_key"] = cache_key

        result = st.session_state.get("last_result")
        if result is None:
            return

        conf_pct = result.confidence * 100.0
        is_healthy = result.status == "Healthy"
        card_class = "status-healthy" if is_healthy else "status-diseased"
        badge_class = "badge" if is_healthy else "badge badge-warn"
        icon = "✅" if is_healthy else "⚠️"

        st.markdown(
            f"""
            <div class="{card_class}">
                <div class="status-title">{icon} {result.display_name}</div>
                <p class="status-meta">
                    <span class="{badge_class}">{result.status}</span>
                    <span class="badge">Crop: {result.crop}</span>
                    <span class="{badge_class}">Severity: {result.severity}</span>
                </p>
                <p class="status-meta" style="margin-top:0.45rem;">
                    <strong>Pathogen:</strong> {result.disease_info['pathogen']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI cards
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_metric_card("Confidence", f"{conf_pct:.1f}%")
        with k2:
            render_metric_card("Health Score", f"{result.health_metrics['health_score']:.0f}/100")
        with k3:
            render_metric_card("Affected Area", f"{result.health_metrics['affected_area_pct']:.1f}%")
        with k4:
            render_metric_card("Excess Green", f"{result.health_metrics['excess_green_index']:.2f}")

        if conf_pct < 60.0:
            st.warning(
                "Low model confidence (< 60%). Consider uploading a clearer, closer photo "
                "or verify that this crop belongs to the model's trained classes."
            )

        # Confidence & Pigment Charts
        c1, c2 = st.columns([1.35, 1.0])
        with c1:
            st.plotly_chart(plotly_top_predictions(result.top_predictions), use_container_width=True)
        with c2:
            st.plotly_chart(plotly_leaf_health_breakdown(result.health_metrics), use_container_width=True)

        # Grad-CAM Comparison
        if show_gradcam and result.gradcam_image is not None:
            st.markdown("#### 🔍 Grad-CAM Visual Explanation")
            st.caption("Warm red/yellow regions indicate the leaf areas that most strongly influenced the neural network's prediction.")
            g1, g2 = st.columns(2)
            with g1:
                st.image(selected_image, caption="Original Leaf", use_container_width=True)
            with g2:
                st.image(result.gradcam_image, caption="Grad-CAM Attention Overlay", use_container_width=True)

        # Agronomic Guidance Tabs
        st.markdown("#### 🌱 Agronomic Insights & Recommended Actions")
        st.write(result.disease_info["description"])
        t1, t2, t3, t4 = st.tabs(["Symptoms", "Organic Care", "Chemical Options", "Prevention"])
        with t1:
            for item in result.disease_info["symptoms"]:
                st.markdown(f"- {item}")
        with t2:
            for item in result.disease_info["organic_treatment"]:
                st.markdown(f"- {item}")
        with t3:
            for item in result.disease_info["chemical_treatment"]:
                st.markdown(f"- {item}")
        with t4:
            for item in result.disease_info["prevention"]:
                st.markdown(f"- {item}")

        # Download JSON Diagnostic Report
        report_payload = {
            "image_name": image_name,
            "model_name": result.model_name,
            "predicted_class": result.class_name,
            "display_name": result.display_name,
            "crop": result.crop,
            "status": result.status,
            "severity": result.severity,
            "confidence_pct": round(conf_pct, 2),
            "pathogen": result.disease_info["pathogen"],
            "health_metrics": result.health_metrics,
            "top_predictions": result.top_predictions,
            "prevention": result.disease_info["prevention"],
        }
        st.download_button(
            label="📥 Download Diagnostic Report (JSON)",
            data=json.dumps(report_payload, indent=2),
            file_name=f"diagnosis_{Path(image_name).stem}.json",
            mime="application/json",
        )
        st.caption(
            "Disclaimer: Educational AI/ML internship prototype. Always confirm critical agricultural "
            "treatment decisions with a certified agronomist or local agricultural extension service."
        )


# ---------------------------------------------------------------------------
# Page 2: Dataset & EDA
# ---------------------------------------------------------------------------
def page_dataset_eda() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>📊 Dataset & Exploratory Data Analysis</h1>
            <p>Powered by Pandas, NumPy, Matplotlib, Seaborn, and Plotly.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not DATASET_CSV.exists():
        st.warning("Dataset metadata not found. Run `python -m src.generate_sample_data` and `python -m src.dataset` (or `python run_pipeline.py`).")
        return

    df = pd.read_csv(DATASET_CSV)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Total Images", f"{len(df):,}")
    with k2:
        render_metric_card("Disease Classes", f"{df['class_name'].nunique()}")
    with k3:
        render_metric_card("Crops Covered", f"{df['crop'].nunique()}")
    with k4:
        split_counts = df["split"].value_counts().to_dict() if "split" in df.columns else {}
        render_metric_card("Train / Val / Test", f"{split_counts.get('train', 0)} / {split_counts.get('val', 0)} / {split_counts.get('test', 0)}")

    st.plotly_chart(plotly_class_distribution(df), use_container_width=True)

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.plotly_chart(plotly_rgb_box(df), use_container_width=True)
    with c2:
        corr_png = FIGURES_DIR / "feature_correlation.png"
        if corr_png.exists():
            st.image(str(corr_png), caption="Seaborn Feature Correlation Heatmap", use_container_width=True)

    sample_grid = FIGURES_DIR / "sample_leaves_grid.png"
    if sample_grid.exists():
        st.subheader("Sample Leaf Gallery (Matplotlib)")
        st.image(str(sample_grid), use_container_width=True)

    st.subheader("Pandas Dataset Metadata Explorer")
    crop_filter = st.multiselect("Filter by crop", sorted(df["crop"].unique().tolist()), default=sorted(df["crop"].unique().tolist()))
    filtered = df[df["crop"].isin(crop_filter)]
    display_cols = [c for c in ["filename", "display_name", "crop", "status", "split", "width", "height", "file_size_kb", "mean_r", "mean_g", "mean_b", "brightness"] if c in filtered.columns]
    st.dataframe(filtered[display_cols].head(200), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 3: Model Evaluation & Comparison
# ---------------------------------------------------------------------------
def page_model_evaluation() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>🧪 Model Evaluation & Benchmark</h1>
            <p>Comparing Classical Machine Learning (Scikit-learn) vs Deep Learning (TensorFlow / Keras) on the held-out test split.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dl_metrics = load_json_if_exists(DL_METRICS_PATH)
    if dl_metrics:
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_metric_card("Test Accuracy", f"{dl_metrics['accuracy'] * 100:.2f}%")
        with k2:
            render_metric_card("Weighted F1", f"{dl_metrics['f1_weighted']:.4f}")
        with k3:
            render_metric_card("Top-3 Accuracy", f"{dl_metrics.get('top_3_accuracy', 0) * 100:.1f}%")
        with k4:
            render_metric_card("Parameters", f"{dl_metrics['total_params']:,}")
        with k5:
            render_metric_card("Train Time", f"{dl_metrics['train_time_sec']:.1f}s")

    if MODEL_COMPARISON_PATH.exists():
        comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
        st.subheader("Classical ML vs Deep Learning Comparison")
        st.plotly_chart(plotly_model_comparison(comp_df), use_container_width=True)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    else:
        st.info("Run `python run_pipeline.py` to generate Scikit-learn baseline and Keras Deep Learning comparison metrics.")

    if TRAINING_HISTORY_PATH.exists():
        st.subheader("Deep Learning Training Curves (Plotly)")
        hist_df = pd.read_csv(TRAINING_HISTORY_PATH)
        st.plotly_chart(plotly_training_curves(hist_df), use_container_width=True)

    cm_col, rep_col = st.columns([1.05, 1.0])
    with cm_col:
        cm_png = FIGURES_DIR / "confusion_matrix.png"
        if cm_png.exists():
            st.subheader("Confusion Matrix (Seaborn)")
            st.image(str(cm_png), use_container_width=True)
        elif CONFUSION_MATRIX_PATH.exists():
            st.subheader("Confusion Matrix")
            st.dataframe(pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0), use_container_width=True)

    with rep_col:
        if CLASSIFICATION_REPORT_PATH.exists():
            st.subheader("Scikit-learn Classification Report")
            rep_df = pd.read_csv(CLASSIFICATION_REPORT_PATH, index_col=0)
            st.dataframe(rep_df.round(3), use_container_width=True)

    baseline_metrics = load_json_if_exists(BASELINE_METRICS_PATH)
    if baseline_metrics:
        st.caption(
            f"Best Classical ML baseline: **{baseline_metrics['best_model']}** "
            f"(Weighted F1: `{baseline_metrics['best_f1_weighted']:.4f}`) on {baseline_metrics['test_samples']} test images."
        )


# ---------------------------------------------------------------------------
# Page 4: Prediction History
# ---------------------------------------------------------------------------
def page_prediction_history() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>🗂️ Prediction History Log</h1>
            <p>Persisted scan records managed with Pandas for monitoring leaf health trends over time.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hist_df = load_history()
    if hist_df.empty:
        st.info("No leaf scans logged yet. Head over to **Detect Disease** to analyze a leaf image.")
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Total Scans", f"{len(hist_df):,}")
    with k2:
        diseased_count = int((hist_df["status"] == "Diseased").sum())
        render_metric_card("Diseased Detected", f"{diseased_count}")
    with k3:
        healthy_count = int((hist_df["status"] == "Healthy").sum())
        render_metric_card("Healthy Detected", f"{healthy_count}")
    with k4:
        render_metric_card("Avg Confidence", f"{hist_df['confidence_pct'].mean():.1f}%")

    st.plotly_chart(plotly_history_breakdown(hist_df), use_container_width=True)

    f1, f2, f3 = st.columns([1.2, 1.2, 0.8])
    with f1:
        status_sel = st.multiselect("Filter by status", ["Healthy", "Diseased"], default=["Healthy", "Diseased"])
    with f2:
        crop_opts = sorted(hist_df["crop"].dropna().unique().tolist())
        crop_sel = st.multiselect("Filter by crop", crop_opts, default=crop_opts)
    with f3:
        st.write("")
        st.write("")
        if st.button("🗑️ Clear History", use_container_width=True):
            clear_history()
            st.rerun()

    filtered = hist_df[hist_df["status"].isin(status_sel) & hist_df["crop"].isin(crop_sel)]
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.download_button(
        "📥 Export History (CSV)",
        data=filtered.to_csv(index=False),
        file_name="plant_disease_prediction_history.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Page 5: 22-Day Internship Roadmap & Tech Stack
# ---------------------------------------------------------------------------
def page_internship_plan() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>🎓 22-Day AI/ML Internship Roadmap</h1>
            <p>Structured curriculum, technology mapping, and viva preparation guide.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Technology Stack Coverage")
    tech_df = pd.DataFrame(
        [
            {"Category": "Programming", "Tool": "Python 3.10+", "Usage in This Project": "Modular src/ package, type hints, CLI scripts (run_pipeline.py)"},
            {"Category": "Data Processing", "Tool": "Pandas & NumPy", "Usage in This Project": "Dataset metadata CSVs, color/lesion math, prediction history logging"},
            {"Category": "Machine Learning", "Tool": "Scikit-learn", "Usage in This Project": "Stratified split, class weights, Random Forest/SVM/LR baselines, metrics"},
            {"Category": "Deep Learning", "Tool": "TensorFlow / Keras", "Usage in This Project": "MobileNetV2 transfer learning, Custom CNN, data augmentation, Grad-CAM"},
            {"Category": "Visualization", "Tool": "Matplotlib & Seaborn", "Usage in This Project": "Report PNGs: sample grid, correlation heatmap, confusion matrix, curves"},
            {"Category": "Interactive Viz", "Tool": "Plotly", "Usage in This Project": "Confidence bars, pigment donut, interactive training & benchmark charts"},
            {"Category": "Web App", "Tool": "Streamlit", "Usage in This Project": "5-page responsive diagnostic dashboard with image upload & exports"},
            {"Category": "AI Coding Tools", "Tool": "IBM Bob / Google Antigravity", "Usage in This Project": "Architecture scaffolding, pipeline automation, Grad-CAM & UI refinement"},
        ]
    )
    st.dataframe(tech_df, use_container_width=True, hide_index=True)

    st.subheader("Week-by-Week Execution Plan")
    with st.expander("Week 1 (Days 1–5): Foundations, Problem Framing & Data Acquisition", expanded=True):
        st.markdown(
            """
            - **Day 1:** Problem statement, crop disease impact, AI/ML system architecture & Git repo setup.
            - **Day 2:** Environment setup (`venv`, Python, TensorFlow/Keras, Scikit-learn, Streamlit).
            - **Day 3:** Dataset acquisition (PlantVillage / synthetic quickstart generator) & folder validation.
            - **Day 4:** Image metadata profiling using **Pandas & NumPy** (resolution, RGB means, file sizes).
            - **Day 5:** Stratified Train/Val/Test split (`70/15/15`) and balanced class weights with **Scikit-learn**.
            """
        )
    with st.expander("Week 2 (Days 6–10): EDA & Classical ML Baselines"):
        st.markdown(
            """
            - **Day 6:** Exploratory Data Analysis — class distribution & sample galleries (**Matplotlib / Seaborn**).
            - **Day 7:** RGB/HSV vegetation color analysis & correlation heatmaps (**Plotly / Seaborn**).
            - **Day 8:** Hand-crafted feature extraction (color histograms, green/yellow/necrotic ratios, texture).
            - **Day 9:** Train **Scikit-learn** baselines: Random Forest, SVM (RBF), Logistic Regression.
            - **Day 10:** Baseline benchmark analysis & motivation for Deep Learning CNN architectures.
            """
        )
    with st.expander("Week 3 (Days 11–16): Deep Learning, Fine-Tuning & Explainability"):
        st.markdown(
            """
            - **Day 11:** Data augmentation pipeline (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`).
            - **Day 12:** Build & train Custom CNN baseline in **TensorFlow / Keras**.
            - **Day 13:** Implement **MobileNetV2 Transfer Learning** with frozen backbone & custom head.
            - **Day 14:** Phase 2 Fine-Tuning (unfreeze top 30 layers, low LR `1e-5`, callbacks).
            - **Day 15:** Evaluation — confusion matrix, precision/recall/F1, Top-3 accuracy, ML vs DL chart.
            - **Day 16:** Implement **Grad-CAM** explainability heatmap & Leaf Health Index analytics.
            """
        )
    with st.expander("Week 4 (Days 17–22): Streamlit Application, Testing & Final Submission"):
        st.markdown(
            """
            - **Day 17:** Build Streamlit core UI (leaf uploader, sample selector, inference engine).
            - **Day 18:** Add interactive **Plotly** charts (confidence bars, pigment donut) & Grad-CAM view.
            - **Day 19:** Add agronomic knowledge base (symptoms, organic/chemical care, prevention) & JSON export.
            - **Day 20:** Add EDA, Model Evaluation, and Pandas CSV Prediction History pages.
            - **Day 21:** End-to-end testing, edge-case handling (low confidence, corrupt image), UI polish.
            - **Day 22:** Final documentation, report figures, demo recording & internship viva presentation.
            """
        )

    plan_file = BASE_DIR / "docs" / "22_DAY_INTERNSHIP_PLAN.md"
    if plan_file.exists():
        st.download_button(
            "📥 Download Full 22-Day Internship Plan (Markdown)",
            data=plan_file.read_text(encoding="utf-8"),
            file_name="22_DAY_INTERNSHIP_PLAN.md",
            mime="text/markdown",
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == "Detect Disease":
    page_detect_disease()
elif page == "Dataset & EDA":
    page_dataset_eda()
elif page == "Model Evaluation":
    page_model_evaluation()
elif page == "Prediction History":
    page_prediction_history()
else:
    page_internship_plan()
