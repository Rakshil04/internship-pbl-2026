# 22-Day AI/ML Internship Program Logbook
## Project: Plant Disease Detection System (Deep Learning + Streamlit)

**Internship Domain:** Artificial Intelligence, Machine Learning & Computer Vision  
**Duration:** 22 Working Days  
**Tech Stack:** Python, Pandas, NumPy, Scikit-learn, TensorFlow/Keras, Matplotlib, Seaborn, Plotly, Streamlit  
**AI Coding Assistants:** IBM Bob / Google Antigravity

---

## Executive Summary
Early detection of plant leaf diseases is critical for reducing crop yield loss and minimizing excessive pesticide use. This capstone project delivers an end-to-end AI/ML pipeline that accepts a plant leaf photograph, classifies the health condition using a Deep Learning model (`MobileNetV2` transfer learning or Custom CNN), explains the decision visually via **Grad-CAM**, estimates affected leaf area, and provides actionable agronomic recommendations through an interactive **Streamlit** web application.

---

## Day-by-Day Internship Schedule & Deliverables

### Week 1 — Foundations, Data Collection & Preprocessing (Days 1–5)
| Day | Focus Area | Tasks Completed | Tools / Libraries | Deliverable |
|---|---|---|---|---|
| **Day 1** | Problem Definition & Architecture | Literature review on leaf disease detection, defined scope (8 PlantVillage classes across Tomato, Potato & Bell Pepper), designed modular folder structure. | Markdown, IBM Bob / Google Antigravity | Project Architecture Diagram & Scope |
| **Day 2** | Environment Setup | Created Python virtual environment, installed dependencies, configured `.streamlit/config.toml` and `.gitignore`. | Python, pip, venv | `requirements.txt` |
| **Day 3** | Dataset Acquisition | Built `download_dataset.py` (PlantVillage Kaggle helper) and `generate_sample_data.py` (offline realistic synthetic leaf dataset generator + demo samples). | Python, NumPy, Pillow | `data/raw/`, `sample_images/` |
| **Day 4** | Metadata Profiling | Scanned images to extract dimensions, file size, channel means (R/G/B), brightness, and crop labels; handled corrupt files safely. | Pandas, NumPy, Pillow | `data/splits/dataset_metadata.csv` |
| **Day 5** | Stratified Splitting & Class Balancing | Applied `train_test_split(stratify=...)` for 70/15/15 split and computed balanced class weights to mitigate imbalance. | Scikit-learn, Pandas | `train.csv`, `val.csv`, `test.csv`, `class_names.json` |

### Week 2 — Exploratory Data Analysis & Classical ML Baselines (Days 6–10)
| Day | Focus Area | Tasks Completed | Tools / Libraries | Deliverable |
|---|---|---|---|---|
| **Day 6** | EDA Visualizations | Created horizontal class distribution charts and sample leaf gallery across all classes. | Matplotlib, Seaborn | `reports/figures/class_distribution.png`, `sample_leaves_grid.png` |
| **Day 7** | Color & Correlation Analysis | Analyzed RGB channel differences between Healthy vs Diseased leaves and plotted correlation heatmap. | Seaborn, Plotly, Pandas | `reports/figures/feature_correlation.png` |
| **Day 8** | Feature Engineering | Engineered 44 hand-crafted leaf features (RGB/HSV moments, green/yellow/brown/dark ratios, Excess Green Index, gradient texture, 24-bin histograms). | NumPy, Pillow | `src/features.py` |
| **Day 9** | Classical ML Training | Built Scikit-learn Pipelines (`StandardScaler` + Classifier) for **Random Forest**, **SVM (RBF)**, and **Logistic Regression**. | Scikit-learn, Joblib | `models/baseline_ml_model.joblib` |
| **Day 10** | Baseline Evaluation | Compared classical models using Accuracy, Weighted Precision/Recall/F1, and training time; documented why CNNs handle spatial lesion patterns better. | Scikit-learn, Pandas | `models/baseline_metrics.json` |

### Week 3 — Deep Learning, Fine-Tuning & Explainability (Days 11–16)
| Day | Focus Area | Tasks Completed | Tools / Libraries | Deliverable |
|---|---|---|---|---|
| **Day 11** | Input Pipeline & Augmentation | Built `tf.data.Dataset` loader with prefetching and in-graph Keras augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`). | TensorFlow / Keras | `src/train.py`, `src/model.py` |
| **Day 12** | Custom CNN Architecture | Designed 4-block Conv2D + BatchNorm + MaxPool + GAP CNN with `gradcam_conv` layer. | TensorFlow / Keras | `build_custom_cnn()` |
| **Day 13** | Transfer Learning (MobileNetV2) | Integrated ImageNet-pretrained `MobileNetV2` backbone with frozen weights and custom Dropout/Dense classification head. | TensorFlow / Keras | `build_mobilenetv2()` |
| **Day 14** | Fine-Tuning & Callbacks | Configured `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`, and optional Phase 2 fine-tuning (unfreeze top 30 layers, LR `1e-5`). | TensorFlow / Keras | `models/plant_disease_model.keras` |
| **Day 15** | Model Evaluation & Benchmarking | Generated held-out test metrics (Top-1, Top-3, Macro/Weighted F1), classification report CSV, confusion matrix heatmap, and ML vs DL comparison plot. | Scikit-learn, Matplotlib, Seaborn | `models/dl_metrics.json`, `confusion_matrix.png`, `model_comparison.png` |
| **Day 16** | Explainable AI (Grad-CAM) & Health Index | Implemented `GradientTape` Grad-CAM heatmap overlay for both Custom CNN and nested MobileNetV2 models plus leaf pigment/health score analytics. | TensorFlow, NumPy, Matplotlib | `src/gradcam.py`, `compute_leaf_health_metrics()` |

### Week 4 — Streamlit Deployment, QA & Final Presentation (Days 17–22)
| Day | Focus Area | Tasks Completed | Tools / Libraries | Deliverable |
|---|---|---|---|---|
| **Day 17** | Streamlit Core App | Created botanical-themed multi-page app with image uploader, one-click sample selector, and unified `PlantDiseasePredictor`. | Streamlit, Pillow | `app.py`, `src/predict.py` |
| **Day 18** | Interactive Visual Analytics | Embedded Plotly Top-K confidence bar chart, pigment donut chart, training curves, and Grad-CAM opacity slider. | Plotly, Streamlit | Interactive Diagnostic Dashboard |
| **Day 19** | Agronomic Knowledge Base & Reporting | Added curated crop/pathogen/symptom/organic/chemical/prevention guidance (`src/disease_info.py`) and JSON report download. | Python, JSON, Streamlit | Actionable Diagnosis Cards |
| **Day 20** | Monitoring & Logging | Implemented persisted CSV Prediction History manager with Pandas filtering, KPI summary cards, and CSV export. | Pandas, Plotly, Streamlit | `src/history.py`, History Page |
| **Day 21** | Testing & Edge Cases | Validated end-to-end `run_pipeline.py`, low-confidence warning, missing-model fallback UI, and Streamlit page rendering. | Python, Streamlit | Verified Working App |
| **Day 22** | Final Documentation & Viva | Completed `README.md`, polished internship logbook, collected figures for slides, and rehearsed viva Q&A. | Markdown, Git | Final Internship Submission |

---

## How AI Coding Tools (IBM Bob / Google Antigravity) Accelerated Development
- **System Design:** Rapidly decomposed the monolithic notebook idea into clean, reusable `src/` modules following ML engineering best practices.
- **Pipeline Automation:** Generated the end-to-end CLI runner (`run_pipeline.py`), stratified splitting, and Scikit-learn comparison table without repetitive boilerplate.
- **Explainability & Debugging:** Helped structure dual-mode Grad-CAM support that seamlessly traces both custom `Conv2D` layers and nested `MobileNetV2` sub-models.
- **UI/UX Polish:** Designed a responsive, botanical-themed Streamlit dashboard with Plotly interactivity and clean agronomic recommendations.

---

## Common Viva / Interview Questions & Answers

1. **Why use Transfer Learning (MobileNetV2) over training a CNN from scratch?**  
   MobileNetV2 is pretrained on ImageNet (~1.4M images), so its early layers already extract strong edges, color blobs, and textures. With limited agricultural datasets, freezing the backbone prevents overfitting, converges much faster on CPU, and keeps the model compact for mobile/edge deployment.

2. **Why compare against Scikit-learn classical ML models?**  
   Establishing a baseline (Random Forest / SVM / Logistic Regression on hand-crafted color & texture features) provides a rigorous benchmark. It demonstrates quantitatively how much extra value Deep Learning adds by learning spatial patterns like concentric blight rings directly from raw pixels.

3. **How do you prevent data leakage?**  
   We perform a stratified `train_test_split` *before* fitting `StandardScaler`, computing class weights, or applying augmentation. In-graph Keras augmentation runs strictly during `training=True` and is disabled during validation and inference.

4. **What is Grad-CAM and why does it matter in agriculture?**  
   Gradient-weighted Class Activation Mapping (Grad-CAM) multiplies the final convolutional feature maps by the class-specific gradients to highlight which pixels drove the prediction. It builds farmer trust by confirming the model looks at the **disease lesions** rather than background artifacts.

5. **What are the current limitations & future scope?**  
   - **Synthetic Quickstart vs Real Field Data:** The bundled demo dataset verifies the pipeline end-to-end offline; real-world deployment requires training on the full PlantVillage dataset and real in-field smartphone photos with varied backgrounds and lighting.
   - **Future Work:** Multi-leaf object detection (YOLO), TensorFlow Lite / ONNX export for offline Android apps, multilingual voice recommendations, and severity grading with semantic segmentation (U-Net).
