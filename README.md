# Renova — Intelligent Kidney Care & Patient Digital Twin

Renova is an advanced Clinical Decision Support System (CDSS) and Digital Twin platform designed to assist clinicians in predicting, explaining, and simulating Chronic Kidney Disease (CKD) progression.

The system integrates trained machine learning models, SHAP explainability, longitudinal clinical trajectories, and counterfactual simulation to evaluate patient risk over time and explore what-if therapeutic scenarios.

---

## Key Modules & Capabilities

### 1. CKD Risk Assessment
- **Calibrated Prediction Pipeline**: Uses a 13-feature clinical model trained on patient-level splits (`models/mimic_ckd_pipeline_patient_split.pkl`).
- **Clinical Decision Threshold**: Standardized 40.0% probability decision boundary for lower vs. higher CKD risk classification.
- **Biomarker Input Panel**: Blood Pressure (`Bp`), Specific Gravity (`Sg`), Albumin (`Al`), Sugar (`Su`), Red Blood Cells (`Rbc`), Blood Urea (`Bu`), Serum Creatinine (`Sc`), Sodium (`Sod`), Potassium (`Pot`), Hemoglobin (`Hemo`), White Blood Cell Count (`Wbcc`), Red Blood Cell Count (`Rbcc`), and Hypertension (`Htn`).
- **SHAP Interpretability**: Computes localized SHAP feature attributions, displaying normalized visual impact bars, directional indicators, and clinical interpretation.
- **Longitudinal Risk Trend Card**: Automatically renders patient trajectory with 40% threshold and cohort switcher for comparing point-in-time predictions against historical visits.

### 2. Patient History & Longitudinal Analytics
- **Multi-Visit Clinical Timeline**: Visualizes longitudinal changes in Serum Creatinine, Blood Urea Nitrogen, Hemoglobin, Blood Pressure, and eGFR over time.
- **2021 CKD-EPI eGFR Engine**: Calculates race-free estimated Glomerular Filtration Rate and stages kidney health (Stage 1 through Stage 5).
- **Interactive Risk Trajectory**: Area-filled risk charts with latest visit callouts, earliest vs. latest risk comparisons, and baseline delta metrics.
- **Clinical Records Export**: Generates clean, formatted CSV exports of the patient's complete laboratory trajectory.

### 3. Patient Digital Twin
- **Counterfactual What-If Exploration**: Simulates how modifications in laboratory biomarkers (e.g. lowering Blood Pressure, normalizing Serum Creatinine or Potassium) shift predicted risk.
- **Clinical Scenario Presets**: Quick-load scenarios including "Intensive BP Control", "Glycemic Optimization", and "Severe Acute Kidney Stress".
- **Baseline vs. Simulated Comparison**: Side-by-side metric cards and interactive comparative risk gauge rings.

### 4. GenAI Clinical Reasoning & RAG
- **KDIGO Guidelines Alignment**: Grounded in clinical practice guidelines for evaluation and management of chronic kidney disease.
- **Stage 4C Clinical Orchestration**: Evaluates model-derived factors, flags potential clinical red flags, and offers guideline-aligned review steps.

---

## Project Structure

```
Renova-CKD-Digital-Twin/
├── app.py                      # Main Streamlit clinical dashboard application
├── requirements.txt            # Runtime dependencies (Streamlit, Plotly, Scikit-learn, etc.)
├── Dockerfile                  # Container deployment specification
├── LICENSE                     # MIT License
├── .gitignore                  # Git exclusion rules (excluding large datasets and secrets)
├── .env.example                # Template for optional GenAI / LLM API keys
├── assets/                     # Official brand vector icons, logos, and medical illustrations
│   ├── renova_mark.svg         # Official Renova SVG brand logo
│   └── renova_logo.jpg         # High-resolution clinical illustration
├── configs/                    # Application and runtime configurations
│   ├── config.yaml             # System configuration parameters
│   └── settings.py             # Settings loader
├── genai/                      # Retrieval-Augmented Generation & reasoning pipelines
│   ├── explainability/         # Clinical SHAP translation and formatting
│   ├── retrieval/              # Guideline vector indexes and chunk store
│   ├── evaluation/             # Stage 4C reasoning orchestrator
│   └── llm/                    # Prompt builders and LLM client handlers
├── models/                     # Trained ML pipelines and preprocessing artifacts
│   ├── mimic_ckd_pipeline_patient_split.pkl  # Patient-split calibrated model
│   ├── mimic_ckd_pipeline.pkl                # Standard MIMIC-IV pipeline
│   └── full_pipeline.pkl                     # Full feature pipeline
├── services/                   # Modular service architecture
│   ├── inference_service.py    # Robust model inference & SHAP computation
│   ├── ui_components.py        # Centralized design system, SVG icons, and chart themes
│   ├── reasoning_service.py    # Clinical reasoning orchestration
│   └── hitl_override_service.py# Human-in-the-loop override auditing
├── tests/                      # Automated regression and unit test suite
│   └── test_ui_regression.py   # Deterministic inference & classification tests
└── docs/                       # Architecture, model cards, and clinical protocol documentation
```

---

## Getting Started

### Prerequisites
- Python 3.10 or 3.11
- Git

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Sanj17ibani/Renova-CKD-Digital-Twin.git
   cd Renova-CKD-Digital-Twin
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Launch the application**:
   ```bash
   streamlit run app.py
   ```
   Open your browser and navigate to `http://localhost:8501`.

---

## Running Automated Tests

Run the test suite to verify deterministic model predictions, classification thresholds, and SHAP calculations:

```bash
python -m unittest tests/test_ui_regression.py
```

---

## Clinical Safety & Disclaimer

Renova is an AI-powered clinical decision support research prototype intended to augment, not replace, professional clinical judgment. Diagnostic and treatment decisions must always be made by qualified healthcare professionals in conjunction with complete clinical evaluation, institutional protocols, and patient history.
