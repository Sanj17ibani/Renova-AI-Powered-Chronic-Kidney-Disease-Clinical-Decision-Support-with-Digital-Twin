import sys
from pathlib import Path

ROOT = Path("d:/CKD_Digital_twin").resolve()
sys.path.insert(0, str(ROOT))

print("=" * 60)
print(f"VERIFYING WORKSPACE AT: {ROOT}")
print("=" * 60)

errors = []

# 1. Verify models
models = [
    ROOT / "models" / "mimic_ckd_pipeline_patient_split.pkl",
    ROOT / "models" / "mimic_ckd_pipeline.pkl",
]
for m in models:
    if m.exists():
        print(f" [PASS] Model found: {m.name} ({m.stat().st_size} bytes)")
    else:
        errors.append(f"Model missing: {m}")

# 2. Verify dataset files
datasets = [
    ROOT / "data" / "mimic" / "processed" / "ckd_model_dataset_grouped.csv",
    ROOT / "data" / "mimic" / "processed" / "ckd_model_dataset.csv",
    ROOT / "data" / "mimic" / "processed" / "ckd_cohort.csv",
    ROOT / "data" / "mimic" / "processed" / "ckd_labeled_longitudinal.csv",
    ROOT / "data" / "mimic" / "processed" / "ckd_longitudinal.csv",
]
for d in datasets:
    if d.exists():
        print(f" [PASS] Dataset found: {d.name} ({d.stat().st_size / 1024 / 1024:.2f} MB)")
    else:
        errors.append(f"Dataset missing: {d}")

# 3. Verify service import and model execution
try:
    import joblib
    pipeline = joblib.load(ROOT / "models" / "mimic_ckd_pipeline_patient_split.pkl")
    print(f" [PASS] Pipeline loaded successfully via joblib: {type(pipeline)}")
except Exception as e:
    errors.append(f"Failed to load pipeline: {e}")

try:
    from services.inference_service import predict_patient
    sample = {
        'bp': 120, 'sg': 1.020, 'al': 0, 'su': 0,
        'rbc': 1, 'bu': 20, 'sc': 1.0,
        'sod': 140, 'pot': 4.2,
        'hemo': 14.0, 'wbcc': 8000, 'rbcc': 5.0, 'htn': 0
    }
    result = predict_patient(sample)
    print(f" [PASS] predict_patient execution verified. Risk score: {result.get('risk_score'):.4f}, features: {len(result.get('shap_features', []))}")
except Exception as e:
    errors.append(f"Failed to execute inference_service: {e}")

# 4. Verify assets & configs
configs = ROOT / "configs" / "config.yaml"
if configs.exists():
    print(f" [PASS] Config found: {configs.name}")
else:
    errors.append(f"Config missing: {configs}")

print("=" * 60)
if errors:
    print(f"VERIFICATION FAILED WITH {len(errors)} ERRORS:")
    for err in errors:
        print(f"  - {err}")
    sys.exit(1)
else:
    print("ALL IMPORTS, CONFIGS, MODELS, AND DATASETS VERIFIED SUCCESSFULLY!")
print("=" * 60)
