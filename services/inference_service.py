"""
CKD model inference service.

Responsibilities:
- Load the trained CKD model pipeline.
- Normalize frontend laboratory units into model units.
- Validate model inputs.
- Prepare model-ready feature data.
- Run CKD probability prediction.
- Generate optional SHAP explanations.
- Return a stable API response for the frontend.

The prediction path must remain functional even when SHAP
explainability is unavailable.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("clinical-ai-inference")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "mimic_ckd_pipeline_patient_split.pkl"
)


# ============================================================
# MODEL FEATURES
# ============================================================

MODEL_FEATURES = [
    "Bp",
    "Sg",
    "Al",
    "Su",
    "Rbc",
    "Bu",
    "Sc",
    "Sod",
    "Pot",
    "Hemo",
    "Wbcc",
    "Rbcc",
    "Htn",
]


# ============================================================
# FRONTEND FEATURE MAPPING
# ============================================================

FEATURE_MAP = {
    "bp": "Bp",
    "sg": "Sg",
    "al": "Al",
    "su": "Su",
    "rbc": "Rbc",
    "bu": "Bu",
    "sc": "Sc",
    "sod": "Sod",
    "pot": "Pot",
    "hemo": "Hemo",
    "wbcc": "Wbcc",
    "rbcc": "Rbcc",
    "htn": "Htn",
}


REQUIRED_FEATURES = list(FEATURE_MAP.keys())


# ============================================================
# CLASSIFICATION THRESHOLD
# ============================================================

CLASSIFICATION_THRESHOLD = 0.40


# ============================================================
# LOAD MODEL
# ============================================================

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"CKD model file not found: {MODEL_PATH}"
    )


pipeline = joblib.load(MODEL_PATH)


logger.info(
    "CKD model loaded from: %s",
    MODEL_PATH,
)


# ============================================================
# MODEL VALIDATION
# ============================================================

try:

    pipeline_features = list(
        pipeline.feature_names_in_
    )

    if pipeline_features != MODEL_FEATURES:

        raise ValueError(
            "Model feature order does not match "
            "MODEL_FEATURES.\n"
            f"Expected: {MODEL_FEATURES}\n"
            f"Found: {pipeline_features}"
        )

except AttributeError:

    logger.warning(
        "Loaded pipeline does not expose "
        "feature_names_in_. Using configured "
        "MODEL_FEATURES."
    )


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def _to_float(
    value: Any,
    field_name: str,
) -> float:

    """
    Convert a value to float.

    Raises:
        ValueError: when conversion fails.
    """

    if value is None:

        raise ValueError(
            f"{field_name} cannot be None."
        )

    if isinstance(value, bool):

        raise ValueError(
            f"{field_name} must be numeric, "
            "not boolean."
        )

    try:

        converted = float(value)

    except (TypeError, ValueError) as e:

        raise ValueError(
            f"{field_name} must be numeric. "
            f"Received: {value!r}"
        ) from e

    if not np.isfinite(converted):

        raise ValueError(
            f"{field_name} must be finite. "
            f"Received: {value!r}"
        )

    return converted


# ============================================================
# UNIT NORMALIZATION
# ============================================================

def normalize_input_units(
    input_data: Dict[str, Any]
) -> Dict[str, Any]:

    """
    Normalize common laboratory units into the units
    expected by the trained CKD model.

    Model units:

        Bp   -> mmHg
        Sg   -> specific gravity
        Al   -> ordinal/categorical encoding
        Su   -> ordinal/categorical encoding
        Rbc  -> urine RBC encoding
        Bu   -> BUN mg/dL
        Sc   -> creatinine mg/dL
        Sod  -> sodium mmol/L
        Pot  -> potassium mmol/L
        Hemo -> hemoglobin g/dL
        Wbcc -> 10^9/L
        Rbcc -> million/uL
        Htn  -> hypertension encoding

    The frontend may provide common alternative units.
    """

    normalized = dict(input_data)

    # --------------------------------------------------------
    # WBC COUNT
    # --------------------------------------------------------

    if "wbcc" in normalized:

        value = _to_float(
            normalized["wbcc"],
            "wbcc",
        )

        unit = str(
            normalized.get(
                "wbcc_unit",
                ""
            )
        ).strip().lower()

        if (
            "cell" in unit
            or "/ul" in unit
            or "cells/uL".lower() in unit
            or value > 1000
        ):

            converted = value / 1000.0

            logger.info(
                "WBC conversion: %.2f cells/uL -> %.4f 10^9/L",
                value,
                converted,
            )

            normalized["wbcc"] = converted

    # --------------------------------------------------------
    # RBC COUNT
    # --------------------------------------------------------

    if "rbcc" in normalized:

        value = _to_float(
            normalized["rbcc"],
            "rbcc",
        )

        unit = str(
            normalized.get(
                "rbcc_unit",
                ""
            )
        ).strip().lower()

        if (
            "cell" in unit
            or "/ul" in unit
            or "cells/uL".lower() in unit
            or value > 100
        ):

            converted = value / 1_000_000.0

            logger.info(
                "RBC conversion: %.2f cells/uL -> %.4f million/uL",
                value,
                converted,
            )

            normalized["rbcc"] = converted

    # --------------------------------------------------------
    # CREATININE
    # --------------------------------------------------------

    if "sc" in normalized:

        value = _to_float(
            normalized["sc"],
            "sc",
        )

        unit = str(
            normalized.get(
                "sc_unit",
                ""
            )
        ).strip().lower()

        if (
            "umol" in unit
            or "µmol" in unit
            or "micromol" in unit
            or value > 20
        ):

            converted = value / 88.4

            logger.info(
                "Creatinine conversion: %.2f umol/L -> %.4f mg/dL",
                value,
                converted,
            )

            normalized["sc"] = converted

    # --------------------------------------------------------
    # HEMOGLOBIN
    # --------------------------------------------------------

    if "hemo" in normalized:

        value = _to_float(
            normalized["hemo"],
            "hemo",
        )

        unit = str(
            normalized.get(
                "hemo_unit",
                ""
            )
        ).strip().lower()

        if (
            "g/l" in unit
            or "gpl" in unit
            or value > 30
        ):

            converted = value / 10.0

            logger.info(
                "Hemoglobin conversion: %.2f g/L -> %.4f g/dL",
                value,
                converted,
            )

            normalized["hemo"] = converted

    # --------------------------------------------------------
    # BUN
    # --------------------------------------------------------

    if "bu" in normalized:

        value = _to_float(
            normalized["bu"],
            "bu",
        )

        unit = str(
            normalized.get(
                "bu_unit",
                ""
            )
        ).strip().lower()

        # BUN mmol/L -> mg/dL
        #
        # Do not automatically infer this from the numeric
        # value because normal BUN mg/dL and mmol/L ranges
        # can overlap in clinically plausible inputs.
        if (
            "mmol" in unit
            or "mmol/l" in unit
        ):

            converted = value * 2.801

            logger.info(
                "BUN conversion: %.4f mmol/L -> %.4f mg/dL",
                value,
                converted,
            )

            normalized["bu"] = converted

    return normalized


# ============================================================
# VALIDATION
# ============================================================

def validate_model_input(
    input_data: Dict[str, Any]
) -> None:

    """
    Validate frontend input before model inference.
    """

    if not isinstance(
        input_data,
        dict,
    ):

        raise ValueError(
            "Patient input must be a dictionary."
        )

    missing = [
        key
        for key in REQUIRED_FEATURES
        if key not in input_data
    ]

    if missing:

        raise ValueError(
            f"Missing required features: {missing}"
        )

    for key in REQUIRED_FEATURES:

        _to_float(
            input_data[key],
            key,
        )


# ============================================================
# PREPARE MODEL DATAFRAME
# ============================================================

def prepare_model_dataframe(
    input_data: Dict[str, Any]
) -> pd.DataFrame:

    """
    Convert frontend input into the exact dataframe
    expected by the trained pipeline.
    """

    validate_model_input(
        input_data
    )

    normalized = normalize_input_units(
        input_data
    )

    mapped_input = {
        FEATURE_MAP[key]: _to_float(
            normalized[key],
            key,
        )
        for key in FEATURE_MAP
    }

    # Explicit model feature order.
    df = pd.DataFrame(
        [mapped_input],
        columns=MODEL_FEATURES,
    )

    logger.info(
        "Patient input prepared for prediction."
    )

    logger.info(
        "Model input:\n%s",
        df.to_string(index=False),
    )

    return df


# ============================================================
# SHAP FEATURE LABELS
# ============================================================

SHAP_DISPLAY_NAMES = {
    "Bp": "Blood Pressure",
    "Sg": "Specific Gravity",
    "Al": "Albumin",
    "Su": "Sugar",
    "Rbc": "Urine RBC",
    "Bu": "Blood Urea Nitrogen",
    "Sc": "Serum Creatinine",
    "Sod": "Sodium",
    "Pot": "Potassium",
    "Hemo": "Hemoglobin",
    "Wbcc": "White Blood Cell Count",
    "Rbcc": "Red Blood Cell Count",
    "Htn": "Hypertension",
}


# ============================================================
# SHAP DIRECTION
# ============================================================

def _shap_direction(
    shap_value: float
) -> str:

    """
    Determine whether the SHAP contribution pushes
    the model toward or away from CKD class 1.
    """

    if shap_value > 0:

        return "increases"

    if shap_value < 0:

        return "decreases"

    return "neutral"


# ============================================================
# BUILD SHAP FEATURES
# ============================================================

def build_shap_features(
    df: pd.DataFrame,
    shap_values: Any,
    feature_names: List[str],
) -> List[Dict[str, Any]]:

    """
    Convert raw SHAP values into a frontend-friendly
    structured representation.

    Results are sorted by absolute SHAP magnitude.
    """

    if shap_values is None:

        return []

    values = np.asarray(
        shap_values,
        dtype=float,
    ).reshape(-1)

    if len(values) != len(feature_names):

        logger.warning(
            "SHAP feature/value length mismatch: "
            "%d values vs %d feature names.",
            len(values),
            len(feature_names),
        )

        return []

    patient_values = df.iloc[0].to_dict()

    features = []

    for feature_name, shap_value in zip(
        feature_names,
        values,
    ):

        shap_value = float(
            shap_value
        )

        patient_value = patient_values.get(
            feature_name
        )

        if isinstance(
            patient_value,
            np.generic,
        ):

            patient_value = patient_value.item()

        features.append(
            {
                "feature": feature_name,
                "display_name": SHAP_DISPLAY_NAMES.get(
                    feature_name,
                    feature_name,
                ),
                "value": patient_value,
                "shap_value": shap_value,
                "absolute_shap_value": abs(
                    shap_value
                ),
                "direction": _shap_direction(
                    shap_value
                ),
            }
        )

    features.sort(
        key=lambda item: item["absolute_shap_value"],
        reverse=True,
    )

    return features[:5]


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_patient(
    input_data: dict
):
    """
    Run CKD prediction for one patient.

    Returns:
        risk_score
        risk_percentage
        prediction
        risk_category
        threshold
        threshold_percentage
        model metadata
        structured SHAP feature contributions
    """

    # --------------------------------------------------------
    # Validate input type
    # --------------------------------------------------------

    if not isinstance(
        input_data,
        dict,
    ):

        raise ValueError(
            "Patient input must be a dictionary."
        )

    # --------------------------------------------------------
    # Check required frontend features
    # --------------------------------------------------------

    missing_features = [
        key
        for key in REQUIRED_FEATURES
        if key not in input_data
    ]

    if missing_features:

        raise ValueError(
            f"Missing required features: "
            f"{missing_features}"
        )

    # --------------------------------------------------------
    # Prepare model input
    # --------------------------------------------------------

    df = prepare_model_dataframe(
        input_data
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    try:

        probability = pipeline.predict_proba(
            df
        )[0]

    except Exception as e:

        logger.exception(
            "Model prediction failed."
        )

        raise RuntimeError(
            f"CKD model prediction failed: {e}"
        ) from e

    # Class 1 = CKD/high-risk class
    risk_score = float(
        probability[1]
    )

    risk_percentage = (
        risk_score * 100.0
    )

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    prediction = int(
        risk_score >= CLASSIFICATION_THRESHOLD
    )

    if prediction == 1:

        risk_category = (
            "Higher CKD Risk"
        )

    else:

        risk_category = (
            "Lower CKD Risk"
        )

    # --------------------------------------------------------
    # Logging
    # --------------------------------------------------------

    logger.info(
        "CKD probability: %.6f",
        risk_score,
    )

    logger.info(
        "CKD probability percentage: %.2f%%",
        risk_percentage,
    )

    logger.info(
        "Prediction: %d",
        prediction,
    )

    logger.info(
        "Risk category: %s",
        risk_category,
    )

    # --------------------------------------------------------
    # SHAP EXPLANATION
    # --------------------------------------------------------

    shap_features: List[Dict[str, Any]] = []

    try:

        from genai.explainability.shap_loader import (
            explain_instance
        )

        shap_values, feature_names = (
            explain_instance(df)
        )

        if (
            shap_values is not None
            and feature_names is not None
        ):

            shap_features = build_shap_features(
                df=df,
                shap_values=shap_values,
                feature_names=feature_names,
            )

            logger.info(
                "SHAP explanation generated successfully."
            )

            logger.info(
                "Top SHAP features: %s",
                [
                    (
                        item["feature"],
                        round(
                            item["shap_value"],
                            4,
                        ),
                    )
                    for item in shap_features
                ],
            )

    except Exception as e:

        # SHAP is optional and must never break prediction.
        logger.warning(
            "SHAP explanation unavailable: %s",
            e,
        )

        shap_features = []

    # --------------------------------------------------------
    # FINAL RESPONSE
    # --------------------------------------------------------

    return {
        "risk_score": risk_score,
        "risk_percentage": risk_percentage,
        "prediction": prediction,
        "risk_category": risk_category,
        "threshold": CLASSIFICATION_THRESHOLD,
        "threshold_percentage": (
            CLASSIFICATION_THRESHOLD * 100.0
        ),
        "model_name": (
            "MIMIC CKD Patient-Level "
            "Logistic Regression"
        ),
        "model_path": str(
            MODEL_PATH
        ),
        "model_features": MODEL_FEATURES,

        # Structured SHAP data for frontend.
        "shap_features": shap_features,
    }