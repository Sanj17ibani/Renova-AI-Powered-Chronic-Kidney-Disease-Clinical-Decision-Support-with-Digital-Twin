import logging
from pathlib import Path

import joblib
import pandas as pd
import shap


logger = logging.getLogger("clinical-ai-shap")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "mimic_ckd_pipeline_patient_split.pkl"
)

BACKGROUND_PATH = (
    BASE_DIR
    / "genai"
    / "data"
    / "artifacts"
    / "background_sample.csv"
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
# LOAD MODEL
# ============================================================

try:
    pipeline = joblib.load(MODEL_PATH)

    logger.info(
        "SHAP CKD model loaded successfully: %s",
        MODEL_PATH,
    )

except Exception as e:
    logger.exception("Failed to load CKD model for SHAP.")
    raise RuntimeError(
        f"Unable to load CKD model for SHAP: {e}"
    ) from e


# ============================================================
# VERIFY PIPELINE
# ============================================================

try:

    if not hasattr(pipeline, "named_steps"):
        raise RuntimeError(
            "Loaded CKD model is not a sklearn Pipeline."
        )

    named_steps = pipeline.named_steps

    logger.info(
        "Pipeline steps: %s",
        list(named_steps.keys()),
    )

    if "model" not in named_steps:
        raise RuntimeError(
            "CKD pipeline does not contain a 'model' step."
        )

    model = named_steps["model"]

except Exception as e:
    logger.exception("Failed to inspect CKD pipeline.")
    raise RuntimeError(
        f"Unable to inspect CKD pipeline: {e}"
    ) from e


# ============================================================
# VERIFY FEATURES
# ============================================================

try:

    pipeline_features = list(
        getattr(
            pipeline,
            "feature_names_in_",
            [],
        )
    )

    if pipeline_features:

        logger.info(
            "Pipeline feature names: %s",
            pipeline_features,
        )

        if pipeline_features != MODEL_FEATURES:

            logger.warning(
                "Pipeline feature order differs from expected order."
            )

            logger.warning(
                "Expected: %s",
                MODEL_FEATURES,
            )

            logger.warning(
                "Found: %s",
                pipeline_features,
            )

except Exception as e:

    logger.warning(
        "Could not verify model feature names: %s",
        e,
    )


# ============================================================
# LAZY GLOBALS
# ============================================================

_explainer = None
_explainer_background = None

_background_raw = None
_background_transformed = None


# ============================================================
# BACKGROUND DATA
# ============================================================

def get_background():

    global _background_raw
    global _background_transformed

    if (
        _background_raw is not None
        and _background_transformed is not None
    ):
        return (
            _background_raw,
            _background_transformed,
        )

    if not BACKGROUND_PATH.exists():

        logger.warning(
            "SHAP background file not found: %s",
            BACKGROUND_PATH,
        )

        return None, None

    try:

        background_df = pd.read_csv(
            BACKGROUND_PATH
        )

        missing = [
            feature
            for feature in MODEL_FEATURES
            if feature not in background_df.columns
        ]

        if missing:

            logger.warning(
                "SHAP background missing features: %s",
                missing,
            )

            return None, None

        background_df = background_df[
            MODEL_FEATURES
        ].copy()

        _background_raw = background_df

        transformed = background_df

        for step_name, step in pipeline.named_steps.items():

            if step_name == "model":
                break

            transformed = step.transform(
                transformed
            )

        _background_transformed = transformed

        logger.info(
            "SHAP background loaded successfully."
        )

        logger.info(
            "SHAP background shape: %s",
            transformed.shape,
        )

        return (
            _background_raw,
            _background_transformed,
        )

    except Exception as e:

        logger.warning(
            "Failed loading SHAP background: %s",
            e,
        )

        _background_raw = None
        _background_transformed = None

        return None, None


# ============================================================
# TRANSFORM INPUT
# ============================================================

def transform_input(df: pd.DataFrame):

    X = df.copy()

    for step_name, step in pipeline.named_steps.items():

        if step_name == "model":
            break

        X = step.transform(X)

    return X


# ============================================================
# CREATE SHAP EXPLAINER
# ============================================================

def get_explainer(background_transformed):

    global _explainer
    global _explainer_background

    if background_transformed is None:
        return None

    if (
        _explainer is not None
        and _explainer_background is background_transformed
    ):
        return _explainer

    try:

        # LogisticRegression is best handled by LinearExplainer.
        _explainer = shap.LinearExplainer(
            model,
            background_transformed,
        )

        _explainer_background = background_transformed

        logger.info(
            "SHAP LinearExplainer created successfully."
        )

        return _explainer

    except Exception as e:

        logger.warning(
            "SHAP LinearExplainer creation failed: %s",
            e,
        )

        _explainer = None
        _explainer_background = None

        return None


# ============================================================
# FEATURE NAMES
# ============================================================

def get_feature_names():

    return list(MODEL_FEATURES)


# ============================================================
# INSTANCE EXPLANATION
# ============================================================

def explain_instance(df: pd.DataFrame):

    try:

        if not isinstance(
            df,
            pd.DataFrame,
        ):
            raise ValueError(
                "SHAP input must be a pandas DataFrame."
            )

        # ----------------------------------------------------
        # Validate columns
        # ----------------------------------------------------

        missing = [
            feature
            for feature in MODEL_FEATURES
            if feature not in df.columns
        ]

        if missing:

            logger.warning(
                "SHAP skipped because input is missing features: %s",
                missing,
            )

            return None, None

        # ----------------------------------------------------
        # Exact feature order
        # ----------------------------------------------------

        df = df[
            MODEL_FEATURES
        ].copy()

        # ----------------------------------------------------
        # Transform using trained pipeline preprocessing
        # ----------------------------------------------------

        X = transform_input(df)

        logger.info(
            "SHAP transformed instance shape: %s",
            getattr(
                X,
                "shape",
                None,
            ),
        )

        # ----------------------------------------------------
        # Load real background
        # ----------------------------------------------------

        (
            background_raw,
            background_transformed,
        ) = get_background()

        # ----------------------------------------------------
        # Do NOT create a fake one-patient background.
        #
        # Without a real background dataset, SHAP is skipped
        # instead of returning misleading explanations.
        # ----------------------------------------------------

        if background_transformed is None:

            logger.warning(
                "SHAP skipped — real background dataset unavailable."
            )

            return None, None

        # ----------------------------------------------------
        # Shape validation
        # ----------------------------------------------------

        if X.shape[1] != background_transformed.shape[1]:

            logger.warning(
                "SHAP skipped due to feature mismatch: "
                "instance=%s background=%s",
                X.shape[1],
                background_transformed.shape[1],
            )

            return None, None

        # ----------------------------------------------------
        # Create explainer
        # ----------------------------------------------------

        explainer = get_explainer(
            background_transformed
        )

        if explainer is None:

            logger.warning(
                "SHAP skipped because explainer could not be created."
            )

            return None, None

        # ----------------------------------------------------
        # Calculate SHAP values
        # ----------------------------------------------------

        shap_result = explainer(
            X
        )

        values = shap_result.values

        # ----------------------------------------------------
        # Normalize SHAP dimensions
        # ----------------------------------------------------

        if hasattr(values, "ndim"):

            if values.ndim == 3:

                # samples × features × classes
                #
                # Class 1 = CKD risk.

                if values.shape[2] > 1:

                    values = values[
                        0,
                        :,
                        1,
                    ]

                else:

                    values = values[
                        0,
                        :,
                        0,
                    ]

            elif values.ndim == 2:

                values = values[
                    0,
                    :,
                ]

            elif values.ndim == 1:

                values = values

            else:

                logger.warning(
                    "Unexpected SHAP dimensions: %s",
                    values.shape,
                )

                return None, None

        # ----------------------------------------------------
        # Convert values to floats
        # ----------------------------------------------------

        shap_values = [
            float(value)
            for value in values
        ]

        feature_names = get_feature_names()

        # ----------------------------------------------------
        # Validate feature count
        # ----------------------------------------------------

        if len(shap_values) != len(feature_names):

            logger.warning(
                "SHAP feature count mismatch: values=%s names=%s",
                len(shap_values),
                len(feature_names),
            )

            return None, None

        # ----------------------------------------------------
        # Log top contributors
        # ----------------------------------------------------

        top_features = sorted(
            zip(
                feature_names,
                shap_values,
            ),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:5]

        logger.info(
            "Top SHAP features: %s",
            top_features,
        )

        logger.info(
            "SHAP explanation generated successfully."
        )

        return (
            shap_values,
            feature_names,
        )

    except Exception as e:

        logger.exception(
            "SHAP explanation failed: %s",
            e,
        )

        return None, None
