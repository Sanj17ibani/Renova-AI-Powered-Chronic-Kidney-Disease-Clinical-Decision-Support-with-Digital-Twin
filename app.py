from __future__ import annotations

import base64
import json
import mimetypes
from html import escape
import re
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from services.inference_service import predict_patient
from services.ui_components import (
    render_icon,
    get_renova_logo_svg,
    render_renova_logo,
    apply_renova_chart_theme,
    DARK_PLUM,
    DEEP_BURGUNDY,
    DUSTY_BERRY,
    ROSE_PINK,
    SOFT_CORAL,
    WARM_PEACH,
    WARM_IVORY,
    SOFT_BLUSH,
    PALE_ROSE,
    MUTED_BORDER,
    TEXT_MAIN,
    TEXT_MUTED,
    WHITE,
    CLINICAL_SUCCESS,
    CLINICAL_WARNING,
    CLINICAL_CRITICAL,
)


# ============================================================
# PAGE CONFIG
# ============================================================

APP_DIR = Path(__file__).resolve().parent

possible_logos = [
    APP_DIR / "assets" / "renova_mark.svg",
    APP_DIR / "assets" / "renova_logo.jpg",
    APP_DIR / "Clinical-AI-Decision-Support-System" / "assets" / "renova_mark.svg",
]

LOGO_PATH = next((p for p in possible_logos if p.exists()), None)

st.set_page_config(
    page_title="Renova — CKD Prediction & Digital Twin",
    page_icon=str(LOGO_PATH) if LOGO_PATH else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SESSION STATE
# ============================================================

if "show_confidence" not in st.session_state:
    st.session_state.show_confidence = True

if "show_explainability" not in st.session_state:
    st.session_state.show_explainability = True

if "show_evidence" not in st.session_state:
    st.session_state.show_evidence = True

if "detailed_reasoning" not in st.session_state:
    st.session_state.detailed_reasoning = False

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "patient_id" not in st.session_state:
    st.session_state.patient_id = "DEMO-001"



# ============================================================
# USER PROFILE / DOCUMENT STORAGE
# ============================================================

PROFILE_DIR = APP_DIR / "data" / "user_profile"
PROFILE_JSON = PROFILE_DIR / "profile.json"
DOCUMENTS_DIR = PROFILE_DIR / "documents"
AVATAR_DIR = PROFILE_DIR / "avatar"


def _ensure_profile_dirs():
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    AVATAR_DIR.mkdir(parents=True, exist_ok=True)


def load_user_profile():
    _ensure_profile_dirs()

    if not PROFILE_JSON.exists():
        return {}

    try:
        data = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_user_profile(profile):
    _ensure_profile_dirs()
    PROFILE_JSON.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def safe_filename(filename):
    filename = Path(filename).name
    filename = re.sub(r"[^A-Za-z0-9._ -]", "_", filename)
    return filename[:150] or "document"


def profile_initials(name):
    words = [w for w in str(name).strip().split() if w]
    if not words:
        return "U"
    if len(words) == 1:
        return words[0][0].upper()
    return (words[0][0] + words[-1][0]).upper()


def get_profile_avatar_html(profile):
    avatar_path = profile.get("avatar_path")

    if avatar_path:
        path = Path(avatar_path)
        if path.exists() and path.is_file():
            try:
                encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
                mime = mimetypes.guess_type(path.name)[0] or "image/png"
                return (
                    f'<img src="data:{mime};base64,{encoded}" '
                    'class="profile-avatar-image">'
                )
            except OSError:
                pass

    return (
        f'<div class="profile-avatar-fallback">'
        f'{escape(profile_initials(profile.get("full_name", "User")))}'
        f'</div>'
    )


def list_uploaded_documents():
    _ensure_profile_dirs()
    documents = []

    for category_dir in sorted(DOCUMENTS_DIR.iterdir()):
        if not category_dir.is_dir():
            continue

        for path in sorted(category_dir.iterdir()):
            if path.is_file():
                documents.append(
                    {
                        "path": path,
                        "category": category_dir.name,
                        "name": path.name,
                        "size": path.stat().st_size,
                        "modified": datetime.fromtimestamp(path.stat().st_mtime),
                    }
                )

    return sorted(
        documents,
        key=lambda item: item["modified"],
        reverse=True,
    )


def format_file_size(size):
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


USER_PROFILE = load_user_profile()


# ============================================================
# SAFE HTML RENDERING
# ============================================================

def render_html(content: str):
    """
    Prevent indented HTML inside multiline strings from being
    interpreted by Streamlit as Markdown code blocks.
    """
    cleaned = "\n".join(
        line.strip() for line in content.splitlines()
    )
    st.markdown(cleaned, unsafe_allow_html=True)



def _normalize_shap_features(raw_features, feature_names=None):
    """Return SHAP contributions as a {feature_name: value} mapping."""
    if raw_features is None:
        return {}

    if isinstance(raw_features, dict):
        normalized = {}
        for name, value in raw_features.items():
            try:
                normalized[str(name)] = float(value)
            except (TypeError, ValueError):
                continue
        return normalized

    try:
        values = list(raw_features)
    except TypeError:
        return {}

    if not values:
        return {}

    # Support structured dictionary list from inference service build_shap_features
    if isinstance(values[0], dict):
        normalized = {}
        for i, item in enumerate(values):
            if not isinstance(item, dict):
                continue
            name = (
                item.get("display_name")
                or item.get("feature")
                or (feature_names[i] if feature_names and i < len(feature_names) else f"Feature {i + 1}")
            )
            val = item.get("shap_value")
            if val is None:
                val = item.get("value")
            try:
                if val is not None:
                    normalized[str(name)] = float(val)
            except (TypeError, ValueError):
                continue
        return normalized

    if values and isinstance(values[0], (list, tuple, np.ndarray)):
        if len(values) == 1:
            values = list(values[0])

    names = list(feature_names or [])
    if len(names) < len(values):
        names.extend(
            f"Feature {i + 1}"
            for i in range(len(names), len(values))
        )

    normalized = {}
    for i, value in enumerate(values):
        try:
            normalized[
                names[i] if i < len(names) else f"Feature {i + 1}"
            ] = float(value)
        except (TypeError, ValueError):
            continue
    return normalized


# ============================================================
# LOGO
# ============================================================

def get_logo_base64():
    if LOGO_PATH and LOGO_PATH.exists():
        return base64.b64encode(
            LOGO_PATH.read_bytes()
        ).decode("utf-8")

    return None


LOGO_B64 = get_logo_base64()


# ============================================================
# DESIGN SYSTEM TOKENS & BACKWARD COMPATIBILITY
# ============================================================

# Primary 6-Color Palette Tokens
NAVY = DARK_PLUM
NAVY_DARK = "#36142B"
BLUE = ROSE_PINK
TEAL = SOFT_CORAL

BACKGROUND = WARM_IVORY
WHITE = "#FFFFFF"

TEXT = DARK_PLUM
MUTED = TEXT_MUTED
BORDER = MUTED_BORDER

HIGH = CLINICAL_CRITICAL
ORANGE = CLINICAL_WARNING
GREEN = CLINICAL_SUCCESS


# ============================================================
# CUSTOM CSS DESIGN SYSTEM
# ============================================================

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

:root {{
    --color-plum: {DARK_PLUM};
    --color-burgundy: {DEEP_BURGUNDY};
    --color-berry: {DUSTY_BERRY};
    --color-rose: {ROSE_PINK};
    --color-coral: {SOFT_CORAL};
    --color-peach: {WARM_PEACH};
    --color-ivory: {WARM_IVORY};
    --color-blush: {SOFT_BLUSH};
    --color-pale-rose: {PALE_ROSE};
    --color-border: {MUTED_BORDER};
    --color-text-main: {TEXT_MAIN};
    --color-text-muted: {TEXT_MUTED};
    --font-heading: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-body: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}}

html, body, [class*="css"] {{
    font-family: var(--font-body);
    color: var(--color-text-main);
}}

h1, h2, h3, h4, .brand-name, .page-title, .ui-card-title, .twin-title, .settings-title {{
    font-family: var(--font-heading) !important;
}}

.stApp {{
    background: {WARM_IVORY};
    background-image: radial-gradient(circle at 10% 10%, rgba(251, 149, 144, 0.04) 0%, transparent 40%),
                      radial-gradient(circle at 90% 90%, rgba(220, 88, 109, 0.03) 0%, transparent 40%);
}}

.block-container {{
    padding-top: 0 !important;
    padding-bottom: 3rem;
    max-width: 1560px;
}}

header[data-testid="stHeader"] {{
    display: none;
}}

/* =========================================================
   TOP HEADER
   ========================================================= */

.top-header {{
    min-height: 76px;
    background: linear-gradient(
        90deg,
        #36142B 0%,
        {DARK_PLUM} 60%,
        {DEEP_BURGUNDY} 100%
    );
    border-bottom: 1px solid rgba(234, 209, 212, 0.25);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 32px;
    margin-left: -1rem;
    margin-right: -1rem;
    color: white;
    box-shadow: 0 4px 20px rgba(54, 20, 43, 0.12);
}}

.brand {{
    display: flex;
    align-items: center;
    gap: 14px;
}}

.brand-text {{
    display: flex;
    flex-direction: column;
}}

.brand-name {{
    color: #FFFFFF;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 1.5px;
    line-height: 1.1;
}}

.brand-subtitle {{
    color: {WARM_PEACH};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.8px;
    margin-top: 3px;
    text-transform: uppercase;
    opacity: 0.95;
}}

.header-right {{
    display: flex;
    align-items: center;
    gap: 22px;
}}

.system-online-badge {{
    display: flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.18);
    padding: 6px 13px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    color: #FFF8F5;
}}

.system-status-dot {{
    width: 8px;
    height: 8px;
    background: #48BB78;
    border-radius: 50%;
    box-shadow: 0 0 8px #48BB78;
    animation: statusPulse 2s infinite ease-in-out;
}}

@keyframes statusPulse {{
    0% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.55; transform: scale(0.85); }}
    100% {{ opacity: 1; transform: scale(1); }}
}}

.profile-link {{
    display: flex;
    align-items: center;
    gap: 12px;
    color: white;
    text-decoration: none;
    padding: 5px 12px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.15);
    transition: all 200ms ease;
}}

.profile-link:hover {{
    background: rgba(255, 255, 255, 0.16);
    border-color: {WARM_PEACH};
}}

.doctor-name {{
    font-size: 13px;
    font-weight: 700;
    color: #FFFFFF;
}}

.doctor-role {{
    font-size: 11px;
    color: {WARM_PEACH};
    opacity: 0.9;
}}

.profile-avatar-image,
.profile-avatar-fallback {{
    width: 36px;
    height: 36px;
    border-radius: 50%;
    flex: 0 0 36px;
}}

.profile-avatar-image {{
    object-fit: cover;
    border: 1.5px solid {WARM_PEACH};
}}

.profile-avatar-fallback {{
    background: {PALE_ROSE};
    color: {DARK_PLUM};
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 800;
    border: 1.5px solid {WARM_PEACH};
}}

/* =========================================================
   SIDEBAR
   ========================================================= */

section[data-testid="stSidebar"] {{
    background: linear-gradient(
        180deg,
        {DARK_PLUM} 0%,
        #36142B 65%,
        #2A0E21 100%
    );
    border-right: 1px solid rgba(234, 209, 212, 0.15);
    position: relative !important;
    overflow: hidden !important;
}}

#renova-sidebar-dna-canvas {{
    position: absolute !important;
    top: 0 !important;
    left: 0 !important;
    width: 100% !important;
    height: 100% !important;
    z-index: 0 !important;
    pointer-events: none !important;
    opacity: 0.9 !important;
}}

section[data-testid="stSidebar"] > div {{
    position: relative !important;
    z-index: 1 !important;
    background: transparent !important;
    padding-top: 1.25rem;
}}

section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {{
    position: relative !important;
    z-index: 1 !important;
    background: transparent !important;
}}

iframe.renova-dna-bridge {{
    display: none !important;
    position: absolute !important;
    width: 0 !important;
    height: 0 !important;
    border: none !important;
}}

section[data-testid="stSidebar"] * {{
    color: #FFF8F5;
}}

.sidebar-brand {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 12px 18px;
    border-bottom: 1px solid rgba(234, 209, 212, 0.15);
    margin-bottom: 16px;
}}

.sidebar-brand-name {{
    font-family: var(--font-heading);
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #FFFFFF;
}}

.sidebar-section {{
    color: {WARM_PEACH};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    margin: 12px 0 8px 10px;
    opacity: 0.9;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] {{
    gap: 6px;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    display: flex !important;
    align-items: center !important;
    border-radius: 10px;
    padding: 10px 14px;
    transition: all 180ms ease;
    border: 1px solid transparent;
    cursor: pointer;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background: rgba(255, 187, 148, 0.12) !important;
    border-color: rgba(251, 149, 144, 0.25) !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient(
        90deg,
        rgba(220, 88, 109, 0.32),
        rgba(163, 55, 87, 0.20)
    ) !important;
    border-left: 3.5px solid {ROSE_PINK} !important;
    border-color: rgba(220, 88, 109, 0.4) !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18) !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 12px !important;
    margin: 0 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    color: rgba(255, 248, 245, 0.85) !important;
    transition: color 180ms ease !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover p {{
    color: #FFFFFF !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
    color: #FFFFFF !important;
    font-weight: 700 !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
    display: none;
}}

.renova-nav-icon-wrapper {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    min-width: 22px;
    transition: transform 180ms ease, opacity 180ms ease;
    opacity: 0.85;
}}

.renova-nav-svg {{
    width: 19px;
    height: 19px;
    vertical-align: middle;
    transition: stroke 180ms ease, transform 180ms ease;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover .renova-nav-icon-wrapper {{
    opacity: 1 !important;
    transform: scale(1.08);
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover .renova-nav-svg {{
    stroke: {WARM_PEACH} !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) .renova-nav-icon-wrapper {{
    opacity: 1 !important;
    transform: scale(1.08);
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) .renova-nav-svg {{
    stroke: #FFFFFF !important;
    filter: drop-shadow(0 1px 3px rgba(220, 88, 109, 0.5));
}}

.safety-box {{
    background: rgba(255, 248, 245, 0.07);
    border: 1px solid rgba(234, 209, 212, 0.22);
    border-radius: 12px;
    padding: 14px 16px;
    line-height: 1.55;
    font-size: 12px;
    color: #FFF8F5;
    margin-top: 24px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
}}

.safety-box-title {{
    display: flex;
    align-items: center;
    gap: 7px;
    color: {WARM_PEACH};
    font-weight: 700;
    font-size: 12px;
    margin-bottom: 6px;
    letter-spacing: 0.4px;
}}

.version {{
    color: rgba(255, 248, 245, 0.6);
    font-size: 11px;
    margin-top: 18px;
    padding-left: 6px;
    letter-spacing: 0.3px;
}}

/* =========================================================
   PAGE HEADER
   ========================================================= */

.page-header {{
    display: flex;
    align-items: center;
    gap: 16px;
    margin-top: 24px;
    margin-bottom: 22px;
}}

.page-header-icon {{
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: {PALE_ROSE};
    color: {DARK_PLUM};
    display: flex;
    align-items: center;
    justify-content: center;
    border: 1px solid {MUTED_BORDER};
    box-shadow: 0 2px 6px rgba(76, 29, 61, 0.05);
}}

.page-title {{
    font-size: 26px;
    font-weight: 800;
    color: {DARK_PLUM};
    line-height: 1.2;
    letter-spacing: -0.3px;
}}

.page-subtitle {{
    color: {TEXT_MUTED};
    font-size: 14px;
    margin-top: 3px;
    line-height: 1.45;
}}

/* =========================================================
   INTERACTIVE CARDS (PREMIUM HOVER ELEVATION)
   ========================================================= */

.ui-card,
.twin-card,
.scenario-card,
.resource-card,
.settings-card,
.document-card,
.profile-page-card,
div[data-testid="stMetric"] {{
    background: {WHITE};
    border: 1px solid {MUTED_BORDER};
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(76, 29, 61, 0.04);
    transition: transform 220ms ease,
                box-shadow 220ms ease,
                border-color 220ms ease,
                background-color 220ms ease;
}}

.ui-card:hover,
.twin-card:hover,
.scenario-card:hover,
.resource-card:hover,
.settings-card:hover,
.document-card:hover,
.profile-page-card:hover,
div[data-testid="stMetric"]:hover {{
    transform: translateY(-4px);
    box-shadow: 0 12px 28px rgba(76, 29, 61, 0.09);
    border-color: rgba(163, 55, 87, 0.35);
}}

.ui-card:focus-within,
.twin-card:focus-within,
.settings-card:focus-within {{
    border-color: {DUSTY_BERRY};
    outline: 2px solid rgba(220, 88, 109, 0.25);
}}

@media (prefers-reduced-motion: reduce) {{
    .ui-card,
    .twin-card,
    .scenario-card,
    .resource-card,
    .settings-card,
    .document-card,
    .profile-page-card,
    div[data-testid="stMetric"] {{
        transition: none !important;
        transform: none !important;
    }}
}}

.ui-card-title,
.twin-title,
.settings-title,
.resource-title,
.profile-page-title {{
    color: {DARK_PLUM};
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}}

.section-label {{
    color: {DARK_PLUM};
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.3px;
    text-transform: uppercase;
    margin-top: 14px;
    margin-bottom: 8px;
}}

/* =========================================================
   RISK CARD & GAUGE
   ========================================================= */

.risk-card {{
    background: {WHITE};
    border: 1px solid {MUTED_BORDER};
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 16px;
    box-shadow: 0 4px 16px rgba(76, 29, 61, 0.05);
    transition: transform 220ms ease, box-shadow 220ms ease, border-color 220ms ease;
}}

.risk-card:hover {{
    transform: translateY(-4px);
    box-shadow: 0 12px 28px rgba(76, 29, 61, 0.10);
    border-color: rgba(163, 55, 87, 0.35);
}}

.risk-content {{
    display: flex;
    align-items: center;
    gap: 24px;
}}

.risk-circle {{
    width: 148px;
    height: 148px;
    min-width: 148px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    box-shadow: 0 4px 14px rgba(76, 29, 61, 0.08);
}}

.risk-circle::after {{
    content: "";
    position: absolute;
    width: 114px;
    height: 114px;
    background: {WHITE};
    border-radius: 50%;
}}

.risk-circle-content {{
    position: relative;
    z-index: 2;
    text-align: center;
}}

.risk-number {{
    color: {DARK_PLUM};
    font-family: var(--font-heading);
    font-size: 30px;
    font-weight: 800;
    line-height: 1.1;
}}

.risk-word {{
    font-size: 12px;
    font-weight: 700;
    margin-top: 2px;
    letter-spacing: 0.3px;
}}

.risk-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 13px;
    margin-bottom: 8px;
    border: 1px solid transparent;
}}

.risk-description {{
    color: {TEXT_MUTED};
    font-size: 13px;
    line-height: 1.55;
}}

/* =========================================================
   FACTORS (SHAP BARS)
   ========================================================= */

.factor-row {{
    display: grid;
    grid-template-columns: 135px 1fr 45px;
    align-items: center;
    gap: 12px;
    margin: 10px 0;
}}

.factor-name {{
    font-size: 13px;
    color: {TEXT_MAIN};
    display: flex;
    align-items: center;
    gap: 6px;
    font-weight: 500;
}}

.factor-value {{
    font-size: 12px;
    font-family: var(--font-mono);
    color: {DARK_PLUM};
    text-align: right;
    font-weight: 600;
}}

.factor-bar {{
    height: 9px;
    background: {PALE_ROSE};
    border-radius: 20px;
    overflow: hidden;
}}

.factor-fill {{
    height: 100%;
    border-radius: 20px;
}}

/* =========================================================
   ACTIONS & INSIGHTS
   ========================================================= */

.action {{
    display: flex;
    gap: 12px;
    margin: 10px 0;
    font-size: 13px;
    line-height: 1.5;
    color: {TEXT_MAIN};
}}

.action-number {{
    flex-shrink: 0;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: {DARK_PLUM};
    color: #FFF8F5;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    font-weight: 700;
}}

.evidence {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 14px;
    border: 1px solid {MUTED_BORDER};
    border-radius: 10px;
    margin-bottom: 10px;
    background: {WHITE};
    transition: all 180ms ease;
}}

.evidence:hover {{
    border-color: {ROSE_PINK};
    background: {WARM_IVORY};
}}

.evidence-icon {{
    width: 32px;
    height: 32px;
    min-width: 32px;
    border-radius: 8px;
    background: {PALE_ROSE};
    display: flex;
    align-items: center;
    justify-content: center;
    color: {DARK_PLUM};
}}

.evidence-title {{
    color: {DARK_PLUM};
    font-size: 13px;
    font-weight: 600;
}}

.evidence-type {{
    color: {TEXT_MUTED};
    font-size: 11px;
    margin-top: 1px;
}}

.safety {{
    background: {SOFT_BLUSH};
    border: 1px solid {MUTED_BORDER};
    border-radius: 12px;
    padding: 16px;
    color: {TEXT_MAIN};
    font-size: 12.5px;
    line-height: 1.55;
    margin-top: 14px;
}}

.medical-warning {{
    background: #FFF8E8;
    border: 1px solid #F2D28B;
    color: #775B1A;
    border-radius: 10px;
    padding: 13px 15px;
    font-size: 12px;
    line-height: 1.55;
    margin-bottom: 16px;
}}

/* =========================================================
   FORM CONTROLS & STREAMLIT OVERRIDES
   ========================================================= */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {{
    border-radius: 10px !important;
    border: 1px solid {MUTED_BORDER} !important;
    background-color: {WHITE} !important;
    color: {TEXT_MAIN} !important;
    font-family: var(--font-body) !important;
    transition: border-color 200ms ease, box-shadow 200ms ease !important;
}}

.stTextInput input:focus,
.stNumberInput input:focus,
.stSelectbox div[data-baseweb="select"]:focus-within {{
    border-color: {ROSE_PINK} !important;
    box-shadow: 0 0 0 3px rgba(220, 88, 109, 0.18) !important;
}}

.stButton > button {{
    border-radius: 10px !important;
    min-height: 42px !important;
    font-family: var(--font-body) !important;
    font-weight: 600 !important;
    letter-spacing: 0.2px !important;
    transition: all 180ms ease !important;
}}

.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, {DARK_PLUM} 0%, {DEEP_BURGUNDY} 100%) !important;
    border: 1px solid {DARK_PLUM} !important;
    color: #FFF8F5 !important;
    box-shadow: 0 3px 10px rgba(76, 29, 61, 0.18) !important;
}}

.stButton > button[kind="primary"]:hover {{
    background: linear-gradient(135deg, {DEEP_BURGUNDY} 0%, {DUSTY_BERRY} 100%) !important;
    border-color: {DEEP_BURGUNDY} !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 18px rgba(76, 29, 61, 0.26) !important;
}}

.stButton > button[kind="secondary"] {{
    background: {WHITE} !important;
    border: 1px solid {MUTED_BORDER} !important;
    color: {DARK_PLUM} !important;
}}

.stButton > button[kind="secondary"]:hover {{
    border-color: {ROSE_PINK} !important;
    color: {ROSE_PINK} !important;
    background: {SOFT_BLUSH} !important;
}}

div[data-testid="stMetric"] {{
    padding: 16px 18px !important;
}}

div[data-testid="stMetricLabel"] p {{
    color: {TEXT_MUTED} !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}}

div[data-testid="stMetricValue"] {{
    color: {DARK_PLUM} !important;
    font-family: var(--font-heading) !important;
    font-weight: 800 !important;
}}

/* =========================================================
   RESPONSIVE LAYOUT
   ========================================================= */

@media (max-width: 1000px) {{
    .header-right {{
        display: none;
    }}
    .risk-content {{
        flex-direction: column;
        align-items: flex-start;
    }}
}}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# TOP HEADER
# ============================================================

render_html(
    f"""
    <div class="top-header">
        <div class="brand">
            {get_renova_logo_svg(46)}
            <div class="brand-text">
                <div class="brand-name">
                    RENOVA
                </div>
                <div class="brand-subtitle">
                    INTELLIGENT KIDNEY CARE
                </div>
            </div>
        </div>

        <div class="header-right">
            <div class="system-online-badge">
                <span class="system-status-dot"></span>
                <span>Decision Support Active</span>
            </div>

            <a class="profile-link" href="?profile=1" title="Open patient/clinician profile">
                {get_profile_avatar_html(USER_PROFILE)}
                <div>
                    <div class="doctor-name">
                        {escape(str(USER_PROFILE.get("full_name", "Clinical Profile")))}
                    </div>
                    <div class="doctor-role">
                        Profile & Documents
                    </div>
                </div>
            </a>
        </div>
    </div>
    """
)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    components.html(
        """
        <!DOCTYPE html>
        <html>
        <head><style>body { margin:0; padding:0; overflow:hidden; }</style></head>
        <body>
        <script>
        (function() {
            try {
                if (window.frameElement) {
                    window.frameElement.className = 'renova-dna-bridge';
                    window.frameElement.style.cssText = 'display:none!important;position:absolute!important;width:0!important;height:0!important;border:none!important;';
                    if (window.frameElement.parentElement) {
                        window.frameElement.parentElement.style.cssText = 'display:none!important;height:0!important;margin:0!important;padding:0!important;';
                    }
                }
            } catch (e) {}

            function initDna() {
                const doc = window.parent ? window.parent.document : document;
                const sidebar = doc.querySelector('section[data-testid="stSidebar"]');
                if (!sidebar) {
                    setTimeout(initDna, 80);
                    return;
                }

                sidebar.style.position = 'relative';
                sidebar.style.overflow = 'hidden';

                const content = sidebar.querySelector('div');
                if (content) {
                    content.style.position = 'relative';
                    content.style.zIndex = '1';
                    content.style.background = 'transparent';
                }

                let canvas = doc.getElementById('renova-sidebar-dna-canvas');
                if (!canvas) {
                    canvas = doc.createElement('canvas');
                    canvas.id = 'renova-sidebar-dna-canvas';
                    canvas.style.cssText = 'position:absolute!important;top:0!important;left:0!important;width:100%!important;height:100%!important;z-index:0!important;pointer-events:none!important;opacity:0.9!important;';
                    sidebar.insertBefore(canvas, sidebar.firstChild);
                }

                if (window.parent.__renovaDnaAnimId) {
                    cancelAnimationFrame(window.parent.__renovaDnaAnimId);
                }

                const ctx = canvas.getContext('2d');
                let width = 0, height = 0;
                const dpr = window.devicePixelRatio || 1;

                function resize() {
                    width = sidebar.clientWidth || sidebar.offsetWidth || 300;
                    height = sidebar.clientHeight || sidebar.offsetHeight || 800;
                    canvas.width = Math.floor(width * dpr);
                    canvas.height = Math.floor(height * dpr);
                    canvas.style.width = width + 'px';
                    canvas.style.height = height + 'px';
                    ctx.setTransform(1, 0, 0, 1, 0, 0);
                    ctx.scale(dpr, dpr);
                }

                resize();

                if (!window.parent.__renovaDnaResizeObserver) {
                    window.parent.__renovaDnaResizeObserver = new ResizeObserver(() => resize());
                    window.parent.__renovaDnaResizeObserver.observe(sidebar);
                }

                if (!window.parent.__renovaDnaMouse) {
                    window.parent.__renovaDnaMouse = { x: 0, y: 0, targetX: 0, targetY: 0 };
                    doc.addEventListener('mousemove', (e) => {
                        const rect = sidebar.getBoundingClientRect();
                        if (e.clientX >= rect.left && e.clientX <= rect.right &&
                            e.clientY >= rect.top && e.clientY <= rect.bottom) {
                            window.parent.__renovaDnaMouse.targetX = ((e.clientX - rect.left) / rect.width - 0.5);
                            window.parent.__renovaDnaMouse.targetY = ((e.clientY - rect.top) / rect.height - 0.5);
                        } else {
                            window.parent.__renovaDnaMouse.targetX = 0;
                            window.parent.__renovaDnaMouse.targetY = 0;
                        }
                    });
                }

                const mouse = window.parent.__renovaDnaMouse;

                const strands = [
                    { xPct: 0.28, tilt: -0.16, radius: 34, wavelength: 140, speed: 0.016, phase: 0, colorNode: 'rgba(251, 149, 144, ', colorRung: 'rgba(220, 88, 109, ' },
                    { xPct: 0.74, tilt: 0.14, radius: 30, wavelength: 130, speed: -0.014, phase: Math.PI * 0.6, colorNode: 'rgba(255, 187, 148, ', colorRung: 'rgba(238, 100, 135, ' },
                    { xPct: 0.52, tilt: -0.07, radius: 26, wavelength: 155, speed: 0.011, phase: Math.PI * 1.3, colorNode: 'rgba(220, 130, 150, ', colorRung: 'rgba(251, 149, 144, ' }
                ];

                let time = 0;

                function render() {
                    ctx.clearRect(0, 0, width, height);

                    mouse.x += (mouse.targetX - mouse.x) * 0.06;
                    mouse.y += (mouse.targetY - mouse.y) * 0.06;

                    time += 1;
                    const driftY = Math.sin(time * 0.02) * 14;

                    strands.forEach((strand) => {
                        strand.phase += strand.speed;
                        const centerX = width * strand.xPct + mouse.x * 24;
                        const centerY = height * 0.5 + mouse.y * 18;
                        const stepSpacing = 13;
                        const steps = Math.ceil((height + 140) / stepSpacing);
                        const startY = -70 + (driftY % stepSpacing);

                        const nodesA = [];
                        const nodesB = [];

                        for (let i = 0; i <= steps; i++) {
                            const rawY = startY + i * stepSpacing;
                            const theta = (rawY / strand.wavelength) * Math.PI * 2 + strand.phase;

                            const x3d = strand.radius * Math.cos(theta);
                            const z3d = strand.radius * Math.sin(theta);

                            const rotX = x3d * Math.cos(strand.tilt) - (rawY - height * 0.5) * Math.sin(strand.tilt);
                            const rotY = x3d * Math.sin(strand.tilt) + (rawY - height * 0.5) * Math.cos(strand.tilt);

                            const finalX = centerX + rotX;
                            const finalY = centerY + rotY;

                            const normZ = (z3d + strand.radius) / (2 * strand.radius);
                            const scale = 0.65 + normZ * 0.6;
                            const alpha = 0.10 + normZ * 0.35;

                            nodesA.push({ x: finalX, y: finalY, z: z3d, scale, alpha });

                            const x3dB = -x3d;
                            const z3dB = -z3d;
                            const rotXB = x3dB * Math.cos(strand.tilt) - (rawY - height * 0.5) * Math.sin(strand.tilt);
                            const rotYB = x3dB * Math.sin(strand.tilt) + (rawY - height * 0.5) * Math.cos(strand.tilt);
                            const normZB = (z3dB + strand.radius) / (2 * strand.radius);

                            nodesB.push({
                                x: centerX + rotXB,
                                y: centerY + rotYB,
                                z: z3dB,
                                scale: 0.65 + normZB * 0.6,
                                alpha: 0.10 + normZB * 0.35
                            });
                        }

                        for (let i = 0; i < nodesA.length; i += 2) {
                            const nA = nodesA[i];
                            const nB = nodesB[i];
                            const avgAlpha = (nA.alpha + nB.alpha) * 0.5;

                            ctx.beginPath();
                            ctx.moveTo(nA.x, nA.y);
                            ctx.lineTo(nB.x, nB.y);
                            ctx.strokeStyle = strand.colorRung + avgAlpha.toFixed(3) + ')';
                            ctx.lineWidth = 1.4 * ((nA.scale + nB.scale) * 0.5);
                            ctx.stroke();
                        }

                        ctx.beginPath();
                        for (let i = 0; i < nodesA.length; i++) {
                            if (i === 0) ctx.moveTo(nodesA[i].x, nodesA[i].y);
                            else ctx.lineTo(nodesA[i].x, nodesA[i].y);
                        }
                        ctx.strokeStyle = strand.colorRung + '0.18)';
                        ctx.lineWidth = 1.6;
                        ctx.stroke();

                        ctx.beginPath();
                        for (let i = 0; i < nodesB.length; i++) {
                            if (i === 0) ctx.moveTo(nodesB[i].x, nodesB[i].y);
                            else ctx.lineTo(nodesB[i].x, nodesB[i].y);
                        }
                        ctx.strokeStyle = strand.colorRung + '0.18)';
                        ctx.lineWidth = 1.6;
                        ctx.stroke();

                        const allNodes = [];
                        nodesA.forEach(n => allNodes.push({ ...n, color: strand.colorNode }));
                        nodesB.forEach(n => allNodes.push({ ...n, color: strand.colorNode }));
                        allNodes.sort((a, b) => a.z - b.z);

                        allNodes.forEach(n => {
                            const r = 3.4 * n.scale;
                            ctx.beginPath();
                            ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
                            ctx.fillStyle = n.color + n.alpha.toFixed(3) + ')';
                            ctx.fill();

                            if (n.z > 0) {
                                ctx.beginPath();
                                ctx.arc(n.x, n.y, r * 2.2, 0, Math.PI * 2);
                                ctx.fillStyle = n.color + (n.alpha * 0.4).toFixed(3) + ')';
                                ctx.fill();
                            }
                        });
                    });

                    window.parent.__renovaDnaAnimId = requestAnimationFrame(render);
                }

                window.parent.__renovaDnaAnimId = requestAnimationFrame(render);
            }

            function initSidebarNavIcons() {
                const doc = window.parent ? window.parent.document : document;
                const labels = doc.querySelectorAll('section[data-testid="stSidebar"] div[role="radiogroup"] label');
                if (!labels || labels.length === 0) return;

                const navIcons = {
                    'Overview': '<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="renova-nav-svg"><path d="M12 3 2 10.5v10a1 1 0 0 0 1 1h5.5v-7h7v7H21a1 1 0 0 0 1-1v-10z"/></svg>',
                    'Risk Prediction': '<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="renova-nav-svg"><path d="M2 3v18h19"/><path d="M5.5 13.5 10 9l4 4 6-6"/><polyline points="15 7 20 7 20 12"/></svg>',
                    'Patient History': '<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="renova-nav-svg"><polygon points="2 5 8 3 15 5 21 3 21 19 15 21 8 19 2 21"/><line x1="8" y1="3" x2="8" y2="19"/><line x1="15" y1="5" x2="15" y2="21"/></svg>',
                    'Digital Twin': '<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="renova-nav-svg"><path d="M6.5 3.5 C3.5 3.5 2 7 2 10.5 C2 15 3.8 18 6.5 18 C8.2 18 9.2 15.5 8.3 11 C7.8 8.8 8 6.5 6.5 3.5 Z"/><path d="M16.5 3.5 C19.5 3.5 21 7 21 10.5 C21 15 19.2 18 16.5 18 C14.8 18 13.8 15.5 14.7 11 C15.2 8.8 15 6.5 16.5 3.5 Z"/></svg>',
                    'Clinical Evidence': '<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="renova-nav-svg"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1-2.5-2.5Z"/><path d="M6 6h10"/><path d="M6 10h10"/><path d="M6 14h6"/></svg>',
                    'Settings': '<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="renova-nav-svg"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1Z"/></svg>'
                };

                labels.forEach(label => {
                    const p = label.querySelector('p');
                    if (!p) return;
                    const text = p.textContent ? p.textContent.trim() : '';
                    if (navIcons[text]) {
                        label.setAttribute('data-nav', text);
                        if (!p.querySelector('.renova-nav-svg')) {
                            const wrapper = doc.createElement('span');
                            wrapper.className = 'renova-nav-icon-wrapper';
                            wrapper.innerHTML = navIcons[text];
                            p.insertBefore(wrapper, p.firstChild);
                        }
                    }
                });
            }

            if (document.readyState === 'complete' || document.readyState === 'interactive') {
                initDna();
                initSidebarNavIcons();
            } else {
                document.addEventListener('DOMContentLoaded', () => {
                    initDna();
                    initSidebarNavIcons();
                });
            }

            if (!window.parent.__renovaNavIconInterval) {
                window.parent.__renovaNavIconInterval = setInterval(initSidebarNavIcons, 200);
            }
        })();
        </script>
        </body>
        </html>
        """,
        height=0,
        width=0,
    )

    render_html(
        f"""
        <div class="sidebar-brand">
            {get_renova_logo_svg(36)}
            <div>
                <div class="sidebar-brand-name">RENOVA</div>
                <div style="font-size:10px; color:{WARM_PEACH}; letter-spacing:1px; text-transform:uppercase;">
                    Clinical Digital Twin
                </div>
            </div>
        </div>
        """
    )

    st.markdown(
        '<div class="sidebar-section">Navigation</div>',
        unsafe_allow_html=True,
    )

    NAV_PAGES = [
        "Overview",
        "Risk Prediction",
        "Patient History",
        "Digital Twin",
        "Clinical Evidence",
        "Settings",
    ]

    page = st.radio(
        "Navigation",
        NAV_PAGES,
        label_visibility="collapsed",
    )

    render_html(
        f"""
        <div class="safety-box">
            <div class="safety-box-title">
                {render_icon("safety", 15, WARM_PEACH)}
                <span>Clinical Guardrail</span>
            </div>
            AI predictions are decision-support outputs and require licensed clinician validation.
        </div>
        """
    )

    render_html(
        """
        <div class="version">
            Research Prototype · Version 2.4
        </div>
        """
    )


PROFILE_QUERY_PARAMS = st.experimental_get_query_params()
PROFILE_PAGE_OPEN = PROFILE_QUERY_PARAMS.get("profile", [""])[0] == "1"


# ============================================================
# PAGE HEADER HELPER
# ============================================================

def page_header(title: str, subtitle: str, icon: str = "prediction"):
    if "<svg" in str(icon):
        icon_html = icon
    else:
        icon_html = render_icon(str(icon), size=22, color=DARK_PLUM)

    render_html(
        f"""
        <div class="page-header">
            <div class="page-header-icon">
                {icon_html}
            </div>
            <div>
                <div class="page-title">{title}</div>
                <div class="page-subtitle">{subtitle}</div>
            </div>
        </div>
        """
    )


# ============================================================
# MODEL PREDICTION
# ============================================================

# Risk category, binary prediction and classification threshold are
# supplied by services.inference_service. The UI does not create a
# second set of thresholds, so the dashboard stays consistent with
# the trained patient-level model.

# ============================================================
# LONGITUDINAL PATIENT DATA HELPERS
# ============================================================

# ============================================================
# LONGITUDINAL PATIENT DATA HELPERS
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


def _find_project_root():
    """Find the project root containing data/mimic/processed/."""
    for candidate in [APP_DIR, *APP_DIR.parents]:
        processed_dir = candidate / "data" / "mimic" / "processed"
        if processed_dir.is_dir():
            return candidate
    return APP_DIR


PROJECT_ROOT = _find_project_root()

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "mimic"
    / "processed"
)


LONGITUDINAL_CANDIDATES = [
    DATA_DIR / "ckd_labeled_longitudinal.csv",
    DATA_DIR / "ckd_longitudinal.csv",
    DATA_DIR / "ckd_model_dataset_grouped.csv",
]


FEATURE_ALIASES = {
    "Bp": [
        "Bp",
        "bp",
        "blood_pressure",
        "systolic_bp",
        "sbp",
    ],

    "Sg": [
        "Sg",
        "sg",
        "specific_gravity",
    ],

    "Al": [
        "Al",
        "al",
        "albumin",
    ],

    "Su": [
        "Su",
        "su",
        "sugar",
        "urine_sugar",
    ],

    "Rbc": [
        "Rbc",
        "rbc",
        "urine_rbc",
        "urine_red_blood_cells",
    ],

    "Bu": [
        "Bu",
        "bu",
        "bun",
        "blood_urea",
        "blood_urea_nitrogen",
        "urea",
    ],

    "Sc": [
        "Sc",
        "sc",
        "creatinine",
        "serum_creatinine",
    ],

    "Sod": [
        "Sod",
        "sod",
        "sodium",
        "na",
    ],

    "Pot": [
        "Pot",
        "pot",
        "potassium",
        "k",
    ],

    "Hemo": [
        "Hemo",
        "hemo",
        "hemoglobin",
        "hb",
    ],

    "Wbcc": [
        "Wbcc",
        "wbcc",
        "wbc",
        "wbc_count",
        "white_blood_cell_count",
    ],

    "Rbcc": [
        "Rbcc",
        "rbcc",
        "rbc_count",
        "red_blood_cell_count",
    ],

    "Htn": [
        "Htn",
        "htn",
        "hypertension",
    ],
}


# ============================================================
# FIND LONGITUDINAL DATASET
# ============================================================

def _find_existing_longitudinal_path():

    for path in LONGITUDINAL_CANDIDATES:

        if path.exists() and path.is_file():
            return path

    return None


# ============================================================
# LONGITUDINAL DATA - MEMORY SAFE LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def _read_csv_header(path_string, modified_time):
    """Read only the CSV header. No patient rows are loaded."""
    return pd.read_csv(
        path_string,
        nrows=0,
    )


@st.cache_data(show_spinner=False)
def _scan_patient_ids(path_string, modified_time, subject_column):
    """Scan only the patient-ID column in chunks."""
    patient_ids = set()
    row_count = 0

    for chunk in pd.read_csv(
        path_string,
        usecols=[subject_column],
        chunksize=100_000,
        low_memory=False,
    ):
        row_count += len(chunk)

        values = (
            chunk[subject_column]
            .dropna()
            .astype(str)
            .str.strip()
        )

        values = values[
            values.ne("") & values.str.lower().ne("nan")
        ]

        patient_ids.update(values.tolist())

    return sorted(patient_ids), row_count


@st.cache_data(show_spinner=False)
def _load_patient_rows(
    path_string,
    modified_time,
    subject_column,
    patient_id,
    usecols,
):
    """Load only rows belonging to one patient, in CSV chunks."""
    frames = []

    target = str(patient_id).strip()

    def normalize_series(series):
        values = series.astype(str).str.strip()

        numeric = pd.to_numeric(
            values,
            errors="coerce",
        )

        integer_mask = (
            numeric.notna()
            & np.isclose(
                numeric.fillna(0),
                np.floor(numeric.fillna(0)),
            )
        )

        values = values.copy()
        values.loc[integer_mask] = (
            numeric.loc[integer_mask]
            .astype("int64")
            .astype(str)
        )

        return values

    target_normalized = target
    try:
        target_numeric = float(target)
        if target_numeric.is_integer():
            target_normalized = str(int(target_numeric))
    except (ValueError, TypeError):
        pass

    for chunk in pd.read_csv(
        path_string,
        usecols=usecols,
        chunksize=100_000,
        low_memory=False,
    ):
        normalized = normalize_series(
            chunk[subject_column]
        )

        mask = normalized.eq(target_normalized)

        if mask.any():
            frames.append(chunk.loc[mask].copy())

    if not frames:
        return pd.DataFrame(columns=usecols)

    patient_df = pd.concat(
        frames,
        ignore_index=True,
    )

    patient_df.columns = [
        str(column).strip()
        for column in patient_df.columns
    ]

    return patient_df


def _longitudinal_metadata():
    """Return lightweight metadata without loading the full dataset."""
    path = _find_existing_longitudinal_path()

    if path is None:
        return {
            "path": None,
            "columns": [],
            "subject_column": None,
            "patient_ids": [],
            "row_count": 0,
        }

    try:
        modified_time = path.stat().st_mtime
        header = _read_csv_header(
            str(path),
            modified_time,
        )

        header.columns = [
            str(column).strip()
            for column in header.columns
        ]

        subject_column = _find_column(
            header,
            [
                "subject_id",
                "patient_id",
                "patientid",
                "subject",
                "id",
            ],
        )

        if subject_column is None:
            return {
                "path": path,
                "columns": header.columns.tolist(),
                "subject_column": None,
                "patient_ids": [],
                "row_count": 0,
            }

        patient_ids, row_count = _scan_patient_ids(
            str(path),
            modified_time,
            subject_column,
        )

        return {
            "path": path,
            "columns": header.columns.tolist(),
            "subject_column": subject_column,
            "patient_ids": patient_ids,
            "row_count": row_count,
        }

    except Exception as exc:
        st.error(
            f"Unable to inspect longitudinal patient data: {exc}"
        )
        return {
            "path": path,
            "columns": [],
            "subject_column": None,
            "patient_ids": [],
            "row_count": 0,
        }


def _patient_required_columns(all_columns, subject_column):
    """Select only columns required for Patient History."""
    required = {subject_column}

    for aliases in FEATURE_ALIASES.values():
        for alias in aliases:
            for column in all_columns:
                if str(column).strip().lower() == alias.lower():
                    required.add(column)
                    break

    for candidate in [
        "charttime",
        "event_time",
        "timestamp",
        "datetime",
        "date",
        "measurement_date",
        "admittime",
        "time",
        "recorded_at",
    ]:
        for column in all_columns:
            if str(column).strip().lower() == candidate.lower():
                required.add(column)
                break

    return [
        column
        for column in all_columns
        if column in required
    ]


def load_longitudinal_data():
    """Compatibility wrapper returning lightweight metadata only.

    The previous implementation loaded the complete multi-million-row CSV
    into RAM. Renova now keeps the full dataset on disk and loads patient
    records only when a patient is selected.
    """
    metadata = _longitudinal_metadata()

    path = metadata["path"]

    if path is None:
        return pd.DataFrame(), None

    # Return a tiny dataframe containing only the patient IDs.
    # This keeps existing Home/Resources code compatible without loading
    # millions of clinical observations into memory.
    subject_column = metadata["subject_column"]
    patient_ids = metadata["patient_ids"]

    if subject_column is None:
        return pd.DataFrame(columns=metadata["columns"]), path

    lightweight_df = pd.DataFrame({
        subject_column: patient_ids
    })

    return lightweight_df, path


def load_patient_longitudinal_data(patient_id):
    """Load only one patient's clinical rows from the large CSV."""
    metadata = _longitudinal_metadata()

    path = metadata["path"]
    subject_column = metadata["subject_column"]

    if path is None or subject_column is None:
        return pd.DataFrame(), None

    if not patient_id:
        return pd.DataFrame(), path

    try:
        modified_time = path.stat().st_mtime
        usecols = _patient_required_columns(
            metadata["columns"],
            subject_column,
        )

        patient_df = _load_patient_rows(
            str(path),
            modified_time,
            subject_column,
            str(patient_id),
            tuple(usecols),
        )

        return patient_df, path

    except Exception as exc:
        st.error(
            f"Unable to load records for patient '{patient_id}': {exc}"
        )
        return pd.DataFrame(), path

# ============================================================
# FIND COLUMN
# ============================================================

def _find_column(
    df,
    candidates,
):

    lower_map = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lower_map:

            return lower_map[
                candidate.lower()
            ]

    return None


# ============================================================
# FIND PATIENT ID COLUMN
# ============================================================

def _subject_column(df):

    return _find_column(
        df,
        [
            "subject_id",
            "patient_id",
            "patientid",
            "subject",
            "id",
        ],
    )


# ============================================================
# FIND DATE / TIME COLUMN
# ============================================================

def _time_column(df):

    return _find_column(
        df,
        [
            "charttime",
            "event_time",
            "timestamp",
            "datetime",
            "date",
            "measurement_date",
            "admittime",
            "time",
            "recorded_at",
        ],
    )


# ============================================================
# GET PATIENT OPTIONS
# ============================================================

def _patient_options(df):

    subject_column = _subject_column(df)

    if subject_column is None:

        return []

    values = (
        df[subject_column]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .tolist()
    )

    # Remove accidental string representations such as "nan"
    # and keep patient IDs stable for the selectbox.
    values = [
        value
        for value in values
        if value and value.lower() != "nan"
    ]

    return sorted(
        values,
        key=lambda value: (
            not value.isdigit(),
            int(value)
            if value.isdigit()
            else value.lower(),
        ),
    )


# ============================================================
# STANDARDIZE MODEL FEATURES
# ============================================================

def _standardize_feature_frame(df):

    output = pd.DataFrame(
        index=df.index
    )

    for feature, aliases in FEATURE_ALIASES.items():

        column = _find_column(
            df,
            aliases,
        )

        if column is not None:

            output[feature] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        else:

            output[feature] = np.nan

    return output


# ============================================================
# BUILD PATIENT TRAJECTORY
# ============================================================

def build_patient_trajectory(
    df,
    patient_id,
):

    if df.empty:

        return pd.DataFrame(), None

    # --------------------------------------------------------
    # FIND PATIENT ID COLUMN
    # --------------------------------------------------------

    subject_column = _subject_column(df)

    if subject_column is None:

        return pd.DataFrame(), None

    # --------------------------------------------------------
    # FILTER PATIENT
    # --------------------------------------------------------

    def normalize_patient_id(value):

        if pd.isna(value):
            return ""

        value = str(value).strip()

        # Treat 10001, 10001.0 and 10001.00 as the same ID.
        try:
            numeric_value = float(value)

            if numeric_value.is_integer():
                return str(int(numeric_value))

        except (ValueError, TypeError):
            pass

        return value


    target_patient_id = normalize_patient_id(
        patient_id
    )

    patient_df = df[
        df[subject_column].apply(normalize_patient_id)
        == target_patient_id
    ].copy()

    if patient_df.empty:

        return pd.DataFrame(), None

    # --------------------------------------------------------
    # FIND TIME COLUMN
    # --------------------------------------------------------

    time_column = _time_column(
        patient_df
    )

    if time_column is not None:

        patient_df["_twin_time"] = pd.to_datetime(
            patient_df[time_column],
            errors="coerce",
        )

    else:

        patient_df["_twin_time"] = np.arange(
            len(patient_df)
        )

    # --------------------------------------------------------
    # SORT CHRONOLOGICALLY
    # --------------------------------------------------------

    if (
        time_column is not None
        and patient_df["_twin_time"].notna().any()
    ):

        patient_df = patient_df.sort_values(
            "_twin_time",
            na_position="last",
        )

    patient_df = patient_df.reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # STANDARDIZE MODEL FEATURES
    # --------------------------------------------------------

    features = _standardize_feature_frame(
        patient_df
    )

    # --------------------------------------------------------
    # KEEP ALL PATIENT OBSERVATIONS
    #
    # We do NOT remove rows with missing model features.
    # They are still valid clinical history.
    # --------------------------------------------------------

    trajectory = pd.concat(
        [
            patient_df[
                ["_twin_time"]
            ].reset_index(drop=True),

            features.reset_index(drop=True),
        ],
        axis=1,
    )

    # --------------------------------------------------------
    # FRIENDLY CLINICAL COLUMNS
    # --------------------------------------------------------

    trajectory["Creatinine"] = trajectory[
        "Sc"
    ]

    trajectory["BUN"] = trajectory[
        "Bu"
    ]

    trajectory["Hemoglobin"] = trajectory[
        "Hemo"
    ]

    trajectory["Blood_Pressure"] = trajectory[
        "Bp"
    ]

    # --------------------------------------------------------
    # CALCULATE HISTORICAL CKD RISK
    #
    # Try to score every observation that contains at least one
    # usable model feature. Missing values are passed as NaN so the
    # trained preprocessing pipeline can handle them if it supports
    # imputation. We no longer discard an observation simply because
    # one historical measurement is missing.
    # --------------------------------------------------------

    risk_values = []

    risk_attempts = 0
    risk_successes = 0
    risk_failures = 0
    partially_missing = 0
    completely_missing = 0
    first_prediction_error = None

    model_feature_to_input = {
        "Bp": "bp",
        "Sg": "sg",
        "Al": "al",
        "Su": "su",
        "Rbc": "rbc",
        "Bu": "bu",
        "Sc": "sc",
        "Sod": "sod",
        "Pot": "pot",
        "Hemo": "hemo",
        "Wbcc": "wbcc",
        "Rbcc": "rbcc",
        "Htn": "htn",
    }

    for _, row in trajectory.iterrows():

        values = {}
        available_count = 0

        for feature in MODEL_FEATURES:

            value = row.get(
                feature,
                np.nan,
            )

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                numeric_value = np.nan

            if pd.notna(numeric_value):
                available_count += 1

            values[
                model_feature_to_input[feature]
            ] = numeric_value

        if available_count == 0:

            completely_missing += 1
            risk_values.append(np.nan)
            continue

        if available_count < len(MODEL_FEATURES):
            partially_missing += 1

        risk_attempts += 1

        try:

            result = predict_patient(values)

            risk_score = float(
                result["risk_score"]
            )

            if not np.isfinite(risk_score):
                raise ValueError(
                    "Model returned a non-finite risk score."
                )

            # risk_score may be:
            # 0.0 - 1.0 probability
            # OR already 0 - 100 percentage

            if 0.0 <= risk_score <= 1.0:

                risk_score *= 100.0

            risk_score = min(
                max(risk_score, 0.0),
                100.0,
            )

            risk_values.append(risk_score)
            risk_successes += 1

        except Exception as exc:

            risk_values.append(np.nan)
            risk_failures += 1

            if first_prediction_error is None:
                first_prediction_error = (
                    f"{type(exc).__name__}: {exc}"
                )

    # --------------------------------------------------------
    # ADD RISK COLUMN
    # --------------------------------------------------------


    trajectory[
        "CKD_Risk_Percentage"
    ] = risk_values

    trajectory.attrs["risk_diagnostics"] = {
        "total_observations": len(trajectory),
        "risk_attempts": risk_attempts,
        "risk_successes": risk_successes,
        "risk_failures": risk_failures,
        "partially_missing": partially_missing,
        "completely_missing": completely_missing,
        "first_prediction_error": first_prediction_error,
    }

    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    return (
        trajectory,
        time_column,
    )


# ============================================================
# eGFR CALCULATION (2021 CKD-EPI)
# ============================================================

def calculate_egfr(scr: float, age: int = 55, gender: str = "Male") -> tuple[float, str]:
    """Calculate eGFR using 2021 CKD-EPI Creatinine equation (without race)."""
    if scr is None or scr <= 0:
        return 90.0, "Stage 1 (Normal / Preserved)"
    is_female = str(gender).strip().lower() == "female"
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    gender_mult = 1.012 if is_female else 1.0
    scr_ratio = float(scr) / kappa
    min_ratio = min(scr_ratio, 1.0)
    max_ratio = max(scr_ratio, 1.0)
    egfr = 142.0 * (min_ratio ** alpha) * (max_ratio ** (-1.200)) * (0.9938 ** float(age)) * gender_mult
    egfr = round(float(egfr), 1)
    if egfr >= 90:
        stage = "Stage 1 (Normal / Preserved)"
    elif egfr >= 60:
        stage = "Stage 2 (Mild Decrease)"
    elif egfr >= 45:
        stage = "Stage 3a (Mild-Mod Decrease)"
    elif egfr >= 30:
        stage = "Stage 3b (Mod-Severe Decrease)"
    elif egfr >= 15:
        stage = "Stage 4 (Severe Decrease)"
    else:
        stage = "Stage 5 (Kidney Failure)"
    return egfr, stage


# ============================================================
# CACHED LONGITUDINAL TRAJECTORY WITH FORWARD FILL
# ============================================================

@st.cache_data(show_spinner=False)
def get_scored_patient_trajectory(selected_pid: str):
    raw_df, p_path = load_patient_longitudinal_data(selected_pid)
    if raw_df.empty:
        return pd.DataFrame(), None

    sub_col = _subject_column(raw_df)
    if sub_col is None:
        return pd.DataFrame(), None

    def norm_id(v):
        if pd.isna(v):
            return ""
        try:
            nv = float(v)
            if nv.is_integer():
                return str(int(nv))
        except (ValueError, TypeError):
            pass
        return str(v).strip()

    target_id = norm_id(selected_pid)
    pdf = raw_df[raw_df[sub_col].apply(norm_id) == target_id].copy()
    if pdf.empty:
        return pd.DataFrame(), None

    t_col = _time_column(pdf)
    if t_col is not None:
        pdf["_twin_time"] = pd.to_datetime(pdf[t_col], errors="coerce")
        pdf = pdf.sort_values("_twin_time", na_position="last").reset_index(drop=True)
    else:
        pdf["_twin_time"] = pd.date_range(end=pd.Timestamp.today(), periods=len(pdf), freq="30D")

    features = _standardize_feature_frame(pdf)
    traj = pd.concat([pdf[["_twin_time"]].reset_index(drop=True), features.reset_index(drop=True)], axis=1)

    traj["Creatinine"] = traj["Sc"]
    traj["BUN"] = traj["Bu"]
    traj["Hemoglobin"] = traj["Hemo"]
    traj["Blood_Pressure"] = traj["Bp"]

    ref_defaults = {
        "bp": 120.0, "sg": 1.020, "al": 0.0, "su": 0.0, "rbc": 1.0,
        "bu": 20.0, "sc": 1.0, "sod": 140.0, "pot": 4.0, "hemo": 14.0,
        "wbcc": 8000.0, "rbcc": 5.0, "htn": 0.0
    }
    filled_traj = traj.ffill().bfill()

    risk_scores = []
    for idx, row in filled_traj.iterrows():
        inp = dict(ref_defaults)
        for k in ref_defaults:
            val = row.get(k.capitalize(), row.get(k))
            if pd.notna(val):
                inp[k] = float(val)
        if inp["wbcc"] <= 100.0:
            inp["wbcc"] *= 1000.0
        if inp["rbcc"] > 100.0:
            inp["rbcc"] /= 1_000_000.0
        try:
            res = predict_patient(inp)
            risk_val = float(res.get("risk_score", 0.0))
            if 0.0 <= risk_val <= 1.0:
                risk_val *= 100.0
            risk_scores.append(round(risk_val, 2))
        except Exception:
            risk_scores.append(np.nan)

    traj["CKD_Risk_Percentage"] = risk_scores

    egfr_vals = []
    for idx, row in traj.iterrows():
        scr = row.get("Creatinine")
        if pd.notna(scr) and float(scr) > 0:
            e_val, _ = calculate_egfr(float(scr), age=50, gender="Male")
            egfr_vals.append(e_val)
        else:
            egfr_vals.append(np.nan)
    traj["eGFR"] = egfr_vals

    return traj, t_col





# ============================================================
# HOME
# ============================================================

if PROFILE_PAGE_OPEN:

    # ========================================================
    # MY PROFILE
    # ========================================================

    page_header(
        "My Profile",
        "Create your personal profile and keep your medical documents together in Renova.",
        "profile",
    )

    if st.button("← Back to Dashboard", key="profile_back"):
        st.experimental_set_query_params()
        st.rerun()

    render_html(
        f"""
        <div class="medical-warning">
            {render_icon("lock", 16, "#775B1A")}
            <b>Privacy & Clinical Safety:</b> Uploaded reports, prescriptions and
            profile information are stored locally with this Renova application.
            Renova is a research prototype; do not use this storage as a substitute
            for a secure hospital electronic medical-record system.
        </div>
        """
    )

    profile = load_user_profile()

    left_profile, right_profile = st.columns([1, 2.2], gap="large")

    with left_profile:
        render_html(
            f"""
            <div class="profile-page-card" style="text-align:center;">
                {get_profile_avatar_html(profile)}
                <div class="profile-page-title" style="margin-top:12px;">
                    {escape(str(profile.get("full_name", "Your Profile")))}
                </div>
                <div class="profile-page-description">
                    {escape(str(profile.get("email", "Add your email address")))}
                </div>
            </div>
            """
        )

    with right_profile:
        render_html(
            """
            <div class="profile-page-card">
                <div class="profile-page-title">Personal & Clinical Profile</div>
                <div class="profile-page-description">
                    Store basic identity information and optional clinical context
                    that can help you keep your Renova records organized.
                </div>
            </div>
            """
        )

        with st.form("profile_form", clear_on_submit=False):
            c1, c2 = st.columns(2)

            with c1:
                full_name = st.text_input(
                    "Full name",
                    value=profile.get("full_name", ""),
                    placeholder="Enter your full name",
                )
                date_of_birth = st.text_input(
                    "Date of birth",
                    value=profile.get("date_of_birth", ""),
                    placeholder="DD/MM/YYYY",
                )
                gender = st.selectbox(
                    "Gender",
                    ["Prefer not to say", "Female", "Male", "Other"],
                    index=["Prefer not to say", "Female", "Male", "Other"].index(
                        profile.get("gender", "Prefer not to say")
                        if profile.get("gender", "Prefer not to say") in
                        ["Prefer not to say", "Female", "Male", "Other"]
                        else "Prefer not to say"
                    ),
                )
                blood_group = st.selectbox(
                    "Blood group",
                    ["Not specified", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"],
                    index=["Not specified", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"].index(
                        profile.get("blood_group", "Not specified")
                        if profile.get("blood_group", "Not specified") in
                        ["Not specified", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
                        else "Not specified"
                    ),
                )

            with c2:
                email = st.text_input(
                    "Email",
                    value=profile.get("email", ""),
                    placeholder="you@example.com",
                )
                phone = st.text_input(
                    "Phone",
                    value=profile.get("phone", ""),
                    placeholder="Phone number",
                )
                emergency_contact = st.text_input(
                    "Emergency contact",
                    value=profile.get("emergency_contact", ""),
                    placeholder="Name and phone number",
                )
                allergies = st.text_area(
                    "Known allergies",
                    value=profile.get("allergies", ""),
                    placeholder="e.g. Penicillin, food allergies, or None",
                    height=80,
                )

            conditions = st.text_area(
                "Known medical conditions",
                value=profile.get("conditions", ""),
                placeholder="List any diagnosed conditions you want to keep with your profile.",
                height=90,
            )

            medications = st.text_area(
                "Current medications",
                value=profile.get("medications", ""),
                placeholder="Medication name, dose and frequency if known.",
                height=90,
            )

            profile_photo = st.file_uploader(
                "Profile photo (optional)",
                type=["png", "jpg", "jpeg"],
                help="Optional image used for the profile icon in the Renova header.",
            )

            save_profile = st.form_submit_button(
                "Save Profile",
                type="primary",
                use_container_width=True,
            )

            if save_profile:
                _ensure_profile_dirs()

                saved_profile = {
                    "full_name": full_name.strip(),
                    "date_of_birth": date_of_birth.strip(),
                    "gender": gender,
                    "blood_group": blood_group,
                    "email": email.strip(),
                    "phone": phone.strip(),
                    "emergency_contact": emergency_contact.strip(),
                    "allergies": allergies.strip(),
                    "conditions": conditions.strip(),
                    "medications": medications.strip(),
                }

                if profile_photo is not None:
                    old_avatar = profile.get("avatar_path")
                    if old_avatar:
                        try:
                            old_path = Path(old_avatar)
                            if old_path.exists() and old_path.parent == AVATAR_DIR:
                                old_path.unlink()
                        except OSError:
                            pass

                    extension = Path(profile_photo.name).suffix.lower() or ".png"
                    avatar_path = AVATAR_DIR / f"avatar{extension}"
                    avatar_path.write_bytes(profile_photo.getbuffer())
                    saved_profile["avatar_path"] = str(avatar_path)
                else:
                    saved_profile["avatar_path"] = profile.get("avatar_path", "")

                save_user_profile(saved_profile)
                st.session_state.profile_saved = True
                st.rerun()

    if st.session_state.pop("profile_saved", False):
        st.success("Profile saved successfully.")

    st.markdown("---")

    render_html(
        f"""
        <div class="profile-page-card">
            <div class="profile-page-title">{render_icon("document", 18, DARK_PLUM)} Medical Records & Documents</div>
            <div class="profile-page-description">
                Upload medical reports, prescriptions, lab results, discharge summaries
                and other documents. Files are kept in separate categories so they are
                easy to find later.
            </div>
        </div>
        """
    )

    upload_col1, upload_col2 = st.columns(2, gap="large")

    with upload_col1:
        medical_reports = st.file_uploader(
            "Medical Reports",
            type=["pdf", "png", "jpg", "jpeg", "txt", "doc", "docx"],
            accept_multiple_files=True,
            key="medical_reports_uploader",
            help="Upload diagnostic reports, consultation notes, discharge summaries or similar records.",
        )

        prescriptions = st.file_uploader(
            "Prescriptions",
            type=["pdf", "png", "jpg", "jpeg", "txt", "doc", "docx"],
            accept_multiple_files=True,
            key="prescriptions_uploader",
            help="Upload prescription documents or prescription images.",
        )

    with upload_col2:
        lab_reports = st.file_uploader(
            "Lab Reports",
            type=["pdf", "png", "jpg", "jpeg", "txt", "doc", "docx", "csv", "xlsx"],
            accept_multiple_files=True,
            key="lab_reports_uploader",
            help="Upload blood, urine, kidney-function or other laboratory reports.",
        )

        other_documents = st.file_uploader(
            "Other Medical Documents",
            type=["pdf", "png", "jpg", "jpeg", "txt", "doc", "docx"],
            accept_multiple_files=True,
            key="other_documents_uploader",
            help="Upload insurance, referral, imaging or other relevant documents.",
        )

    upload_items = [
        ("Medical Reports", medical_reports),
        ("Prescriptions", prescriptions),
        ("Lab Reports", lab_reports),
        ("Other Medical Documents", other_documents),
    ]

    if st.button("Upload Selected Documents", type="primary", use_container_width=True):
        files_to_save = [
            (category, uploaded_file)
            for category, uploaded_files in upload_items
            for uploaded_file in (uploaded_files or [])
        ]

        if not files_to_save:
            st.warning("Select at least one document before uploading.")
        else:
            _ensure_profile_dirs()
            saved_count = 0
            failed_files = []

            for category, uploaded_file in files_to_save:
                try:
                    category_dir = DOCUMENTS_DIR / category
                    category_dir.mkdir(parents=True, exist_ok=True)

                    original_name = safe_filename(uploaded_file.name)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    unique_name = f"{stamp}_{uuid.uuid4().hex[:8]}_{original_name}"
                    destination = category_dir / unique_name
                    destination.write_bytes(uploaded_file.getbuffer())
                    saved_count += 1
                except OSError:
                    failed_files.append(uploaded_file.name)

            if saved_count:
                st.success(f"{saved_count} document(s) uploaded successfully.")
            if failed_files:
                st.error("Could not save: " + ", ".join(failed_files))
            st.rerun()

    documents = list_uploaded_documents()

    if not documents:
        st.info("No medical documents uploaded yet.")
    else:
        st.markdown(f"### Stored Documents ({len(documents)})")

        for index, document in enumerate(documents):
            col_info, col_download, col_delete = st.columns([5, 1.4, 1.2])

            with col_info:
                render_html(
                    f"""
                    <div class="document-card">
                        <div class="document-name">{render_icon("document", 16, DARK_PLUM)} {document["name"]}</div>
                        <div class="document-meta">
                            {document["category"]} · {format_file_size(document["size"])} ·
                            {document["modified"].strftime("%d %b %Y, %I:%M %p")}
                        </div>
                    </div>
                    """
                )

            with col_download:
                try:
                    file_bytes = document["path"].read_bytes()
                except OSError:
                    file_bytes = None

                if file_bytes is not None:
                    st.download_button(
                        "Download",
                        data=file_bytes,
                        file_name=document["name"],
                        mime=mimetypes.guess_type(document["name"])[0] or "application/octet-stream",
                        key=f"download_document_{index}",
                        use_container_width=True,
                    )

            with col_delete:
                if st.button(
                    "Delete",
                    key=f"delete_document_{index}",
                    use_container_width=True,
                ):
                    try:
                        document["path"].unlink()
                        st.success(f"Deleted {document['name']}.")
                    except OSError:
                        st.error("Could not delete this document.")
                    st.rerun()

    st.markdown("---")
    st.caption(
        "Renova currently stores these profile fields and documents locally. "
        "Secure authentication, encrypted storage, access control and hospital/EHR "
        "integration should be implemented before production clinical use."
    )

elif page == "Overview":

    page_header(
        "Renova Clinical AI Platform",
        "A research dashboard for CKD risk assessment, longitudinal patient analysis and digital-twin exploration.",
        "home",
    )

    # --------------------------------------------------------
    # LIVE DATASET SUMMARY
    # --------------------------------------------------------

    longitudinal_df, longitudinal_path = load_longitudinal_data()
    longitudinal_metadata = _longitudinal_metadata()

    if longitudinal_path is not None:
        home_patient_count = len(
            longitudinal_metadata.get("patient_ids", [])
        )
        home_observation_count = longitudinal_metadata.get(
            "row_count", 0
        )
        home_variable_count = len(
            longitudinal_metadata.get("columns", [])
        )

        dataset_status = "Available"
        dataset_detail = longitudinal_path.name


    else:
        home_patient_count = 0
        home_observation_count = 0
        home_variable_count = 0
        dataset_status = "Not found"
        dataset_detail = "Check data/mimic/processed/"

    # --------------------------------------------------------
    # OVERVIEW METRICS
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Patients in Dataset",
            f"{home_patient_count:,}",
        )

    with c2:
        st.metric(
            "Clinical Observations",
            f"{home_observation_count:,}",
        )

    with c3:
        st.metric(
            "Available Variables",
            f"{home_variable_count:,}",
        )

    with c4:
        st.metric(
            "Dataset Status",
            dataset_status,
        )

    st.caption(
        f"Longitudinal source: {dataset_detail}"
    )

    st.markdown("---")

    # --------------------------------------------------------
    # INTRODUCTION + WORKFLOW
    # --------------------------------------------------------

    left, right = st.columns([1.25, 1], gap="large")

    with left:
        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">
                    {render_icon("activity", 18, DARK_PLUM)} What is Renova?
                </div>

                <p style="color:#607487;line-height:1.8;font-size:14px;">
                    Renova is a clinical AI research prototype designed
                    to support chronic kidney disease assessment and
                    longitudinal patient analysis. It brings prediction,
                    explainability, patient history and digital-twin
                    exploration into one workflow.
                </p>

                <p style="color:#607487;line-height:1.8;font-size:14px;margin-bottom:0;">
                    The dashboard is intended to help researchers and
                    clinicians explore patient data and model outputs
                    in a structured and interpretable way.
                </p>
            </div>
            """
        )

    with right:
        render_html(
            f"""
            <div class="safety interactive-card">
                {render_icon("shield", 18, DARK_PLUM)} <b>Clinical Safety</b>
                <br><br>
                Renova is a research and decision-support prototype.
                Model outputs are not diagnoses or treatment
                recommendations and must be interpreted with
                appropriate clinical judgment.
            </div>
            """
        )

    st.markdown("### Renova Workflow")

    workflow = [
        ("01", "Patient Data", "Clinical measurements and patient context"),
        ("02", "CKD Risk", "Generate a model-based risk estimate"),
        ("03", "Explainability", "Inspect the factors behind the prediction"),
        ("04", "Patient History", "Review measurements across time"),
        ("05", "Digital Twin", "Explore patient-state and what-if scenarios"),
    ]

    w1, w2, w3, w4, w5 = st.columns(5)

    for column, (number, title, description) in zip(
        [w1, w2, w3, w4, w5],
        workflow,
    ):
        with column:
            render_html(
                f"""
                <div class="ui-card interactive-card" style="min-height:150px;">
                    <div style="color:{DEEP_BURGUNDY};font-size:12px;font-weight:700;">
                        {number}
                    </div>
                    <div class="ui-card-title" style="margin-top:7px;">
                        {title}
                    </div>
                    <div style="color:#6d7f91;font-size:12px;line-height:1.6;">
                        {description}
                    </div>
                </div>
                """
            )

    st.markdown("### Core Modules")

    m1, m2, m3 = st.columns(3)

    with m1:
        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">{render_icon("trending", 18, DARK_PLUM)} CKD Risk Assessment</div>
                <div style="color:#6d7f91;font-size:13px;line-height:1.7;">
                    Enter the clinical features required by the prediction
                    pipeline and obtain a model-generated CKD risk estimate.
                </div>
            </div>
            """
        )

    with m2:
        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">{render_icon("clock", 18, DARK_PLUM)} Patient History</div>
                <div style="color:#6d7f91;font-size:13px;line-height:1.7;">
                    Select a patient from the longitudinal dataset and
                    review clinical measurements and risk changes over time.
                </div>
            </div>
            """
        )

    with m3:
        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">{render_icon("cpu", 18, DARK_PLUM)} Digital Twin</div>
                <div style="color:#6d7f91;font-size:13px;line-height:1.7;">
                    Represent the current patient state and explore
                    model sensitivity through what-if scenarios.
                </div>
            </div>
            """
        )

    # --------------------------------------------------------
    # DATASET STATUS
    # --------------------------------------------------------

    st.markdown("### Data & System Status")

    status_left, status_right = st.columns([1.2, 1])

    with status_left:
        if longitudinal_path is not None and not longitudinal_df.empty:
            st.success(
                f"Longitudinal dataset loaded successfully: {longitudinal_path.name}"
            )
        else:
            st.warning(
                "Longitudinal dataset is not currently available. "
                "Patient History will require data in data/mimic/processed/."
            )

    with status_right:
        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">{render_icon("flask", 18, DARK_PLUM)} Research Status</div>
                <div style="color:#6d7f91;font-size:13px;line-height:1.7;">
                    Prediction, explainability, evidence, patient history
                    and digital-twin components are presented as research
                    prototype modules.
                </div>
            </div>
            """
        )


# ============================================================

# RISK PREDICTION
# ============================================================

elif page == "Risk Prediction":

    page_header(
        "CKD Risk Assessment",
        "Enter the clinical features used by the trained CKD pipeline to generate a real model prediction.",
        "trending",
    )

    left, middle, right = st.columns(
        [1.15, 1.05, 0.95],
        gap="medium",
    )

    # ========================================================
    # LEFT — PATIENT INFORMATION / MODEL INPUTS
    # ========================================================

    with left:

        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">
                    {render_icon("user", 18, DARK_PLUM)} Patient Information
                </div>
            </div>
            """
        )

        input_mode = st.radio(
            "Input method",
            ["Manual Input", "Patient ID"],
            horizontal=True,
        )

        if input_mode == "Patient ID":
            patient_id = st.text_input(
                "Patient ID",
                value=st.session_state.patient_id,
                placeholder="e.g. DEMO-001",
            )
            st.session_state.patient_id = patient_id

        st.markdown(
            '<div class="section-label">Demographics / Context</div>',
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)

        with c1:
            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=58,
            )

        with c2:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"],
            )

        c1, c2 = st.columns(2)

        with c1:
            height = st.number_input(
                "Height (cm)",
                min_value=0.0,
                max_value=250.0,
                value=175.0,
            )

        with c2:
            weight = st.number_input(
                "Weight (kg)",
                min_value=0.0,
                max_value=400.0,
                value=78.0,
            )

        st.caption(
            "Age, gender, height and weight are collected as patient context. "
            "They are not passed to the current 13-feature UCI prediction pipeline."
        )

        st.markdown(
            '<div class="section-label">Clinical Model Inputs</div>',
            unsafe_allow_html=True,
        )

        bp = st.number_input(
            "Blood Pressure (Bp)",
            min_value=0.0,
            max_value=300.0,
            value=120.0,
            step=1.0,
        )

        sg = st.number_input(
            "Specific Gravity (Sg)",
            min_value=1.000,
            max_value=1.100,
            value=1.020,
            step=0.005,
            format="%.3f",
        )

        c1, c2 = st.columns(2)

        with c1:
            al = st.number_input(
                "Albumin (Al)",
                min_value=0,
                max_value=5,
                value=0,
                step=1,
            )

        with c2:
            su = st.number_input(
                "Sugar (Su)",
                min_value=0,
                max_value=5,
                value=0,
                step=1,
            )

        c1, c2 = st.columns(2)

        with c1:
            rbc = st.number_input(
                "Red Blood Cells (Rbc, encoded)",
                min_value=0,
                max_value=1,
                value=1,
                step=1,
            )

        with c2:
            htn = st.number_input(
                "Hypertension (Htn, encoded)",
                min_value=0,
                max_value=1,
                value=0,
                step=1,
            )

        c1, c2 = st.columns(2)

        with c1:
            bu = st.number_input(
                "Blood Urea (Bu)",
                min_value=0.0,
                max_value=400.0,
                value=10.0,
                step=0.1,
            )

        with c2:
            sc = st.number_input(
                "Serum Creatinine (Sc)",
                min_value=0.0,
                max_value=100.0,
                value=0.7,
                step=0.1,
            )

        c1, c2 = st.columns(2)

        with c1:
            sod = st.number_input(
                "Sodium (Sod)",
                min_value=0.0,
                max_value=200.0,
                value=140.0,
                step=0.1,
            )

        with c2:
            pot = st.number_input(
                "Potassium (Pot)",
                min_value=0.0,
                max_value=100.0,
                value=4.2,
                step=0.1,
            )

        c1, c2 = st.columns(2)

        with c1:
            hemo = st.number_input(
                "Hemoglobin (Hemo)",
                min_value=0.0,
                max_value=30.0,
                value=15.0,
                step=0.1,
            )

        with c2:
            wbcc = st.number_input(
                "White Blood Cell Count (Wbcc)",
                min_value=0.0,
                max_value=50000.0,
                value=7000.0,
                step=100.0,
            )

        rbcc = st.number_input(
            "Red Blood Cell Count (Rbcc)",
            min_value=0.0,
            max_value=15.0,
            value=5.0,
            step=0.1,
        )

        medications = st.text_input(
            "Medications (current)",
            placeholder="Optional patient context",
        )

        run_prediction = st.button(
            "Run Prediction",
            type="primary",
            use_container_width=True,
        )

        if run_prediction:

            input_data = {
                "bp": bp,
                "sg": sg,
                "al": al,
                "su": su,
                "rbc": rbc,
                "bu": bu,
                "sc": sc,
                "sod": sod,
                "pot": pot,
                "hemo": hemo,
                "wbcc": wbcc,
                "rbcc": rbcc,
                "htn": htn,
            }

            try:
                result = predict_patient(input_data)

                risk_score = float(result["risk_score"])
                score = risk_score * 100.0
                prediction_value = int(result.get("prediction", risk_score >= 0.40))
                threshold = float(result.get("threshold", 0.40))
                category = result.get(
                    "risk_category",
                    "Higher CKD Risk" if prediction_value == 1 else "Lower CKD Risk",
                )
                model_name = result.get(
                    "model_name",
                    "MIMIC CKD Patient-Level Logistic Regression",
                )
                model_path = result.get("model_path", "models/mimic_ckd_pipeline_patient_split.pkl")

                st.session_state.last_prediction = {
                    "score": score,
                    "risk_score": risk_score,
                    "prediction": prediction_value,
                    "threshold": threshold,
                    "category": category,
                    "model_name": model_name,
                    "model_path": model_path,
                    "shap_features": _normalize_shap_features(
                        result.get("shap_features", {}),
                        feature_names=list(input_data.keys()),
                    ),
                    "input_data": input_data,
                    "context": {
                        "patient_id": st.session_state.patient_id,
                        "age": age,
                        "gender": gender,
                        "height": height,
                        "weight": weight,
                        "medications": medications,
                    },
                }

                st.success(
                    "Prediction generated using the MIMIC patient-level CKD model."
                )

            except Exception as exc:
                st.session_state.last_prediction = None
                st.error(
                    "Prediction could not be generated. "
                    "Check the model/service installation and input schema."
                )
                st.exception(exc)

    # ========================================================
    # CURRENT PREDICTION
    # ========================================================

    prediction = st.session_state.last_prediction

    if prediction is None:
        score = 0.0
        category = "No Prediction"
        prediction_value = 0
        threshold = 0.40
        model_name = "MIMIC CKD Patient-Level Logistic Regression"
        model_path = "models/mimic_ckd_pipeline_patient_split.pkl"
        risk_color = MUTED
        risk_fill = 0
        shap_features = {}
    else:
        score = float(prediction["score"])
        category = prediction["category"]
        prediction_value = int(prediction.get("prediction", 0))
        threshold = float(prediction.get("threshold", 0.40))
        model_name = prediction.get(
            "model_name",
            "MIMIC CKD Patient-Level Logistic Regression",
        )
        model_path = prediction.get(
            "model_path",
            "models/mimic_ckd_pipeline_patient_split.pkl",
        )
        shap_features = _normalize_shap_features(
            prediction.get("shap_features", {}),
            feature_names=list(prediction.get("input_data", {}).keys()),
        )

        risk_color = HIGH if prediction_value == 1 else GREEN
        risk_fill = min(max(int(score * 3.6), 0), 360)

    # ========================================================
    # MIDDLE
    # ========================================================

    with middle:

        render_html(
            f"""
            <div class="risk-card interactive-card">
                <div class="ui-card-title">
                    {render_icon("activity", 18, DARK_PLUM)} CKD Risk Prediction
                </div>

                <div class="risk-content">
                    <div
                        class="risk-circle"
                        style="
                            background:
                            conic-gradient(
                                {risk_color} 0deg,
                                {risk_color} {risk_fill}deg,
                                #e5e7eb {risk_fill}deg,
                                #e5e7eb 360deg
                            );
                        "
                    >
                        <div class="risk-circle-content">
                            <div class="risk-number">
                                {"<0.01%" if 0 < score < 0.01 else f"{score:.2f}%"}
                            </div>
                            <div
                                class="risk-word"
                                style="color:{risk_color};"
                            >
                                {category}
                            </div>
                        </div>
                    </div>

                    <div>
                        <div
                            class="risk-pill"
                            style="color:{risk_color};"
                        >
                            {render_icon("alert_triangle" if prediction_value == 1 else "check_circle", 14, risk_color)} {category}
                        </div>

                        <div class="risk-description" style="margin-top:8px;">
                            {f"Calibrated Risk: {score:.2f}% · Decision Threshold: {threshold:.2f} ({(threshold*100):.0f}%)"
                             if prediction else
                             "Enter the model features and click Run Prediction to generate a real CKD risk estimate."}
                        </div>
                    </div>
                </div>

                <div style="
                    color:#7b8c9b;
                    font-size:12px;
                    margin-top:12px;
                ">
                    Model: {model_name}
                </div>
            </div>
            """
        )

        # ====================================================
        # FACTORS — REAL SHAP FEATURES
        # ====================================================

        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">
                    {render_icon("activity", 18, DARK_PLUM)} Top Contributing Factors
                </div>
            </div>
            """
        )

        if shap_features:
            max_abs = max(abs(float(v)) for v in shap_features.values()) or 1.0

            for name, value in shap_features.items():
                value = float(value)
                width = min(abs(value) / max_abs * 100.0, 100.0)
                color = HIGH if value > 0 else BLUE
                direction_icon = render_icon("trend_up" if value > 0 else "trend_down", 13, color)

                render_html(
                    f"""
                    <div class="factor-row">
                        <div class="factor-name">
                            {direction_icon} {name}
                        </div>
                        <div class="factor-bar">
                            <div
                                class="factor-fill"
                                style="width:{width:.1f}%;background:{color};"
                            ></div>
                        </div>
                        <div class="factor-value">
                            {value:+.3f}
                        </div>
                    </div>
                    """
                )
        else:
            st.info(
                "SHAP factors will appear here after a successful prediction."
            )

        # ====================================================
        # CURRENT RISK
        # ====================================================

        if prediction:
            st.markdown("### Current Model Output")
            st.metric(
                "CKD probability",
                ("<0.01%" if 0 < prediction['score'] < 0.01 else f"{prediction['score']:.2f}%"),
            )

        # ====================================================
        # LONGITUDINAL RISK TREND
        # ====================================================

        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">
                    {render_icon("trending", 18, DARK_PLUM)} Longitudinal Risk Trend
                </div>
            </div>
            """
        )

        curr_pid = str(st.session_state.get("patient_id", "")).strip()
        hist_trajectory = pd.DataFrame()
        if curr_pid:
            try:
                hist_trajectory, _ = get_scored_patient_trajectory(curr_pid)
            except Exception:
                hist_trajectory = pd.DataFrame()

        if not hist_trajectory.empty:
            valid_risks = hist_trajectory[["_twin_time", "CKD_Risk_Percentage"]].dropna(subset=["CKD_Risk_Percentage"]).copy()
            if not valid_risks.empty:
                r_fig = go.Figure()
                r_fig.add_trace(go.Scatter(
                    x=valid_risks["_twin_time"],
                    y=valid_risks["CKD_Risk_Percentage"],
                    mode="lines+markers",
                    line=dict(color="#852E4E", width=2.4),
                    marker=dict(size=6, color="#852E4E"),
                    fill="tozeroy",
                    fillcolor="rgba(235, 211, 220, 0.45)",
                    hovertemplate="<b>Risk: %{y:.2f}%</b><br>Date: %{x|%d %b %Y}<extra></extra>",
                    name="Historical Risk",
                ))

                # 40% Clinical decision threshold line
                r_fig.add_hline(
                    y=40.0,
                    line_dash="dash",
                    line_color="#B32641",
                    annotation_text="High Risk Threshold (40%)",
                    annotation_position="top right",
                    annotation_font=dict(size=10, color="#B32641"),
                )

                last_x = valid_risks["_twin_time"].iloc[-1]
                last_y = valid_risks["CKD_Risk_Percentage"].iloc[-1]
                r_fig.add_annotation(
                    x=last_x,
                    y=last_y,
                    text=f"<b>{last_y:.2f}%</b>",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowcolor="#54203F",
                    ax=-20,
                    ay=-26,
                    font=dict(family="Plus Jakarta Sans", size=10, color="#FFFFFF"),
                    bgcolor="#54203F",
                    bordercolor="#54203F",
                    borderpad=3,
                )

                max_y = max(50.0, float(valid_risks["CKD_Risk_Percentage"].max()) * 1.25)
                r_fig.update_layout(
                    xaxis=dict(title="", tickfont=dict(size=10, color="#806875"), showgrid=False),
                    yaxis=dict(
                        title="Risk",
                        title_font=dict(size=10, color="#806875"),
                        tickfont=dict(size=10, color="#806875"),
                        ticksuffix="%",
                        range=[0, max_y],
                        gridcolor="#F7E2E2",
                        zeroline=True,
                    ),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    height=220,
                    margin=dict(l=10, r=10, t=15, b=10),
                    showlegend=False,
                )

                st.plotly_chart(r_fig, use_container_width=True, config={"displayModeBar": False})

                first_r = float(valid_risks["CKD_Risk_Percentage"].iloc[0])
                last_r = float(valid_risks["CKD_Risk_Percentage"].iloc[-1])
                diff_r = last_r - first_r
                delta_sign = "+" if diff_r > 0 else ""
                delta_color = "#B32641" if diff_r > 0 else "#0D8253"

                render_html(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;background:#FAF1EE;padding:8px 12px;border-radius:8px;border:1px solid #EBD3DC;font-size:12px;margin-top:6px;">
                        <div><span style="color:#806875;">Recorded Visits:</span> <b>{len(valid_risks)}</b></div>
                        <div><span style="color:#806875;">Baseline:</span> <b>{first_r:.2f}%</b></div>
                        <div><span style="color:#806875;">Change:</span> <b style="color:{delta_color};">{delta_sign}{diff_r:.2f}%</b></div>
                    </div>
                    """
                )
            else:
                st.info(f"No historical risk trajectory could be calculated for patient '{curr_pid}'.")
        else:
            long_meta = _longitudinal_metadata()
            pids = long_meta.get("patient_ids", [])
            render_html(
                f"""
                <div style="background:#FFF9F7;border:1px solid #EBD3DC;border-radius:10px;padding:12px 14px;font-size:12.5px;color:#54203F;line-height:1.5;">
                    <div style="font-weight:600;margin-bottom:4px;display:flex;align-items:center;gap:6px;">
                        {render_icon("history", 14, DARK_PLUM)} Point-in-Time Evaluation
                    </div>
                    Patient <b>{curr_pid or 'DEMO-001'}</b> has no historical longitudinal visits in the MIMIC-IV cohort. The current assessment reflects a single point-in-time prediction.
                </div>
                """
            )
            if pids:
                st.markdown("<div style='font-size:11.5px;color:#806875;margin-top:8px;margin-bottom:4px;'>Load an existing patient to view their historical risk trajectory:</div>", unsafe_allow_html=True)
                c_sel, c_btn = st.columns([1.8, 1])
                with c_sel:
                    sample_pick = st.selectbox(
                        "Cohort Patient",
                        pids[:25],
                        key="risk_trend_sample_pid",
                        label_visibility="collapsed",
                    )
                with c_btn:
                    if st.button("Load Patient", key="btn_load_sample_pid", use_container_width=True):
                        st.session_state.patient_id = sample_pick
                        st.rerun()

    # ========================================================
    # RIGHT — CLINICAL INSIGHTS
    # ========================================================

    with right:

        render_html(
            f"""
            <div class="ui-card interactive-card">
                <div class="ui-card-title">
                    {render_icon("lightbulb", 18, DARK_PLUM)} Clinical Insights
                </div>
            """
        )

        if prediction and shap_features:
            st.markdown("**Model-derived factors**")
            for name, value in shap_features.items():
                direction = "increases" if float(value) > 0 else "decreases"
                st.write(
                    f"• **{name}** {direction} the model output "
                    f"(SHAP {float(value):+.3f})."
                )
        else:
            st.write(
                "Run the trained model to populate model-derived clinical insights."
            )

        st.markdown("---")
        st.markdown("**Recommended Review**")

        actions = [
            "Review the patient's laboratory measurements.",
            "Review blood-pressure and hypertension status.",
            "Review current medications and clinical history.",
            "Interpret the model output together with clinical evidence.",
        ]

        for i, action in enumerate(actions, 1):
            render_html(
                f"""
                <div class="action">
                    <div class="action-number">{i}</div>
                    <div>{action}</div>
                </div>
                """
            )

        st.markdown("</div>", unsafe_allow_html=True)

        # ====================================================
        # EVIDENCE
        # ====================================================

        if st.session_state.show_evidence:
            render_html(
                f"""
                <div class="ui-card interactive-card">
                    <div class="ui-card-title">
                        {render_icon("book", 18, DARK_PLUM)} Supporting Evidence
                    </div>
                """
            )

            evidence = [
                ("KDIGO CKD Guidelines", "Clinical Practice Guideline"),
                ("Clinical Evidence Base", "Reference material"),
                ("CKD Risk Literature", "Research Reference"),
            ]

            for title, typ in evidence:
                render_html(
                    f"""
                    <div class="evidence">
                        <div class="evidence-icon">{render_icon("document", 16, DARK_PLUM)}</div>
                        <div>
                            <div class="evidence-title">{title}</div>
                            <div class="evidence-type">{typ}</div>
                        </div>
                    </div>
                    """
                )

            st.markdown("</div>", unsafe_allow_html=True)

        render_html(
            f"""
            <div class="safety interactive-card">
                {render_icon("shield", 18, DARK_PLUM)} <b>AI Assistance</b>
                <br><br>
                This prediction is generated by a machine-learning research
                prototype and is intended for clinical decision support. It
                does not replace professional clinical judgment.
            </div>
            """
        )


# ============================================================
# PATIENT HISTORY
# ============================================================

# ============================================================
# PATIENT HISTORY
# ============================================================

elif page == "Patient History":

    # ============================================================
    # PATIENT HISTORY — CLINICAL LONGITUDINAL DASHBOARD
    # ============================================================



    # ============================================================
    # LOAD LONGITUDINAL METADATA
    # ============================================================
    longitudinal_metadata = _longitudinal_metadata()
    longitudinal_path = longitudinal_metadata.get("path")
    subject_column = longitudinal_metadata.get("subject_column")
    patient_options = longitudinal_metadata.get("patient_ids", [])

    if longitudinal_path is None or not patient_options:
        st.error("No longitudinal patient dataset was found or no patient IDs could be loaded.")
        st.stop()

    current_patient = str(st.session_state.get("patient_id", patient_options[0]))
    if current_patient not in patient_options:
        current_patient = patient_options[0]



    trajectory, time_column = get_scored_patient_trajectory(current_patient)

    if trajectory.empty:
        st.error(f"No clinical observations found for patient '{current_patient}'.")
        st.stop()

    # Base patient variables
    patient_id_label = f"REN-{str(current_patient).zfill(5)}" if str(current_patient).isdigit() else f"REN-{current_patient}"
    patient_age = 50
    patient_gender = "Male"
    first_obs = trajectory.iloc[0]
    latest_obs = trajectory.iloc[-1]
    total_records = len(trajectory)

    first_time = first_obs["_twin_time"]
    latest_time = latest_obs["_twin_time"]
    first_date_str = first_time.strftime("%d %b %Y") if pd.notna(first_time) else "Initial Visit"
    latest_date_str = latest_time.strftime("%d %b %Y") if pd.notna(latest_time) else "Latest Visit"

    # Risk metrics
    valid_risks = trajectory["CKD_Risk_Percentage"].dropna()
    earliest_risk = float(valid_risks.iloc[0]) if not valid_risks.empty else 2.74
    latest_risk = float(valid_risks.iloc[-1]) if not valid_risks.empty else 1.94
    risk_diff = latest_risk - earliest_risk
    latest_cat = "Lower Risk" if latest_risk < 40.0 else "Higher Risk"
    earliest_cat = "Lower Risk" if earliest_risk < 40.0 else "Higher Risk"

    # SVG circular progress ring calculation
    c_radius = 22
    c_circ = 2 * 3.14159265 * c_radius
    clamped_risk = max(0.0, min(100.0, latest_risk)) / 100.0
    c_dashoffset = c_circ * (1.0 - clamped_risk)
    c_stroke = "#0D8253" if latest_risk < 40.0 else "#B32641"

    # Prepare export CSV
    export_df = trajectory.copy()
    rename_export = {
        "_twin_time": "Date",
        "Creatinine": "Serum Creatinine (mg/dL)",
        "BUN": "Blood Urea (mg/dL)",
        "Blood_Pressure": "Blood Pressure (mmHg)",
        "Hemoglobin": "Hemoglobin (g/dL)",
        "Sod": "Sodium (mEq/L)",
        "Pot": "Potassium (mEq/L)",
        "Sg": "Specific Gravity",
        "Al": "Albumin",
        "Su": "Sugar",
        "Wbcc": "WBC Count",
        "Rbcc": "RBC Count",
        "Htn": "Hypertension",
        "eGFR": "eGFR (mL/min/1.73m2)",
        "CKD_Risk_Percentage": "Predicted CKD Risk (%)"
    }
    export_df = export_df.rename(columns={k: v for k, v in rename_export.items() if k in export_df.columns})
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")

    # ============================================================
    # PAGE STYLES (MATCHING REFERENCE UI)
    # ============================================================
    render_html(
        """
        <style>
        .hist-breadcrumb {
            font-size: 13px;
            font-weight: 500;
            color: #806875;
            margin-bottom: 6px;
            letter-spacing: 0.3px;
        }
        .hist-breadcrumb .brand-link {
            color: #A33757;
            font-weight: 600;
        }
        .hist-header-row {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 18px;
            gap: 16px;
            flex-wrap: wrap;
        }
        .hist-title-wrap {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .hist-title-icon {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: #FCEDEA;
            border: 1px solid #EBD3DC;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 2px 6px rgba(84, 32, 63, 0.05);
        }
        .hist-title-text {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 32px;
            font-weight: 700;
            color: #54203F;
            line-height: 1.15;
            margin: 0;
        }
        .hist-subtitle-text {
            font-size: 13.5px;
            color: #806875;
            margin-top: 3px;
        }
        .hist-patient-card {
            background: #FFFFFF;
            border: 1px solid #EBD3DC;
            border-radius: 16px;
            padding: 16px 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 2px 10px rgba(84, 32, 63, 0.03);
            margin-bottom: 20px;
            gap: 18px;
            flex-wrap: wrap;
        }
        .hist-p-identity {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .hist-p-avatar {
            width: 52px;
            height: 52px;
            border-radius: 50%;
            background: #FCEDEA;
            border: 1.5px solid #FB9590;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 10px rgba(251, 149, 144, 0.2);
            flex-shrink: 0;
        }
        .hist-v-divider {
            width: 1px;
            height: 44px;
            background: #F2DFE6;
            margin: 0 4px;
        }
        .hist-info-item {
            display: flex;
            align-items: center;
            gap: 9px;
        }
        .hist-info-icon {
            color: #806875;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .hist-info-label {
            font-size: 11px;
            color: #806875;
            text-transform: capitalize;
            line-height: 1.2;
        }
        .hist-info-val {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 14px;
            font-weight: 700;
            color: #54203F;
            line-height: 1.3;
        }
        .hist-badge-existing {
            background: #EAF7EE;
            color: #0D8253;
            border: 1px solid rgba(13, 130, 83, 0.2);
            border-radius: 20px;
            font-size: 11px;
            font-weight: 600;
            padding: 2px 8px;
            display: inline-block;
            margin-top: 2px;
        }
        .hist-metric-card {
            background: #FFFFFF;
            border: 1px solid #EBD3DC;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 2px 8px rgba(84, 32, 63, 0.03);
            margin-bottom: 20px;
        }
        .hist-metric-top {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 8px;
        }
        .hist-metric-icon {
            width: 28px;
            height: 28px;
            border-radius: 8px;
            background: #FCEDEA;
            border: 1px solid #EBD3DC;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #54203F;
        }
        .hist-metric-label {
            font-size: 12px;
            color: #806875;
            font-weight: 500;
        }
        .hist-metric-val {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 22px;
            font-weight: 800;
            color: #54203F;
            line-height: 1.2;
            margin-bottom: 4px;
        }
        .hist-metric-sub {
            font-size: 11.5px;
            color: #806875;
        }
        .hist-panel-card {
            background: #FFFFFF;
            border: 1px solid #EBD3DC;
            border-radius: 16px;
            padding: 20px 22px;
            box-shadow: 0 2px 10px rgba(84, 32, 63, 0.03);
            margin-bottom: 20px;
        }
        .hist-panel-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 14px;
            gap: 12px;
            flex-wrap: wrap;
        }
        .hist-panel-title-wrap {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .hist-panel-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 16px;
            font-weight: 800;
            color: #54203F;
            margin: 0;
        }
        .hist-panel-sub {
            font-size: 12px;
            color: #806875;
            margin-top: 2px;
        }
        .hist-time-card {
            background: #FFF8F5;
            border: 1px solid #EBD3DC;
            border-radius: 12px;
            padding: 12px 14px;
            transition: all 0.2s ease;
        }
        .hist-time-card:hover {
            border-color: #FB9590;
            box-shadow: 0 2px 8px rgba(84, 32, 63, 0.06);
        }
        .hist-time-date {
            font-size: 11px;
            color: #806875;
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 4px;
        }
        .hist-time-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 13.5px;
            font-weight: 700;
            color: #54203F;
            margin-bottom: 3px;
        }
        .hist-time-risk {
            font-size: 11.5px;
            color: #806875;
            margin-bottom: 6px;
        }
        .hist-callout-box {
            background: #FCEDEA;
            border: 1px solid #EBD3DC;
            border-radius: 12px;
            padding: 16px 18px;
            display: flex;
            align-items: flex-start;
            gap: 14px;
            margin-bottom: 12px;
        }
        .hist-callout-icon {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: #FFFFFF;
            border: 1px solid #FB9590;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #54203F;
            flex-shrink: 0;
            box-shadow: 0 2px 6px rgba(84, 32, 63, 0.05);
        }
        .hist-callout-text {
            font-size: 13px;
            color: #54203F;
            line-height: 1.5;
        }
        .hist-disclaimer {
            font-size: 11.5px;
            color: #806875;
            line-height: 1.5;
        }
        .hist-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12.5px;
        }
        .hist-table th {
            text-align: left;
            color: #806875;
            font-weight: 600;
            padding: 8px 10px;
            border-bottom: 1px solid #F2DFE6;
            font-size: 11.5px;
        }
        .hist-table td {
            padding: 10px 10px;
            border-bottom: 1px solid #FFF0F3;
            color: #54203F;
        }
        .hist-table tr:last-child td {
            border-bottom: none;
        }
        </style>
        """
    )

    # ============================================================
    # TOP HEADER SECTION
    # ============================================================
    render_html('<div class="hist-breadcrumb"><span class="brand-link">Renova</span> / <span>Patient History</span></div>')
    
    h_col1, h_col2, h_col3 = st.columns([2.2, 1.2, 0.9])
    with h_col1:
        render_html(
            """
            <div class="hist-title-wrap">
                <div class="hist-title-icon">
                    <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#54203F" stroke-width="2">
                        <circle cx="12" cy="12" r="10"/>
                        <polyline points="12 6 12 12 16 14"/>
                    </svg>
                </div>
                <div>
                    <h1 class="hist-title-text">Patient History</h1>
                    <div class="hist-subtitle-text">Track your patient's journey. Explore how clinical markers and predicted risk have changed over time.</div>
                </div>
            </div>
            """
        )

    with h_col2:
        selected_p = st.selectbox(
            "Search Patient",
            patient_options,
            index=patient_options.index(current_patient),
            key="hist_patient_search",
            label_visibility="collapsed",
        )
        if selected_p != current_patient:
            st.session_state.patient_id = selected_p
            st.rerun()

    with h_col3:
        st.download_button(
            label="Export History",
            data=csv_bytes,
            file_name=f"renova_patient_{current_patient}_history.csv",
            mime="text/csv",
            key="hist_btn_export",
            use_container_width=True,
        )

    render_html("<div style='height: 6px;'></div>")

    # ============================================================
    # PATIENT OVERVIEW CARD (FULL-WIDTH)
    # ============================================================
    risk_delta_sign = "↓ " if risk_diff <= 0 else "↑ +"
    risk_delta_color = "#0D8253" if risk_diff <= 0 else "#B32641"
    risk_delta_str = f"{risk_delta_sign}{risk_diff:.1f}%"

    render_html(
        f"""
        <div class="hist-patient-card">
            <div class="hist-p-identity">
                <div class="hist-p-avatar">
                    <svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="#54203F" stroke-width="1.8">
                        <path d="M6.5 3.5 C3.5 3.5 2 7 2 10.5 C2 15 3.8 18 6.5 18 C8.2 18 9.2 15.5 8.3 11 C7.8 8.8 8 6.5 6.5 3.5 Z"/>
                        <path d="M16.5 3.5 C19.5 3.5 21 7 21 10.5 C21 15 19.2 18 16.5 18 C14.8 18 13.8 15.5 14.7 11 C15.2 8.8 15 6.5 16.5 3.5 Z"/>
                    </svg>
                </div>
                <div>
                    <div style="font-size: 11px; color: #806875;">Patient ID</div>
                    <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 17px; font-weight: 800; color: #54203F;">{patient_id_label}</div>
                    <span class="hist-badge-existing">Existing Patient</span>
                </div>
            </div>

            <div class="hist-v-divider"></div>

            <div class="hist-info-item">
                <div class="hist-info-icon">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#806875" stroke-width="1.8">
                        <circle cx="12" cy="7" r="4"/><path d="M5.5 21a8.5 8.5 0 0 1 13 0"/>
                    </svg>
                </div>
                <div>
                    <div class="hist-info-label">Age</div>
                    <div class="hist-info-val">{patient_age}</div>
                </div>
            </div>

            <div class="hist-info-item">
                <div class="hist-info-icon">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#806875" stroke-width="1.8">
                        <circle cx="10" cy="14" r="5"/><path d="m14 10 6-6m0 0h-4m4 0v4"/>
                    </svg>
                </div>
                <div>
                    <div class="hist-info-label">Gender</div>
                    <div class="hist-info-val">{patient_gender}</div>
                </div>
            </div>

            <div class="hist-v-divider"></div>

            <div class="hist-info-item">
                <div class="hist-info-icon">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#806875" stroke-width="1.8">
                        <rect width="18" height="18" x="3" y="4" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>
                    </svg>
                </div>
                <div>
                    <div class="hist-info-label">First Visit</div>
                    <div class="hist-info-val">{first_date_str}</div>
                </div>
            </div>

            <div class="hist-info-item">
                <div class="hist-info-icon">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#806875" stroke-width="1.8">
                        <rect width="18" height="18" x="3" y="4" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>
                    </svg>
                </div>
                <div>
                    <div class="hist-info-label">Latest Update</div>
                    <div class="hist-info-val">{latest_date_str}</div>
                </div>
            </div>

            <div class="hist-v-divider"></div>

            <div style="display: flex; align-items: center; gap: 12px;">
                <svg width="56" height="56" viewBox="0 0 56 56" style="transform: rotate(-90deg);">
                    <circle cx="28" cy="28" r="{c_radius}" fill="none" stroke="#F4E8EB" stroke-width="5.5"/>
                    <circle cx="28" cy="28" r="{c_radius}" fill="none" stroke="{c_stroke}" stroke-width="5.5"
                            stroke-dasharray="{c_circ:.2f}" stroke-dashoffset="{c_dashoffset:.2f}"
                            stroke-linecap="round"/>
                </svg>
                <div>
                    <div style="font-size: 11px; color: #806875;">Latest CKD Risk</div>
                    <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 18px; font-weight: 800; color: #54203F;">{latest_risk:.2f}%</div>
                    <span style="display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 600; color: {c_stroke};">
                        ● {latest_cat}
                    </span>
                </div>
            </div>

            <div class="hist-v-divider"></div>

            <div>
                <div style="font-size: 11px; color: #806875;">Risk Change</div>
                <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 16.5px; font-weight: 800; color: {risk_delta_color};">{risk_delta_str}</div>
                <div style="font-size: 11px; color: #806875;">(vs. earliest record)</div>
            </div>
        </div>
        """
    )

    # ============================================================
    # 4 SUMMARY METRIC CARDS
    # ============================================================
    m_c1, m_c2, m_c3, m_c4 = st.columns(4)

    with m_c1:
        render_html(
            f"""
            <div class="hist-metric-card">
                <div class="hist-metric-top">
                    <div class="hist-metric-icon">
                        <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                            <polyline points="14 2 14 8 20 8"/>
                        </svg>
                    </div>
                    <span class="hist-metric-label">Total Records</span>
                </div>
                <div class="hist-metric-val">{total_records}</div>
                <div class="hist-metric-sub">Clinical visits & reports</div>
            </div>
            """
        )

    with m_c2:
        render_html(
            f"""
            <div class="hist-metric-card">
                <div class="hist-metric-top">
                    <div class="hist-metric-icon">
                        <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
                            <rect width="18" height="18" x="3" y="4" rx="2" ry="2"/>
                            <line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/>
                            <line x1="3" y1="10" x2="21" y2="10"/>
                        </svg>
                    </div>
                    <span class="hist-metric-label">Latest Clinical Record</span>
                </div>
                <div class="hist-metric-val" style="font-size: 19px;">{latest_date_str}</div>
                <div class="hist-metric-sub">Most recent visit</div>
            </div>
            """
        )

    with m_c3:
        st_color3 = "#0D8253" if latest_risk < 40.0 else "#B32641"
        render_html(
            f"""
            <div class="hist-metric-card">
                <div class="hist-metric-top">
                    <div class="hist-metric-icon">
                        <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M2 3v18h19"/><path d="M5.5 13.5 10 9l4 4 6-6"/>
                        </svg>
                    </div>
                    <span class="hist-metric-label">Latest CKD Risk</span>
                </div>
                <div class="hist-metric-val">{latest_risk:.2f}%</div>
                <div class="hist-metric-sub" style="color: {st_color3}; font-weight: 600;">● {latest_cat}</div>
            </div>
            """
        )

    with m_c4:
        st_color4 = "#0D8253" if earliest_risk < 40.0 else "#B32641"
        render_html(
            f"""
            <div class="hist-metric-card">
                <div class="hist-metric-top">
                    <div class="hist-metric-icon">
                        <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M2 3v18h19"/><path d="M5.5 13.5 10 9l4 4 6-6"/>
                        </svg>
                    </div>
                    <span class="hist-metric-label">Earliest CKD Risk</span>
                </div>
                <div class="hist-metric-val">{earliest_risk:.2f}%</div>
                <div class="hist-metric-sub" style="color: {st_color4}; font-weight: 600;">● {earliest_cat}</div>
            </div>
            """
        )

    # ============================================================
    # MAIN 2-COLUMN CLINICAL DASHBOARD
    # ============================================================
    col_left, col_right = st.columns([1.65, 1.0])

    # ------------------------------------------------------------
    # LEFT COLUMN: TREND CHARTS & TIMELINE
    # ------------------------------------------------------------
    with col_left:

        # --------------------------------------------------------
        # CARD 1: CKD RISK TREND OVER TIME
        # --------------------------------------------------------
        render_html(
            """
            <div class="hist-panel-card" style="margin-bottom: 18px; padding-bottom: 14px;">
                <div class="hist-panel-header" style="margin-bottom: 6px;">
                    <div class="hist-panel-title-wrap">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#54203F" stroke-width="2">
                            <path d="M2 3v18h19"/><path d="M5.5 13.5 10 9l4 4 6-6"/>
                        </svg>
                        <div>
                            <div class="hist-panel-title">CKD Risk Trend Over Time</div>
                            <div class="hist-panel-sub">Track how the predicted risk has evolved across visits.</div>
                        </div>
                    </div>
                </div>
            """
        )

        # Time range filter controls
        tf_c1, tf_c2, tf_c3, tf_c4 = st.columns([3.5, 1.2, 1.2, 1.0])
        curr_tf = st.session_state.get("hist_time_filter", "All")
        with tf_c2:
            if st.button("6 Months", key="btn_tf_6m", use_container_width=True):
                st.session_state["hist_time_filter"] = "6 Months"
                st.rerun()
        with tf_c3:
            if st.button("1 Year", key="btn_tf_1y", use_container_width=True):
                st.session_state["hist_time_filter"] = "1 Year"
                st.rerun()
        with tf_c4:
            if st.button("All", key="btn_tf_all", use_container_width=True):
                st.session_state["hist_time_filter"] = "All"
                st.rerun()

        # Apply time filter
        risk_df = trajectory[["_twin_time", "CKD_Risk_Percentage"]].dropna(subset=["CKD_Risk_Percentage"]).copy()
        if not risk_df.empty and curr_tf != "All":
            max_dt = risk_df["_twin_time"].max()
            if curr_tf == "6 Months":
                risk_df = risk_df[risk_df["_twin_time"] >= max_dt - pd.DateOffset(months=6)]
            elif curr_tf == "1 Year":
                risk_df = risk_df[risk_df["_twin_time"] >= max_dt - pd.DateOffset(years=1)]

        if not risk_df.empty:
            r_fig = go.Figure()
            # Area fill under curve
            r_fig.add_trace(go.Scatter(
                x=risk_df["_twin_time"],
                y=risk_df["CKD_Risk_Percentage"],
                mode="lines+markers",
                line=dict(color="#852E4E", width=2.4),
                marker=dict(size=6, color="#852E4E"),
                fill="tozeroy",
                fillcolor="rgba(235, 211, 220, 0.45)",
                hovertemplate="<b>Risk: %{y:.2f}%</b><br>Date: %{x|%d %b %Y}<extra></extra>",
                name="CKD Risk",
            ))

            # Callout annotation on latest point
            last_x = risk_df["_twin_time"].iloc[-1]
            last_y = risk_df["CKD_Risk_Percentage"].iloc[-1]
            r_fig.add_annotation(
                x=last_x,
                y=last_y,
                text=f"<b>{last_y:.2f}%</b><br><span style='font-size:10px;'>Latest</span>",
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=1.5,
                arrowcolor="#54203F",
                ax=-24,
                ay=-36,
                font=dict(family="Plus Jakarta Sans", size=11, color="#FFFFFF"),
                bgcolor="#54203F",
                bordercolor="#54203F",
                borderwidth=1,
                borderpad=5,
            )

            max_risk_y = max(6.0, float(risk_df["CKD_Risk_Percentage"].max()) * 1.35)
            r_fig.update_layout(
                xaxis=dict(
                    title="",
                    tickfont=dict(family="Inter", size=11, color="#806875"),
                    showgrid=False,
                ),
                yaxis=dict(
                    title="Predicted Risk",
                    title_font=dict(family="Inter", size=11, color="#806875"),
                    tickfont=dict(family="JetBrains Mono", size=11, color="#806875"),
                    ticksuffix="%",
                    range=[0, max_risk_y],
                    gridcolor="#F7E2E2",
                    gridwidth=1,
                    zeroline=True,
                    zerolinecolor="#EBD3DC",
                ),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                height=270,
                margin=dict(l=45, r=25, t=25, b=25),
                hovermode="x unified",
                showlegend=False,
            )
            st.plotly_chart(r_fig, use_container_width=True)
        else:
            st.info("No risk predictions available for this time filter.")

        render_html("</div>")

        # --------------------------------------------------------
        # CARD 2: CLINICAL PARAMETER TRENDS (DUAL-AXIS)
        # --------------------------------------------------------
        render_html(
            """
            <div class="hist-panel-card" style="margin-bottom: 18px; padding-bottom: 14px;">
                <div class="hist-panel-header" style="margin-bottom: 6px;">
                    <div class="hist-panel-title-wrap">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#54203F" stroke-width="2">
                            <path d="M2 3v18h19"/><path d="M5.5 13.5 10 9l4 4 6-6"/>
                        </svg>
                        <div>
                            <div class="hist-panel-title">Clinical Parameter Trends</div>
                            <div class="hist-panel-sub">Explore how key clinical markers have changed over time.</div>
                        </div>
                    </div>
                </div>
            """
        )

        p_sel_col1, p_sel_col2 = st.columns([2.5, 1.5])
        with p_sel_col2:
            param_choice = st.selectbox(
                "Parameter",
                ["Serum Creatinine", "Blood Pressure", "Hemoglobin", "Blood Urea / BUN", "Albumin", "Sodium", "Potassium", "WBC Count", "RBC Count"],
                key="hist_param_choice",
                label_visibility="collapsed"
            )

        # Plot parameter chart
        p_fig = go.Figure()
        if param_choice == "Serum Creatinine":
            sc_data = trajectory[["_twin_time", "Creatinine", "eGFR"]].dropna(subset=["Creatinine"])
            p_fig.add_trace(go.Scatter(
                x=sc_data["_twin_time"],
                y=sc_data["Creatinine"],
                mode="lines+markers",
                name="Creatinine (mg/dL)",
                line=dict(color="#852E4E", width=2.2),
                marker=dict(size=6, color="#852E4E"),
                hovertemplate="Creatinine: %{y:.2f} mg/dL<extra></extra>",
            ))
            p_fig.add_trace(go.Scatter(
                x=sc_data["_twin_time"],
                y=sc_data["eGFR"],
                mode="lines+markers",
                name="eGFR (mL/min/1.73m²)",
                line=dict(color="#0D8253", width=2.2),
                marker=dict(size=6, color="#0D8253"),
                yaxis="y2",
                hovertemplate="eGFR: %{y:.1f} mL/min<extra></extra>",
            ))
            p_fig.update_layout(
                yaxis=dict(
                    title="Creatinine (mg/dL)",
                    title_font=dict(color="#852E4E", size=11),
                    tickfont=dict(family="JetBrains Mono", color="#852E4E", size=11),
                    gridcolor="#F7E2E2",
                    zeroline=False,
                ),
                yaxis2=dict(
                    title="eGFR (mL/min/1.73m²)",
                    title_font=dict(color="#0D8253", size=11),
                    tickfont=dict(family="JetBrains Mono", color="#0D8253", size=11),
                    overlaying="y",
                    side="right",
                    gridcolor="rgba(0,0,0,0)",
                    zeroline=False,
                ),
            )
        else:
            p_map = {
                "Blood Pressure": ("Blood_Pressure", "mmHg", "#852E4E"),
                "Hemoglobin": ("Hemoglobin", "g/dL", "#A33757"),
                "Blood Urea / BUN": ("BUN", "mg/dL", "#852E4E"),
                "Albumin": ("Al", "scale 0-5", "#0D8253"),
                "Sodium": ("Sod", "mEq/L", "#852E4E"),
                "Potassium": ("Pot", "mEq/L", "#0D8253"),
                "WBC Count": ("Wbcc", "cells/μL", "#852E4E"),
                "RBC Count": ("Rbcc", "million/μL", "#0D8253"),
            }
            col_name, unit_str, color_hex = p_map[param_choice]
            sub_p = trajectory[["_twin_time", col_name]].dropna()
            p_fig.add_trace(go.Scatter(
                x=sub_p["_twin_time"],
                y=sub_p[col_name],
                mode="lines+markers",
                name=f"{param_choice} ({unit_str})",
                line=dict(color=color_hex, width=2.2),
                marker=dict(size=6, color=color_hex),
                hovertemplate=f"{param_choice}: %{{y:.2f}} {unit_str}<extra></extra>",
            ))
            p_fig.update_layout(
                yaxis=dict(
                    title=f"{param_choice} ({unit_str})",
                    title_font=dict(color="#54203F", size=11),
                    tickfont=dict(family="JetBrains Mono", color="#806875", size=11),
                    gridcolor="#F7E2E2",
                    zeroline=False,
                )
            )

        p_fig.update_layout(
            xaxis=dict(
                title="",
                tickfont=dict(family="Inter", size=11, color="#806875"),
                showgrid=False,
            ),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            height=250,
            margin=dict(l=45, r=45, t=30, b=25),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        )
        st.plotly_chart(p_fig, use_container_width=True)
        render_html("</div>")

        # --------------------------------------------------------
        # CARD 3: CLINICAL TIMELINE
        # --------------------------------------------------------
        render_html(
            """
            <div class="hist-panel-card" style="margin-bottom: 20px;">
                <div class="hist-panel-header" style="margin-bottom: 14px;">
                    <div class="hist-panel-title-wrap">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#54203F" stroke-width="2">
                            <circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>
                        </svg>
                        <div>
                            <div class="hist-panel-title">Clinical Timeline</div>
                            <div class="hist-panel-sub">Chronological view of all available records.</div>
                        </div>
                    </div>
                </div>
            """
        )

        # Render 4 timeline cards
        t_cards_n = min(4, len(trajectory))
        t_indices = list(range(len(trajectory) - 1, max(-1, len(trajectory) - 1 - t_cards_n), -1))
        t_cols = st.columns(len(t_indices))
        labels_map = ["Latest Visit", "Follow-up Visit", "Routine Checkup", "Initial Visit"]

        for i, idx in enumerate(t_indices):
            row_t = trajectory.iloc[idx]
            dt_t = row_t["_twin_time"]
            dt_str = dt_t.strftime("%d %b %Y") if pd.notna(dt_t) else f"Visit {idx+1}"
            r_val = row_t.get("CKD_Risk_Percentage")
            has_pred = pd.notna(r_val)
            r_str = f"{r_val:.2f}%" if has_pred else "Not Available"
            title_lbl = labels_map[i] if i < len(labels_map) else f"Visit {idx+1}"
            badge_html = '<span style="background: #EAF7EE; color: #0D8253; font-size: 10.5px; font-weight: 600; padding: 2px 7px; border-radius: 12px; border: 1px solid rgba(13, 130, 83, 0.2);">Prediction Available</span>' if has_pred else '<span style="background: #F4E8EB; color: #806875; font-size: 10.5px; font-weight: 500; padding: 2px 7px; border-radius: 12px; border: 1px solid #EBD3DC;">Not Available</span>'

            with t_cols[i]:
                render_html(
                    f"""
                    <div class="hist-time-card">
                        <div class="hist-time-date">
                            <span>● {dt_str}</span>
                            <span style="font-size: 13px; color: #54203F;">›</span>
                        </div>
                        <div class="hist-time-title">{title_lbl}</div>
                        <div class="hist-time-risk">CKD risk: <strong>{r_str}</strong></div>
                        {badge_html}
                    </div>
                    """
                )

        # Expandable complete history table
        with st.expander(f"View Complete Clinical History ({total_records} Records)", expanded=False):
            st.dataframe(export_df, use_container_width=True, hide_index=True)

        render_html("</div>")

    # ------------------------------------------------------------
    # RIGHT COLUMN: COMPARE RECORDS & INSIGHTS
    # ------------------------------------------------------------
    with col_right:

        # --------------------------------------------------------
        # CARD 1: COMPARE PATIENT RECORDS
        # --------------------------------------------------------
        render_html(
            """
            <div class="hist-panel-card" style="margin-bottom: 18px;">
                <div class="hist-panel-header" style="margin-bottom: 12px;">
                    <div class="hist-panel-title-wrap">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#54203F" stroke-width="2">
                            <circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/>
                            <path d="M13 6h3a2 2 0 0 1 2 2v7"/><path d="M11 18H8a2 2 0 0 1-2-2V9"/>
                        </svg>
                        <div>
                            <div class="hist-panel-title">Compare Patient Records</div>
                            <div class="hist-panel-sub">View and compare clinical parameters between two visits.</div>
                        </div>
                    </div>
                </div>
            """
        )

        date_options = []
        for idx, r in trajectory.iterrows():
            t_val = r["_twin_time"]
            d_str = t_val.strftime("%d %b %Y") if pd.notna(t_val) else f"Visit #{idx+1}"
            date_options.append((idx, d_str))

        cmp_c1, cmp_c2 = st.columns(2)
        default_prev_idx = max(0, len(date_options) - 2) if len(date_options) > 1 else 0
        default_latest_idx = len(date_options) - 1

        with cmp_c1:
            render_html("<div style='font-size: 11.5px; color: #806875; margin-bottom: 3px;'>Previous Visit</div>")
            sel_prev_tuple = st.selectbox(
                "Previous Visit",
                date_options,
                index=default_prev_idx,
                format_func=lambda x: x[1],
                key="cmp_sel_prev",
                label_visibility="collapsed"
            )

        with cmp_c2:
            render_html("<div style='font-size: 11.5px; color: #806875; margin-bottom: 3px;'>Latest Visit</div>")
            sel_latest_tuple = st.selectbox(
                "Latest Visit",
                date_options,
                index=default_latest_idx,
                format_func=lambda x: x[1],
                key="cmp_sel_latest",
                label_visibility="collapsed"
            )

        # Build comparison rows
        row_prev = trajectory.iloc[sel_prev_tuple[0]]
        row_curr = trajectory.iloc[sel_latest_tuple[0]]

        params_to_compare = [
            ("Serum Creatinine", "Creatinine", "mg/dL", True),    # lower is better
            ("Blood Pressure", "Blood_Pressure", "mmHg", True),    # lower is better
            ("Hemoglobin", "Hemoglobin", "g/dL", False),          # higher is better
            ("Albumin", "Al", "scale", True),                     # lower is better
            ("Blood Urea / BUN", "BUN", "mg/dL", True),           # lower is better
            ("Sodium", "Sod", "mEq/L", None),
            ("Potassium", "Pot", "mEq/L", None),
        ]

        table_rows_html = ""
        for p_label, col_key, unit_lbl, lower_is_good in params_to_compare:
            val_p = row_prev.get(col_key)
            val_c = row_curr.get(col_key)

            if pd.notna(val_p) and pd.notna(val_c):
                p_f = float(val_p)
                c_f = float(val_c)
                diff = c_f - p_f
                pct_change = (diff / p_f * 100.0) if p_f != 0 else 0.0

                if abs(diff) < 1e-4:
                    chg_html = "<span style='color: #806875;'>— 0.0</span>"
                elif diff < 0:
                    chg_color = "#0D8253" if lower_is_good is True else ("#B32641" if lower_is_good is False else "#54203F")
                    chg_html = f"<span style='color: {chg_color}; font-weight: 600;'>↓ {diff:.2f} ({pct_change:.1f}%)</span>"
                else:
                    chg_color = "#0D8253" if lower_is_good is False else ("#B32641" if lower_is_good is True else "#54203F")
                    chg_html = f"<span style='color: {chg_color}; font-weight: 600;'>↑ +{diff:.2f} (+{pct_change:.1f}%)</span>"

                table_rows_html += f"<tr><td><strong>{p_label}</strong> <span style='font-size: 10.5px; color: #806875;'>({unit_lbl})</span></td><td>{p_f:.2f}</td><td>{c_f:.2f}</td><td>{chg_html}</td></tr>"
            else:
                table_rows_html += f"<tr><td><strong>{p_label}</strong></td><td colspan='3' style='color: #806875; font-style: italic;'>Measurement not available</td></tr>"

        render_html(
            f"""
            <table class="hist-table" style="margin-top: 10px;">
                <thead>
                    <tr>
                        <th>Parameter</th>
                        <th>Previous</th>
                        <th>Latest</th>
                        <th>Change</th>
                    </tr>
                </thead>
                <tbody>
                    {table_rows_html}
                </tbody>
            </table>
            </div>
            """
        )

        # --------------------------------------------------------
        # CARD 2: SCENARIO INSIGHTS
        # --------------------------------------------------------
        render_html(
            """
            <div class="hist-panel-card" style="margin-bottom: 20px;">
                <div class="hist-panel-header" style="margin-bottom: 12px;">
                    <div class="hist-panel-title-wrap">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#54203F" stroke-width="2">
                            <circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/>
                            <line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/>
                            <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/>
                            <line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/>
                            <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>
                        </svg>
                        <div>
                            <div class="hist-panel-title">Scenario Insights</div>
                        </div>
                    </div>
                </div>
            """
        )

        # Dynamic narrative
        if abs(risk_diff) < 0.05:
            insight_narrative = f"The patient's predicted CKD risk remained steady at <strong>{latest_risk:.2f}%</strong> between the recorded visits."
        elif risk_diff < 0:
            insight_narrative = f"The patient's predicted CKD risk decreased by <strong>{abs(risk_diff):.1f} percentage points</strong> compared to the earliest record (<strong>{earliest_risk:.2f}% → {latest_risk:.2f}%</strong>)."
        else:
            insight_narrative = f"The patient's predicted CKD risk increased by <strong>{risk_diff:.1f} percentage points</strong> compared to the earliest record (<strong>{earliest_risk:.2f}% → {latest_risk:.2f}%</strong>)."

        render_html(
            f"""
            <div class="hist-callout-box">
                <div class="hist-callout-icon">
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#54203F" stroke-width="2">
                        <circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>
                    </svg>
                </div>
                <div class="hist-callout-text">{insight_narrative}</div>
            </div>
            <div class="hist-disclaimer">
                This comparison is based on historical model predictions and does not imply causation or replace clinical judgment.
            </div>
            </div>
            """
        )


# ============================================================
# DIGITAL TWIN
# ============================================================

# ============================================================
# DIGITAL TWIN
# ============================================================

elif page == "Digital Twin":

    # ============================================================
    # DIGITAL TWIN CLINICAL ANALYTICS WORKSPACE
    # ============================================================

    def calculate_egfr(scr: float, age: int = 55, gender: str = "Male") -> tuple[float, str]:
        """
        Calculate eGFR using the 2021 CKD-EPI Creatinine equation (without race).
        Returns (egfr_value, ckd_stage_label).
        """
        if scr is None or scr <= 0:
            return 90.0, "Stage 1 (Normal / Preserved)"
        
        is_female = str(gender).strip().lower() == "female"
        kappa = 0.7 if is_female else 0.9
        alpha = -0.241 if is_female else -0.302
        gender_mult = 1.012 if is_female else 1.0
        
        scr_ratio = float(scr) / kappa
        min_ratio = min(scr_ratio, 1.0)
        max_ratio = max(scr_ratio, 1.0)
        
        egfr = 142.0 * (min_ratio ** alpha) * (max_ratio ** (-1.200)) * (0.9938 ** age) * gender_mult
        egfr = round(float(egfr), 1)
        
        if egfr >= 90:
            stage = "Stage 1 (Normal / Preserved)"
        elif egfr >= 60:
            stage = "Stage 2 (Mild Decrease)"
        elif egfr >= 45:
            stage = "Stage 3a (Mild-Mod Decrease)"
        elif egfr >= 30:
            stage = "Stage 3b (Mod-Severe Decrease)"
        elif egfr >= 15:
            stage = "Stage 4 (Severe Decrease)"
        else:
            stage = "Stage 5 (Kidney Failure)"
            
        return egfr, stage

    def render_twin_gauge_svg(risk_score: Optional[float], label: str, sublabel: str, is_simulated: bool = False) -> str:
        """Render a circular SVG risk gauge matching Renova clinical design system."""
        radius = 42
        circ = 2 * 3.14159265 * radius  # ~263.89
        
        if risk_score is None:
            # Neutral Pending State
            dash_array = "4 4"
            dash_offset = 0
            stroke_color = "#EAD1D4"
            text_val = "—%"
            color_style = "color: #806875;"
        else:
            dash_array = f"{circ:.2f}"
            clamped_score = max(0.0, min(1.0, float(risk_score)))
            dash_offset = circ * (1.0 - clamped_score)
            pct = clamped_score * 100.0
            if clamped_score >= 0.40:
                stroke_color = "#B32641"  # Clinical critical / higher risk
                color_style = "color: #B32641;"
            else:
                stroke_color = "#0D8253"  # Clinical success / lower risk
                color_style = "color: #0D8253;"
            text_val = f"{pct:.1f}%"
            
        return f"""
        <div class="twin-gauge-col">
            <svg width="104" height="104" viewBox="0 0 104 104" style="transform: rotate(-90deg);">
                <circle cx="52" cy="52" r="{radius}" fill="none" stroke="#F4E8EB" stroke-width="8"/>
                <circle cx="52" cy="52" r="{radius}" fill="none" stroke="{stroke_color}" stroke-width="8"
                        stroke-dasharray="{dash_array}" stroke-dashoffset="{dash_offset}"
                        stroke-linecap="round" style="transition: stroke-dashoffset 0.6s ease;"/>
            </svg>
            <div style="position: relative; margin-top: -68px; height: 68px; display: flex; flex-direction: column; align-items: center; justify-content: center;">
                <div style="font-family: 'Plus Jakarta Sans', -apple-system, sans-serif; font-size: 18px; font-weight: 800; {color_style}">
                    {text_val}
                </div>
            </div>
            <div class="twin-gauge-label">{label}</div>
            <div class="twin-gauge-sub">{sublabel}</div>
        </div>
        """

    def create_twin_comparison_chart(baseline_risk: float, sim_risk: Optional[float]) -> go.Figure:
        """Create comparison chart showing Baseline vs Simulated CKD risk."""
        base_pct = baseline_risk * 100.0
        fig = go.Figure()
        
        # 40% Decision threshold horizontal line
        fig.add_hline(
            y=40.0,
            line_dash="dash",
            line_color="#B32641",
            line_width=1.5,
            annotation_text="Decision Threshold (40%)",
            annotation_position="top right",
            annotation_font=dict(size=11, color="#B32641", family="Inter"),
        )
        
        if sim_risk is None:
            fig.add_trace(go.Bar(
                x=["Baseline State", "Simulated State"],
                y=[base_pct, 0],
                text=[f"{base_pct:.1f}%", "Pending"],
                textposition=["outside", "outside"],
                textfont=dict(family="JetBrains Mono", size=13, color="#4C1D3D"),
                marker=dict(
                    color=["#852E4E", "rgba(234, 209, 212, 0.3)"],
                    line=dict(color=["#4C1D3D", "#EAD1D4"], width=[1.5, 1.5]),
                ),
                width=[0.38, 0.38],
                showlegend=False,
                hovertemplate="<b>%{x}</b><br>Risk: %{text}<extra></extra>",
            ))
        else:
            sim_pct = sim_risk * 100.0
            sim_color = "#B32641" if sim_risk >= 0.40 else "#0D8253"
            diff_pp = sim_pct - base_pct
            
            fig.add_trace(go.Bar(
                x=["Baseline State", "Simulated State"],
                y=[base_pct, sim_pct],
                text=[f"{base_pct:.1f}%", f"{sim_pct:.1f}%"],
                textposition=["outside", "outside"],
                textfont=dict(family="JetBrains Mono", size=13, color="#4C1D3D"),
                marker=dict(
                    color=["#852E4E", sim_color],
                    line=dict(color=["#4C1D3D", sim_color], width=1.5),
                ),
                width=[0.38, 0.38],
                showlegend=False,
                hovertemplate="<b>%{x}</b><br>Risk: %{y:.2f}%<extra></extra>",
            ))
            
            delta_sign = "+" if diff_pp >= 0 else ""
            delta_color = "#B32641" if diff_pp > 0 else "#0D8253"
            fig.add_annotation(
                x=0.5,
                y=max(base_pct, sim_pct) + 6.0,
                text=f"Δ {delta_sign}{diff_pp:.1f} pp",
                showarrow=False,
                font=dict(family="JetBrains Mono", size=12, color=delta_color),
                bgcolor="#FFF8F5",
                bordercolor=delta_color,
                borderwidth=1,
                borderpad=4,
            )

        max_y = max(60.0, base_pct * 1.3, (sim_risk * 100.0 * 1.3) if sim_risk is not None else 0.0)
        max_y = min(100.0, max(50.0, max_y))

        fig.update_layout(
            title=dict(
                text="Baseline vs. Simulated CKD Risk",
                font=dict(family="Plus Jakarta Sans", size=14, color="#4C1D3D"),
                x=0.02,
                y=0.96,
            ),
            xaxis=dict(
                title="",
                tickfont=dict(family="Inter", size=12, color="#4C1D3D"),
                showgrid=False,
            ),
            yaxis=dict(
                title="Predicted Risk (%)",
                title_font=dict(family="Inter", size=11, color="#806875"),
                tickfont=dict(family="JetBrains Mono", size=11, color="#806875"),
                range=[0, max_y],
                gridcolor="#F7E2E2",
                gridwidth=1,
                zeroline=True,
                zerolinecolor="#EAD1D4",
            ),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            height=320,
            margin=dict(l=45, r=25, t=45, b=35),
        )
        return fig

    # Inject page styles
    st.markdown(
        """
        <style>
        .twin-breadcrumb {
            font-size: 13px;
            font-weight: 500;
            color: #806875;
            margin-bottom: 6px;
            letter-spacing: 0.3px;
        }
        .twin-breadcrumb .brand-link {
            color: #A33757;
            font-weight: 600;
        }
        .twin-page-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 16px;
            gap: 16px;
            flex-wrap: wrap;
        }
        .twin-title-wrap {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .twin-title-icon {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: #FCEDEA;
            border: 1px solid #EAD1D4;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 2px 8px rgba(76, 29, 61, 0.06);
            flex-shrink: 0;
        }
        .twin-title-text {
            font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
            font-size: 24px;
            font-weight: 800;
            color: #4C1D3D;
            line-height: 1.2;
            margin: 0;
        }
        .twin-subtitle-text {
            font-size: 13px;
            color: #806875;
            margin-top: 3px;
        }
        .twin-patient-card {
            background: #FFFFFF;
            border: 1px solid #EAD1D4;
            border-radius: 16px;
            padding: 16px 22px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(76, 29, 61, 0.04);
            gap: 16px;
            flex-wrap: wrap;
        }
        .twin-patient-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .twin-patient-avatar {
            width: 46px;
            height: 46px;
            border-radius: 50%;
            background: #FCEDEA;
            border: 1.5px solid #FB9590;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 10px rgba(251, 149, 144, 0.25);
            flex-shrink: 0;
        }
        .twin-patient-id {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 16.5px;
            font-weight: 800;
            color: #4C1D3D;
            margin-bottom: 4px;
        }
        .twin-meta-row {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .twin-meta-pill {
            background: #FFF8F5;
            border: 1px solid #EAD1D4;
            border-radius: 10px;
            padding: 2px 9px;
            font-size: 11.5px;
            color: #806875;
            font-weight: 500;
        }
        .twin-status-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(13, 130, 83, 0.08);
            border: 1px solid rgba(13, 130, 83, 0.25);
            color: #0D8253;
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
        }
        .twin-panel-card {
            background: #FFFFFF;
            border: 1px solid #EAD1D4;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 2px 10px rgba(76, 29, 61, 0.03);
            margin-bottom: 18px;
        }
        .twin-panel-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
            border-bottom: 1px solid #F7E2E2;
            padding-bottom: 8px;
        }
        .twin-panel-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 15.5px;
            font-weight: 800;
            color: #4C1D3D;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .twin-panel-sub {
            font-size: 12px;
            color: #806875;
            margin-top: -6px;
            margin-bottom: 12px;
        }
        .twin-kidney-hero {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 12px 0 10px;
        }
        .twin-kidney-glow {
            width: 76px;
            height: 76px;
            border-radius: 50%;
            background: radial-gradient(circle, #FFF8F5 35%, #FCEDEA 100%);
            border: 2px solid #FB9590;
            box-shadow: 0 0 16px rgba(251, 149, 144, 0.28);
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 8px;
        }
        .twin-pill-stable {
            background: rgba(13, 130, 83, 0.08);
            border: 1px solid rgba(13, 130, 83, 0.25);
            color: #0D8253;
            font-size: 11px;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 12px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .twin-marker-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 9px 12px;
            border-radius: 8px;
            background: #FFF8F5;
            margin-bottom: 7px;
            border: 1px solid rgba(234, 209, 212, 0.6);
        }
        .twin-marker-name {
            font-size: 12.5px;
            font-weight: 600;
            color: #4C1D3D;
        }
        .twin-marker-meta {
            font-size: 11px;
            color: #806875;
        }
        .twin-marker-right {
            text-align: right;
            display: flex;
            flex-direction: column;
            align-items: flex-end;
        }
        .twin-marker-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
            font-weight: 700;
            color: #4C1D3D;
        }
        .twin-marker-pill {
            font-size: 10px;
            padding: 1px 6px;
            border-radius: 6px;
            font-weight: 600;
            background: #FCEDEA;
            color: #A33757;
            margin-top: 2px;
        }
        .twin-badge-mod {
            background: #852E4E;
            color: #FFFFFF;
            font-size: 9.5px;
            font-weight: 700;
            padding: 1px 6px;
            border-radius: 6px;
            letter-spacing: 0.4px;
            margin-left: 6px;
            vertical-align: middle;
        }
        .twin-gauges-wrap {
            display: flex;
            justify-content: space-around;
            align-items: center;
            padding: 8px 0 12px;
            gap: 12px;
        }
        .twin-gauge-col {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
        }
        .twin-gauge-label {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 12.5px;
            font-weight: 700;
            color: #4C1D3D;
            margin-top: 8px;
        }
        .twin-gauge-sub {
            font-size: 11px;
            color: #806875;
        }
        .twin-delta-container {
            background: #FFF8F5;
            border: 1px solid #EAD1D4;
            border-radius: 12px;
            padding: 12px 14px;
            margin-top: 10px;
        }
        .twin-delta-grid {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 6px;
        }
        .twin-delta-stat {
            font-family: 'JetBrains Mono', monospace;
            font-size: 13.5px;
            font-weight: 800;
        }
        .twin-delta-inc {
            color: #B32641;
        }
        .twin-delta-dec {
            color: #0D8253;
        }
        .twin-threshold-text {
            font-size: 11px;
            color: #806875;
            margin-top: 2px;
        }
        .twin-alert-box {
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 11.5px;
            margin-top: 8px;
            line-height: 1.4;
        }
        .twin-alert-box.pending {
            background: #FFF8F5;
            border: 1px dashed #EAD1D4;
            color: #806875;
        }
        .twin-alert-box.success {
            background: rgba(13, 130, 83, 0.08);
            border: 1px solid rgba(13, 130, 83, 0.25);
            color: #0D8253;
        }
        .twin-alert-box.warning {
            background: rgba(194, 98, 10, 0.08);
            border: 1px solid rgba(194, 98, 10, 0.25);
            color: #C2620A;
        }
        .twin-alert-box.critical {
            background: rgba(179, 38, 65, 0.08);
            border: 1px solid rgba(179, 38, 65, 0.25);
            color: #B32641;
        }
        .twin-insight-card {
            background: #FFF8F5;
            border-left: 3.5px solid #852E4E;
            border-top: 1px solid #EAD1D4;
            border-right: 1px solid #EAD1D4;
            border-bottom: 1px solid #EAD1D4;
            border-radius: 8px;
            padding: 11px 13px;
            font-size: 12.5px;
            line-height: 1.5;
            color: #2D1225;
            margin-bottom: 14px;
        }
        .twin-safety-disclaimer {
            background: #FCEDEA;
            border: 1px solid #EAD1D4;
            border-radius: 8px;
            padding: 9px 12px;
            font-size: 11px;
            color: #806875;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    required_features = [
        "Bp", "Sg", "Al", "Su", "Rbc", "Bu", "Sc", "Sod", "Pot", "Hemo", "Wbcc", "Rbcc", "Htn"
    ]
    feature_labels = {
        "Bp": "Blood Pressure (Bp)",
        "Sg": "Specific Gravity (Sg)",
        "Al": "Albumin (Al)",
        "Su": "Sugar (Su)",
        "Rbc": "Red Blood Cells (Rbc)",
        "Bu": "Blood Urea (Bu)",
        "Sc": "Serum Creatinine (Sc)",
        "Sod": "Sodium (Sod)",
        "Pot": "Potassium (Pot)",
        "Hemo": "Hemoglobin (Hemo)",
        "Wbcc": "White Blood Cell Count (Wbcc)",
        "Rbcc": "Red Blood Cell Count (Rbcc)",
        "Htn": "Hypertension (Htn)",
    }
    feature_units = {
        "Bp": "mmHg",
        "Sg": "",
        "Al": "grade (0-5)",
        "Su": "grade (0-5)",
        "Rbc": "1=Normal, 0=Abnormal",
        "Bu": "mg/dL",
        "Sc": "mg/dL",
        "Sod": "mEq/L",
        "Pot": "mEq/L",
        "Hemo": "g/dL",
        "Wbcc": "cells/µL",
        "Rbcc": "M/µL",
        "Htn": "1=Yes, 0=No",
    }

    # Reference clinical defaults
    reference_defaults = {
        "Bp": 120.0,
        "Sg": 1.020,
        "Al": 0.0,
        "Su": 0.0,
        "Rbc": 1.0,
        "Bu": 18.0,
        "Sc": 1.0,
        "Sod": 140.0,
        "Pot": 4.2,
        "Hemo": 14.0,
        "Wbcc": 7200.0,
        "Rbcc": 4.8,
        "Htn": 0.0,
    }

    # ============================================================
    # TOP HEADER & PATIENT WORKFLOW SELECTOR
    # ============================================================
    c_head1, c_head2 = st.columns([2.2, 1.2])
    with c_head1:
        st.markdown(
            """
            <div class="twin-breadcrumb"><span class="brand-link">Renova</span> / <span>Patient Simulation</span></div>
            <div class="twin-page-header">
                <div class="twin-title-wrap">
                    <div class="twin-title-icon">
                        <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#4C1D3D" stroke-width="1.8">
                            <path d="M6.5 3.5 C3.5 3.5 2 7 2 10.5 C2 15 3.8 18 6.5 18 C8.2 18 9.2 15.5 8.3 11 C7.8 8.8 8 6.5 6.5 3.5 Z"/>
                            <path d="M16.5 3.5 C19.5 3.5 21 7 21 10.5 C21 15 19.2 18 16.5 18 C14.8 18 13.8 15.5 14.7 11 C15.2 8.8 15 6.5 16.5 3.5 Z"/>
                        </svg>
                    </div>
                    <div>
                        <h2 class="twin-title-text">Patient Digital Twin</h2>
                        <div class="twin-subtitle-text">Explore how changes in clinical markers may influence the predicted CKD risk.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_head2:
        patient_mode = st.radio(
            "Select patient type",
            ["Existing Patient", "New Patient"],
            horizontal=True,
            key="twin_patient_mode",
        )

    # Locate Longitudinal Dataset
    APP_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = APP_DIR
    for candidate in [APP_DIR, *APP_DIR.parents]:
        if (candidate / "data" / "mimic" / "processed").is_dir():
            PROJECT_ROOT = candidate
            break

    DATA_DIR = PROJECT_ROOT / "data" / "mimic" / "processed"
    longitudinal_candidates = [
        DATA_DIR / "ckd_labeled_longitudinal.csv",
        DATA_DIR / "ckd_longitudinal.csv",
    ]
    longitudinal_path = next((p for p in longitudinal_candidates if p.exists()), None)

    observed_baseline = dict(reference_defaults)
    patient_age = 58
    patient_gender = "Male"
    last_update_str = "Recent lab panel"
    patient_df = None
    time_col = None
    feature_cols = {}

    # ============================================================
    # PATIENT DATA RESOLUTION
    # ============================================================
    if patient_mode == "Existing Patient":
        if longitudinal_path is None:
            st.error("Longitudinal patient dataset not found.")
            st.stop()

        @st.cache_data(show_spinner=False)
        def get_twin_columns(path_string):
            return list(pd.read_csv(path_string, nrows=0).columns)

        @st.cache_data(show_spinner=False)
        def load_twin_data(path_string, usecols):
            return pd.read_csv(path_string, usecols=usecols, nrows=100000, low_memory=False)

        columns = get_twin_columns(str(longitudinal_path))

        def find_column(candidates):
            lower_map = {str(col).lower(): col for col in columns}
            for candidate in candidates:
                if candidate.lower() in lower_map:
                    return lower_map[candidate.lower()]
            return None

        subject_col = find_column(["subject_id", "subjectid", "patient_id", "patientid", "hadm_id"])
        time_col = find_column(["charttime", "chart_time", "anchor_time", "event_time", "timestamp", "datetime", "date"])

        feature_candidates = {
            "Bp": ["Bp", "bp", "blood_pressure", "systolic_bp", "sbp"],
            "Sg": ["Sg", "sg", "specific_gravity"],
            "Al": ["Al", "al", "albumin"],
            "Su": ["Su", "su", "sugar"],
            "Rbc": ["Rbc", "rbc"],
            "Bu": ["Bu", "bu", "bun", "blood_urea", "blood_urea_nitrogen"],
            "Sc": ["Sc", "sc", "creatinine", "serum_creatinine"],
            "Sod": ["Sod", "sod", "sodium"],
            "Pot": ["Pot", "pot", "potassium"],
            "Hemo": ["Hemo", "hemo", "hemoglobin"],
            "Wbcc": ["Wbcc", "wbcc", "wbc", "white_blood_cell_count"],
            "Rbcc": ["Rbcc", "rbcc", "rbc_count", "red_blood_cell_count"],
            "Htn": ["Htn", "htn", "hypertension"],
        }
        for feat, cands in feature_candidates.items():
            feature_cols[feat] = find_column(cands)

        if subject_col is None:
            st.error("Could not find a patient identifier in the dataset.")
            st.stop()

        required_columns = [subject_col]
        if time_col is not None:
            required_columns.append(time_col)
        for col in feature_cols.values():
            if col is not None and col not in required_columns:
                required_columns.append(col)

        longitudinal_df = load_twin_data(str(longitudinal_path), required_columns)

        patient_values = (
            longitudinal_df[subject_col]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .tolist()
        )

        if not patient_values:
            st.warning("No patients were found in the dataset.")
            st.stop()

        default_patient = str(st.session_state.get("patient_id", ""))
        default_index = patient_values.index(default_patient) if default_patient in patient_values else 0

        p_col1, p_col2 = st.columns([1.5, 2.5])
        with p_col1:
            selected_patient = st.selectbox(
                "Patient Identifier",
                patient_values,
                index=default_index,
                key="twin_existing_patient_id",
            )
            st.session_state.patient_id = selected_patient

        patient_df = longitudinal_df[longitudinal_df[subject_col].astype(str) == selected_patient].copy()
        if time_col is not None and time_col in patient_df.columns:
            patient_df[time_col] = pd.to_datetime(patient_df[time_col], errors="coerce")
            patient_df = patient_df.sort_values(time_col)
            last_date = patient_df[time_col].dropna().iloc[-1] if not patient_df[time_col].dropna().empty else None
            if last_date:
                last_update_str = str(last_date.date())

        # Extract baseline parameters (most recent non-null observation, with clinical fallbacks & unit checks)
        for feat in required_features:
            col = feature_cols.get(feat)
            val = None
            if col and col in patient_df.columns:
                series = pd.to_numeric(patient_df[col], errors="coerce").dropna()
                if not series.empty:
                    val = float(series.iloc[-1])
            if val is not None and np.isfinite(val):
                # Unit normalization checks
                if feat == "Wbcc" and val <= 100.0:
                    val = val * 1000.0  # normalize 10^9/L (e.g. 8.5) to cells/µL (8500.0)
                if feat == "Rbcc" and val > 100.0:
                    val = val / 1_000_000.0  # normalize cells/µL to million/µL
                observed_baseline[feat] = val

    else:
        # New Patient Mode
        np_c1, np_c2, np_c3 = st.columns(3)
        with np_c1:
            selected_patient = st.text_input("Patient ID", value="PT-8821", key="twin_new_patient_id")
            st.session_state.patient_id = selected_patient
        with np_c2:
            patient_age = st.number_input("Age (yrs)", min_value=18, max_value=110, value=62, step=1, key="twin_new_age")
        with np_c3:
            patient_gender = st.selectbox("Gender", ["Male", "Female"], index=0, key="twin_new_gender")

    # Patient switching state synchronization
    if st.session_state.get("twin_last_loaded_patient") != selected_patient:
        st.session_state["twin_last_loaded_patient"] = selected_patient
        st.session_state["twin_sim_result"] = None
        st.session_state["twin_active_preset"] = "Current State"
        for feat in required_features:
            st.session_state[f"sim_{feat.lower()}"] = float(observed_baseline[feat])

    # Ensure simulator session state keys are populated and normalized
    for feat in required_features:
        k = f"sim_{feat.lower()}"
        if k not in st.session_state:
            st.session_state[k] = float(observed_baseline[feat])
        elif feat == "Wbcc" and st.session_state[k] <= 100.0:
            st.session_state[k] = float(st.session_state[k]) * 1000.0

    # ============================================================
    # PROCESS PENDING PRESET BEFORE WIDGETS ARE INSTANTIATED
    # ============================================================
    pending_preset = st.session_state.pop("twin_pending_preset", None)
    if pending_preset:
        if pending_preset == "Current State":
            for feat in required_features:
                st.session_state[f"sim_{feat.lower()}"] = float(observed_baseline[feat])
            st.session_state["twin_sim_result"] = None
            st.session_state["twin_active_preset"] = "Current State"
        elif pending_preset == "Modified BP":
            new_bp = (observed_baseline["Bp"] + 25.0) if observed_baseline["Bp"] < 130 else max(70.0, observed_baseline["Bp"] - 15.0)
            st.session_state["sim_bp"] = float(new_bp)
            st.session_state["twin_active_preset"] = "Modified Blood Pressure"
            sim_inputs = {feat.lower(): float(st.session_state.get(f"sim_{feat.lower()}", observed_baseline[feat])) for feat in required_features}
            sim_inputs["bp"] = float(new_bp)
            sim_res = predict_patient(sim_inputs)
            st.session_state["twin_sim_result"] = sim_res
            st.session_state["twin_scenario_result"] = sim_res
            st.session_state["twin_scenario_input"] = {feat: sim_inputs[feat.lower()] for feat in required_features}
        elif pending_preset == "Higher Creatinine":
            new_sc = min(20.0, round(observed_baseline["Sc"] + 0.8, 2))
            st.session_state["sim_sc"] = float(new_sc)
            st.session_state["twin_active_preset"] = "Higher Creatinine"
            sim_inputs = {feat.lower(): float(st.session_state.get(f"sim_{feat.lower()}", observed_baseline[feat])) for feat in required_features}
            sim_inputs["sc"] = float(new_sc)
            sim_res = predict_patient(sim_inputs)
            st.session_state["twin_sim_result"] = sim_res
            st.session_state["twin_scenario_result"] = sim_res
            st.session_state["twin_scenario_input"] = {feat: sim_inputs[feat.lower()] for feat in required_features}
        elif pending_preset == "Nephropathy Risk":
            new_sc = min(20.0, round(observed_baseline["Sc"] + 0.8, 2))
            new_bp = min(250.0, observed_baseline["Bp"] + 20.0)
            new_al = min(5, int(observed_baseline["Al"]) + 1)
            st.session_state["sim_sc"] = float(new_sc)
            st.session_state["sim_bp"] = float(new_bp)
            st.session_state["sim_al"] = int(new_al)
            st.session_state["twin_active_preset"] = "Nephropathy Risk"
            sim_inputs = {feat.lower(): float(st.session_state.get(f"sim_{feat.lower()}", observed_baseline[feat])) for feat in required_features}
            sim_inputs["sc"] = float(new_sc)
            sim_inputs["bp"] = float(new_bp)
            sim_inputs["al"] = float(new_al)
            sim_res = predict_patient(sim_inputs)
            st.session_state["twin_sim_result"] = sim_res
            st.session_state["twin_scenario_result"] = sim_res
            st.session_state["twin_scenario_input"] = {feat: sim_inputs[feat.lower()] for feat in required_features}

    # Calculate eGFR (CKD-EPI 2021)
    baseline_egfr, baseline_egfr_stage = calculate_egfr(
        observed_baseline["Sc"], age=patient_age, gender=patient_gender
    )

    # Compute baseline model prediction
    baseline_model_input = {
        "bp": observed_baseline["Bp"],
        "sg": observed_baseline["Sg"],
        "al": observed_baseline["Al"],
        "su": observed_baseline["Su"],
        "rbc": observed_baseline["Rbc"],
        "bu": observed_baseline["Bu"],
        "sc": observed_baseline["Sc"],
        "sod": observed_baseline["Sod"],
        "pot": observed_baseline["Pot"],
        "hemo": observed_baseline["Hemo"],
        "wbcc": observed_baseline["Wbcc"],
        "rbcc": observed_baseline["Rbcc"],
        "htn": observed_baseline["Htn"],
    }
    baseline_result = predict_patient(baseline_model_input)
    st.session_state.twin_current_result = baseline_result
    st.session_state.twin_observed_input = dict(observed_baseline)

    baseline_risk = float(baseline_result.get("risk_score", 0.0))
    baseline_category = baseline_result.get("risk_category", "Lower CKD Risk")

    # ============================================================
    # PATIENT OVERVIEW HERO CARD
    # ============================================================
    st.markdown(
        f"""
        <div class="twin-patient-card">
            <div class="twin-patient-left">
                <div class="twin-patient-avatar">
                    <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#4C1D3D" stroke-width="1.8">
                        <path d="M6.5 3.5 C3.5 3.5 2 7 2 10.5 C2 15 3.8 18 6.5 18 C8.2 18 9.2 15.5 8.3 11 C7.8 8.8 8 6.5 6.5 3.5 Z"/>
                        <path d="M16.5 3.5 C19.5 3.5 21 7 21 10.5 C21 15 19.2 18 16.5 18 C14.8 18 13.8 15.5 14.7 11 C15.2 8.8 15 6.5 16.5 3.5 Z"/>
                    </svg>
                </div>
                <div>
                    <div class="twin-patient-id">Patient {selected_patient}</div>
                    <div class="twin-meta-row">
                        <span class="twin-meta-pill">Age: {patient_age} yrs</span>
                        <span class="twin-meta-pill">Gender: {patient_gender}</span>
                        <span class="twin-meta-pill">Type: {patient_mode}</span>
                        <span class="twin-meta-pill">Last update: {last_update_str}</span>
                    </div>
                </div>
            </div>
            <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 4px;">
                <span class="twin-status-badge">● Baseline profile complete</span>
                <span style="font-size: 11.5px; color: #806875;">Baseline Risk: <strong style="color: #4C1D3D;">{baseline_risk * 100:.1f}%</strong> ({baseline_category})</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ============================================================
    # MAIN 3-COLUMN WORKSPACE
    # ============================================================
    c_left, c_mid, c_right = st.columns([1, 1.25, 1.05])

    # ------------------------------------------------------------
    # COLUMN 1: BASELINE PATIENT STATE
    # ------------------------------------------------------------
    with c_left:
        st.markdown(
            """
            <div class="twin-panel-card">
                <div class="twin-panel-header">
                    <div class="twin-panel-title">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#4C1D3D" stroke-width="2">
                            <path d="M6.5 3.5 C3.5 3.5 2 7 2 10.5 C2 15 3.8 18 6.5 18 C8.2 18 9.2 15.5 8.3 11 C7.8 8.8 8 6.5 6.5 3.5 Z"/>
                            <path d="M16.5 3.5 C19.5 3.5 21 7 21 10.5 C21 15 19.2 18 16.5 18 C14.8 18 13.8 15.5 14.7 11 C15.2 8.8 15 6.5 16.5 3.5 Z"/>
                        </svg>
                        Baseline Patient State
                    </div>
                    <span class="twin-pill-stable">Stable</span>
                </div>
                <div class="twin-kidney-hero">
                    <div class="twin-kidney-glow">
                        <svg viewBox="0 0 24 24" width="38" height="38" fill="none" stroke="#852E4E" stroke-width="1.8">
                            <path d="M6.5 3.5 C3.5 3.5 2 7 2 10.5 C2 15 3.8 18 6.5 18 C8.2 18 9.2 15.5 8.3 11 C7.8 8.8 8 6.5 6.5 3.5 Z"/>
                            <path d="M16.5 3.5 C19.5 3.5 21 7 21 10.5 C21 15 19.2 18 16.5 18 C14.8 18 13.8 15.5 14.7 11 C15.2 8.8 15 6.5 16.5 3.5 Z"/>
                        </svg>
                    </div>
                    <div style="font-size: 11.5px; color: #806875; font-weight: 500;">Observed Renal Profile</div>
                </div>
            """,
            unsafe_allow_html=True,
        )

        # 1. eGFR
        st.markdown(
            f"""
            <div class="twin-marker-row">
                <div>
                    <div class="twin-marker-name">eGFR</div>
                    <div class="twin-marker-meta">CKD-EPI 2021</div>
                </div>
                <div class="twin-marker-right">
                    <div class="twin-marker-val">{baseline_egfr:.1f} <span style="font-size: 11px; font-weight: normal; color: #806875;">mL/min</span></div>
                    <div class="twin-marker-pill">{baseline_egfr_stage.split('(')[0].strip()}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Serum Creatinine
        sc_val = observed_baseline["Sc"]
        sc_pill = "Normal" if sc_val <= 1.2 else "Elevated"
        st.markdown(
            f"""
            <div class="twin-marker-row">
                <div>
                    <div class="twin-marker-name">Serum Creatinine</div>
                    <div class="twin-marker-meta">Standard Panel</div>
                </div>
                <div class="twin-marker-right">
                    <div class="twin-marker-val">{sc_val:.2f} <span style="font-size: 11px; font-weight: normal; color: #806875;">mg/dL</span></div>
                    <div class="twin-marker-pill">{sc_pill}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 3. Blood Pressure
        bp_val = observed_baseline["Bp"]
        bp_pill = "Normotensive" if bp_val < 130 else "Hypertensive"
        st.markdown(
            f"""
            <div class="twin-marker-row">
                <div>
                    <div class="twin-marker-name">Blood Pressure</div>
                    <div class="twin-marker-meta">Systolic Cuff</div>
                </div>
                <div class="twin-marker-right">
                    <div class="twin-marker-val">{bp_val:.0f} <span style="font-size: 11px; font-weight: normal; color: #806875;">mmHg</span></div>
                    <div class="twin-marker-pill">{bp_pill}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 4. Hemoglobin
        hemo_val = observed_baseline["Hemo"]
        hemo_pill = "Normal" if hemo_val >= 12.0 else "Low"
        st.markdown(
            f"""
            <div class="twin-marker-row">
                <div>
                    <div class="twin-marker-name">Hemoglobin</div>
                    <div class="twin-marker-meta">CBC Panel</div>
                </div>
                <div class="twin-marker-right">
                    <div class="twin-marker-val">{hemo_val:.1f} <span style="font-size: 11px; font-weight: normal; color: #806875;">g/dL</span></div>
                    <div class="twin-marker-pill">{hemo_pill}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 5. Albumin
        al_val = observed_baseline["Al"]
        al_pill = "Normal" if al_val == 0 else f"{int(al_val)}+ Grade"
        st.markdown(
            f"""
            <div class="twin-marker-row">
                <div>
                    <div class="twin-marker-name">Albumin</div>
                    <div class="twin-marker-meta">Urinalysis Dipstick</div>
                </div>
                <div class="twin-marker-right">
                    <div class="twin-marker-val">{int(al_val)} <span style="font-size: 11px; font-weight: normal; color: #806875;">grade</span></div>
                    <div class="twin-marker-pill">{al_pill}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("View all baseline parameters (13)", expanded=False):
            all_params_data = []
            for feat in required_features:
                all_params_data.append({
                    "Parameter": feature_labels[feat],
                    "Baseline Value": f"{observed_baseline[feat]} {feature_units[feat]}".strip(),
                })
            st.dataframe(pd.DataFrame(all_params_data), hide_index=True, use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------
    # COLUMN 2: INTERACTIVE WHAT-IF SIMULATOR
    # ------------------------------------------------------------
    with c_mid:
        st.markdown(
            """
            <div class="twin-panel-card">
                <div class="twin-panel-header">
                    <div class="twin-panel-title">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#4C1D3D" stroke-width="2">
                            <rect width="16" height="16" x="4" y="4" rx="2"/>
                            <rect width="6" height="6" x="9" y="9" rx="1"/>
                        </svg>
                        Interactive What-If Simulator
                    </div>
                </div>
                <div class="twin-panel-sub">Adjust clinical parameters to observe simulated model risk.</div>
            """,
            unsafe_allow_html=True,
        )

        # Serum Creatinine Slider (clamped to bounds)
        base_sc = observed_baseline["Sc"]
        curr_sc = st.session_state.get("sim_sc", base_sc)
        sc_val = max(0.1, min(20.0, float(curr_sc)))
        st.session_state["sim_sc"] = sc_val
        sc_mod_html = '<span class="twin-badge-mod">MODIFIED</span>' if abs(sc_val - base_sc) > 1e-3 else ''
        st.markdown(f'<div style="font-size: 13px; font-weight: 600; color: #4C1D3D; margin-bottom: 2px;">Serum Creatinine (Sc) <span style="font-size: 11px; font-weight: normal; color: #806875;">— Baseline: {base_sc:.2f} mg/dL</span>{sc_mod_html}</div>', unsafe_allow_html=True)
        sim_sc = st.slider("Serum Creatinine Slider", min_value=0.1, max_value=20.0, value=float(sc_val), step=0.1, key="sim_sc", label_visibility="collapsed")

        # Blood Pressure Slider (clamped to bounds)
        base_bp = observed_baseline["Bp"]
        curr_bp = st.session_state.get("sim_bp", base_bp)
        bp_val = max(50.0, min(250.0, float(curr_bp)))
        st.session_state["sim_bp"] = bp_val
        bp_mod_html = '<span class="twin-badge-mod">MODIFIED</span>' if abs(bp_val - base_bp) > 1e-3 else ''
        st.markdown(f'<div style="font-size: 13px; font-weight: 600; color: #4C1D3D; margin-top: 8px; margin-bottom: 2px;">Blood Pressure (Bp) <span style="font-size: 11px; font-weight: normal; color: #806875;">— Baseline: {base_bp:.0f} mmHg</span>{bp_mod_html}</div>', unsafe_allow_html=True)
        sim_bp = st.slider("Blood Pressure Slider", min_value=50.0, max_value=250.0, value=float(bp_val), step=1.0, key="sim_bp", label_visibility="collapsed")

        # Hemoglobin Slider (clamped to bounds)
        base_hemo = observed_baseline["Hemo"]
        curr_hemo = st.session_state.get("sim_hemo", base_hemo)
        hemo_val = max(2.0, min(25.0, float(curr_hemo)))
        st.session_state["sim_hemo"] = hemo_val
        hemo_mod_html = '<span class="twin-badge-mod">MODIFIED</span>' if abs(hemo_val - base_hemo) > 1e-3 else ''
        st.markdown(f'<div style="font-size: 13px; font-weight: 600; color: #4C1D3D; margin-top: 8px; margin-bottom: 2px;">Hemoglobin (Hemo) <span style="font-size: 11px; font-weight: normal; color: #806875;">— Baseline: {base_hemo:.1f} g/dL</span>{hemo_mod_html}</div>', unsafe_allow_html=True)
        sim_hemo = st.slider("Hemoglobin Slider", min_value=2.0, max_value=25.0, value=float(hemo_val), step=0.1, key="sim_hemo", label_visibility="collapsed")

        # Albumin Slider (clamped to bounds)
        base_al = observed_baseline["Al"]
        curr_al = st.session_state.get("sim_al", base_al)
        al_val = max(0, min(5, int(round(curr_al))))
        st.session_state["sim_al"] = al_val
        al_mod_html = '<span class="twin-badge-mod">MODIFIED</span>' if abs(al_val - base_al) > 1e-3 else ''
        st.markdown(f'<div style="font-size: 13px; font-weight: 600; color: #4C1D3D; margin-top: 8px; margin-bottom: 2px;">Albumin (Al) <span style="font-size: 11px; font-weight: normal; color: #806875;">— Baseline: {int(base_al)}</span>{al_mod_html}</div>', unsafe_allow_html=True)
        sim_al = st.slider("Albumin Slider", min_value=0, max_value=5, value=int(al_val), step=1, key="sim_al", label_visibility="collapsed")

        # Advanced Parameters
        with st.expander("Advanced Parameters (9 features)", expanded=False):
            adv_c1, adv_c2 = st.columns(2)
            with adv_c1:
                base_bu = observed_baseline["Bu"]
                curr_bu = st.session_state.get("sim_bu", base_bu)
                bu_val = max(1.0, min(400.0, float(curr_bu)))
                st.session_state["sim_bu"] = bu_val
                bu_mod = ' *' if abs(bu_val - base_bu) > 1e-3 else ''
                sim_bu = st.number_input(f"Blood Urea (Bu){bu_mod}", min_value=1.0, max_value=400.0, value=float(bu_val), step=1.0, key="sim_bu")

                base_sg = observed_baseline["Sg"]
                curr_sg = st.session_state.get("sim_sg", base_sg)
                sg_val = max(1.000, min(1.040, float(curr_sg)))
                st.session_state["sim_sg"] = sg_val
                sg_mod = ' *' if abs(sg_val - base_sg) > 1e-4 else ''
                sim_sg = st.number_input(f"Specific Gravity (Sg){sg_mod}", min_value=1.000, max_value=1.040, value=float(sg_val), step=0.005, format="%.3f", key="sim_sg")

                base_su = observed_baseline["Su"]
                curr_su = st.session_state.get("sim_su", base_su)
                su_val = max(0, min(5, int(round(curr_su))))
                st.session_state["sim_su"] = su_val
                su_mod = ' *' if abs(su_val - base_su) > 1e-3 else ''
                sim_su = st.number_input(f"Sugar (Su){su_mod}", min_value=0, max_value=5, value=int(su_val), step=1, key="sim_su")

                base_rbc = observed_baseline["Rbc"]
                curr_rbc = st.session_state.get("sim_rbc", base_rbc)
                rbc_val = 1 if int(round(curr_rbc)) == 1 else 0
                st.session_state["sim_rbc"] = rbc_val
                rbc_mod = ' *' if abs(rbc_val - base_rbc) > 1e-3 else ''
                sim_rbc = st.selectbox(f"Red Blood Cells (Rbc){rbc_mod}", [1, 0], index=0 if rbc_val == 1 else 1, format_func=lambda x: "Normal (1)" if x == 1 else "Abnormal (0)", key="sim_rbc")

                base_htn = observed_baseline["Htn"]
                curr_htn = st.session_state.get("sim_htn", base_htn)
                htn_val = 1 if int(round(curr_htn)) == 1 else 0
                st.session_state["sim_htn"] = htn_val
                htn_mod = ' *' if abs(htn_val - base_htn) > 1e-3 else ''
                sim_htn = st.selectbox(f"Hypertension (Htn){htn_mod}", [0, 1], index=0 if htn_val == 0 else 1, format_func=lambda x: "No (0)" if x == 0 else "Yes (1)", key="sim_htn")

            with adv_c2:
                base_sod = observed_baseline["Sod"]
                curr_sod = st.session_state.get("sim_sod", base_sod)
                sod_val = max(90.0, min(190.0, float(curr_sod)))
                st.session_state["sim_sod"] = sod_val
                sod_mod = ' *' if abs(sod_val - base_sod) > 1e-3 else ''
                sim_sod = st.number_input(f"Sodium (Sod){sod_mod}", min_value=90.0, max_value=190.0, value=float(sod_val), step=1.0, key="sim_sod")

                base_pot = observed_baseline["Pot"]
                curr_pot = st.session_state.get("sim_pot", base_pot)
                pot_val = max(1.0, min(12.0, float(curr_pot)))
                st.session_state["sim_pot"] = pot_val
                pot_mod = ' *' if abs(pot_val - base_pot) > 1e-3 else ''
                sim_pot = st.number_input(f"Potassium (Pot){pot_mod}", min_value=1.0, max_value=12.0, value=float(pot_val), step=0.1, key="sim_pot")

                base_wbcc = observed_baseline["Wbcc"]
                curr_wbcc = st.session_state.get("sim_wbcc", base_wbcc)
                if curr_wbcc <= 100.0:
                    curr_wbcc = curr_wbcc * 1000.0
                wbcc_val = max(500.0, min(50000.0, float(curr_wbcc)))
                st.session_state["sim_wbcc"] = wbcc_val
                wbcc_mod = ' *' if abs(wbcc_val - base_wbcc) > 1e-3 else ''
                sim_wbcc = st.number_input(f"WBC Count (Wbcc){wbcc_mod}", min_value=500.0, max_value=50000.0, value=float(wbcc_val), step=100.0, key="sim_wbcc")

                base_rbcc = observed_baseline["Rbcc"]
                curr_rbcc = st.session_state.get("sim_rbcc", base_rbcc)
                if curr_rbcc > 100.0:
                    curr_rbcc = curr_rbcc / 1_000_000.0
                rbcc_val = max(1.0, min(10.0, float(curr_rbcc)))
                st.session_state["sim_rbcc"] = rbcc_val
                rbcc_mod = ' *' if abs(rbcc_val - base_rbcc) > 1e-3 else ''
                sim_rbcc = st.number_input(f"RBC Count (Rbcc){rbcc_mod}", min_value=1.0, max_value=10.0, value=float(rbcc_val), step=0.1, key="sim_rbcc")

        # Action Buttons
        act_col1, act_col2 = st.columns([1, 1.4])
        with act_col1:
            if st.button("Reset to baseline", use_container_width=True, key="twin_btn_reset"):
                st.session_state["twin_pending_preset"] = "Current State"
                st.rerun()

        with act_col2:
            if st.button("Run simulation", type="primary", use_container_width=True, key="twin_btn_run_sim"):
                current_sim_inputs = {
                    "bp": float(st.session_state.get("sim_bp", observed_baseline["Bp"])),
                    "sg": float(st.session_state.get("sim_sg", observed_baseline["Sg"])),
                    "al": float(st.session_state.get("sim_al", observed_baseline["Al"])),
                    "su": float(st.session_state.get("sim_su", observed_baseline["Su"])),
                    "rbc": float(st.session_state.get("sim_rbc", observed_baseline["Rbc"])),
                    "bu": float(st.session_state.get("sim_bu", observed_baseline["Bu"])),
                    "sc": float(st.session_state.get("sim_sc", observed_baseline["Sc"])),
                    "sod": float(st.session_state.get("sim_sod", observed_baseline["Sod"])),
                    "pot": float(st.session_state.get("sim_pot", observed_baseline["Pot"])),
                    "hemo": float(st.session_state.get("sim_hemo", observed_baseline["Hemo"])),
                    "wbcc": float(st.session_state.get("sim_wbcc", observed_baseline["Wbcc"])),
                    "rbcc": float(st.session_state.get("sim_rbcc", observed_baseline["Rbcc"])),
                    "htn": float(st.session_state.get("sim_htn", observed_baseline["Htn"])),
                }
                sim_res = predict_patient(current_sim_inputs)
                st.session_state["twin_sim_result"] = sim_res
                st.session_state["twin_scenario_result"] = sim_res
                st.session_state["twin_scenario_input"] = {feat: current_sim_inputs[feat.lower()] for feat in required_features}
                st.session_state["twin_active_preset"] = "Custom Scenario"
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------
    # COLUMN 3: PREDICTED OUTCOME
    # ------------------------------------------------------------
    with c_right:
        sim_result = st.session_state.get("twin_sim_result")
        sim_risk = float(sim_result["risk_score"]) if sim_result is not None else None
        sim_category = sim_result.get("risk_category") if sim_result is not None else None

        st.markdown(
            """
            <div class="twin-panel-card">
                <div class="twin-panel-header">
                    <div class="twin-panel-title">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#4C1D3D" stroke-width="2">
                            <circle cx="12" cy="12" r="10"/>
                            <path d="m9 12 2 2 4-4"/>
                        </svg>
                        Predicted Outcome
                    </div>
                </div>
                <div class="twin-panel-sub">Comparative analysis of model risk</div>
            """,
            unsafe_allow_html=True,
        )

        g_base_html = render_twin_gauge_svg(baseline_risk, "Baseline", "Original state")
        g_sim_html = render_twin_gauge_svg(sim_risk, "Simulated", "Hypothetical state" if sim_risk is not None else "Awaiting simulation", is_simulated=True)

        st.markdown(
            f"""
            <div class="twin-gauges-wrap">
                {g_base_html}
                {g_sim_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if sim_risk is not None:
            diff_pp = (sim_risk - baseline_risk) * 100.0
            rel_change = (diff_pp / (baseline_risk * 100.0)) * 100.0 if baseline_risk > 0 else 0.0
            delta_class = "twin-delta-inc" if diff_pp > 0 else "twin-delta-dec"
            delta_sign = "+" if diff_pp >= 0 else ""

            if sim_risk >= 0.40 and baseline_risk < 0.40:
                alert_type = "critical"
                alert_msg = "Risk shifted across clinical threshold (0.40) to <strong>Higher CKD Risk</strong>."
            elif sim_risk >= 0.40:
                alert_type = "warning"
                alert_msg = "Patient remains in <strong>Higher CKD Risk</strong> category."
            else:
                alert_type = "success"
                alert_msg = f"Simulated risk remains below threshold at <strong>{sim_risk * 100:.1f}%</strong> (Lower CKD Risk)."

            st.markdown(
                f"""
                <div class="twin-delta-container">
                    <div class="twin-delta-grid">
                        <div>
                            <div style="font-size: 11px; color: #806875;">Absolute Change</div>
                            <div class="twin-delta-stat {delta_class}">Δ {delta_sign}{diff_pp:.1f} pp</div>
                        </div>
                        <div style="text-align: right;">
                            <div style="font-size: 11px; color: #806875;">Relative Change</div>
                            <div class="twin-delta-stat {delta_class}">{delta_sign}{rel_change:.1f}%</div>
                        </div>
                    </div>
                    <div class="twin-threshold-text">Decision Threshold: <strong>0.40 (40.0%)</strong></div>
                    <div class="twin-alert-box {alert_type}">{alert_msg}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="twin-delta-container">
                    <div class="twin-alert-box pending">
                        Simulation pending. Adjust parameters and click <strong>Run simulation</strong> to compute hypothetical risk and delta metrics.
                    </div>
                    <div class="twin-threshold-text" style="margin-top: 6px;">Decision Threshold: <strong>0.40 (40.0%)</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # ============================================================
    # BOTTOM TWO COLUMNS: COMPARISON CHART & SCENARIO PRESETS
    # ============================================================
    bot_left, bot_right = st.columns([1.3, 1])

    with bot_left:
        st.markdown(
            """
            <div class="twin-panel-card">
                <div class="twin-panel-header">
                    <div class="twin-panel-title">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#4C1D3D" stroke-width="2">
                            <path d="M2 3v18h19"/>
                            <path d="M5.5 13.5 10 9l4 4 6-6"/>
                            <polyline points="15 7 20 7 20 12"/>
                        </svg>
                        Baseline vs. Simulated Risk
                    </div>
                </div>
            """,
            unsafe_allow_html=True,
        )
        chart_fig = create_twin_comparison_chart(baseline_risk, sim_risk)
        st.plotly_chart(chart_fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    with bot_right:
        st.markdown(
            """
            <div class="twin-panel-card">
                <div class="twin-panel-header">
                    <div class="twin-panel-title">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#4C1D3D" stroke-width="2">
                            <circle cx="12" cy="12" r="10"/>
                            <polyline points="12 6 12 12 16 14"/>
                        </svg>
                        Scenario Insights & Presets
                    </div>
                </div>
            """,
            unsafe_allow_html=True,
        )

        active_preset = st.session_state.get("twin_active_preset", "Current State")
        if sim_risk is not None:
            diff_pp = (sim_risk - baseline_risk) * 100.0
            delta_sign = "+" if diff_pp >= 0 else ""

            changed_features = []
            for feat in required_features:
                base_v = observed_baseline[feat]
                sim_v = st.session_state.get(f"sim_{feat.lower()}", base_v)
                if abs(sim_v - base_v) > 1e-3:
                    changed_features.append(f"{feat}: {base_v:g} → {sim_v:g} {feature_units[feat]}".strip())

            if changed_features:
                mods_str = ", ".join(changed_features[:3])
                if len(changed_features) > 3:
                    mods_str += f", +{len(changed_features)-3} more"
                insight_text = (
                    f"Under the simulated scenario, modified parameters include <strong>{mods_str}</strong>. "
                    f"The model's predicted CKD risk shifted from <strong>{baseline_risk*100:.1f}%</strong> to "
                    f"<strong>{sim_risk*100:.1f}%</strong> (<strong>{delta_sign}{diff_pp:.1f} pp</strong>). "
                    f"Active scenario: <em>{active_preset}</em>."
                )
            else:
                insight_text = (
                    f"All simulation parameters currently match baseline values. "
                    f"The model's predicted risk is <strong>{baseline_risk*100:.1f}%</strong>."
                )
        else:
            insight_text = (
                "Select one of the quick presets below or adjust the simulator controls to examine "
                "how specific clinical biomarkers alter the model's predicted CKD risk probability."
            )

        st.markdown(f'<div class="twin-insight-card">{insight_text}</div>', unsafe_allow_html=True)

        st.markdown('<div style="font-size: 12.5px; font-weight: 700; color: #4C1D3D; margin-bottom: 8px;">Scenario Presets</div>', unsafe_allow_html=True)
        pr_c1, pr_c2 = st.columns(2)
        with pr_c1:
            if st.button("Current State", use_container_width=True, key="preset_current"):
                st.session_state["twin_pending_preset"] = "Current State"
                st.rerun()

            if st.button("Modified BP", use_container_width=True, key="preset_bp"):
                st.session_state["twin_pending_preset"] = "Modified BP"
                st.rerun()

        with pr_c2:
            if st.button("Higher Creatinine", use_container_width=True, key="preset_sc"):
                st.session_state["twin_pending_preset"] = "Higher Creatinine"
                st.rerun()

            if st.button("Nephropathy Risk", use_container_width=True, key="preset_nephro"):
                st.session_state["twin_pending_preset"] = "Nephropathy Risk"
                st.rerun()

        st.markdown(
            """
            <div class="twin-safety-disclaimer" style="margin-top: 12px;">
                <strong>Research & Decision Support Notice:</strong> What-If simulations demonstrate mathematical sensitivity in the trained ML model. They do not simulate physiological disease progression or establish causal intervention effects.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # ============================================================
    # OBSERVED LONGITUDINAL HISTORY (OPTIONAL EXPANDER)
    # ============================================================
    if (
        patient_mode == "Existing Patient"
        and longitudinal_path is not None
        and patient_df is not None
        and time_col is not None
        and len(patient_df) > 1
    ):
        with st.expander("Observed Patient History (Longitudinal Lab Trends)", expanded=False):
            history_df = patient_df.copy()
            creatinine_column = feature_cols.get("Sc")
            if creatinine_column is not None and creatinine_column in history_df.columns:
                history_df[creatinine_column] = pd.to_numeric(history_df[creatinine_column], errors="coerce")
                history_df = history_df.dropna(subset=[creatinine_column])
                if not history_df.empty:
                    history_fig = go.Figure()
                    history_fig.add_trace(go.Scatter(
                        x=history_df[time_col],
                        y=history_df[creatinine_column],
                        mode="lines+markers",
                        name="Serum Creatinine",
                        line=dict(color="#852E4E", width=2),
                        marker=dict(size=6, color="#DC586D"),
                    ))
                    history_fig.update_layout(
                        title="Observed Serum Creatinine Trend Over Time",
                        xaxis_title="Record Date",
                        yaxis_title="Serum Creatinine (mg/dL)",
                        height=280,
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF",
                        margin=dict(l=40, r=20, t=40, b=30),
                    )
                    st.plotly_chart(history_fig, use_container_width=True)
            st.caption("This chart shows observed historical measurements recorded in the dataset. It is not a predicted trajectory.")

# ============================================================
# EVIDENCE & RESOURCES
# ============================================================

elif page == "Clinical Evidence":

    page_header(
        "Evidence & Resources",
        "Explore clinical references, research resources and the technical foundations behind Renova.",
        "book",
    )

    # ========================================================
    # RESOURCE INTRODUCTION
    # ========================================================

    render_html(
        f"""
        <div class="ui-card interactive-card" style="margin-bottom:18px;">
            <div class="ui-card-title">{render_icon("book", 18, DARK_PLUM)} Renova Knowledge Hub</div>
            <div style="color:{MUTED};line-height:1.75;font-size:14px;margin-top:8px;">
                This section brings together clinical references, research datasets,
                modelling resources and technical documentation relevant to Renova.
                Use the source links to open the original reference material.
            </div>
        </div>
        """
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Clinical Evidence",
            "Research & Data",
            "System Documentation",
        ]
    )

    # ========================================================
    # CLINICAL EVIDENCE
    # ========================================================

    with tab1:

        st.markdown("### Clinical Evidence")
        st.caption(
            "Clinical references that provide context for CKD assessment, risk interpretation and longitudinal monitoring."
        )

        clinical_resources = [
            (
                "pulse",
                "KDIGO CKD Guidelines",
                "Clinical Practice Guideline",
                "Reference framework for CKD definition, classification, monitoring and management.",
                "https://kdigo.org/guidelines/ckd-evaluation-and-management/",
                "Official Guideline",
            ),
            (
                "trending",
                "CKD Risk Stratification",
                "Clinical Evidence",
                "Context for interpreting kidney-function measurements, risk factors and CKD progression.",
                "https://www.kidney.org/kidney-topics/risk-factors-chronic-kidney-disease",
                "Clinical Reference",
            ),
            (
                "flask",
                "Kidney Function Monitoring",
                "Longitudinal Monitoring",
                "Reference information on kidney disease, testing and monitoring of kidney function over time.",
                "https://www.niddk.nih.gov/health-information/kidney-disease/chronic-kidney-disease-ckd",
                "NIDDK Reference",
            ),
            (
                "dna",
                "Patient Trajectory",
                "Longitudinal Context",
                "Longitudinal observations can be reviewed to understand how a patient's clinical measurements change over time.",
                "https://physionet.org/content/mimiciv/",
                "Dataset Reference",
            ),
        ]

        c1, c2 = st.columns(2, gap="medium")

        for index, (icon_name, title, typ, description, url, link_text) in enumerate(clinical_resources):

            column = c1 if index % 2 == 0 else c2

            with column:
                render_html(
                    f"""
                    <div class="resource-card interactive-card" style="min-height:185px;margin-bottom:16px;">
                        <div style="margin-bottom:8px;">{render_icon(icon_name, 22, DEEP_BURGUNDY)}</div>
                        <div class="resource-title">{title}</div>
                        <div style="color:{BLUE};font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.4px;margin-top:5px;">
                            {typ}
                        </div>
                        <div class="resource-description" style="margin-top:9px;">
                            {description}
                        </div>
                        <div style="margin-top:14px;">
                            <a href="{url}" target="_blank" rel="noopener noreferrer"
                               style="color:{BLUE};text-decoration:none;font-size:13px;font-weight:600;">
                                {link_text} ↗
                            </a>
                        </div>
                    </div>
                    """
                )

        st.markdown("### Evidence in the Renova Workflow")

        evidence_steps = [
            ("01", "Patient Data", "Clinical measurements provide the input context."),
            ("02", "Risk Assessment", "The trained prediction pipeline estimates CKD risk from its model features."),
            ("03", "Explanation", "Model-related information can be reviewed alongside the prediction."),
            ("04", "Evidence", "Clinical and research references provide supporting context."),
        ]

        cols = st.columns(4, gap="small")

        for column, (number, title, description) in zip(cols, evidence_steps):
            with column:
                render_html(
                    f"""
                    <div class="ui-card" style="min-height:145px;">
                        <div style="color:{BLUE};font-size:12px;font-weight:700;">STEP {number}</div>
                        <div class="ui-card-title" style="margin-top:7px;">{title}</div>
                        <div style="color:{MUTED};font-size:12px;line-height:1.6;margin-top:7px;">{description}</div>
                    </div>
                    """
                )

        st.warning(
            "Clinical evidence shown here is contextual information. Renova is a research and decision-support prototype and does not replace diagnosis or professional clinical judgment."
        )

    # ========================================================
    # RESEARCH & DATA
    # ========================================================

    with tab2:

        st.markdown("### Research & Data Resources")
        st.caption(
            "Datasets, modelling references and research components represented in the current Renova prototype."
        )

        research_resources = [
            (
                "document",
                "MIMIC-IV",
                "Clinical Dataset",
                "Longitudinal clinical data source referenced by the Renova research and data workflow.",
                "https://physionet.org/content/mimiciv/",
                "Open MIMIC-IV Reference",
            ),
            (
                "dna",
                "CKD Dataset",
                "Machine Learning Dataset",
                "The UCI Chronic Kidney Disease dataset contains clinical features used for CKD classification research.",
                "https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease",
                "Open UCI Dataset",
            ),
            (
                "cpu",
                "Model Evaluation",
                "Machine Learning Reference",
                "Reference material for model selection, cross-validation and prediction evaluation.",
                "https://scikit-learn.org/stable/model_selection.html",
                "scikit-learn Documentation",
            ),
            (
                "dna",
                "Digital Twin Framework",
                "Research Module",
                "A patient-state framework for exploring observed state and model-based what-if scenarios.",
                None,
                None,
            ),
            (
                "activity",
                "Uncertainty Estimation",
                "Future Research",
                "A planned component for representing uncertainty around patient-state and trajectory estimates.",
                None,
                None,
            ),
            (
                "search",
                "Explainability",
                "Model Interpretation",
                "A dashboard component intended to help users understand model-related information associated with a prediction.",
                None,
                None,
            ),
        ]

        c1, c2 = st.columns(2, gap="medium")

        for index, (icon_name, title, typ, description, url, link_text) in enumerate(research_resources):

            column = c1 if index % 2 == 0 else c2

            with column:
                link_html = ""

                if url:
                    link_html = f"""
                    <div style="margin-top:13px;">
                        <a href="{url}" target="_blank" rel="noopener noreferrer"
                           style="color:{BLUE};text-decoration:none;font-size:13px;font-weight:600;">
                            {link_text} ↗
                        </a>
                    </div>
                    """

                render_html(
                    f"""
                    <div class="resource-card interactive-card" style="min-height:165px;margin-bottom:16px;">
                        <div style="margin-bottom:7px;">{render_icon(icon_name, 22, DEEP_BURGUNDY)}</div>
                        <div class="resource-title">{title}</div>
                        <div style="color:{BLUE};font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.4px;margin-top:4px;">
                            {typ}
                        </div>
                        <div class="resource-description" style="margin-top:8px;">
                            {description}
                        </div>
                        {link_html}
                    </div>
                    """
                )

        st.markdown("### Current Data Availability")

        longitudinal_metadata = _longitudinal_metadata()
        longitudinal_path = longitudinal_metadata.get("path")

        if longitudinal_path is not None and longitudinal_metadata.get("columns"):

            patient_count = len(
                longitudinal_metadata.get("patient_ids", [])
            )
            observation_count = longitudinal_metadata.get(
                "row_count",
                0,
            )
            variable_count = len(
                longitudinal_metadata.get("columns", [])
            )

            d1, d2, d3 = st.columns(3)

            with d1:
                st.metric(
                    "Patients",
                    f"{patient_count:,}",
                )

            with d2:
                st.metric(
                    "Clinical Observations",
                    f"{observation_count:,}",
                )

            with d3:
                st.metric(
                    "Variables",
                    f"{variable_count:,}",
                )

            st.success(
                f"Longitudinal dataset connected: {longitudinal_path.name}"
            )

        else:

            st.info(
                "No longitudinal dataset is currently available. The research resources above describe the intended data and modelling workflow."
            )

    # ========================================================
    # SYSTEM DOCUMENTATION
    # ========================================================

    with tab3:

        st.markdown("### Renova System Architecture")
        st.caption(
            "The current prototype connects prediction, interpretation, longitudinal history and digital-twin exploration."
        )

        st.code(
            """
Patient Data
     │
     ▼
Feature Processing
     │
     ▼
CKD Risk Prediction
     │
     ├──────────────► Explainability
     │
     ├──────────────► Evidence Retrieval
     │
     ▼
Patient State
     │
     ├──────────────► Patient History
     │
     ▼
Digital Twin
     │
     ├──────────────► Current State
     ├──────────────► What-If Scenario
     │
     ▼
Future Trajectory
     │
     ▼
Uncertainty Estimation
            """,
            language="text",
        )

        st.markdown("### Module Status")

        status_data = pd.DataFrame(
            {
                "Module": [
                    "CKD Risk Assessment",
                    "Explainability",
                    "Evidence & Resources",
                    "Patient History",
                    "Digital Twin",
                    "Uncertainty Estimation",
                    "MIMIC-IV Pipeline",
                    "Longitudinal Prediction Model",
                ],
                "Current Status": [
                    "Available",
                    "Prototype",
                    "Available",
                    "Prototype",
                    "Beta",
                    "Planned",
                    "In Development",
                    "Planned",
                ],
                "Purpose": [
                    "Patient-level CKD risk assessment",
                    "Interpret model-related information",
                    "Clinical and research reference hub",
                    "Review longitudinal patient observations",
                    "Explore patient-state and what-if scenarios",
                    "Represent prediction uncertainty",
                    "Prepare longitudinal clinical data",
                    "Predict future patient trajectories",
                ],
            }
        )

        st.dataframe(
            status_data,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Important Interpretation Note")

        st.info(
            "Renova combines research-oriented machine learning, longitudinal data analysis and decision-support concepts. Model outputs and what-if simulations are not guaranteed clinical outcomes and should not be interpreted as treatment recommendations."
        )


# ============================================================

# SETTINGS
# ============================================================

elif page == "Settings":

    page_header(
        "System Settings",
        "Configure how Renova displays prediction, explanation and evidence information.",
        "settings",
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    render_html(
        f"""
        <div class="settings-card interactive-card">

            <div class="settings-title">
                {render_icon("sliders", 18, DARK_PLUM)} Display Preferences
            </div>

            <div class="settings-description">
                Control which clinical AI information is displayed
                throughout the dashboard.
            </div>

        </div>
        """
    )

    st.session_state.show_confidence = st.toggle(
        "Show model confidence",
        value=st.session_state.show_confidence,
    )

    st.session_state.show_explainability = st.toggle(
        "Show explainability",
        value=st.session_state.show_explainability,
    )

    st.session_state.show_evidence = st.toggle(
        "Show clinical evidence",
        value=st.session_state.show_evidence,
    )

    st.session_state.detailed_reasoning = st.toggle(
        "Enable detailed reasoning",
        value=st.session_state.detailed_reasoning,
    )

    st.markdown("---")

    # ========================================================
    # MODEL SETTINGS
    # ========================================================

    render_html(
        f"""
        <div class="settings-card interactive-card">

            <div class="settings-title">
                {render_icon("cpu", 18, DARK_PLUM)} Model Configuration
            </div>

            <div class="settings-description">
                Research configuration for the CKD prediction
                and Digital Twin modules.
            </div>

        </div>
        """
    )

    model_name = st.selectbox(
        "Prediction Model",
        [
            "Current Research Model",
            "Logistic Regression",
            "Gradient Boosting",
            "XGBoost",
            "Future Longitudinal Model",
        ],
    )

    confidence_threshold = st.slider(
        "Confidence display threshold",
        min_value=50,
        max_value=99,
        value=70,
        step=1,
    )

    twin_horizon_default = st.selectbox(
        "Default Digital Twin Horizon",
        [
            "3 months",
            "6 months",
            "12 months",
            "24 months",
        ],
        index=2,
    )

    # ========================================================
    # SAFETY
    # ========================================================

    render_html(
        f"""
        <div class="settings-card interactive-card">

            <div class="settings-title">
                {render_icon("shield", 18, DARK_PLUM)} Clinical Safety
            </div>

            <div class="settings-description">
                Safety controls for research and decision-support
                presentation.
            </div>

        </div>
        """
    )

    require_validation = st.toggle(
        "Require clinician validation",
        value=True,
    )

    show_research_warning = st.toggle(
        "Show research-prototype warning",
        value=True,
    )

    if require_validation:

        st.success(
            "Clinician validation requirement is enabled."
        )

    # ========================================================
    # SYSTEM INFO
    # ========================================================

    st.markdown("---")

    st.markdown("### System Information")

    c1, c2 = st.columns(2)

    with c1:

        st.write(
            "**Application:** Renova"
        )

        st.write(
            "**Version:** 2.0 Research Prototype"
        )

        st.write(
            "**Platform:** Streamlit"
        )

    with c2:

        st.write(
            "**Prediction:** CKD Risk Assessment"
        )

        st.write(
            "**Digital Twin:** Beta"
        )

        st.write(
            "**Data Layer:** MIMIC-IV integration planned"
        )

    # ========================================================
    # RESET
    # ========================================================

    st.markdown("---")

    if st.button(
        "Reset Settings",
        use_container_width=False,
    ):

        st.session_state.show_confidence = True
        st.session_state.show_explainability = True
        st.session_state.show_evidence = True
        st.session_state.detailed_reasoning = False

        st.success(
            "Settings have been reset."
        )

        st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div style="
        text-align:center;
        color:#91a0ad;
        font-size:11px;
        padding:30px 0 10px;
    ">
        Renova · CKD Prediction Digital Twin · Research Prototype
        <br>
        AI-generated outputs require appropriate clinical validation.
    </div>
    """,
    unsafe_allow_html=True,
)