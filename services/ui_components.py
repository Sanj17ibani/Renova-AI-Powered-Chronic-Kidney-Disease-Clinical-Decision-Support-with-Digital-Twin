"""
Renova Clinical AI — UI Components & Design System
Provides:
- Exact 6-color plum & rose palette tokens
- Explicit SVG vector icon allowlist (replacing emojis)
- Brand logo rendering (assets/renova_mark.svg)
- Centralized Plotly chart theming without modifying underlying data/calculations
"""

from __future__ import annotations
import base64
from pathlib import Path
from typing import Optional, Dict, Any
import plotly.graph_objects as go

# ============================================================
# DESIGN SYSTEM COLOR TOKENS
# ============================================================

# Primary 6-Color Palette
WARM_PEACH = "#FFBB94"     # Primary highlights, warm accents, selected elements
SOFT_CORAL = "#FB9590"     # Secondary accents, hover highlights, visual emphasis
ROSE_PINK = "#DC586D"      # Primary actions, active navigation, chart accents
DUSTY_BERRY = "#A33757"    # Secondary buttons, chart series, important labels
DEEP_BURGUNDY = "#852E4E"  # Navigation accents, dark surfaces, strong emphasis
DARK_PLUM = "#4C1D3D"      # Main brand color, headings, dark backgrounds, text

# Supporting Tones
WARM_IVORY = "#FFF8F5"     # Primary page canvas background
SOFT_BLUSH = "#FCEDEA"     # Card background tints, neutral secondary fills
PALE_ROSE = "#F7E2E2"      # Accent panels, pill backgrounds
MUTED_BORDER = "#EAD1D4"   # Muted hairline borders
TEXT_MAIN = "#2D1225"      # High contrast plum charcoal for readable body text
TEXT_MUTED = "#806875"     # Secondary labels, captions, metadata
WHITE = "#FFFFFF"          # Pure white cards and surfaces

# Accessible Clinical Semantic Colors (used sparingly for patient safety)
CLINICAL_SUCCESS = "#0D8253"  # Stable / Normal
CLINICAL_WARNING = "#C2620A"  # Moderate / Review
CLINICAL_CRITICAL = "#B32641" # Elevated risk / Action required

# ============================================================
# SVG ICON ALLOWLIST & RENDERER
# ============================================================

# Strict Allowlist of Lucide-style SVG Path Definitions (viewBox 0 0 24 24)
ICON_ALLOWLIST: Dict[str, str] = {
    "dashboard": """
        <rect width="7" height="9" x="3" y="3" rx="1.5"/>
        <rect width="7" height="5" x="14" y="3" rx="1.5"/>
        <rect width="7" height="9" x="14" y="12" rx="1.5"/>
        <rect width="7" height="5" x="3" y="16" rx="1.5"/>
    """,
    "home": """
        <path d="M12 3 2 10.5v10a1 1 0 0 0 1 1h5.5v-7h7v7H21a1 1 0 0 0 1-1v-10z"/>
    """,
    "overview": """
        <path d="M12 3 2 10.5v10a1 1 0 0 0 1 1h5.5v-7h7v7H21a1 1 0 0 0 1-1v-10z"/>
    """,
    "prediction": """
        <path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>
        <path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>
        <path d="M12 3v18"/>
        <path d="M6 8.5h12"/>
        <path d="M5.5 13.5h13"/>
    """,
    "trending": """
        <path d="M2 3v18h19"/>
        <path d="M5.5 13.5 10 9l4 4 6-6"/>
        <polyline points="15 7 20 7 20 12"/>
    """,
    "chart_trend": """
        <path d="M2 3v18h19"/>
        <path d="M5.5 13.5 10 9l4 4 6-6"/>
        <polyline points="15 7 20 7 20 12"/>
    """,
    "history": """
        <circle cx="12" cy="12" r="10"/>
        <polyline points="12 6 12 12 16 14"/>
    """,
    "clock": """
        <circle cx="12" cy="12" r="10"/>
        <polyline points="12 6 12 12 16 14"/>
    """,
    "records_brochure": """
        <polygon points="2 5 8 3 15 5 21 3 21 19 15 21 8 19 2 21"/>
        <line x1="8" y1="3" x2="8" y2="19"/>
        <line x1="15" y1="5" x2="15" y2="21"/>
    """,
    "kidneys": """
        <path d="M6.5 3.5 C3.5 3.5 2 7 2 10.5 C2 15 3.8 18 6.5 18 C8.2 18 9.2 15.5 8.3 11 C7.8 8.8 8 6.5 6.5 3.5 Z"/>
        <path d="M16.5 3.5 C19.5 3.5 21 7 21 10.5 C21 15 19.2 18 16.5 18 C14.8 18 13.8 15.5 14.7 11 C15.2 8.8 15 6.5 16.5 3.5 Z"/>
    """,
    "digital_twin": """
        <path d="M6.5 3.5 C3.5 3.5 2 7 2 10.5 C2 15 3.8 18 6.5 18 C8.2 18 9.2 15.5 8.3 11 C7.8 8.8 8 6.5 6.5 3.5 Z"/>
        <path d="M16.5 3.5 C19.5 3.5 21 7 21 10.5 C21 15 19.2 18 16.5 18 C14.8 18 13.8 15.5 14.7 11 C15.2 8.8 15 6.5 16.5 3.5 Z"/>
    """,
    "cpu": """
        <rect width="16" height="16" x="4" y="4" rx="2"/>
        <rect width="6" height="6" x="9" y="9" rx="1"/>
        <path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>
    """,
    "evidence": """
        <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1-2.5-2.5Z"/>
        <path d="M6 6h10"/>
        <path d="M6 10h10"/>
        <path d="M6 14h6"/>
    """,
    "settings": """
        <circle cx="12" cy="12" r="3"/>
        <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1Z"/>
    """,
    "profile": """
        <circle cx="12" cy="7" r="4"/>
        <path d="M5.5 21a8.5 8.5 0 0 1 13 0"/>
    """,
    "safety": """
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/>
        <path d="m9 12 2 2 4-4"/>
    """,
    "alert_triangle": """
        <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>
        <line x1="12" y1="9" x2="12" y2="13"/>
        <line x1="12" y1="17" x2="12.01" y2="17"/>
    """,
    "alert_circle": """
        <circle cx="12" cy="12" r="10"/>
        <line x1="12" y1="8" x2="12" y2="12"/>
        <line x1="12" y1="16" x2="12.01" y2="16"/>
    """,
    "check_circle": """
        <circle cx="12" cy="12" r="10"/>
        <path d="m9 12 2 2 4-4"/>
    """,
    "info": """
        <circle cx="12" cy="12" r="10"/>
        <path d="M12 16v-4"/>
        <path d="M12 8h.01"/>
    """,
    "activity": """
        <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
    """,
    "trend_up": """
        <polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>
        <polyline points="16 7 22 7 22 13"/>
    """,
    "trend_down": """
        <polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/>
        <polyline points="16 17 22 17 22 11"/>
    """,
    "document": """
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
        <polyline points="14 2 14 8 20 8"/>
        <line x1="16" y1="13" x2="8" y2="13"/>
        <line x1="16" y1="17" x2="8" y2="17"/>
        <line x1="10" y1="9" x2="8" y2="9"/>
    """,
    "prescription": """
        <rect width="16" height="8" x="4" y="8" rx="4" transform="rotate(-45 12 12)"/>
        <line x1="6" y1="18" x2="18" y2="6"/>
    """,
    "lab": """
        <path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.069-10.127A2 2 0 0 1 14 9.527V2"/>
        <path d="M8.5 2h7"/>
        <path d="M7 16h10"/>
    """,
    "trash": """
        <path d="M3 6h18"/>
        <path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/>
        <path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>
        <line x1="10" y1="11" x2="10" y2="17"/>
        <line x1="14" y1="11" x2="14" y2="17"/>
    """,
    "download": """
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
        <polyline points="7 10 12 15 17 10"/>
        <line x1="12" y1="15" x2="12" y2="3"/>
    """,
    "upload": """
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
        <polyline points="17 8 12 3 7 8"/>
        <line x1="12" y1="3" x2="12" y2="15"/>
    """,
    "search": """
        <circle cx="11" cy="11" r="8"/>
        <path d="m21 21-4.3-4.3"/>
    """,
    "plus": """
        <line x1="12" y1="5" x2="12" y2="19"/>
        <line x1="5" y1="12" x2="19" y2="12"/>
    """,
    "arrow_up_right": """
        <line x1="7" y1="17" x2="17" y2="7"/>
        <polyline points="7 7 17 7 17 17"/>
    """,
    "eye": """
        <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/>
        <circle cx="12" cy="12" r="3"/>
    """,
    "lock": """
        <rect width="18" height="11" x="3" y="11" rx="2" ry="2"/>
        <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
    """,
    "bell": """
        <path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/>
        <path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>
    """,
    "crosshair": """
        <circle cx="12" cy="12" r="10"/>
        <line x1="22" y1="12" x2="18" y2="12"/>
        <line x1="6" y1="12" x2="2" y2="12"/>
        <line x1="12" y1="6" x2="12" y2="2"/>
        <line x1="12" y1="22" x2="12" y2="18"/>
    """,
    "users": """
        <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>
        <circle cx="9" cy="7" r="4"/>
        <path d="M22 21v-2a4 4 0 0 0-3-3.87"/>
        <path d="M16 3.13a4 4 0 0 1 0 7.75"/>
    """,
    "database": """
        <ellipse cx="12" cy="5" rx="9" ry="3"/>
        <path d="M3 5V19A9 3 0 0 0 21 19V5"/>
        <path d="M3 12A9 3 0 0 0 21 12"/>
    """,
    "flask": """
        <path d="M10 2v7.31L4.67 19.3A1 1 0 0 0 5.54 21h12.92a1 1 0 0 0 .87-1.7L14 9.31V2"/>
        <line x1="8.5" y1="2" x2="15.5" y2="2"/>
    """,
    "filter": """
        <polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>
    """
}

def render_icon(
    name: str,
    size: int = 18,
    color: Optional[str] = None,
    extra_class: str = "",
    stroke_width: float = 2.0,
) -> str:
    """
    Renders an inline SVG icon from the allowlist with guaranteed pixel perfection.
    Falls back to 'activity' icon if an unknown name is requested.
    """
    path_data = ICON_ALLOWLIST.get(name.lower())
    if not path_data:
        # Graceful fallback to activity icon
        path_data = ICON_ALLOWLIST["activity"]

    color_attr = f'stroke="{color}"' if color else 'stroke="currentColor"'
    classes = f"renova-icon {extra_class}".strip()

    return (
        f'<svg class="{classes}" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" {color_attr} '
        f'stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round" '
        f'style="display:inline-block; vertical-align:middle;">'
        f'{path_data.strip()}'
        f'</svg>'
    )

# ============================================================
# BRAND ASSET HELPER
# ============================================================

def get_renova_logo_svg(size: int = 44) -> str:
    """
    Loads and returns the standalone assets/renova_mark.svg as inline SVG.
    """
    candidates = [
        Path("assets/renova_mark.svg"),
        Path(__file__).resolve().parent.parent / "assets" / "renova_mark.svg",
        Path("d:/CKD_Digital_twin/assets/renova_mark.svg"),
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            try:
                content = p.read_text(encoding="utf-8")
                # Wrap in custom-sized wrapper
                return (
                    f'<div class="renova-brand-mark" style="width:{size}px; height:{size}px; display:inline-flex; align-items:center; justify-content:center;">'
                    f'{content}'
                    f'</div>'
                )
            except OSError:
                pass

    # High-quality programmatic SVG fallback if file not found
    return (
        f'<svg class="renova-brand-mark" width="{size}" height="{size}" viewBox="0 0 100 100" fill="none">'
        f'<ellipse cx="50" cy="50" rx="42" ry="42" stroke="{MUTED_BORDER}" stroke-width="2" stroke-dasharray="4 3"/>'
        f'<path d="M 22 26 A 42 42 0 0 1 82 32" stroke="{ROSE_PINK}" stroke-width="3" stroke-linecap="round"/>'
        f'<circle cx="82" cy="32" r="3.5" fill="{ROSE_PINK}"/>'
        f'<path d="M 44 23 C 62 23, 76 33, 76 50 C 76 66, 62 77, 44 77 C 28 77, 24 64, 25 50 C 26 36, 28 23, 44 23 Z" fill="{DARK_PLUM}"/>'
        f'<path d="M 28 42 C 34 45, 36 55, 28 58 C 31 52, 31 48, 28 42 Z" fill="{SOFT_BLUSH}"/>'
        f'<path d="M 40 40 C 49 35, 59 42, 57 51 C 55 59, 45 61, 40 56 C 36 52, 38 45, 43 43 C 47 41, 51 44, 50 48" fill="none" stroke="{ROSE_PINK}" stroke-width="3" stroke-linecap="round"/>'
        f'</svg>'
    )


def render_renova_logo(size: int = 44) -> str:
    """Reusable helper for rendering the official Renova brand logo."""
    return get_renova_logo_svg(size=size)


# ============================================================
# CENTRALIZED PLOTLY CHART THEME HELPER
# ============================================================

def apply_renova_chart_theme(
    fig: go.Figure,
    height: Optional[int] = None,
    title: Optional[str] = None,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    showlegend: bool = True,
) -> go.Figure:
    """
    Applies the cohesive Renova plum & rose visual theme to any Plotly figure
    without altering any underlying traces, values, time ranges, or calculation logic.
    """
    # Palette sequence for multi-trace charts
    palette_sequence = [
        DARK_PLUM,     # Main data series
        ROSE_PINK,     # Highlight / What-If / Active trend
        DEEP_BURGUNDY, # Secondary comparative series
        DUSTY_BERRY,   # Supporting marker
        SOFT_CORAL,    # Tertiary accent
        WARM_PEACH,    # Highlight point
    ]

    # Safely theme each trace color if not already custom-colored
    for idx, trace in enumerate(fig.data):
        color = palette_sequence[idx % len(palette_sequence)]
        if hasattr(trace, "marker"):
            if isinstance(trace, go.Scatter):
                # Smooth lines + subtle markers
                if not trace.line.color:
                    trace.line.color = color
                    trace.line.width = 2.5
                if not trace.marker.color:
                    trace.marker.color = color
                    trace.marker.size = 6
            elif isinstance(trace, go.Bar):
                # If single bar with multiple entries, give distinctive colors
                if not trace.marker.color:
                    if len(getattr(trace, "x", [])) == 2:
                        # e.g., Current vs What-If
                        trace.marker.color = [DARK_PLUM, ROSE_PINK]
                    else:
                        trace.marker.color = color
                # Add rounded corner styling for modern look
                trace.marker.cornerradius = 6

    # Update figure layout with clean editorial typography and soft grid
    layout_updates: Dict[str, Any] = {
        "plot_bgcolor": "rgba(255, 255, 255, 0.6)",
        "paper_bgcolor": "rgba(0, 0, 0, 0)",
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            "size": 12,
            "color": TEXT_MAIN,
        },
        "hoverlabel": {
            "bgcolor": DARK_PLUM,
            "font_size": 12,
            "font_family": "Inter, sans-serif",
            "font_color": WHITE,
            "bordercolor": DUSTY_BERRY,
        },
        "xaxis": {
            "gridcolor": MUTED_BORDER,
            "gridwidth": 0.75,
            "zerolinecolor": MUTED_BORDER,
            "tickfont": {"size": 11, "color": TEXT_MUTED},
            "title_font": {"size": 12, "color": TEXT_MAIN},
            "showline": True,
            "linecolor": MUTED_BORDER,
        },
        "yaxis": {
            "gridcolor": MUTED_BORDER,
            "gridwidth": 0.75,
            "zerolinecolor": MUTED_BORDER,
            "tickfont": {"size": 11, "color": TEXT_MUTED},
            "title_font": {"size": 12, "color": TEXT_MAIN},
            "showline": True,
            "linecolor": MUTED_BORDER,
        },
        "margin": {"l": 50, "r": 20, "t": 50, "b": 45},
        "showlegend": showlegend,
    }

    if title:
        layout_updates["title"] = {
            "text": f"<b>{title}</b>",
            "font": {"size": 15, "color": DARK_PLUM, "family": "'Plus Jakarta Sans', Inter, sans-serif"},
            "x": 0.0,
            "xanchor": "left",
        }

    if xaxis_title:
        layout_updates["xaxis"]["title"] = xaxis_title
    if yaxis_title:
        layout_updates["yaxis"]["title"] = yaxis_title
    if height:
        layout_updates["height"] = height

    fig.update_layout(**layout_updates)
    return fig
