"""Centralized Dark & Light Mode design system tokens, CSS, and Matplotlib styling."""

from __future__ import annotations

import matplotlib as mpl
import streamlit as st

DARK_MODE = "Dark Mode"
LIGHT_MODE = "Light Mode"
THEME_MODES = (DARK_MODE, LIGHT_MODE)

THEMES: dict[str, dict[str, str]] = {
    DARK_MODE: {
        "mode": DARK_MODE,
        "main_bg": "#101010",
        "header_bg": "rgba(16, 16, 16, 0.90)",
        "sidebar_bg": "#090909",
        "card_bg": "#191919",
        "card_hover_bg": "#1D1D20",
        "elevated_bg": "#202020",
        "hover_bg": "#27272A",
        "border": "#2A2A2A",
        "border_hover": "#3A3A3E",
        "text_primary": "#F5F5F5",
        "text_secondary": "#A1A1AA",
        "text_muted": "#71717A",
        "primary_btn_bg": "#F5F5F5",
        "primary_btn_text": "#090909",
        "primary_btn_hover": "#E4E4E7",
        "success": "#10B981",
        "success_soft": "rgba(16, 185, 129, 0.14)",
        "success_border": "rgba(16, 185, 129, 0.38)",
        "safe_pill_bg": "#0D2B20",
        "safe_pill_text": "#34D399",
        "safe_pill_border": "rgba(52, 211, 153, 0.30)",
        "danger": "#EF4444",
        "danger_soft": "rgba(239, 68, 68, 0.14)",
        "danger_border": "rgba(239, 68, 68, 0.38)",
        "alert_pill_bg": "#351515",
        "alert_pill_text": "#F87171",
        "alert_pill_border": "rgba(248, 113, 113, 0.30)",
        "neutral_soft": "rgba(161, 161, 170, 0.12)",
        "logo_fg": "#FFFFFF",
        "table_bg": "#101010",
        "table_header_bg": "#202020",
        "table_row_hover": "#191919",
        "table_row_border": "#222225",
        "search_bg": "#171717",
        "search_text": "#F5F5F5",
        "search_placeholder": "#858585",
        "search_border": "#303030",
        "search_focus_border": "#505050",
        "search_icon_hex": "%23999999",
        "search_kbd_bg": "#222225",
        "select_bg": "#171717",
        "select_border": "#303030",
        "select_focus_border": "#505050",
        "chip_bg": "#292929",
        "chip_border": "#3A3A3E",
        "dropdown_bg": "#191919",
        "dropdown_hover": "#27272A",
        "chart_line": "#F5F5F5",
        "chart_area_top": "rgba(245, 245, 245, 0.22)",
        "chart_area_bottom": "rgba(245, 245, 245, 0.01)",
        "chart_bar_neutral": "#A1A1AA",
        "cm_cmap": "bone",
    },
    LIGHT_MODE: {
        "mode": LIGHT_MODE,
        "main_bg": "#F5F5F5",
        "header_bg": "rgba(245, 245, 245, 0.92)",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "card_hover_bg": "#FAFAFA",
        "elevated_bg": "#F9FAFB",
        "hover_bg": "#F3F4F6",
        "border": "#E5E7EB",
        "border_hover": "#D1D5DB",
        "text_primary": "#171717",
        "text_secondary": "#71717A",
        "text_muted": "#71717A",
        "primary_btn_bg": "#171717",
        "primary_btn_text": "#FFFFFF",
        "primary_btn_hover": "#27272A",
        "success": "#059669",
        "success_soft": "rgba(16, 185, 129, 0.12)",
        "success_border": "rgba(16, 185, 129, 0.35)",
        "safe_pill_bg": "#ECFDF5",
        "safe_pill_text": "#059669",
        "safe_pill_border": "rgba(5, 150, 105, 0.30)",
        "danger": "#DC2626",
        "danger_soft": "rgba(239, 68, 68, 0.10)",
        "danger_border": "rgba(239, 68, 68, 0.35)",
        "alert_pill_bg": "#FEF2F2",
        "alert_pill_text": "#DC2626",
        "alert_pill_border": "rgba(220, 38, 38, 0.30)",
        "neutral_soft": "rgba(113, 113, 122, 0.10)",
        "logo_fg": "#171717",
        "table_bg": "#FFFFFF",
        "table_header_bg": "#F3F4F6",
        "table_row_hover": "#F9FAFB",
        "table_row_border": "#E5E7EB",
        "search_bg": "#F3F4F5",
        "search_text": "#171717",
        "search_placeholder": "#858585",
        "search_border": "#E0E2E5",
        "search_focus_border": "#B8BBC0",
        "search_icon_hex": "%23777777",
        "search_kbd_bg": "#FFFFFF",
        "select_bg": "#FFFFFF",
        "select_border": "#E0E2E5",
        "select_focus_border": "#B8BBC0",
        "chip_bg": "#F3F4F5",
        "chip_border": "#E0E2E5",
        "dropdown_bg": "#FFFFFF",
        "dropdown_hover": "#F3F4F5",
        "chart_line": "#171717",
        "chart_area_top": "rgba(23, 23, 23, 0.14)",
        "chart_area_bottom": "rgba(23, 23, 23, 0.01)",
        "chart_bar_neutral": "#71717A",
        "cm_cmap": "Greys",
    },
}

# Backwards-compatible default reference
COLORS = THEMES[DARK_MODE]


def init_theme_state() -> str:
    """Initialize theme_mode in session state and persist via query_params."""
    if "theme_mode" not in st.session_state:
        qp_val = str(st.query_params.get("theme", "")).strip().lower()
        st.session_state["theme_mode"] = LIGHT_MODE if qp_val == "light" else DARK_MODE
    return str(st.session_state["theme_mode"])


def get_active_theme() -> str:
    """Return active theme mode ('Dark Mode' or 'Light Mode')."""
    mode = init_theme_state()
    return mode if mode in THEMES else DARK_MODE


def set_theme_mode(mode: str) -> None:
    """Update active theme in session state and browser URL query params."""
    normalized = LIGHT_MODE if mode == LIGHT_MODE else DARK_MODE
    st.session_state["theme_mode"] = normalized
    st.query_params["theme"] = "light" if normalized == LIGHT_MODE else "dark"


def get_theme_colors(theme_mode: str | None = None) -> dict[str, str]:
    """Return the palette dictionary for the specified or active theme."""
    mode = theme_mode or get_active_theme()
    return THEMES.get(mode, THEMES[DARK_MODE])


def compact_html(raw: str) -> str:
    """Strip line indentation so st.markdown never parses HTML blocks as code."""
    return "".join(line.strip() for line in raw.splitlines())


def apply_matplotlib_theme(theme_mode: str | None = None) -> None:
    """Configure Matplotlib globally to match the active CreditGuard AI theme."""
    c = get_theme_colors(theme_mode)
    mpl.rcParams.update(
        {
            "figure.facecolor": c["card_bg"],
            "axes.facecolor": c["card_bg"],
            "savefig.facecolor": c["card_bg"],
            "axes.edgecolor": c["border"],
            "axes.labelcolor": c["text_secondary"],
            "axes.titlecolor": c["text_primary"],
            "xtick.color": c["text_secondary"],
            "ytick.color": c["text_secondary"],
            "grid.color": c["border"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "text.color": c["text_primary"],
            "legend.facecolor": c["elevated_bg"],
            "legend.edgecolor": c["border"],
            "legend.labelcolor": c["text_primary"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 9.5,
        }
    )


def inject_global_styles(theme_mode: str | None = None) -> None:
    """Inject centralized Dark/Light SaaS CSS across every CreditGuard AI page."""
    c = get_theme_colors(theme_mode)
    is_light = c["mode"] == LIGHT_MODE
    alert_err_bg = "rgba(239, 68, 68, 0.08)" if is_light else "rgba(239, 68, 68, 0.10)"
    alert_ok_bg = "rgba(16, 185, 129, 0.08)" if is_light else "rgba(16, 185, 129, 0.10)"
    nav_active_bg = c["hover_bg"] if is_light else c["card_bg"]

    css = f"""
    <style>
    :root {{
        --cg-main-bg: {c["main_bg"]};
        --cg-sidebar-bg: {c["sidebar_bg"]};
        --cg-card-bg: {c["card_bg"]};
        --cg-elevated-bg: {c["elevated_bg"]};
        --cg-border: {c["border"]};
        --cg-text-primary: {c["text_primary"]};
        --cg-text-secondary: {c["text_secondary"]};
        --cg-search-bg: {c["search_bg"]};
        --cg-search-text: {c["search_text"]};
        --cg-search-placeholder: {c["search_placeholder"]};
        --cg-search-border: {c["search_border"]};
        --cg-search-focus-border: {c["search_focus_border"]};
        --cg-search-kbd-bg: {c["search_kbd_bg"]};
    }}

    /* =================================================================
       1. APP CANVAS & LAYOUT
       ================================================================= */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{
        background-color: {c["main_bg"]} !important;
        color: {c["text_primary"]} !important;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        overflow-x: hidden;
    }}

    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stAppViewContainer"] span,
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4 {{
        color: inherit;
    }}

    [data-testid="stHeader"] {{
        background-color: {c["header_bg"]} !important;
        backdrop-filter: blur(8px);
        border-bottom: 1px solid {c["border"]};
        color: {c["text_primary"]} !important;
    }}

    [data-testid="stHeader"] button,
    [data-testid="stHeader"] svg {{
        color: {c["text_primary"]} !important;
        fill: {c["text_primary"]} !important;
    }}

    .block-container,
    [data-testid="stMainBlockContainer"] {{
        padding-top: 1.5rem !important;
        padding-bottom: 2.25rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
        width: 100% !important;
        color: {c["text_primary"]} !important;
    }}

    /* =================================================================
       2. FIXED DESKTOP SIDEBAR (252px) & LEFT-ALIGNED NAVIGATION
       ================================================================= */
    @media (min-width: 769px) {{
        [data-testid="stSidebar"] {{
            min-width: 252px !important;
            max-width: 252px !important;
            width: 252px !important;
        }}
    }}

    [data-testid="stSidebar"] {{
        background-color: {c["sidebar_bg"]} !important;
        border-right: 1px solid {c["border"]} !important;
        overflow-x: hidden !important;
    }}

    [data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebarUserContent"] {{
        background-color: {c["sidebar_bg"]} !important;
        padding: 0.55rem 0.65rem 0.7rem 0.65rem !important;
        overflow-x: hidden !important;
    }}

    [data-testid="stSidebarHeader"] {{
        padding: 0.4rem 0.65rem 0 0.65rem !important;
        margin-bottom: 0 !important;
        min-height: 2.1rem !important;
    }}

    [data-testid="stSidebar"] .stElementContainer {{
        margin-bottom: 0.06rem !important;
    }}

    /* Force left-aligned icon + label inside Streamlit sidebar nav buttons */
    [data-testid="stSidebar"] .stButton > button {{
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
        gap: 0.5rem !important;
        background-color: transparent !important;
        color: {c["text_secondary"]} !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        padding: 0.32rem 0.56rem !important;
        min-height: 32px !important;
        font-size: 0.83rem !important;
        font-weight: 500 !important;
        white-space: nowrap !important;
        transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
    }}

    [data-testid="stSidebar"] .stButton > button > div {{
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        width: 100% !important;
        gap: 0.5rem !important;
    }}

    [data-testid="stSidebar"] .stButton > button p {{
        margin: 0 !important;
        text-align: left !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }}

    [data-testid="stSidebar"] .stButton > button:hover {{
        background-color: {nav_active_bg} !important;
        color: {c["text_primary"]} !important;
        border-color: {c["border"]} !important;
    }}

    [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background-color: {nav_active_bg} !important;
        color: {c["text_primary"]} !important;
        border: 1px solid {c["border"]} !important;
        font-weight: 600 !important;
        box-shadow: inset 2.5px 0 0 {c["text_primary"]} !important;
    }}

    .cg-sidebar-brand {{
        padding: 0.15rem 0.2rem 0.65rem 0.2rem;
        margin-bottom: 0.2rem;
    }}

    .cg-brand-tagline {{
        font-size: 0.69rem;
        color: {c["text_muted"]};
        margin-top: 0.14rem;
        letter-spacing: 0.02em;
    }}

    .cg-nav-group {{
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {c["text_muted"]};
        padding: 0.42rem 0.35rem 0.15rem 0.35rem;
    }}

    .cg-sidebar-footer {{
        margin-top: 0.45rem;
        padding-top: 0.55rem;
        border-top: 1px solid {c["border"]};
    }}

    .cg-sidebar-footer-card {{
        background-color: {c["elevated_bg"]};
        border: 1px solid {c["border"]};
        border-radius: 10px;
        padding: 0.65rem 0.78rem;
    }}

    /* =================================================================
       3. MAIN BUTTONS, INPUTS, SELECTBOXES & MULTISELECTS
       ================================================================= */
    [data-testid="stMain"] .stButton > button,
    [data-testid="stMain"] .stDownloadButton > button {{
        background-color: {c["elevated_bg"]} !important;
        color: {c["text_primary"]} !important;
        border: 1px solid {c["border"]} !important;
        border-radius: 9px !important;
        min-height: 40px !important;
        padding: 0.45rem 0.95rem !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        transition: background-color 0.15s ease, border-color 0.15s ease !important;
    }}

    [data-testid="stMain"] .stButton > button:hover,
    [data-testid="stMain"] .stDownloadButton > button:hover {{
        background-color: {c["hover_bg"]} !important;
        border-color: {c["border_hover"]} !important;
    }}

    [data-testid="stMain"] .stButton > button[kind="primary"] {{
        background-color: {c["primary_btn_bg"]} !important;
        color: {c["primary_btn_text"]} !important;
        border: 1px solid {c["primary_btn_bg"]} !important;
        font-weight: 600 !important;
    }}

    [data-testid="stMain"] .stButton > button[kind="primary"]:hover {{
        background-color: {c["primary_btn_hover"]} !important;
        color: {c["primary_btn_text"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stNumberInput"] input,
    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stTextInput"] [data-testid="stTextInputRootElement"],
    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stNumberInput"] div[data-baseweb="base-input"],
    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stNumberInput"] div[data-baseweb="input"] {{
        background-color: {c["elevated_bg"]} !important;
        color: {c["text_primary"]} !important;
        border-color: {c["border"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stTextInput"] [data-testid="stTextInputRootElement"],
    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stNumberInput"] div[data-baseweb="input"] {{
        border: 1px solid {c["border"]} !important;
        border-radius: 9px !important;
        min-height: 40px !important;
        box-shadow: none !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stTextInput"] [data-testid="stTextInputField"] {{
        background: transparent !important;
        color: {c["text_primary"]} !important;
        -webkit-text-fill-color: {c["text_primary"]} !important;
        caret-color: {c["text_primary"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stTextInput"] input,
    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stNumberInput"] input {{
        color: {c["text_primary"]} !important;
        caret-color: {c["text_primary"]} !important;
        -webkit-text-fill-color: {c["text_primary"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stTextInput"] input::placeholder,
    html body [data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stNumberInput"] input::placeholder {{
        color: {c["search_placeholder"]} !important;
        opacity: 1 !important;
        -webkit-text-fill-color: {c["search_placeholder"]} !important;
    }}

    /* =================================================================
       3B. SIDEBAR SEARCH INPUT (SCOPED TO REACT-ARIA TEXTFIELD DOM)
       ================================================================= */
    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search {{
        margin-top: 0.1rem !important;
        margin-bottom: 16px !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search .react-aria-TextField {{
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search [data-testid="stTextInputRootElement"] {{
        box-sizing: border-box !important;
        position: relative !important;
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
        height: 44px !important;
        min-height: 44px !important;
        max-height: 44px !important;
        background-color: {c["search_bg"]} !important;
        border: 1px solid {c["search_border"]} !important;
        border-radius: 11px !important;
        box-shadow: none !important;
        outline: none !important;
        padding: 0 50px 0 26px !important;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='{c['search_icon_hex']}' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E") !important;
        background-repeat: no-repeat !important;
        background-position: 12px center !important;
        background-size: 15px 15px !important;
        transition: border-color 0.15s ease, background-color 0.15s ease !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search [data-testid="stTextInputRootElement"]:hover {{
        border-color: {c["search_focus_border"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search [data-testid="stTextInputRootElement"]:focus-within {{
        border-color: {c["search_focus_border"]} !important;
        box-shadow: none !important;
        outline: none !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search [data-testid="stTextInputRootElement"]::after {{
        content: "⌘ K";
        position: absolute;
        right: 10px;
        top: 50%;
        transform: translateY(-50%);
        font-size: 11px;
        font-weight: 500;
        line-height: 1;
        color: {c["search_placeholder"]};
        background-color: {c["search_kbd_bg"]};
        border: 1px solid {c["search_border"]};
        border-radius: 6px;
        padding: 3px 6px;
        pointer-events: none;
        letter-spacing: 0.02em;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search [data-testid="stTextInputRootElement"] > div {{
        display: none !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search [data-testid="stTextInputField"] {{
        box-sizing: border-box !important;
        width: 100% !important;
        height: 42px !important;
        min-height: 42px !important;
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        outline: none !important;
        padding: 0 12px !important;
        margin: 0 !important;
        font-size: 14px !important;
        line-height: 20px !important;
        color: {c["search_text"]} !important;
        caret-color: {c["search_text"]} !important;
        -webkit-text-fill-color: {c["search_text"]} !important;
        -webkit-appearance: none !important;
        appearance: none !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSidebar"] .st-key-sidebar_nav_search [data-testid="stTextInputField"]::placeholder {{
        color: {c["search_placeholder"]} !important;
        opacity: 1 !important;
        -webkit-text-fill-color: {c["search_placeholder"]} !important;
        font-size: 14px !important;
    }}

    [data-testid="stSidebar"] [data-testid="InputInstructions"] {{
        display: none !important;
    }}

    [data-testid="stSidebar"] iframe {{
        display: none !important;
        height: 0 !important;
    }}

    /* =================================================================
       3C. REACT-ARIA SELECTBOX & MULTISELECT (STREAMLIT 1.68 DOM)
       ================================================================= */
    html body [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"],
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] .react-aria-ComboBox > div[role="group"] {{
        background-color: {c["select_bg"]} !important;
        color: {c["text_primary"]} !important;
        border: 1px solid {c["select_border"]} !important;
        border-radius: 9px !important;
        min-height: 40px !important;
        box-shadow: none !important;
        transition: border-color 0.15s ease, background-color 0.15s ease !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:hover,
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] .react-aria-ComboBox > div[role="group"]:hover,
    html body [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:focus-within,
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] .react-aria-ComboBox > div[role="group"]:focus-within {{
        border-color: {c["select_focus_border"]} !important;
        box-shadow: none !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] input[role="combobox"],
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] input[role="combobox"] {{
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        outline: none !important;
        color: {c["text_primary"]} !important;
        caret-color: {c["text_primary"]} !important;
        -webkit-text-fill-color: {c["text_primary"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] input[role="combobox"]::placeholder,
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] input[role="combobox"]::placeholder {{
        color: {c["search_placeholder"]} !important;
        opacity: 1 !important;
        -webkit-text-fill-color: {c["search_placeholder"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] button[aria-label="Open"],
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] button[aria-label="Open"],
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] button[aria-label="Clear all"] {{
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        color: {c["text_secondary"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] button[aria-label="Open"] svg,
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] button[aria-label="Open"] svg,
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] button[aria-label="Clear all"] svg {{
        fill: {c["text_secondary"]} !important;
        color: {c["text_secondary"]} !important;
    }}

    /* Multiselect tags container & selected chips (span[data-tag]) */
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"],
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"] > span[role="group"] {{
        background: transparent !important;
        background-color: transparent !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] span[data-tag] {{
        background-color: {c["chip_bg"]} !important;
        color: {c["text_primary"]} !important;
        border: 1px solid {c["chip_border"]} !important;
        border-radius: 6px !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] span[data-tag] span {{
        color: {c["text_primary"]} !important;
        -webkit-text-fill-color: {c["text_primary"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] span[data-tag] button {{
        background: transparent !important;
        border: none !important;
        color: {c["text_secondary"]} !important;
    }}

    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] span[data-tag] button svg,
    html body [data-testid="stAppViewContainer"] [data-testid="stMultiSelect"] span[data-tag] button svg path {{
        stroke: {c["text_secondary"]} !important;
        color: {c["text_secondary"]} !important;
    }}

    /* Dropdown Portals (rendered under body) */
    html body div[data-testid="stSelectboxVirtualDropdown"],
    html body div[data-testid="stMultiSelectDropdown"] {{
        background-color: {c["dropdown_bg"]} !important;
        border: 1px solid {c["select_border"]} !important;
        border-radius: 10px !important;
        box-shadow: {"0 8px 24px rgba(0, 0, 0, 0.08)" if is_light else "0 8px 24px rgba(0, 0, 0, 0.48)"} !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
    }}

    html body div[data-testid="stSelectboxVirtualDropdown"] [role="listbox"],
    html body div[data-testid="stMultiSelectDropdown"] [role="listbox"] {{
        background-color: {c["dropdown_bg"]} !important;
        color: {c["text_primary"]} !important;
    }}

    html body div[data-testid="stSelectboxVirtualDropdown"] [role="option"],
    html body div[data-testid="stSelectboxVirtualDropdown"] [role="option"] > div,
    html body div[data-testid="stMultiSelectDropdown"] [role="option"],
    html body div[data-testid="stMultiSelectDropdown"] [role="option"] > div,
    html body div[data-testid="stMultiSelectDropdown"] [role="option"] span {{
        background-color: transparent !important;
        color: {c["text_primary"]} !important;
    }}

    html body div[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
    html body div[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
    html body div[data-testid="stMultiSelectDropdown"] [role="option"]:hover,
    html body div[data-testid="stMultiSelectDropdown"] [role="option"][data-focused="true"] {{
        background-color: {c["dropdown_hover"]} !important;
        color: {c["text_primary"]} !important;
    }}

    html body div[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
    html body div[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-selected="true"],
    html body div[data-testid="stMultiSelectDropdown"] [role="option"][aria-selected="true"],
    html body div[data-testid="stMultiSelectDropdown"] [role="option"][data-selected="true"] {{
        background-color: {c["dropdown_hover"]} !important;
        font-weight: 600 !important;
    }}

    [data-testid="stNumberInput"] input:focus,
    [data-testid="stTextInput"] input:focus {{
        border-color: {c["text_secondary"]} !important;
        box-shadow: none !important;
        outline: none !important;
    }}

    [data-testid="stNumberInput"] button {{
        background-color: {c["card_bg"]} !important;
        color: {c["text_secondary"]} !important;
        border-color: {c["border"]} !important;
    }}

    /* Tooltip icons, radio circles & inline code in both themes */
    [data-testid="stTooltipIcon"] svg {{
        color: {c["text_secondary"]} !important;
        stroke: {c["text_secondary"]} !important;
    }}

    [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child {{
        background-color: {c["card_bg"]} !important;
        border-color: {c["text_secondary"]} !important;
    }}

    [data-testid="stMain"] code {{
        background-color: {c["hover_bg"]} !important;
        color: {c["text_primary"]} !important;
        border: 1px solid {c["border"]} !important;
        padding: 0.12rem 0.36rem !important;
        border-radius: 5px !important;
    }}

    label, .stRadio label, .stSelectbox label, .stMultiSelect label,
    .stNumberInput label, .stTextInput label, .stSlider label {{
        color: {c["text_secondary"]} !important;
        font-size: 0.81rem !important;
        font-weight: 500 !important;
    }}

    .stRadio div[role="radiogroup"] label p {{
        color: {c["text_primary"]} !important;
    }}

    [data-testid="stFileUploader"] section {{
        background-color: {c["elevated_bg"]} !important;
        border: 1px dashed {c["border_hover"]} !important;
        color: {c["text_primary"]} !important;
    }}

    [data-testid="stCodeBlock"], pre {{
        background-color: {c["elevated_bg"]} !important;
        border: 1px solid {c["border"]} !important;
        color: {c["text_primary"]} !important;
    }}

    /* =================================================================
       4. PAGE HEADERS, CARDS & KPI GRID
       ================================================================= */
    .cg-page-header {{
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 1.35rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid {c["border"]};
        flex-wrap: wrap;
    }}

    .cg-page-title {{
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: {c["text_primary"]};
        line-height: 1.2;
    }}

    .cg-page-subtitle {{
        margin: 0.35rem 0 0 0;
        font-size: 0.87rem;
        line-height: 1.5;
        color: {c["text_secondary"]};
    }}

    .cg-header-badge {{
        background-color: {c["card_bg"]};
        border: 1px solid {c["border"]};
        color: {c["text_secondary"]};
        padding: 0.34rem 0.72rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 500;
        white-space: nowrap;
    }}

    .cg-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.9rem;
        align-items: stretch;
        margin-bottom: 1rem;
    }}

    .cg-metric-card {{
        background-color: {c["card_bg"]};
        border: 1px solid {c["border"]};
        border-radius: 12px;
        padding: 1.05rem 1.15rem;
        transition: border-color 0.15s ease, background-color 0.15s ease;
        min-height: 118px;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        overflow: hidden;
    }}

    .cg-metric-card:hover {{
        border-color: {c["border_hover"]};
        background-color: {c["card_hover_bg"]};
    }}

    .cg-metric-top {{
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.65rem;
    }}

    .cg-metric-label {{
        font-size: 0.80rem;
        font-weight: 500;
        color: {c["text_secondary"]};
        line-height: 1.25;
    }}

    .cg-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        padding: 0.14rem 0.48rem;
        border-radius: 999px;
        font-size: 0.70rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
        flex-shrink: 0;
    }}

    .cg-pill-success {{
        background-color: {c["success_soft"]};
        color: {c["success"]};
        border: 1px solid {c["success_border"]};
    }}

    .cg-pill-danger {{
        background-color: {c["danger_soft"]};
        color: {c["danger"]};
        border: 1px solid {c["danger_border"]};
    }}

    .cg-pill-neutral {{
        background-color: {c["neutral_soft"]};
        color: {c["text_secondary"]};
        border: 1px solid {c["border"]};
    }}

    .cg-metric-bottom {{
        display: flex;
        align-items: baseline;
        gap: 0.55rem;
        flex-wrap: wrap;
    }}

    .cg-metric-value {{
        font-size: 1.72rem;
        font-weight: 700;
        color: {c["text_primary"]};
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        line-height: 1.1;
    }}

    .cg-metric-delta {{
        font-size: 0.78rem;
        color: {c["text_muted"]};
    }}

    .cg-card {{
        background-color: {c["card_bg"]};
        border: 1px solid {c["border"]};
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }}

    .cg-card-title {{
        margin: 0 0 0.2rem 0;
        font-size: 0.96rem;
        font-weight: 600;
        color: {c["text_primary"]};
    }}

    .cg-card-subtitle {{
        margin: 0 0 0.85rem 0;
        font-size: 0.80rem;
        color: {c["text_muted"]};
    }}

    /* =================================================================
       5. NATIVE CONTAINERS, TABS, ALERTS, EXPANDERS & DATAFRAMES
       ================================================================= */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {c["card_bg"]} !important;
        border: 1px solid {c["border"]} !important;
        border-radius: 12px !important;
    }}

    [data-testid="stMetric"] {{
        background-color: {c["elevated_bg"]};
        border: 1px solid {c["border"]};
        border-radius: 10px;
        padding: 0.8rem 0.95rem;
    }}

    [data-testid="stMetricLabel"] p {{
        color: {c["text_secondary"]} !important;
        font-size: 0.78rem !important;
    }}

    [data-testid="stMetricValue"] {{
        color: {c["text_primary"]} !important;
        font-variant-numeric: tabular-nums;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 1.25rem;
        border-bottom: 1px solid {c["border"]};
        background-color: transparent;
    }}

    .stTabs button[data-baseweb="tab"],
    .stTabs button[data-baseweb="tab"] p,
    .stTabs button[data-baseweb="tab"] span {{
        color: {c["text_secondary"]} !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        padding: 0.55rem 0.15rem !important;
        background-color: transparent !important;
    }}

    .stTabs button[data-baseweb="tab"]:hover,
    .stTabs button[data-baseweb="tab"]:hover p {{
        color: {c["text_primary"]} !important;
    }}

    .stTabs button[data-baseweb="tab"][aria-selected="true"],
    .stTabs button[data-baseweb="tab"][aria-selected="true"] p,
    .stTabs button[data-baseweb="tab"][aria-selected="true"] span {{
        color: {c["text_primary"]} !important;
        font-weight: 600 !important;
    }}

    .stTabs button[data-baseweb="tab"][aria-selected="true"] {{
        border-bottom: 2px solid {c["text_primary"]} !important;
    }}

    [data-testid="stExpander"] {{
        background-color: {c["card_bg"]} !important;
        border: 1px solid {c["border"]} !important;
        border-radius: 11px !important;
    }}

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {{
        color: {c["text_primary"]} !important;
        font-weight: 500 !important;
    }}

    [data-testid="stAlert"],
    [data-testid="stAlertContainer"] {{
        border-radius: 11px !important;
        border-width: 1px !important;
        background-color: {c["card_bg"]} !important;
        color: {c["text_primary"]} !important;
    }}

    [data-testid="stAlert"] p,
    [data-testid="stAlertContainer"] p {{
        color: {c["text_primary"]} !important;
    }}

    .stAlert:has([data-testid="stAlertContentError"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
        background-color: {alert_err_bg} !important;
        border: 1px solid {c["danger_border"]} !important;
    }}

    .stAlert:has([data-testid="stAlertContentSuccess"]),
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
        background-color: {alert_ok_bg} !important;
        border: 1px solid {c["success_border"]} !important;
    }}

    [data-testid="stCaptionContainer"] p {{
        color: {c["text_secondary"]} !important;
    }}

    /* =================================================================
       5B. STYLED TABLES & TRANSLUCENT STATUS PILLS
       ================================================================= */
    .cg-table-wrap {{
        border: 1px solid {c["border"]};
        border-radius: 10px;
        overflow-x: auto;
        overflow-y: auto;
        background-color: {c["table_bg"]};
    }}

    .cg-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.81rem;
        font-variant-numeric: tabular-nums;
        text-align: left;
    }}

    .cg-table thead th {{
        position: sticky;
        top: 0;
        z-index: 2;
        background-color: {c["table_header_bg"]};
        color: {c["text_secondary"]};
        font-weight: 600;
        font-size: 0.76rem;
        padding: 0.62rem 0.75rem;
        border-bottom: 1px solid {c["border"]};
        white-space: nowrap;
    }}

    .cg-table tbody td {{
        padding: 0.56rem 0.75rem;
        color: {c["text_primary"]};
        border-bottom: 1px solid {c["table_row_border"]};
        white-space: nowrap;
    }}

    .cg-table tbody tr:last-child td {{
        border-bottom: none;
    }}

    .cg-table tbody tr:hover td {{
        background-color: {c["table_row_hover"]};
    }}

    .cg-status-pill {{
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        padding: 0.16rem 0.58rem !important;
        border-radius: 999px !important;
        font-size: 0.70rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em !important;
        line-height: 1.25 !important;
        white-space: nowrap !important;
    }}

    .cg-status-safe {{
        background-color: {c["safe_pill_bg"]} !important;
        color: {c["safe_pill_text"]} !important;
        border: 1px solid {c["safe_pill_border"]} !important;
    }}

    .cg-status-alert {{
        background-color: {c["alert_pill_bg"]} !important;
        color: {c["alert_pill_text"]} !important;
        border: 1px solid {c["alert_pill_border"]} !important;
    }}

    hr {{
        border-color: {c["border"]} !important;
    }}

    /* =================================================================
       6. RESPONSIVE BREAKPOINTS
       ================================================================= */
    @media (max-width: 1100px) {{
        .cg-kpi-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}

    @media (max-width: 900px) {{
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}
        .cg-page-title {{
            font-size: 1.38rem;
        }}
        .cg-metric-value {{
            font-size: 1.42rem;
        }}
    }}

    @media (max-width: 600px) {{
        .cg-kpi-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
