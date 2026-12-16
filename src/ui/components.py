"""Reusable theme-aware SaaS UI components and sidebar navigation for CreditGuard AI."""

from __future__ import annotations

import html
import streamlit as st
import streamlit.components.v1 as components

from src.ui.branding import get_primary_logo_svg, get_sidebar_logo_svg
from src.ui.theme import (
    compact_html,
    get_active_theme,
    get_theme_colors,
)

NAV_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "Platform",
        [
            ("Dashboard", ":material/dashboard:"),
            ("Transaction Analyzer", ":material/radar:"),
            ("Transaction History", ":material/receipt_long:"),
            ("Fraud Analytics", ":material/analytics:"),
            ("Model Performance", ":material/monitoring:"),
        ],
    ),
    (
        "System",
        [
            ("Settings", ":material/settings:"),
            ("Documentation", ":material/menu_book:"),
            ("About Project", ":material/info:"),
        ],
    ),
]

ALL_NAV_ITEMS: list[tuple[str, str]] = [
    item for _, items in NAV_GROUPS for item in items
]


def render_page_header(
    title: str,
    line1: str,
    line2: str | None = None,
    badge_text: str | None = None,
) -> None:
    """Render a consistent page title, two-line subtitle, optional badge, and divider."""
    badge_html = (
        f'<span class="cg-header-badge">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )
    subtitle_html = (
        f"{html.escape(line1)}<br/>{html.escape(line2)}"
        if line2
        else html.escape(line1)
    )
    st.markdown(
        compact_html(
            f"""
            <div class="cg-page-header">
                <div>
                    <h1 class="cg-page-title">{html.escape(title)}</h1>
                    <p class="cg-page-subtitle">{subtitle_html}</p>
                </div>
                {badge_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_branded_banner(subtitle: str) -> None:
    """Render a selective halftone-framed brand showcase with the custom creditguard logo."""
    logo_svg = get_primary_logo_svg(with_halftone=True, width=320)
    st.markdown(
        compact_html(
            f"""
            <div class="cg-card" style="background:#090909;border-color:#2A2A2A;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;padding:1.25rem 1.5rem;">
                <div>{logo_svg}</div>
                <div style="text-align:right;">
                    <div style="font-size:0.82rem;font-weight:600;color:#F5F5F5;letter-spacing:0.06em;text-transform:uppercase;">
                        CREDITGUARD AI
                    </div>
                    <div style="font-size:0.80rem;color:#A1A1AA;margin-top:0.2rem;">
                        {html.escape(subtitle)}
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _metric_card_html(
    label: str,
    value: str,
    delta_text: str | None = None,
    pill_text: str | None = None,
    pill_variant: str = "neutral",
    tooltip: str | None = None,
) -> str:
    c = get_theme_colors()
    pill_cls = {
        "success": "cg-pill cg-pill-success",
        "danger": "cg-pill cg-pill-danger",
    }.get(pill_variant, "cg-pill cg-pill-neutral")

    pill_html = (
        f'<span class="{pill_cls}">{html.escape(pill_text)}</span>'
        if pill_text
        else ""
    )
    delta_html = (
        f'<span class="cg-metric-delta">{html.escape(delta_text)}</span>'
        if delta_text
        else ""
    )
    info_html = (
        f' <span title="{html.escape(tooltip)}" style="color:{c["text_muted"]};cursor:help;">ⓘ</span>'
        if tooltip
        else ""
    )

    return compact_html(
        f"""
        <div class="cg-metric-card">
            <div class="cg-metric-top">
                <span class="cg-metric-label">{html.escape(label)}{info_html}</span>
                {pill_html}
            </div>
            <div class="cg-metric-bottom">
                <span class="cg-metric-value">{html.escape(value)}</span>
                {delta_html}
            </div>
        </div>
        """
    )


def render_metric_card(
    label: str,
    value: str,
    delta_text: str | None = None,
    pill_text: str | None = None,
    pill_variant: str = "neutral",
    tooltip: str | None = None,
) -> None:
    """Render a standalone metric card."""
    st.markdown(
        _metric_card_html(label, value, delta_text, pill_text, pill_variant, tooltip),
        unsafe_allow_html=True,
    )


def render_metric_grid(cards: list[dict]) -> None:
    """Render a responsive equal-height 4-column KPI card grid."""
    cards_html = "".join(_metric_card_html(**c) for c in cards)
    st.markdown(f'<div class="cg-kpi-grid">{cards_html}</div>', unsafe_allow_html=True)


def render_card_header(title: str, subtitle: str | None = None) -> None:
    """Render a consistent card title and muted subtitle inside bordered containers."""
    sub_html = (
        f'<p class="cg-card-subtitle">{html.escape(subtitle)}</p>'
        if subtitle
        else ""
    )
    st.markdown(
        compact_html(
            f"""
            <div style="margin-bottom:0.55rem;">
                <p class="cg-card-title">{html.escape(title)}</p>
                {sub_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def status_pill_html(
    is_alert: bool,
    safe_label: str = "SAFE",
    alert_label: str = "FRAUD ALERT",
) -> str:
    """Return a translucent green SAFE or red FRAUD ALERT pill without dots."""
    cls = "cg-status-pill cg-status-alert" if is_alert else "cg-status-pill cg-status-safe"
    label = alert_label if is_alert else safe_label
    return f'<span class="{cls}">{html.escape(label)}</span>'


def render_styled_table(
    headers: list[str],
    body_rows_html: str,
    max_height_px: int = 420,
) -> None:
    """Render a scrollable themed table with sticky header and translucent status pills."""
    th_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    table_html = (
        f'<div class="cg-table-wrap" style="max-height:{max_height_px}px;">'
        f'<table class="cg-table">'
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{body_rows_html}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_alert_panel(
    is_fraud: bool,
    probability: float,
    threshold: float,
    risk_label: str,
    explanation_items: list[str],
) -> None:
    """Render high-contrast translucent SAFE / FRAUD ALERT result panel and risk drivers."""
    c = get_theme_colors()
    if is_fraud:
        banner_bg = "#351515"
        banner_border = "rgba(248, 113, 113, 0.42)"
        headline_color = "#F87171"
        body_color = "#FEE2E2"
        pill_style = "background-color:#4B1D1D;color:#FCA5A5;border:1px solid rgba(248,113,113,0.45);"
        pill_text = "FRAUD ALERT"
        headline = "Transaction flagged for review"
        message = "The transaction exceeds the configured alert threshold and requires further review."
    else:
        banner_bg = "#0D2B20"
        banner_border = "rgba(52, 211, 153, 0.40)"
        headline_color = "#34D399"
        body_color = "#D1FAE5"
        pill_style = "background-color:#123B2B;color:#34D399;border:1px solid rgba(52,211,153,0.45);"
        pill_text = "SAFE"
        headline = "Transaction approved"
        message = "No fraud alert triggered. The transaction falls below the active decision threshold."

    bullets = "".join(
        f'<li style="margin:0.3rem 0;color:{c["text_secondary"]};font-size:0.84rem;line-height:1.45;">{html.escape(item)}</li>'
        for item in explanation_items
    )

    st.markdown(
        compact_html(
            f"""
            <div style="background-color:{banner_bg};border:1px solid {banner_border};border-radius:12px;padding:1rem 1.15rem;margin-top:0.55rem;">
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.55rem;">
                    <div style="display:flex;align-items:center;gap:0.55rem;flex-wrap:wrap;">
                        <span class="cg-status-pill" style="{pill_style}">{pill_text}</span>
                        <span style="font-size:0.98rem;font-weight:700;color:{headline_color};">{headline}</span>
                    </div>
                    <span style="font-size:0.72rem;font-weight:600;color:{headline_color};letter-spacing:0.04em;text-transform:uppercase;">
                        {html.escape(risk_label)}
                    </span>
                </div>
                <div style="display:flex;gap:1.35rem;flex-wrap:wrap;margin-bottom:0.5rem;font-size:0.84rem;font-variant-numeric:tabular-nums;color:{body_color};">
                    <span><strong>Fraud Probability:</strong> <span style="color:{headline_color};font-weight:700;">{probability * 100:.2f}%</span></span>
                    <span><strong>Active Alert Threshold:</strong> <span style="color:{body_color};font-weight:600;">{threshold * 100:.2f}%</span></span>
                </div>
                <p style="margin:0;font-size:0.84rem;color:{body_color};line-height:1.45;">
                    {message}
                </p>
            </div>
            <div class="cg-card" style="border-color:{c['border']};background:{c['elevated_bg']};margin-top:0.75rem;margin-bottom:0.25rem;">
                <p style="margin:0 0 0.45rem 0;font-size:0.84rem;font-weight:600;color:{c['text_primary']};">
                    Risk Breakdown &amp; Decision Explanation
                </p>
                <ul style="margin:0;padding-left:1.15rem;">
                    {bullets}
                </ul>
                <p style="margin:0.65rem 0 0 0;font-size:0.74rem;color:{c['text_muted']};">
                    Educational fraud detection prototype: results reflect trained model scoring rather than live banking authorization.
                </p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _navigate_and_clear_search(page_name: str) -> None:
    st.session_state["active_page"] = page_name
    st.session_state["sidebar_nav_search"] = ""


def _handle_search_enter() -> None:
    query = str(st.session_state.get("sidebar_nav_search", "")).strip().lower()
    if not query:
        return
    exact = [name for name, _ in ALL_NAV_ITEMS if name.lower() == query]
    matches = exact or [name for name, _ in ALL_NAV_ITEMS if query in name.lower()]
    if len(matches) == 1:
        _navigate_and_clear_search(matches[0])


def render_sidebar(
    metadata: dict,
    active_precision: float | None = None,
    active_recall: float | None = None,
    model_online: bool = True,
) -> str:
    """Render compact 252px sidebar with logo, functional Search Pages, nav, and Policy card."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"

    active_theme = get_active_theme()
    c = get_theme_colors(active_theme)
    fixed_op = metadata["model"]["fixed_precision_operating_point"]
    active_threshold = float(st.session_state.get("alert_threshold", fixed_op["threshold"]))
    disp_prec = float(active_precision if active_precision is not None else fixed_op["precision"])
    disp_rec = float(active_recall if active_recall is not None else fixed_op["recall"])
    sidebar_logo = get_sidebar_logo_svg(width=156, fg_color=c["logo_fg"])

    with st.sidebar:
        st.markdown(
            compact_html(
                f"""
                <div class="cg-sidebar-brand">
                    {sidebar_logo}
                    <div class="cg-brand-tagline">Intelligent Fraud Detection System</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        search_query = st.text_input(
            "Search pages",
            placeholder="Search pages...",
            label_visibility="collapsed",
            key="sidebar_nav_search",
            on_change=_handle_search_enter,
        ).strip().lower()

        components.html(
            """
            <script>
            (function() {
                const doc = window.parent.document;
                if (doc.__cgSearchKeyBound) return;
                doc.__cgSearchKeyBound = true;
                doc.addEventListener('keydown', function(e) {
                    const input = doc.querySelector('[data-testid="stSidebar"] input[placeholder="Search pages..."]');
                    if (!input) return;
                    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
                        e.preventDefault();
                        input.focus();
                        input.select();
                    } else if (e.key === 'Escape' && doc.activeElement === input) {
                        const nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                        nativeSetter.call(input, '');
                        input.dispatchEvent(new Event('input', { bubbles: true }));
                        input.blur();
                    }
                });
            })();
            </script>
            """,
            height=0,
        )

        if search_query:
            matches = [
                (name, icon)
                for name, icon in ALL_NAV_ITEMS
                if search_query in name.lower()
            ]
            st.markdown('<div class="cg-nav-group">Matching Pages</div>', unsafe_allow_html=True)
            if not matches:
                st.markdown(
                    f'<div style="font-size:0.78rem;color:{c["text_muted"]};padding:0.35rem 0.5rem;">'
                    f'No pages match "{html.escape(search_query)}".</div>',
                    unsafe_allow_html=True,
                )
            else:
                for page_name, icon in matches:
                    st.button(
                        page_name,
                        key=f"search_res_{page_name}",
                        icon=icon,
                        type="primary" if st.session_state["active_page"] == page_name else "secondary",
                        on_click=_navigate_and_clear_search,
                        args=(page_name,),
                        use_container_width=True,
                    )
        else:
            for group_name, items in NAV_GROUPS:
                st.markdown(
                    f'<div class="cg-nav-group">{html.escape(group_name)}</div>',
                    unsafe_allow_html=True,
                )
                for page_name, icon in items:
                    is_active = st.session_state["active_page"] == page_name
                    if st.button(
                        page_name,
                        key=f"nav_{page_name}",
                        icon=icon,
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["active_page"] = page_name
                        st.rerun()

        status_pill = (
            f'<span class="cg-status-pill cg-status-safe" '
            f'style="background-color:{c["safe_pill_bg"]} !important;color:{c["safe_pill_text"]} !important;border:1px solid {c["safe_pill_border"]} !important;font-size:0.64rem !important;padding:0.12rem 0.50rem !important;">ONLINE</span>'
            if model_online
            else f'<span class="cg-status-pill cg-status-alert" '
            f'style="background-color:{c["alert_pill_bg"]} !important;color:{c["alert_pill_text"]} !important;border:1px solid {c["alert_pill_border"]} !important;font-size:0.64rem !important;padding:0.12rem 0.50rem !important;">OFFLINE</span>'
        )

        st.markdown(
            compact_html(
                f"""
                <div class="cg-sidebar-footer">
                    <div class="cg-sidebar-footer-card">
                        <div style="display:flex;align-items:center;justify-content:space-between;gap:0.4rem;margin-bottom:0.42rem;">
                            <span style="font-size:0.74rem;font-weight:600;color:{c['text_primary']};">Active Inference Policy</span>
                            {status_pill}
                        </div>
                        <div style="font-size:0.73rem;color:{c['text_secondary']};line-height:1.58;font-variant-numeric:tabular-nums;">
                            <div style="display:flex;justify-content:space-between;">
                                <span>Active Threshold</span>
                                <strong style="color:{c['text_primary']};">{active_threshold * 100:.2f}%</strong>
                            </div>
                            <div style="display:flex;justify-content:space-between;">
                                <span>Model Precision</span>
                                <strong style="color:{c['success']};">{disp_prec * 100:.1f}%</strong>
                            </div>
                            <div style="display:flex;justify-content:space-between;">
                                <span>Model Recall</span>
                                <strong style="color:{c['text_primary']};">{disp_rec * 100:.1f}%</strong>
                            </div>
                            <div style="display:flex;justify-content:space-between;">
                                <span>Model Config</span>
                                <span style="color:{c['text_muted']};">Balanced LR</span>
                            </div>
                        </div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    return str(st.session_state["active_page"])
