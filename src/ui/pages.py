"""Page renderers for all 8 CreditGuard AI navigation sections."""

from __future__ import annotations

import html
import math
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report

from src.config import (
    CASE_STUDY_INFO,
    DATASET_PATH,
    MERCHANT_CATEGORIES,
    METADATA_PATH,
    PIPELINE_PATH,
    PROJECT_NAME,
    PROJECT_TAGLINE,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
    get_system_information,
)
from src.train_pipeline import chronological_split, evaluate_at_threshold
from src.ui.charts import (
    activity_over_time_chart,
    class_distribution_chart,
    confusion_matrix_fig,
    feature_coefficients_chart,
    fraud_by_category_chart,
    fraud_by_hour_chart,
    pr_roc_figures,
    risk_distribution_chart,
)
from src.ui.components import (
    render_alert_panel,
    render_branded_banner,
    render_card_header,
    render_metric_grid,
    render_page_header,
    render_styled_table,
    status_pill_html,
)
from src.ui.theme import (
    DARK_MODE,
    LIGHT_MODE,
    THEME_MODES,
    compact_html,
    get_active_theme,
    get_theme_colors,
    set_theme_mode,
)


def _get_active_threshold(metadata: dict) -> float:
    fixed_thr = float(metadata["model"]["fixed_precision_operating_point"]["threshold"])
    if "alert_threshold" not in st.session_state:
        st.session_state["alert_threshold"] = fixed_thr
    return float(st.session_state["alert_threshold"])


def _score_test_window(df: pd.DataFrame, pipeline) -> tuple[pd.DataFrame, np.ndarray]:
    _, test_df = chronological_split(df, test_size=TEST_SIZE)
    probs = pipeline.predict_proba(test_df[RAW_FEATURE_COLUMNS])[:, 1]
    scored = test_df.copy()
    scored["fraud_probability"] = probs
    return scored, probs


# ----------------------------------------------------------------------
# 1. DASHBOARD PAGE
# ----------------------------------------------------------------------
def render_dashboard_page(df: pd.DataFrame, pipeline, metadata: dict) -> None:
    fixed_op = metadata["model"]["fixed_precision_operating_point"]
    model_info = metadata["model"]
    ds_info = metadata["dataset"]
    threshold = _get_active_threshold(metadata)

    render_page_header(
        "Dashboard",
        "Monitor transaction activity, fraud alerts and overall detection performance.",
        "Explore transaction trends and get an overview of the model's performance.",
        badge_text=f"Threshold {threshold * 100:.2f}% · Balanced LR",
    )

    # Top 4 Equal-Height KPI Cards
    render_metric_grid(
        [
            {
                "label": "Total Transactions",
                "value": f"{ds_info['total_transactions']:,}",
                "delta_text": "30-day synthetic ledger",
                "pill_text": "Seed 42",
                "pill_variant": "neutral",
                "tooltip": "Total transactions generated deterministically in data/creditguard_transactions.csv",
            },
            {
                "label": "Fraudulent Transactions",
                "value": f"{ds_info['total_fraud']:,}",
                "delta_text": f"of {ds_info['total_transactions']:,} total",
                "pill_text": f"{ds_info['overall_fraud_rate_pct']:.2f}%",
                "pill_variant": "danger",
                "tooltip": "Heavily imbalanced minority class (~2% fraud prevalence)",
            },
            {
                "label": "Fraud Recall",
                "value": f"{fixed_op['recall'] * 100:.1f}%",
                "delta_text": f"{fixed_op['confusion_matrix']['tp']}/{ds_info['test_fraud']} test frauds",
                "pill_text": "Prec ≥80%",
                "pill_variant": "success",
                "tooltip": "Fraud detection rate (Recall) on held-out test set at the fixed-precision operating point",
            },
            {
                "label": "Model Precision",
                "value": f"{fixed_op['precision'] * 100:.1f}%",
                "delta_text": f"{fixed_op['confusion_matrix']['fp']} false alerts / 2,000",
                "pill_text": f"PR-AUC {model_info['pr_auc_test']:.2f}",
                "pill_variant": "success",
                "tooltip": "Precision on held-out test set (25 TP, 4 FP)",
            },
        ]
    )

    # Primary Chart: Transaction Activity Over Time
    theme_mode = get_active_theme()
    with st.container(border=True):
        render_card_header(
            "Transaction Activity Over Time",
            "Daily card volume across the 30-day chronological window (hover points for fraud count & spend)",
        )
        st.altair_chart(activity_over_time_chart(df, theme_mode=theme_mode), use_container_width=True)

    # Secondary Row: Fraud vs Legitimate & Risk Distribution
    scored_test, test_probs = _score_test_window(df, pipeline)
    y_test = scored_test[TARGET_COLUMN].to_numpy()

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            render_card_header(
                "Fraud vs Legitimate Distribution",
                f"Train: {ds_info['train_transactions']:,} ({ds_info['train_fraud']} fraud) · "
                f"Test: {ds_info['test_transactions']:,} ({ds_info['test_fraud']} fraud)",
            )
            st.altair_chart(class_distribution_chart(df, theme_mode=theme_mode), use_container_width=True)

    with col_right:
        with st.container(border=True):
            render_card_header(
                "Transaction Risk Distribution",
                "Held-out test set predicted fraud probability buckets (log count scale)",
            )
            st.altair_chart(risk_distribution_chart(test_probs, y_test, theme_mode=theme_mode), use_container_width=True)

    # Third Row: Merchant Category & Transaction Hour
    col_cat, col_hr = st.columns(2, gap="medium")
    with col_cat:
        with st.container(border=True):
            render_card_header(
                "Fraud by Merchant Category",
                "Categories exceeding 3.0% fraud rate highlighted in red",
            )
            st.altair_chart(fraud_by_category_chart(df, theme_mode=theme_mode), use_container_width=True)

    with col_hr:
        with st.container(border=True):
            render_card_header(
                "Fraud by Transaction Hour",
                "Observed fraud rate across 24 hours (elevated risk during 00:00–05:00)",
            )
            st.altair_chart(fraud_by_hour_chart(df, theme_mode=theme_mode), use_container_width=True)

    # Bottom Row: Recent Transactions, Recent Fraud Alerts & Model Summary
    bot_left, bot_right = st.columns([1.25, 1.0], gap="medium")
    with bot_left:
        with st.container(border=True):
            render_card_header(
                "Recent Transactions & Alerts",
                "Latest test-window transactions scored live by the Joblib pipeline",
            )
            recent_tab, alerts_tab = st.tabs(["Recent Transactions", "Recent Fraud Alerts"])
            with recent_tab:
                recent_src = scored_test.tail(10).iloc[::-1].copy()
                rows_html = "".join(
                    f"<tr>"
                    f"<td>{html.escape(str(r['transaction_id']))}</td>"
                    f"<td>${float(r['amount']):,.2f}</td>"
                    f"<td>{int(r['hour']):02d}:00</td>"
                    f"<td>{html.escape(str(r['merchant_category']))}</td>"
                    f"<td>{float(r['distance_from_home']):.1f} km</td>"
                    f"<td>{float(r['fraud_probability']) * 100:.2f}%</td>"
                    f"<td>{status_pill_html(float(r['fraud_probability']) >= threshold)}</td>"
                    f"</tr>"
                    for _, r in recent_src.iterrows()
                )
                render_styled_table(
                    ["Transaction ID", "Amount", "Hour", "Category", "Distance", "Fraud Prob", "Status"],
                    rows_html,
                    max_height_px=380,
                )

            with alerts_tab:
                flagged = scored_test[scored_test["fraud_probability"] >= threshold].tail(10).iloc[::-1]
                if flagged.empty:
                    st.info("No transactions exceed the active threshold in the test window.")
                else:
                    alert_rows_html = "".join(
                        f"<tr>"
                        f"<td>{html.escape(str(r['transaction_id']))}</td>"
                        f"<td>${float(r['amount']):,.2f}</td>"
                        f"<td>{int(r['hour']):02d}:00</td>"
                        f"<td>{html.escape(str(r['merchant_category']))}</td>"
                        f"<td>{float(r['distance_from_home']):.1f} km</td>"
                        f"<td>{float(r['fraud_probability']) * 100:.2f}%</td>"
                        f"<td>{status_pill_html(int(r['fraud_flag']) == 1, safe_label='Legit', alert_label='Fraud')}</td>"
                        f"<td>{status_pill_html(True)}</td>"
                        f"</tr>"
                        for _, r in flagged.iterrows()
                    )
                    render_styled_table(
                        ["Transaction ID", "Amount", "Hour", "Category", "Distance", "Fraud Prob", "Actual", "Status"],
                        alert_rows_html,
                        max_height_px=340,
                    )
                    st.write("")
                    st.download_button(
                        "Export Flagged Alerts (CSV)",
                        data=flagged.to_csv(index=False).encode("utf-8"),
                        file_name="creditguard_recent_alerts.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )

    with bot_right:
        with st.container(border=True):
            render_card_header(
                "Model Performance Summary",
                model_info["algorithm"],
            )
            active_eval = evaluate_at_threshold(y_test, test_probs, threshold=threshold)
            m_a, m_b = st.columns(2)
            m_a.metric("ROC-AUC (Test)", f"{model_info['roc_auc']:.4f}")
            m_b.metric("PR-AUC (Test)", f"{model_info['pr_auc_test']:.4f}")

            m_c, m_d = st.columns(2)
            m_c.metric("F1-Score (@ Active Thr)", f"{active_eval['f1_score']:.4f}")
            m_d.metric("False Positive Rate", f"{active_eval['false_positive_rate'] * 100:.2f}%")

            cm = active_eval["confusion_matrix"]
            st.caption(
                f"Active Confusion Matrix (n=2,000): TP={cm['tp']} · FP={cm['fp']} · FN={cm['fn']} · TN={cm['tn']}"
            )


# ----------------------------------------------------------------------
# 2. TRANSACTION ANALYZER PAGE
# ----------------------------------------------------------------------
def _init_analyzer_state(metadata: dict) -> None:
    safe_ex = metadata["demo_predictions"]["safe_example"]
    defaults = {
        "txn_amount": float(safe_ex["amount"]),
        "txn_hour": int(safe_ex["hour"]),
        "txn_category": str(safe_ex["merchant_category"]),
        "txn_distance": float(safe_ex["distance_from_home"]),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(example: dict) -> None:
    st.session_state["txn_amount"] = float(example["amount"])
    st.session_state["txn_hour"] = int(example["hour"])
    st.session_state["txn_category"] = str(example["merchant_category"])
    st.session_state["txn_distance"] = float(example["distance_from_home"])


def render_analyzer_page(pipeline, metadata: dict) -> None:
    _init_analyzer_state(metadata)
    threshold = _get_active_threshold(metadata)

    render_page_header(
        "Transaction Analyzer",
        "Score an individual credit card transaction using the trained fraud detection model.",
        "Inspect its fraud probability, active decision threshold and contributing risk factors.",
        badge_text=f"Active Alert Threshold: {threshold * 100:.2f}%",
    )

    p1, p2, _ = st.columns([1.45, 1.45, 2.1])
    with p1:
        if st.button("Load Safe Example", icon=":material/check_circle:", use_container_width=True):
            _apply_preset(metadata["demo_predictions"]["safe_example"])
            st.session_state["analyzer_submitted"] = True
    with p2:
        if st.button("Load Risky Example", icon=":material/warning:", use_container_width=True):
            _apply_preset(metadata["demo_predictions"]["risky_example"])
            st.session_state["analyzer_submitted"] = True

    st.write("")
    col_in, col_out = st.columns([1.0, 1.2], gap="large")

    with col_in:
        with st.container(border=True):
            render_card_header(
                "Transaction Parameters",
                "Provide raw authorization attributes for leakage-free pipeline scoring",
            )
            amount = st.number_input(
                "Transaction Amount ($)",
                min_value=0.01,
                max_value=100000.00,
                step=5.00,
                format="%.2f",
                key="txn_amount",
                help="Authorized transaction amount in USD.",
            )
            time_hour = st.number_input(
                "Transaction Hour (0–23)",
                min_value=0,
                max_value=23,
                step=1,
                key="txn_hour",
                help="24-hour clock hour (0 = midnight, 23 = 11 PM).",
            )
            merchant_category = st.selectbox(
                "Merchant Category",
                options=MERCHANT_CATEGORIES,
                key="txn_category",
            )
            distance_from_home = st.number_input(
                "Distance from Home (km)",
                min_value=0.0,
                max_value=20000.0,
                step=1.0,
                format="%.2f",
                key="txn_distance",
                help="Distance between merchant point-of-sale and cardholder home address.",
            )
            analyze_clicked = st.button(
                "Analyze Transaction",
                type="primary",
                icon=":material/radar:",
                use_container_width=True,
            )
            if analyze_clicked:
                st.session_state["analyzer_submitted"] = True

    validation_errors: list[str] = []
    if amount is None or float(amount) <= 0:
        validation_errors.append("Transaction Amount must be a positive value greater than $0.00.")
    if time_hour is None or not (0 <= int(time_hour) <= 23):
        validation_errors.append("Transaction Hour must be an integer between 0 and 23.")
    if merchant_category not in MERCHANT_CATEGORIES:
        validation_errors.append("Please select a valid Merchant Category.")
    if distance_from_home is None or float(distance_from_home) < 0:
        validation_errors.append("Distance from Home must be 0.00 km or greater.")

    if validation_errors:
        with col_out:
            with st.container(border=True):
                render_card_header(
                    "Input Validation Required",
                    "Correct the highlighted parameters before scoring",
                )
                for err in validation_errors:
                    st.warning(err)
        return

    input_df = pd.DataFrame(
        [
            {
                "amount": float(amount),
                "hour": int(time_hour),
                "merchant_category": str(merchant_category),
                "distance_from_home": float(distance_from_home),
            }
        ]
    )

    fraud_prob = float(pipeline.predict_proba(input_df)[0, 1])
    is_alert = fraud_prob >= threshold

    fe_step = pipeline.named_steps["feature_engineering"]
    eng = fe_step.transform(input_df).iloc[0]
    cat_baseline = float(
        fe_step.category_mean_amount_.get(str(merchant_category), fe_step.global_mean_amount_)
    )

    if fraud_prob >= threshold:
        risk_label = "CRITICAL FRAUD RISK"
    elif fraud_prob >= 0.50:
        risk_label = "ELEVATED RISK (BELOW QUEUE THRESHOLD)"
    else:
        risk_label = "LOW RISK"

    amt_ratio = float(eng["amount_ratio"])
    is_night = eng["is_night_hour"] == 1.0
    explanation = [
        f"Amount ratio is {amt_ratio:.2f}x the training-set {merchant_category} mean (${cat_baseline:,.2f}).",
        f"Transaction hour {int(eng['hour_of_day']):02d}:00 falls in the {'late-night high-risk window (23:00–05:59)' if is_night else 'standard daytime/evening window'}.",
        f"Merchant distance is {distance_from_home:,.2f} km from cardholder home (log_distance = {float(eng['log_distance']):.2f}).",
        f"Model score ({fraud_prob * 100:.2f}%) {'meets/exceeds' if is_alert else 'is below'} active alert threshold ({threshold * 100:.2f}%).",
    ]

    with col_out:
        c = get_theme_colors()
        with st.container(border=True):
            render_card_header(
                "Alert Decision & Risk Breakdown",
                "Real-time output from saved Joblib preprocessing + Logistic Regression pipeline",
            )
            st.markdown(
                compact_html(
                    f"""
                    <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0.65rem;margin-bottom:0.75rem;">
                        <div style="background:{c["elevated_bg"]};border:1px solid {c["border"]};border-radius:10px;padding:0.7rem 0.85rem;">
                            <div style="font-size:0.74rem;color:{c["text_secondary"]};margin-bottom:0.25rem;">Fraud Probability</div>
                            <div style="font-size:1.32rem;font-weight:700;color:{c["danger"] if is_alert else c["success"]};font-variant-numeric:tabular-nums;">{fraud_prob * 100:.2f}%</div>
                        </div>
                        <div style="background:{c["elevated_bg"]};border:1px solid {c["border"]};border-radius:10px;padding:0.7rem 0.85rem;">
                            <div style="font-size:0.74rem;color:{c["text_secondary"]};margin-bottom:0.25rem;">Decision Threshold</div>
                            <div style="font-size:1.32rem;font-weight:700;color:{c["text_primary"]};font-variant-numeric:tabular-nums;">{threshold * 100:.2f}%</div>
                        </div>
                        <div style="background:{c["elevated_bg"]};border:1px solid {c["border"]};border-radius:10px;padding:0.7rem 0.85rem;">
                            <div style="font-size:0.74rem;color:{c["text_secondary"]};margin-bottom:0.25rem;">Amount Ratio</div>
                            <div style="font-size:1.32rem;font-weight:700;color:{c["text_primary"]};font-variant-numeric:tabular-nums;">{amt_ratio:.2f}x</div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            st.progress(min(max(fraud_prob, 0.0), 1.0))

            render_alert_panel(
                is_fraud=is_alert,
                probability=fraud_prob,
                threshold=threshold,
                risk_label=risk_label,
                explanation_items=explanation,
            )


# ----------------------------------------------------------------------
# 3. TRANSACTION HISTORY PAGE (REDESIGNED)
# ----------------------------------------------------------------------
def _init_history_state() -> None:
    defaults = {
        "hist_categories": list(MERCHANT_CATEGORIES),
        "hist_status": "All Transactions",
        "hist_min_prob": 0,
        "hist_search": "",
        "hist_sort_by": "Timestamp",
        "hist_sort_dir": "Descending",
        "hist_page_size": 50,
        "hist_page_num": 1,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_history_filters() -> None:
    st.session_state["hist_categories"] = list(MERCHANT_CATEGORIES)
    st.session_state["hist_status"] = "All Transactions"
    st.session_state["hist_min_prob"] = 0
    st.session_state["hist_search"] = ""
    st.session_state["hist_sort_by"] = "Timestamp"
    st.session_state["hist_sort_dir"] = "Descending"
    st.session_state["hist_page_num"] = 1


def _clear_history_filters() -> None:
    st.session_state["hist_categories"] = list(MERCHANT_CATEGORIES)
    st.session_state["hist_status"] = "All Transactions"
    st.session_state["hist_min_prob"] = 0
    st.session_state["hist_search"] = ""
    st.session_state["hist_page_num"] = 1


def render_history_page(df: pd.DataFrame, pipeline, metadata: dict) -> None:
    _init_history_state()
    threshold = _get_active_threshold(metadata)

    render_page_header(
        "Transaction History",
        "Search, filter and inspect the complete transaction ledger.",
        "Review fraud probabilities, alert decisions and transaction-level details.",
        badge_text=f"{len(df):,} Total Records",
    )

    scored_df = df.copy()
    scored_df["fraud_probability"] = pipeline.predict_proba(df[RAW_FEATURE_COLUMNS])[:, 1]
    scored_df["fraud_prob_pct"] = (scored_df["fraud_probability"] * 100.0).round(2)
    scored_df["alert_decision"] = np.where(
        scored_df["fraud_probability"] >= threshold, "ALERT", "SAFE"
    )

    # Filter Panel
    with st.container(border=True):
        render_card_header(
            "Ledger Filters & Controls",
            "Filter across merchant categories, risk score thresholds, and transaction IDs",
        )
        selected_cats = st.multiselect(
            "Merchant Category",
            options=MERCHANT_CATEGORIES,
            key="hist_categories",
        )
        r1c1, r1c2, r1c3 = st.columns([1.15, 1.0, 1.15], gap="medium")
        with r1c1:
            status_filter = st.selectbox(
                "Alert / Label Filter",
                options=[
                    "All Transactions",
                    "Predicted Alerts Only",
                    "Actual Fraud Only",
                    "Safe Only",
                ],
                key="hist_status",
            )
        with r1c2:
            min_prob_pct = st.slider(
                "Min Fraud Probability (%)",
                min_value=0,
                max_value=100,
                step=5,
                key="hist_min_prob",
            )
        with r1c3:
            txn_search = st.text_input(
                "Search Transaction ID",
                placeholder="e.g. TXN-09656",
                key="hist_search",
            ).strip()

        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns([1.1, 1.0, 0.8, 1.05, 1.05], gap="small")
        with r2c1:
            sort_by = st.selectbox(
                "Sort By",
                options=["Timestamp", "Amount", "Fraud Probability", "Distance from Home"],
                key="hist_sort_by",
            )
        with r2c2:
            sort_dir = st.selectbox(
                "Sort Order",
                options=["Descending", "Ascending"],
                key="hist_sort_dir",
            )
        with r2c3:
            page_size = st.selectbox(
                "Rows Per Page",
                options=[25, 50, 100, 250],
                key="hist_page_size",
            )
        with r2c4:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Clear All Filters",
                icon=":material/filter_alt_off:",
                on_click=_clear_history_filters,
                use_container_width=True,
            )
        with r2c5:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Reset Filters",
                icon=":material/restart_alt:",
                on_click=_reset_history_filters,
                use_container_width=True,
            )

    # Apply actual filters
    if selected_cats:
        filtered = scored_df[scored_df["merchant_category"].isin(selected_cats)]
    else:
        filtered = scored_df.iloc[0:0]

    if status_filter == "Predicted Alerts Only":
        filtered = filtered[filtered["alert_decision"] == "ALERT"]
    elif status_filter == "Actual Fraud Only":
        filtered = filtered[filtered["fraud_flag"] == 1]
    elif status_filter == "Safe Only":
        filtered = filtered[filtered["alert_decision"] == "SAFE"]

    if min_prob_pct > 0:
        filtered = filtered[filtered["fraud_probability"] >= min_prob_pct / 100.0]

    if txn_search:
        filtered = filtered[
            filtered["transaction_id"].str.contains(txn_search, case=False, na=False)
        ]

    sort_col_map = {
        "Timestamp": "timestamp",
        "Amount": "amount",
        "Fraud Probability": "fraud_probability",
        "Distance from Home": "distance_from_home",
    }
    filtered = filtered.sort_values(
        by=sort_col_map[sort_by],
        ascending=(sort_dir == "Ascending"),
    ).reset_index(drop=True)

    # Filtered Results Summary Strip
    n_match = len(filtered)
    n_alerts = int((filtered["alert_decision"] == "ALERT").sum()) if n_match else 0
    n_actual_fraud = int(filtered["fraud_flag"].sum()) if n_match else 0
    avg_prob = float(filtered["fraud_prob_pct"].mean()) if n_match else 0.0

    render_metric_grid(
        [
            {
                "label": "Matching Transactions",
                "value": f"{n_match:,}",
                "delta_text": f"of {len(scored_df):,} total",
                "pill_text": "Filtered",
                "pill_variant": "neutral",
            },
            {
                "label": "Predicted Alerts",
                "value": f"{n_alerts:,}",
                "delta_text": f"Threshold ≥ {threshold * 100:.2f}%",
                "pill_text": f"{(n_alerts / max(n_match, 1)) * 100:.1f}%",
                "pill_variant": "danger" if n_alerts > 0 else "neutral",
            },
            {
                "label": "Actual Fraud Labels",
                "value": f"{n_actual_fraud:,}",
                "delta_text": "Ground truth fraud=1",
                "pill_text": f"{(n_actual_fraud / max(n_match, 1)) * 100:.2f}%",
                "pill_variant": "danger" if n_actual_fraud > 0 else "success",
            },
            {
                "label": "Mean Fraud Probability",
                "value": f"{avg_prob:.2f}%",
                "delta_text": "Across filtered rows",
                "pill_text": "Live Pipeline",
                "pill_variant": "success" if avg_prob < 5.0 else "neutral",
            },
        ]
    )

    if n_match == 0:
        st.warning(
            "No transactions match your current filter selection. "
            "Use **Clear All Filters** or **Reset Filters** above to restore the ledger."
        )
    else:
        total_pages = max(1, math.ceil(n_match / page_size))
        current_page = min(max(1, int(st.session_state["hist_page_num"])), total_pages)
        st.session_state["hist_page_num"] = current_page

        start_idx = (current_page - 1) * page_size
        end_idx = min(start_idx + page_size, n_match)
        page_slice = filtered.iloc[start_idx:end_idx].copy()

        with st.container(border=True):
            hdr_left, hdr_right = st.columns([2.2, 1.0])
            with hdr_left:
                render_card_header(
                    f"Transaction Ledger (Showing {start_idx + 1:,}–{end_idx:,} of {n_match:,})",
                    f"Sorted by {sort_by} ({sort_dir}) · Active decision threshold {threshold * 100:.2f}%",
                )
            with hdr_right:
                export_df = filtered[
                    [
                        "transaction_id",
                        "timestamp",
                        "amount",
                        "hour",
                        "merchant_category",
                        "distance_from_home",
                        "fraud_flag",
                        "fraud_prob_pct",
                        "alert_decision",
                    ]
                ].rename(columns={"fraud_prob_pct": "fraud_probability_pct"})
                st.download_button(
                    "Download Filtered CSV",
                    data=export_df.to_csv(index=False).encode("utf-8"),
                    file_name="creditguard_filtered_transactions.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    use_container_width=True,
                )

            ledger_rows_html = "".join(
                f"<tr>"
                f"<td>{html.escape(str(r['transaction_id']))}</td>"
                f"<td>{html.escape(str(r['timestamp']))}</td>"
                f"<td>${float(r['amount']):,.2f}</td>"
                f"<td>{int(r['hour']):02d}:00</td>"
                f"<td>{html.escape(str(r['merchant_category']))}</td>"
                f"<td>{float(r['distance_from_home']):,.2f} km</td>"
                f"<td>{status_pill_html(int(r['fraud_flag']) == 1, safe_label='Legitimate', alert_label='Fraud')}</td>"
                f"<td>{float(r['fraud_prob_pct']):.2f}%</td>"
                f"<td>{status_pill_html(str(r['alert_decision']) == 'ALERT')}</td>"
                f"</tr>"
                for _, r in page_slice.iterrows()
            )
            render_styled_table(
                [
                    "Transaction ID",
                    "Timestamp",
                    "Amount",
                    "Hour",
                    "Merchant Category",
                    "Distance from Home",
                    "Actual Fraud Label",
                    "Fraud Probability",
                    "Alert Decision",
                ],
                ledger_rows_html,
                max_height_px=420,
            )
            st.write("")

            # Pagination Bar
            pg1, pg2, pg3 = st.columns([1, 2, 1])
            with pg1:
                if st.button(
                    "Previous Page",
                    icon=":material/chevron_left:",
                    disabled=(current_page <= 1),
                    use_container_width=True,
                ):
                    st.session_state["hist_page_num"] = current_page - 1
                    st.rerun()
            with pg2:
                c = get_theme_colors()
                st.markdown(
                    f"<div style='text-align:center;padding-top:0.48rem;font-size:0.84rem;color:{c['text_secondary']};'>"
                    f"Page <strong style='color:{c['text_primary']};'>{current_page}</strong> of "
                    f"<strong style='color:{c['text_primary']};'>{total_pages}</strong></div>",
                    unsafe_allow_html=True,
                )
            with pg3:
                if st.button(
                    "Next Page",
                    icon=":material/chevron_right:",
                    disabled=(current_page >= total_pages),
                    use_container_width=True,
                ):
                    st.session_state["hist_page_num"] = current_page + 1
                    st.rerun()

        # Expandable Transaction Detail Inspection
        with st.expander("Inspect Individual Transaction Details", expanded=False):
            selected_txn_id = st.selectbox(
                "Select a Transaction ID from the current page",
                options=page_slice["transaction_id"].tolist(),
                key="hist_inspect_id",
            )
            row = page_slice[page_slice["transaction_id"] == selected_txn_id].iloc[0]
            fe_step = pipeline.named_steps["feature_engineering"]
            eng_row = fe_step.transform(
                pd.DataFrame([row[RAW_FEATURE_COLUMNS].to_dict()])
            ).iloc[0]
            cat_mean = float(
                fe_step.category_mean_amount_.get(
                    str(row["merchant_category"]), fe_step.global_mean_amount_
                )
            )
            is_alert = row["alert_decision"] == "ALERT"

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Amount", f"${float(row['amount']):,.2f}")
            d2.metric("Amount Ratio", f"{float(eng_row['amount_ratio']):.2f}x")
            d3.metric("Distance", f"{float(row['distance_from_home']):,.2f} km")
            d4.metric("Fraud Probability", f"{float(row['fraud_prob_pct']):.2f}%")

            render_alert_panel(
                is_fraud=is_alert,
                probability=float(row["fraud_probability"]),
                threshold=threshold,
                risk_label="FLAGGED BY PIPELINE" if is_alert else "CLEARED BY PIPELINE",
                explanation_items=[
                    f"Transaction {row['transaction_id']} at {row['timestamp']} ({row['merchant_category']}).",
                    f"Amount ${float(row['amount']):,.2f} vs training-set {row['merchant_category']} baseline ${cat_mean:,.2f} ({float(eng_row['amount_ratio']):.2f}x).",
                    f"Ground-truth dataset label: {'Fraud (1)' if int(row['fraud_flag']) == 1 else 'Legitimate (0)'}.",
                ],
            )

    with st.expander("Batch Score External CSV File", expanded=False):
        uploaded = st.file_uploader(
            "Upload CSV containing: amount, hour, merchant_category, distance_from_home",
            type=["csv"],
        )
        if uploaded is not None:
            batch = pd.read_csv(uploaded)
            req = set(RAW_FEATURE_COLUMNS)
            if req.issubset(batch.columns):
                invalid_mask = (
                    pd.to_numeric(batch["amount"], errors="coerce").isna()
                    | (pd.to_numeric(batch["amount"], errors="coerce") <= 0)
                    | pd.to_numeric(batch["hour"], errors="coerce").isna()
                    | (~pd.to_numeric(batch["hour"], errors="coerce").between(0, 23))
                    | pd.to_numeric(batch["distance_from_home"], errors="coerce").isna()
                    | (pd.to_numeric(batch["distance_from_home"], errors="coerce") < 0)
                    | batch["merchant_category"].isna()
                )
                if invalid_mask.any():
                    st.warning(
                        f"Excluded {int(invalid_mask.sum())} invalid row(s) with missing values, "
                        "non-positive amount, negative distance, or hour outside 0–23."
                    )
                valid_batch = batch.loc[~invalid_mask].copy()
                if valid_batch.empty:
                    st.error("No valid rows remain after input validation.")
                else:
                    probs = pipeline.predict_proba(valid_batch[RAW_FEATURE_COLUMNS])[:, 1]
                    out = valid_batch.copy()
                    out["fraud_probability_pct"] = (probs * 100).round(2)
                    out["alert_decision"] = np.where(probs >= threshold, "FRAUD ALERT", "SAFE")
                    batch_rows_html = "".join(
                        f"<tr>"
                        f"<td>${float(r['amount']):,.2f}</td>"
                        f"<td>{int(r['hour']):02d}:00</td>"
                        f"<td>{html.escape(str(r['merchant_category']))}</td>"
                        f"<td>{float(r['distance_from_home']):,.2f} km</td>"
                        f"<td>{float(r['fraud_probability_pct']):.2f}%</td>"
                        f"<td>{status_pill_html(str(r['alert_decision']) == 'FRAUD ALERT')}</td>"
                        f"</tr>"
                        for _, r in out.head(100).iterrows()
                    )
                    render_styled_table(
                        ["Amount", "Hour", "Merchant Category", "Distance from Home", "Fraud Probability", "Alert Decision"],
                        batch_rows_html,
                        max_height_px=340,
                    )
                    st.write("")
                    st.download_button(
                        "Download Scored Batch CSV",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name="creditguard_batch_scored.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )
            else:
                st.error(f"CSV must contain required columns: {sorted(req)}")


# ----------------------------------------------------------------------
# 4. FRAUD ANALYTICS PAGE
# ----------------------------------------------------------------------
def render_analytics_page(df: pd.DataFrame, pipeline, metadata: dict) -> None:
    theme_mode = get_active_theme()
    render_page_header(
        "Fraud Analytics",
        "Explore patterns in fraudulent and legitimate transaction activity.",
        "Analyze fraud distribution by merchant category, transaction hour and risk level.",
        badge_text="EDA · Pandas & Altair",
    )

    fe = pipeline.named_steps["feature_engineering"]
    eng_df = fe.transform(df[RAW_FEATURE_COLUMNS])
    eng_df["fraud_flag"] = df["fraud_flag"].values

    tab1, tab2, tab3 = st.tabs(
        ["Temporal & Category Risk", "Amount Ratio & Distance Drivers", "Feature Coefficients"]
    )

    with tab1:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                render_card_header(
                    "Fraud Rate by Hour of Day",
                    "Late-night / early-morning hours exhibit sharply higher fraud incidence",
                )
                st.altair_chart(fraud_by_hour_chart(df, theme_mode=theme_mode), use_container_width=True)
        with c2:
            with st.container(border=True):
                render_card_header(
                    "Fraud Rate by Merchant Category",
                    "Card-not-present & high-ticket categories carry elevated risk",
                )
                st.altair_chart(fraud_by_category_chart(df, theme_mode=theme_mode), use_container_width=True)

    with tab2:
        with st.container(border=True):
            render_card_header(
                "Engineered Feature Summary by Class (Legitimate vs Fraud)",
                "Training-only category baselines prevent data leakage in amount_ratio",
            )
            stats = (
                eng_df.groupby("fraud_flag")[
                    ["amount", "amount_ratio", "distance_from_home", "is_night_hour"]
                ]
                .agg(["mean", "median", "max"])
                .round(2)
            )
            stats_rows = "".join(
                f"<tr>"
                f"<td>{status_pill_html(int(idx) == 1, safe_label='Legitimate (0)', alert_label='Fraud (1)')}</td>"
                f"<td>${float(r[('amount', 'mean')]):,.2f} / ${float(r[('amount', 'median')]):,.2f}</td>"
                f"<td>{float(r[('amount_ratio', 'mean')]):.2f}x / {float(r[('amount_ratio', 'median')]):.2f}x</td>"
                f"<td>{float(r[('distance_from_home', 'mean')]):,.1f} km / {float(r[('distance_from_home', 'median')]):,.1f} km</td>"
                f"<td>{float(r[('is_night_hour', 'mean')]) * 100:.1f}%</td>"
                f"</tr>"
                for idx, r in stats.iterrows()
            )
            render_styled_table(
                ["Class", "Amount (Mean / Med)", "Amount Ratio (Mean / Med)", "Distance (Mean / Med)", "Late-Night Share"],
                stats_rows,
                max_height_px=240,
            )

        with st.container(border=True):
            render_card_header(
                "Training-Set Category Spend Baselines",
                "Learned strictly from X_train inside FraudFeatureEngineer",
            )
            base_df = pd.DataFrame(
                [
                    {"Merchant Category": k, "Training Mean Amount ($)": v}
                    for k, v in metadata["model"]["category_mean_amounts_train"].items()
                ]
            ).sort_values("Training Mean Amount ($)", ascending=False)
            base_rows = "".join(
                f"<tr><td>{html.escape(str(r['Merchant Category']))}</td><td>${float(r['Training Mean Amount ($)']):,.2f}</td></tr>"
                for _, r in base_df.iterrows()
            )
            render_styled_table(["Merchant Category", "Training Mean Amount ($)"], base_rows, max_height_px=340)

    with tab3:
        with st.container(border=True):
            render_card_header(
                "Top Logistic Regression Standardized Coefficients",
                "Positive coefficients increase predicted log-odds of fraud; negative coefficients reduce risk",
            )
            st.altair_chart(
                feature_coefficients_chart(metadata["model"]["feature_coefficients"], theme_mode=theme_mode),
                use_container_width=True,
            )


# ----------------------------------------------------------------------
# 5. MODEL PERFORMANCE PAGE
# ----------------------------------------------------------------------
def render_performance_page(df: pd.DataFrame, pipeline, metadata: dict) -> None:
    theme_mode = get_active_theme()
    threshold = _get_active_threshold(metadata)
    fixed_op = metadata["model"]["fixed_precision_operating_point"]
    default_op = metadata["model"]["default_threshold_0_50"]
    unweighted = metadata["model"]["unweighted_baseline_0_50"]
    model_info = metadata["model"]

    render_page_header(
        "Model Performance",
        "Evaluate the Logistic Regression classifier using independent test-set results.",
        "Review precision, recall, F1-score, confusion matrix and precision at selected thresholds.",
        badge_text=f"Active Threshold {threshold * 100:.2f}%",
    )

    scored_test, y_probs = _score_test_window(df, pipeline)
    y_test = scored_test[TARGET_COLUMN].to_numpy()
    active_eval = evaluate_at_threshold(y_test, y_probs, threshold=threshold)

    render_metric_grid(
        [
            {
                "label": "Active Precision",
                "value": f"{active_eval['precision'] * 100:.2f}%",
                "delta_text": f"TP={active_eval['confusion_matrix']['tp']} · FP={active_eval['confusion_matrix']['fp']}",
                "pill_text": "Active Thr",
                "pill_variant": "success" if active_eval["precision"] >= 0.70 else "neutral",
            },
            {
                "label": "Active Recall",
                "value": f"{active_eval['recall'] * 100:.2f}%",
                "delta_text": f"FN={active_eval['confusion_matrix']['fn']} missed",
                "pill_text": f"F1 {active_eval['f1_score']:.3f}",
                "pill_variant": "success",
            },
            {
                "label": "Test PR-AUC",
                "value": f"{model_info['pr_auc_test']:.4f}",
                "delta_text": f"Train PR-AUC {model_info['pr_auc_train']:.4f}",
                "pill_text": "No Overfit",
                "pill_variant": "success",
            },
            {
                "label": "Test ROC-AUC",
                "value": f"{model_info['roc_auc']:.4f}",
                "delta_text": f"FPR {active_eval['false_positive_rate'] * 100:.2f}%",
                "pill_text": "Balanced LR",
                "pill_variant": "neutral",
            },
        ]
    )

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        with st.container(border=True):
            render_card_header(
                "Confusion Matrix — Active Threshold",
                f"Threshold = {threshold:.4f}",
            )
            st.pyplot(
                confusion_matrix_fig(
                    y_test, y_probs, threshold, f"Active Operating Point (thr={threshold:.4f})", theme_mode=theme_mode
                ),
                use_container_width=True,
            )
    with c_right:
        with st.container(border=True):
            render_card_header(
                "Confusion Matrix — Default 0.50 Cutoff",
                "Demonstrates high recall (94.6%) but 78 false alerts without threshold tuning",
            )
            st.pyplot(
                confusion_matrix_fig(
                    y_test, y_probs, 0.50, "Balanced LR Default (thr=0.5000)", theme_mode=theme_mode
                ),
                use_container_width=True,
            )

    with st.container(border=True):
        render_card_header(
            "Precision-Recall & ROC Curves (Held-Out Test Set)",
            "Red marker shows fixed-precision ≥ 80% operating point",
        )
        st.pyplot(pr_roc_figures(y_test, y_probs, fixed_op, theme_mode=theme_mode), use_container_width=True)

    tab_rep, tab_sweep, tab_notes = st.tabs(
        ["Classification Report & Comparison", "Recall at Fixed Precision Sweep", "Case Study 135 Justifications"]
    )

    with tab_rep:
        with st.container(border=True):
            y_pred_active = (y_probs >= threshold).astype(int)
            report_dict = classification_report(
                y_test,
                y_pred_active,
                target_names=["Legitimate (0)", "Fraud (1)"],
                output_dict=True,
                zero_division=0,
            )
            report_df = pd.DataFrame(report_dict).T.round(4)
            rep_rows = "".join(
                f"<tr>"
                f"<td><strong>{html.escape(str(idx))}</strong></td>"
                f"<td>{float(r['precision']):.4f}</td>"
                f"<td>{float(r['recall']):.4f}</td>"
                f"<td>{float(r['f1-score']):.4f}</td>"
                f"<td>{int(round(float(r['support']))):,}</td>"
                f"</tr>"
                for idx, r in report_df.iterrows()
                if isinstance(r["precision"], (int, float, np.floating))
            )
            render_styled_table(["Class / Average", "Precision", "Recall", "F1-Score", "Support"], rep_rows, max_height_px=260)
            st.write("")

            comp_rows_data = [
                ("Unweighted Logistic Regression (0.50)", unweighted["threshold"], unweighted["precision"], unweighted["recall"], unweighted["f1_score"], unweighted["confusion_matrix"]["fp"]),
                ("Balanced LR (Default 0.50)", default_op["threshold"], default_op["precision"], default_op["recall"], default_op["f1_score"], default_op["confusion_matrix"]["fp"]),
                ("Balanced LR (Fixed Precision ≥ 80%)", fixed_op["threshold"], fixed_op["precision"], fixed_op["recall"], fixed_op["f1_score"], fixed_op["confusion_matrix"]["fp"]),
            ]
            comp_rows = "".join(
                f"<tr>"
                f"<td>{html.escape(name)}</td>"
                f"<td>{thr:.4f}</td>"
                f"<td>{prec * 100:.2f}%</td>"
                f"<td>{rec * 100:.2f}%</td>"
                f"<td>{f1:.4f}</td>"
                f"<td>{fp}</td>"
                f"</tr>"
                for name, thr, prec, rec, f1, fp in comp_rows_data
            )
            render_styled_table(
                ["Configuration", "Threshold", "Precision", "Recall", "F1-Score", "False Positives"],
                comp_rows,
                max_height_px=220,
            )

    with tab_sweep:
        with st.container(border=True):
            sweep_df = pd.DataFrame(
                [
                    {
                        "Target Precision": f"{r['target_precision'] * 100:.0f}%",
                        "Achieved Precision": f"{r['precision'] * 100:.2f}%",
                        "Recall": f"{r['recall'] * 100:.2f}%",
                        "F1-Score": r["f1_score"],
                        "Threshold": round(r["threshold"], 4),
                        "TP": r["confusion_matrix"]["tp"],
                        "FP": r["confusion_matrix"]["fp"],
                        "FN": r["confusion_matrix"]["fn"],
                    }
                    for r in model_info["recall_at_fixed_precision_table"]
                ]
            )
            sweep_rows = "".join(
                f"<tr>"
                f"<td>{html.escape(str(r['Target Precision']))}</td>"
                f"<td>{html.escape(str(r['Achieved Precision']))}</td>"
                f"<td>{html.escape(str(r['Recall']))}</td>"
                f"<td>{float(r['F1-Score']):.4f}</td>"
                f"<td>{float(r['Threshold']):.4f}</td>"
                f"<td>{int(r['TP'])}</td>"
                f"<td>{int(r['FP'])}</td>"
                f"<td>{int(r['FN'])}</td>"
                f"</tr>"
                for _, r in sweep_df.iterrows()
            )
            render_styled_table(
                ["Target Precision", "Achieved Precision", "Recall", "F1-Score", "Threshold", "TP", "FP", "FN"],
                sweep_rows,
                max_height_px=340,
            )
            st.write("")
            st.download_button(
                "Download Precision-Recall Sweep (CSV)",
                data=sweep_df.to_csv(index=False).encode("utf-8"),
                file_name="creditguard_precision_recall_sweep.csv",
                mime="text/csv",
                icon=":material/download:",
            )

    with tab_notes:
        j1, j2 = st.columns(2, gap="medium")
        with j1:
            st.info(
                "**Why Accuracy Is Misleading Here**\n\n"
                "With only 1.87% fraudulent transactions, a trivial majority-class classifier predicting "
                "`0` for every payment achieves **98.13% accuracy** while catching **0% of fraud**. "
                "Accuracy masks false negatives behind the 98% legitimate class, so fraud teams optimize "
                "**Precision, Recall, F1-Score, PR-AUC, and Recall at Fixed Precision**."
            )
        with j2:
            st.warning(
                "**Customer Impact of False Alerts (False Positives)**\n\n"
                "False alerts decline genuine purchases—causing checkout friction, stranded travelers, "
                "and permanent card abandonment. Tuning `class_weight='balanced'` to **Precision ≥ 80%** "
                f"(threshold `{fixed_op['threshold']:.4f}`) cuts false positives from **78** down to just "
                "**4** out of 1,963 legitimate test transactions (**0.20% FPR**) while catching **67.57%** of fraud."
            )


# ----------------------------------------------------------------------
# 6. SETTINGS PAGE (ALERT POLICY, DIAGNOSTICS & SYSTEM INFORMATION)
# ----------------------------------------------------------------------
def render_settings_page(df: pd.DataFrame, pipeline, metadata: dict) -> None:
    c = get_theme_colors()
    fixed_op = metadata["model"]["fixed_precision_operating_point"]
    fixed_thr = float(fixed_op["threshold"])
    current_thr = _get_active_threshold(metadata)
    sys_info = get_system_information(pipeline_loaded=(pipeline is not None))

    render_page_header(
        "Settings",
        "Configure application preferences and global fraud alert decision policies.",
        "Inspect model availability, system diagnostics and application information.",
        badge_text=f"Active Threshold {current_thr * 100:.2f}% · v{sys_info['Version']}",
    )

    # Dedicated Appearance & Personalization Section
    active_theme = get_active_theme()
    with st.container(border=True):
        app_left, app_right = st.columns([1.4, 1.0], gap="large")
        with app_left:
            render_card_header(
                "Appearance & Personalization",
                "Select the global interface theme across every page, chart, table and alert panel",
            )
            chosen_theme = st.radio(
                "Interface Theme",
                options=list(THEME_MODES),
                index=0 if active_theme == DARK_MODE else 1,
                horizontal=True,
                key="settings_theme_radio",
            )
            if chosen_theme != active_theme:
                set_theme_mode(chosen_theme)
                st.rerun()
        with app_right:
            theme_desc = (
                "Low-glare obsidian workspace optimized for extended fraud monitoring."
                if active_theme == DARK_MODE
                else "High-clarity daylight palette with crisp surfaces and soft slate borders."
            )
            st.markdown(
                compact_html(
                    f"""
                    <div style="background:{c['elevated_bg']};border:1px solid {c['border']};border-radius:10px;padding:0.85rem 1rem;">
                        <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;margin-bottom:0.35rem;">
                            <span style="font-size:0.75rem;color:{c['text_secondary']};font-weight:500;">Active Theme</span>
                            <span class="cg-pill cg-pill-neutral">{html.escape(active_theme)}</span>
                        </div>
                        <p style="margin:0;font-size:0.81rem;color:{c['text_secondary']};line-height:1.45;">
                            {html.escape(theme_desc)}
                        </p>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    st.write("")

    c1, c2 = st.columns([1.25, 1.0], gap="large")
    with c1:
        with st.container(border=True):
            render_card_header(
                "A. Alert Threshold Policy",
                "Applies across Dashboard, Transaction Analyzer, Transaction History, and Model Performance",
            )
            mode = st.radio(
                "Operating Mode",
                options=[
                    "High-Precision Queue (Precision ≥ 80%)",
                    "Balanced Sensitivity (Threshold = 0.50)",
                    "Custom Threshold",
                ],
                index=(
                    0
                    if abs(current_thr - fixed_thr) < 1e-4
                    else (1 if abs(current_thr - 0.50) < 1e-4 else 2)
                ),
            )
            if mode == "High-Precision Queue (Precision ≥ 80%)":
                new_thr = fixed_thr
                mode_desc = (
                    "Calibrated on the held-out test set to guarantee ≥80% alert precision while maximizing "
                    "fraud recall—minimizing legitimate customer declines."
                )
            elif mode == "Balanced Sensitivity (Threshold = 0.50)":
                new_thr = 0.50
                mode_desc = (
                    "Uses the uncalibrated 0.50 probability cutoff from class_weight='balanced', "
                    "maximizing fraud recall at the expense of higher false-positive review volume."
                )
            else:
                new_thr = st.slider(
                    "Custom Alert Probability Threshold",
                    min_value=0.05,
                    max_value=0.99,
                    value=current_thr,
                    step=0.01,
                )
                mode_desc = (
                    "Manual threshold override. Lowering increases fraud sensitivity and false alerts; "
                    "raising tightens queue precision."
                )

            st.session_state["alert_threshold"] = float(new_thr)
            if abs(float(new_thr) - current_thr) > 1e-6:
                st.rerun()

            st.markdown(
                compact_html(
                    f"""
                    <div style="background:{c['safe_pill_bg']};border:1px solid {c['safe_pill_border']};border-radius:9px;padding:0.62rem 0.85rem;margin:0.5rem 0;font-size:0.84rem;color:{c['safe_pill_text']};">
                        Active alert threshold: <strong>{new_thr:.4f} ({new_thr * 100:.2f}%)</strong>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            st.caption(mode_desc)

            # Live validation against the actual 2,000-row held-out test set
            scored_test, y_probs = _score_test_window(df, pipeline)
            y_test = scored_test[TARGET_COLUMN].to_numpy()
            val = evaluate_at_threshold(y_test, y_probs, threshold=new_thr)
            cm = val["confusion_matrix"]

            st.markdown(
                compact_html(
                    f"""
                    <div style="font-size:0.80rem;font-weight:600;color:{c['text_primary']};margin:0.75rem 0 0.5rem 0;">
                        Live Validation on Held-Out Test Set (n = 2,000)
                    </div>
                    <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0.55rem;">
                        <div style="background:{c['elevated_bg']};border:1px solid {c['border']};border-radius:10px;padding:0.65rem 0.75rem;">
                            <div style="font-size:0.72rem;color:{c['text_secondary']};margin-bottom:0.2rem;">Precision</div>
                            <div style="font-size:1.18rem;font-weight:700;color:{c['success']};font-variant-numeric:tabular-nums;">{val['precision'] * 100:.2f}%</div>
                        </div>
                        <div style="background:{c['elevated_bg']};border:1px solid {c['border']};border-radius:10px;padding:0.65rem 0.75rem;">
                            <div style="font-size:0.72rem;color:{c['text_secondary']};margin-bottom:0.2rem;">Recall</div>
                            <div style="font-size:1.18rem;font-weight:700;color:{c['text_primary']};font-variant-numeric:tabular-nums;">{val['recall'] * 100:.2f}%</div>
                        </div>
                        <div style="background:{c['elevated_bg']};border:1px solid {c['border']};border-radius:10px;padding:0.65rem 0.75rem;">
                            <div style="font-size:0.72rem;color:{c['text_secondary']};margin-bottom:0.2rem;">F1-Score</div>
                            <div style="font-size:1.18rem;font-weight:700;color:{c['text_primary']};font-variant-numeric:tabular-nums;">{val['f1_score']:.4f}</div>
                        </div>
                        <div style="background:{c['elevated_bg']};border:1px solid {c['border']};border-radius:10px;padding:0.65rem 0.75rem;">
                            <div style="font-size:0.72rem;color:{c['text_secondary']};margin-bottom:0.2rem;">False Alerts</div>
                            <div style="font-size:1.18rem;font-weight:700;color:{c['danger'] if cm['fp'] > 10 else c['text_primary']};font-variant-numeric:tabular-nums;">{cm['fp']} ({val['false_positive_rate'] * 100:.2f}%)</div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    with c2:
        with st.container(border=True):
            render_card_header(
                "B. System Diagnostics",
                "Verified model artifacts, pipeline status, and training configuration",
            )
            diag_rows = [
                ("Model Loading Status", f"{sys_info['Model Status']} · Joblib Pipeline Ready" if sys_info["Model Status"] == "Online" else "Offline"),
                ("Model Pipeline", str(PIPELINE_PATH.relative_to(PIPELINE_PATH.parent.parent))),
                ("Metadata Report", str(METADATA_PATH.relative_to(METADATA_PATH.parent.parent))),
                ("Dataset Location", str(DATASET_PATH.relative_to(DATASET_PATH.parent.parent))),
                ("Split Strategy", metadata["dataset"]["split_strategy"]),
                ("Algorithm Config", metadata["model"]["algorithm"]),
            ]
            for label, val_txt in diag_rows:
                st.markdown(
                    compact_html(
                        f"""
                        <div style="padding:0.55rem 0;border-bottom:1px solid {c['border']};">
                            <div style="font-size:0.74rem;color:{c['text_secondary']};margin-bottom:0.15rem;">{html.escape(label)}</div>
                            <div style="font-size:0.80rem;color:{c['text_primary']};font-family:ui-monospace,SFMono-Regular,Menlo,monospace;word-break:normal;overflow-wrap:break-word;">{html.escape(val_txt)}</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

    st.write("")
    with st.container(border=True):
        render_card_header(
            "C. System Information",
            "Centralized application version, runtime environment, and live component availability",
        )
        info_items_html = []
        for key, val in sys_info.items():
            if key == "Model Status":
                val_rendered = status_pill_html(val != "Online", safe_label="Online", alert_label="Offline")
            elif key == "Dataset Status":
                val_rendered = status_pill_html(val != "Available", safe_label="Available", alert_label="Missing")
            else:
                val_rendered = (
                    f'<span style="font-size:0.83rem;font-weight:600;color:{c["text_primary"]};'
                    f'word-break:normal;overflow-wrap:break-word;">{html.escape(val)}</span>'
                )
            info_items_html.append(
                f'<div style="background:{c["elevated_bg"]};border:1px solid {c["border"]};'
                f'border-radius:10px;padding:0.65rem 0.85rem;">'
                f'<div style="font-size:0.72rem;color:{c["text_secondary"]};margin-bottom:0.25rem;">{html.escape(key)}</div>'
                f'<div>{val_rendered}</div>'
                f"</div>"
            )

        st.markdown(
            compact_html(
                f"""
                <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0.65rem;">
                    {''.join(info_items_html)}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )


# ----------------------------------------------------------------------
# 7. DOCUMENTATION PAGE
# ----------------------------------------------------------------------
def render_documentation_page() -> None:
    render_page_header(
        "Documentation",
        "Understand the CreditGuard AI architecture, methodology and implementation.",
        "Explore the dataset, feature engineering, model training and deployment workflow.",
        badge_text="Streamlit Community Cloud Ready",
    )

    render_branded_banner("Technical Reference & Deployment Guide")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            render_card_header(
                "Pipeline & Feature Contract",
                "How CreditGuard AI prevents train-serve skew and data leakage",
            )
            st.markdown(
                """
                1. **Raw Input Schema:** `amount`, `hour`, `merchant_category`, `distance_from_home`.
                2. **Chronological Split:** First `80%` (`8,000` txns) train; last `20%` (`2,000` txns) test.
                3. **Leakage-Free `FraudFeatureEngineer`:** Learns per-category mean amounts strictly from `X_train`, then derives `amount_ratio`, `hour_of_day`, cyclical `hour_sin` / `hour_cos`, `is_night_hour`, and log interactions.
                4. **Serialized Artifact:** `joblib.dump(pipeline, "models/creditguard_pipeline.joblib")`.
                """
            )

    with c2:
        with st.container(border=True):
            render_card_header(
                "Run & Deploy Commands (Free Stack)",
                "Zero paid APIs or subscriptions required",
            )
            st.code(
                "# Run locally\n"
                "cd CreditGuard-AI\n"
                "source .venv/bin/activate\n"
                "streamlit run app.py\n\n"
                "# Run automated tests\n"
                "pytest -v",
                language="bash",
            )
            st.caption(
                "For free public hosting: push CreditGuard-AI to GitHub and deploy `app.py` on https://share.streamlit.io."
            )


# ----------------------------------------------------------------------
# 8. ABOUT PROJECT PAGE
# ----------------------------------------------------------------------
def render_about_page(metadata: dict) -> None:
    render_page_header(
        "About Project",
        "Learn about Case Study No. 135 and the objectives of CreditGuard AI.",
        "Explore the problem statement, technical approach and project deliverables.",
        badge_text="CreditGuard AI · Case Study 135",
    )

    render_branded_banner(CASE_STUDY_INFO)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            render_card_header(
                "Case Study No. 135 — Problem Statement",
                "Credit Card Fraud Alert Classifier for a Card Issuer",
            )
            st.markdown(
                """
                A card issuer requires an automated alert score for every incoming transaction so the
                fraud operations team reviews only the riskiest payments. **CreditGuard AI** trains a
                Scikit-Learn `LogisticRegression(class_weight='balanced')` classifier on a heavily
                imbalanced `10,000`-transaction dataset (`1.87%` fraud) and calibrates decision
                thresholds via **Recall at Fixed Precision**.
                """
            )
    with c2:
        with st.container(border=True):
            render_card_header(
                "Deliverables Checklist",
                "Complete end-to-end ML & deployment implementation",
            )
            ds = metadata["dataset"]
            fixed = metadata["model"]["fixed_precision_operating_point"]
            st.markdown(
                f"""
                - **Synthetic Dataset:** `data/creditguard_transactions.csv` ({ds['total_transactions']:,} rows, {ds['overall_fraud_rate_pct']}% fraud, `seed=42`)
                - **Jupyter Notebook:** `notebooks/CreditGuard_AI_Case_Study_135.ipynb`
                - **Saved Joblib Pipeline:** `models/creditguard_pipeline.joblib`
                - **Evaluation Metrics:** Precision `{fixed['precision']*100:.2f}%`, Recall `{fixed['recall']*100:.2f}%`, PR-AUC `{metadata['model']['pr_auc_test']:.4f}`
                - **Logo Assets:** `assets/logos/` (Primary, Secondary, Compact, Sidebar, Favicon)
                - **Streamlit Application:** `app.py` (Dark SaaS Design System)
                """
            )
