"""Theme-aware Altair & Matplotlib charts for CreditGuard AI (Dark & Light Mode)."""

from __future__ import annotations

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.ui.theme import apply_matplotlib_theme, get_active_theme, get_theme_colors


def _style_altair(chart: alt.Chart, height: int = 290, theme_mode: str | None = None) -> alt.Chart:
    """Apply consistent CreditGuard AI Dark/Light styling to an Altair chart."""
    c = get_theme_colors(theme_mode)
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor=c["border"],
            gridOpacity=0.85,
            domainColor=c["border"],
            tickColor=c["border"],
            labelColor=c["text_secondary"],
            titleColor=c["text_secondary"],
            labelFontSize=11,
            titleFontSize=11,
            titlePadding=8,
        )
        .configure_legend(
            labelColor=c["text_secondary"],
            titleColor=c["text_primary"],
            orient="top-right",
        )
    )


def activity_over_time_chart(df: pd.DataFrame, theme_mode: str | None = None) -> alt.Chart:
    """Daily transaction volume & fraud alert trend over the 30-day dataset."""
    c = get_theme_colors(theme_mode)
    daily = df.copy()
    daily["date"] = pd.to_datetime(daily["timestamp"]).dt.floor("D")
    agg = (
        daily.groupby("date", as_index=False)
        .agg(
            transactions=("transaction_id", "count"),
            frauds=("fraud_flag", "sum"),
            total_volume=("amount", "sum"),
        )
        .sort_values("date")
    )
    agg["fraud_rate_pct"] = (agg["frauds"] / agg["transactions"] * 100).round(2)
    agg["date_label"] = agg["date"].dt.strftime("%b %d")

    area = (
        alt.Chart(agg)
        .mark_area(
            line={"color": c["chart_line"], "strokeWidth": 2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color=c["chart_area_top"], offset=0),
                    alt.GradientStop(color=c["chart_area_bottom"], offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %d", grid=False)),
            y=alt.Y("transactions:Q", title="Daily Transactions", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("date_label:N", title="Date"),
                alt.Tooltip("transactions:Q", title="Transactions", format=","),
                alt.Tooltip("frauds:Q", title="Fraud Cases"),
                alt.Tooltip("fraud_rate_pct:Q", title="Fraud Rate (%)", format=".2f"),
                alt.Tooltip("total_volume:Q", title="Total Spend ($)", format=",.0f"),
            ],
        )
    )

    points = (
        alt.Chart(agg)
        .mark_circle(size=55, color=c["chart_line"], opacity=0.0)
        .encode(
            x="date:T",
            y="transactions:Q",
            tooltip=[
                alt.Tooltip("date_label:N", title="Date"),
                alt.Tooltip("transactions:Q", title="Transactions", format=","),
                alt.Tooltip("frauds:Q", title="Fraud Cases"),
                alt.Tooltip("fraud_rate_pct:Q", title="Fraud Rate (%)", format=".2f"),
            ],
        )
    )

    return _style_altair(area + points, height=275, theme_mode=theme_mode)


def fraud_by_category_chart(df: pd.DataFrame, theme_mode: str | None = None) -> alt.Chart:
    """Horizontal bar chart of fraud rate (%) and count by merchant category."""
    c = get_theme_colors(theme_mode)
    cat_df = (
        df.groupby("merchant_category", as_index=False)
        .agg(total=("fraud_flag", "count"), frauds=("fraud_flag", "sum"))
    )
    cat_df["fraud_rate_pct"] = (cat_df["frauds"] / cat_df["total"] * 100).round(2)

    chart = (
        alt.Chart(cat_df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, size=20)
        .encode(
            y=alt.Y("merchant_category:N", sort="-x", title=None),
            x=alt.X("fraud_rate_pct:Q", title="Fraud Rate (%)"),
            color=alt.condition(
                alt.datum.fraud_rate_pct >= 3.0,
                alt.value(c["danger"]),
                alt.value(c["chart_bar_neutral"]),
            ),
            tooltip=[
                alt.Tooltip("merchant_category:N", title="Category"),
                alt.Tooltip("fraud_rate_pct:Q", title="Fraud Rate (%)", format=".2f"),
                alt.Tooltip("frauds:Q", title="Fraud Cases"),
                alt.Tooltip("total:Q", title="Total Transactions", format=","),
            ],
        )
    )
    return _style_altair(chart, height=270, theme_mode=theme_mode)


def fraud_by_hour_chart(df: pd.DataFrame, theme_mode: str | None = None) -> alt.Chart:
    """Line + area chart of fraud rate (%) across 24 hours of the day."""
    c = get_theme_colors(theme_mode)
    hr_df = (
        df.groupby("hour", as_index=False)
        .agg(total=("fraud_flag", "count"), frauds=("fraud_flag", "sum"))
    )
    hr_df["fraud_rate_pct"] = (hr_df["frauds"] / hr_df["total"] * 100).round(2)

    area = (
        alt.Chart(hr_df)
        .mark_area(
            line={"color": c["danger"], "strokeWidth": 2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(239,68,68,0.26)", offset=0),
                    alt.GradientStop(color="rgba(239,68,68,0.02)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X("hour:O", title="Hour of Day (0–23)"),
            y=alt.Y("fraud_rate_pct:Q", title="Fraud Rate (%)"),
            tooltip=[
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("fraud_rate_pct:Q", title="Fraud Rate (%)", format=".2f"),
                alt.Tooltip("frauds:Q", title="Fraud Cases"),
                alt.Tooltip("total:Q", title="Total Transactions"),
            ],
        )
    )
    return _style_altair(area, height=270, theme_mode=theme_mode)


def risk_distribution_chart(
    probs: np.ndarray, y_true: np.ndarray, theme_mode: str | None = None
) -> alt.Chart:
    """Binned probability risk distribution on the held-out test set."""
    c = get_theme_colors(theme_mode)
    bins = np.linspace(0.0, 1.0, 11)
    labels = [f"{int(bins[i]*100)}–{int(bins[i+1]*100)}%" for i in range(len(bins) - 1)]
    bucket_idx = np.clip(np.digitize(probs, bins, right=True) - 1, 0, len(labels) - 1)

    temp = pd.DataFrame(
        {
            "risk_bucket": [labels[i] for i in bucket_idx],
            "bucket_order": bucket_idx,
            "class_label": np.where(y_true == 1, "Fraud", "Legitimate"),
        }
    )
    agg = (
        temp.groupby(["risk_bucket", "bucket_order", "class_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )

    chart = (
        alt.Chart(agg)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("risk_bucket:N", sort=labels, title="Predicted Risk Score Bucket"),
            y=alt.Y("count:Q", title="Transactions (log scale)", scale=alt.Scale(type="symlog")),
            color=alt.Color(
                "class_label:N",
                title="Class",
                scale=alt.Scale(
                    domain=["Legitimate", "Fraud"],
                    range=[c["success"], c["danger"]],
                ),
            ),
            tooltip=[
                alt.Tooltip("risk_bucket:N", title="Risk Bucket"),
                alt.Tooltip("class_label:N", title="Class"),
                alt.Tooltip("count:Q", title="Count", format=","),
            ],
        )
    )
    return _style_altair(chart, height=270, theme_mode=theme_mode)


def class_distribution_chart(df: pd.DataFrame, theme_mode: str | None = None) -> alt.Chart:
    """Clean bar chart showing legitimate vs fraudulent transaction counts."""
    c = get_theme_colors(theme_mode)
    counts = df["fraud_flag"].value_counts().sort_index()
    dist_df = pd.DataFrame(
        {
            "Class": ["Legitimate (0)", "Fraudulent (1)"],
            "Count": [int(counts.get(0, 0)), int(counts.get(1, 0))],
        }
    )
    dist_df["Share (%)"] = (dist_df["Count"] / len(df) * 100).round(2)

    chart = (
        alt.Chart(dist_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=32)
        .encode(
            y=alt.Y("Class:N", title=None),
            x=alt.X("Count:Q", title="Transaction Count"),
            color=alt.Color(
                "Class:N",
                legend=None,
                scale=alt.Scale(
                    domain=["Legitimate (0)", "Fraudulent (1)"],
                    range=[c["success"], c["danger"]],
                ),
            ),
            tooltip=[
                alt.Tooltip("Class:N", title="Class"),
                alt.Tooltip("Count:Q", title="Transactions", format=","),
                alt.Tooltip("Share (%):Q", title="Portfolio Share (%)", format=".2f"),
            ],
        )
    )
    return _style_altair(chart, height=160, theme_mode=theme_mode)


def confusion_matrix_fig(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float,
    title: str,
    theme_mode: str | None = None,
):
    """Create a theme-aware Matplotlib confusion matrix figure."""
    mode = theme_mode or get_active_theme()
    c = get_theme_colors(mode)
    apply_matplotlib_theme(mode)

    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.imshow(cm, cmap=c["cm_cmap"], alpha=0.35 if mode == "Light Mode" else 0.75)

    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            is_err = (i == 0 and j == 1) or (i == 1 and j == 0)
            txt_color = c["danger"] if (is_err and val > 0) else c["text_primary"]
            if i == 1 and j == 1:
                txt_color = c["success"]
            ax.text(
                j,
                i,
                f"{labels[i][j]}\n{val:,}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=txt_color,
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor=c["elevated_bg"],
                    edgecolor=c["border"],
                    alpha=0.92,
                ),
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Safe", "Predicted Fraud"])
    ax.set_yticklabels(["Actual Safe", "Actual Fraud"])
    ax.set_title(title, pad=10, fontweight="bold")
    ax.grid(False)
    fig.tight_layout()
    return fig


def pr_roc_figures(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    fixed_op: dict,
    theme_mode: str | None = None,
):
    """Create theme-aware Precision-Recall and ROC curve figures."""
    mode = theme_mode or get_active_theme()
    c = get_theme_colors(mode)
    apply_matplotlib_theme(mode)

    precisions, recalls, _ = precision_recall_curve(y_true, y_probs)
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    pr_auc_val = auc(recalls, precisions)
    roc_auc_val = auc(fpr, tpr)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    axes[0].plot(
        recalls,
        precisions,
        color=c["chart_line"],
        linewidth=2.0,
        label=f"Balanced LR (PR-AUC = {pr_auc_val:.4f})",
    )
    axes[0].fill_between(recalls, precisions, alpha=0.10, color=c["chart_line"])
    axes[0].scatter(
        [fixed_op["recall"]],
        [fixed_op["precision"]],
        color=c["danger"],
        s=75,
        zorder=5,
        label=f"Operating Pt (P={fixed_op['precision']:.1%}, R={fixed_op['recall']:.1%})",
    )
    axes[0].axhline(fixed_op["target_precision"], linestyle="--", color=c["text_muted"], linewidth=1.0)
    axes[0].set_title("Test Precision-Recall Curve", fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, alpha=0.5)
    axes[0].legend(loc="lower left", fontsize=8.5)

    axes[1].plot(
        fpr,
        tpr,
        color=c["success"],
        linewidth=2.0,
        label=f"Balanced LR (ROC-AUC = {roc_auc_val:.4f})",
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color=c["text_muted"], linewidth=1.0, label="Random Baseline")
    axes[1].set_title("Test ROC Curve", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.5)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    return fig


def feature_coefficients_chart(
    coefs_list: list[dict], theme_mode: str | None = None
) -> alt.Chart:
    """Horizontal bar chart of top standardized Logistic Regression coefficients."""
    c = get_theme_colors(theme_mode)
    coef_df = pd.DataFrame(coefs_list).head(12).copy()
    coef_df["direction"] = np.where(
        coef_df["coefficient"] > 0, "Increases Fraud Risk", "Decreases Fraud Risk"
    )

    chart = (
        alt.Chart(coef_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=18)
        .encode(
            y=alt.Y("feature:N", sort=alt.SortField("coefficient", order="descending"), title=None),
            x=alt.X("coefficient:Q", title="Standardized Log-Odds Coefficient"),
            color=alt.Color(
                "direction:N",
                title="Effect",
                scale=alt.Scale(
                    domain=["Increases Fraud Risk", "Decreases Fraud Risk"],
                    range=[c["danger"], c["success"]],
                ),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Engineered Feature"),
                alt.Tooltip("coefficient:Q", title="Coefficient", format=".4f"),
                alt.Tooltip("direction:N", title="Effect"),
            ],
        )
    )
    return _style_altair(chart, height=320, theme_mode=theme_mode)
