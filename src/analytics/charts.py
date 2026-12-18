"""Plotly visualizations driven strictly by calculated Pandas aggregations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.schemas import KPISummary


def _empty_figure(title: str, message: str = "No matching records for the current filter selection.") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#64748b"),
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=340,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_attrition_donut(kpis: KPISummary, title: str = "Overall attrition distribution") -> go.Figure:
    """Create a donut chart showing retained vs. departed counts and share."""
    if kpis.valid_target_rows == 0:
        return _empty_figure(title)

    dist_df = pd.DataFrame(
        {
            "Status": ["Remaining (No)", "Left (Yes)"],
            "Employees": [kpis.employees_remaining, kpis.employees_left],
        }
    )
    fig = px.pie(
        dist_df,
        names="Status",
        values="Employees",
        hole=0.55,
        color="Status",
        color_discrete_map={"Remaining (No)": "#16a34a", "Left (Yes)": "#dc2626"},
        title=title,
    )
    fig.update_traces(textposition="outside", textinfo="label+percent+value")
    fig.add_annotation(
        text=f"{kpis.total_employees:,}<br>Employees",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#0f172a"),
    )
    fig.update_layout(
        height=360,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    return fig


def plot_group_attrition_bar(
    group_df: pd.DataFrame,
    group_col: str,
    title: str,
    *,
    horizontal: bool = True,
) -> go.Figure:
    """Create a bar chart of attrition rate (%) by category with sample size annotations."""
    if group_df.empty or group_col not in group_df.columns:
        return _empty_figure(title)

    plot_df = group_df.copy()
    plot_df["sample_note"] = plot_df.apply(
        lambda r: f"{r['attrition_rate_pct']:.1f}% (n={int(r['total_employees'])})"
        + (" [Low n]" if r["is_low_sample"] else ""),
        axis=1,
    )
    plot_df["Reliability"] = plot_df["is_low_sample"].map(
        {True: "Low Sample (n < 30)", False: "Adequate Sample"}
    )
    color_map = {"Adequate Sample": "#2563eb", "Low Sample (n < 30)": "#f59e0b"}

    if horizontal:
        plot_df = plot_df.sort_values("attrition_rate_pct", ascending=True)
        fig = px.bar(
            plot_df,
            x="attrition_rate_pct",
            y=group_col,
            orientation="h",
            color="Reliability",
            color_discrete_map=color_map,
            text="sample_note",
            hover_data={
                "total_employees": True,
                "employees_left": True,
                "employees_remaining": True,
                "attrition_rate_pct": ":.2f",
                "Reliability": False,
            },
            title=title,
        )
        fig.update_xaxes(title="Attrition rate (%)", range=[0, max(plot_df["attrition_rate_pct"].max() * 1.28, 10)])
        fig.update_yaxes(title="")
    else:
        fig = px.bar(
            plot_df,
            x=group_col,
            y="attrition_rate_pct",
            color="Reliability",
            color_discrete_map=color_map,
            text="sample_note",
            hover_data={
                "total_employees": True,
                "employees_left": True,
                "employees_remaining": True,
                "attrition_rate_pct": ":.2f",
                "Reliability": False,
            },
            title=title,
        )
        fig.update_yaxes(title="Attrition rate (%)", range=[0, max(plot_df["attrition_rate_pct"].max() * 1.25, 10)])
        fig.update_xaxes(title="")

    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        height=max(340, 44 * len(plot_df) + 120) if horizontal else 370,
        margin=dict(l=20, r=40, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_numeric_comparison_box(
    df: pd.DataFrame,
    numeric_col: str,
    target_col: str = "Attrition",
    title: str = "Numeric distribution by attrition",
) -> go.Figure:
    """Create a privacy-safe box plot comparing a numeric metric across attrition status."""
    if df.empty or numeric_col not in df.columns or target_col not in df.columns:
        return _empty_figure(title)

    work = df[[numeric_col, target_col]].dropna().copy()
    work[numeric_col] = pd.to_numeric(work[numeric_col], errors="coerce")
    work = work.dropna()
    if work.empty:
        return _empty_figure(title)

    fig = px.box(
        work,
        x=target_col,
        y=numeric_col,
        color=target_col,
        color_discrete_map={"No": "#2563eb", "Yes": "#dc2626"},
        points=False,
        title=title,
    )
    fig.update_layout(
        height=370,
        showlegend=False,
        margin=dict(l=20, r=20, t=55, b=30),
        xaxis_title=target_col,
        yaxis_title=numeric_col,
    )
    return fig


def plot_age_group_attrition(age_df: pd.DataFrame, title: str = "Attrition rate by age group") -> go.Figure:
    """Plot attrition rate across ordered age bands."""
    if age_df.empty:
        return _empty_figure(title)
    return plot_group_attrition_bar(age_df, "AgeGroup", title, horizontal=False)


def plot_tenure_attrition(tenure_df: pd.DataFrame, title: str = "Attrition rate by company tenure") -> go.Figure:
    """Plot attrition rate across company tenure bands."""
    if tenure_df.empty:
        return _empty_figure(title)
    return plot_group_attrition_bar(tenure_df, "TenureBand", title, horizontal=False)
