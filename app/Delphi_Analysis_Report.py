import sys
from io import BytesIO
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.append(str(APP_DIR))

import pandas as pd
import streamlit as st

from lib.score_helper import (
    DEFAULT_LIKERT_MAP,
    UNQUALIFIED_LABEL,
    build_stats_table,
    categories_with_unqualified,
    compute_consensus_reached,
    compute_mean_scores,
    compute_percent_agreement,
    count_unqualified,
    load_data,
    map_likert_to_numeric,
    plot_answer_percentages,
    plot_question_ridgeline,
    select_question_columns,
    split_header_rows,
)

st.set_page_config(page_title="Delphi Analysis 2", page_icon="📈")

st.title("📈 Delphi Analysis 2 — Mean Agreement Scores")
st.caption(
    "Upload panelist rating data (CSV or Excel) to map Likert-scale answers "
    "to numbers and view the mean agreement score per question."
)

uploaded = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
if not uploaded:
    st.info("Upload a file to begin.")
    st.stop()

try:
    df_raw = load_data(uploaded)
except Exception as e:
    st.error(f"Could not read the file: {e}")
    st.stop()

df_raw, group_map, _ = split_header_rows(df_raw)

st.subheader("Preview")
st.dataframe(df_raw.head())
st.caption(f"{len(df_raw)} rows x {len(df_raw.columns)} columns")

st.subheader("Select columns")
columns = list(df_raw.columns)
question_guess = select_question_columns(df_raw)
question_cols = st.multiselect(
    "Question columns to score",
    columns,
    default=question_guess or columns,
)
if not question_cols:
    st.info("Select at least one column to compute scores.")
    st.stop()

st.sidebar.header("Likert scale")
use_default_map = st.sidebar.checkbox(
    "Map text answers (Strongly disagree...Strongly agree) to 1-5",
    value=True,
)
likert_map = DEFAULT_LIKERT_MAP if use_default_map else {}
include_unqualified = True
if use_default_map:
    st.sidebar.table(pd.Series(likert_map, name="Value"))
    include_unqualified = st.sidebar.toggle(
        f"Include '{UNQUALIFIED_LABEL}' in statistics and plot",
        value=True,
        help="When off, those answers are dropped and percentages are computed "
        "over the Likert answers only.",
    )
    st.sidebar.caption(
        f"'{UNQUALIFIED_LABEL}' has no numeric value: it is counted in the "
        "statistics and plot but excluded from mean scores, the ridgeline "
        "and consensus."
    )
else:
    st.sidebar.caption(
        "Values will be parsed as numbers as-is; non-numeric text becomes missing."
    )

default_lo = min(likert_map.values()) if likert_map else 1
default_hi = max(likert_map.values()) if likert_map else 5
scale_min = st.sidebar.number_input("Scale minimum", value=float(default_lo))
scale_max = st.sidebar.number_input("Scale maximum", value=float(default_hi))

df_num = map_likert_to_numeric(df_raw[question_cols], likert_map)
mean_scores = compute_mean_scores(df_num).dropna()

if mean_scores.empty:
    st.warning("No numeric scores could be computed from the selected columns.")
    st.stop()

st.subheader("Statistics")
groups, show_count = [], False
if likert_map:
    categories = categories_with_unqualified(likert_map, include_unqualified)
    with st.expander("Combine answer categories"):
        n_groups = st.number_input("Number of combined groups", 0, 5, 0, step=1)
        used = set()
        for i in range(int(n_groups)):
            members = st.multiselect(
                f"Group {i + 1}",
                [c for c in categories if c not in used],
                key=f"combine_group_{i}",
                help="Pick two or more categories to merge into one column.",
            )
            used.update(members)
            groups.append(members)
    show_count = st.toggle("Show count", value=False)
stats_table, percents, answer_counts = build_stats_table(
    df_raw,
    mean_scores.index.tolist(),
    likert_map,
    group_map=group_map,
    combine_groups=groups,
    show_count=show_count,
    include_unqualified=include_unqualified,
)
st.dataframe(stats_table)

st.subheader("Plot")
if likert_map:
    fig = plot_answer_percentages(percents, answer_counts)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Enable the Likert text mapping in the sidebar to plot answer percentages.")

st.subheader("Rating distribution by question")
unq = count_unqualified(df_raw, mean_scores.index.tolist())
if unq.sum():
    st.caption(
        f"{int(unq.sum())} '{UNQUALIFIED_LABEL}' answer(s) across {int((unq > 0).sum())} "
        "question(s) are excluded from these ratings."
    )
    with st.expander(f"'{UNQUALIFIED_LABEL}' count per question"):
        st.dataframe(unq[unq > 0].rename("Count"))
st.sidebar.header("Consensus zone (for ridgeline colors)")
default_lo = max(scale_min, scale_max - 2)
consensus_lo, consensus_hi = st.sidebar.slider(
    "Consensus zone",
    min_value=float(scale_min),
    max_value=float(scale_max),
    value=(float(default_lo), float(scale_max)),
    help="Ratings in this range count toward a question's percent agreement.",
)
agreement_threshold = st.sidebar.slider(
    "Consensus-reached threshold (% agreement)", 0, 100, 75
)

pct_agreement = compute_percent_agreement(df_num[mean_scores.index], consensus_lo, consensus_hi)
consensus_reached = compute_consensus_reached(pct_agreement, agreement_threshold)

fig_ridge = plot_question_ridgeline(
    df_num,
    consensus_reached,
    order=list(mean_scores.index),
    scale_min=scale_min,
    scale_max=scale_max,
)
st.pyplot(fig_ridge)

svg_buffer = BytesIO()
fig_ridge.savefig(svg_buffer, format="svg", transparent=True)
st.download_button(
    "Download ridgeline plot (SVG)",
    svg_buffer.getvalue(),
    file_name="rating_distribution_ridgeline.svg",
    mime="image/svg+xml",
)
