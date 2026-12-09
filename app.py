"""ReviewLens - Streamlit version (Member 4).

Run:  streamlit run app.py
"""

import altair as alt
import streamlit as st

import core
import labeler
from taxonomy import CATEGORIES

st.set_page_config(page_title="ReviewLens", layout="wide")

FREQUENCIES = {"Weekly": 7, "Every 2 weeks": 14, "Monthly": None}


def hbar(df, value, title, signed=False):
    """Horizontal bar chart sorted by value, with full issue names."""
    color = (alt.condition(alt.datum[value] < 0, alt.value("#2e7d32"), alt.value("#c62828"))
             if signed else alt.value("#1f5fbf"))
    chart = (alt.Chart(df).mark_bar()
             .encode(x=alt.X(f"{value}:Q", title=title),
                     y=alt.Y("issue:N", sort=alt.EncodingSortField(field=value, order="ascending" if signed else "descending"),
                             title=None, axis=alt.Axis(labelLimit=400)),
                     color=color,
                     tooltip=["issue", value])
             .properties(height=max(120, 32 * len(df))))
    st.altair_chart(chart, width="stretch")


def pct(x):
    return "—" if x is None else f"{x:.0%}"


# ---------------------------------------------------------------- data

@st.cache_data
def get_reviews():
    return core.load_reviews()


reviews = get_reviews()
aspects, flags = core.load_labels()
labeled = not flags.empty

# ---------------------------------------------------------------- sidebar

st.sidebar.title("ReviewLens")
st.sidebar.caption("Customer-review intelligence for small takeaway restaurants. "
                   "Demo data is synthetic.")

stores = sorted(reviews["store_id"].unique())
chosen_stores = st.sidebar.multiselect("Outlets", stores, default=stores)
reviews_f = reviews[reviews["store_id"].isin(chosen_stores)]

st.sidebar.subheader("Analysis frequency")
freq_name = st.sidebar.selectbox("Trend grouping", list(FREQUENCIES), index=0)

st.sidebar.subheader("Comparison periods")
(b0, b1), (a0, a1) = core.DEFAULT_PERIODS.values()
before = st.sidebar.date_input("Before period", (b0, b1))
after = st.sidebar.date_input("After period", (a0, a1))
if not (isinstance(before, tuple) and len(before) == 2 and isinstance(after, tuple) and len(after) == 2):
    st.sidebar.warning("Pick a start and end date for both periods.")
    st.stop()

before_reviews = core.in_period(reviews_f, *before)
after_reviews = core.in_period(reviews_f, *after)

methods = set(flags["method"]) if labeled else set()
if "rules" in methods:
    st.warning("Labels currently come from the **placeholder keyword rules** used for development. "
               "Re-label with the LLM before presenting results.", icon="⚠️")

tab_reviews, tab_label, tab_dash, tab_compare, tab_actions = st.tabs(
    ["Reviews", "Labeling", "Issue dashboard", "Before vs after", "Action register"])

# ---------------------------------------------------------------- reviews

with tab_reviews:
    st.subheader("Review browser")
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Search review text")
    dates = c2.date_input("Date range", (reviews_f["review_date"].min(), reviews_f["review_date"].max()))
    shown = reviews_f
    if isinstance(dates, tuple) and len(dates) == 2:
        shown = core.in_period(shown, *dates)
    if query:
        shown = shown[shown["review_text"].str.contains(query, case=False, regex=False)]
    st.caption(f"{len(shown)} of {len(reviews_f)} reviews")
    st.dataframe(shown[["review_id", "review_date", "store_id", "source", "review_text"]],
                 hide_index=True, width="stretch")

# ---------------------------------------------------------------- labeling

with tab_label:
    st.subheader("Label reviews")
    st.markdown("Same classification as the Dify workflow: the model tags each review with one or more "
                "aspects from the shared taxonomy, in batches of 10. Code then normalizes label names, checks "
                "every label against the taxonomy and checks that each evidence quote appears word for word "
                "in the review; aspects that fail are dropped and the review goes to manual review.")
    labeled_ids = set(flags["review_id"])
    todo = reviews_f[~reviews_f["review_id"].isin(labeled_ids)]
    st.metric("Labeled reviews", f"{len(labeled_ids & set(reviews_f['review_id']))} / {len(reviews_f)}")

    with st.expander("AI settings", expanded=not labeler.llm_available()):
        api_key = st.text_input("HKUST GenAI API key", type="password",
                                help="From https://hkust.developer.azure-api.net/ → Products → HKUST GenAI. "
                                     "Used for this session only; never saved to disk.")
        model = st.text_input("Model", labeler.DEFAULT_MODEL)

    options = ["LLM (same prompt as Dify)", "Placeholder keyword rules (development only)"]
    method = st.radio("Labeling method", options, index=0 if labeler.llm_available(api_key) else 1)
    scope = st.radio("Which reviews", ["Only unlabeled", "All in current filter (overwrite)"], horizontal=True)
    target = todo if scope == "Only unlabeled" else reviews_f

    if method == options[0] and not labeler.llm_available(api_key):
        st.info("Paste your HKUST GenAI API key in AI settings above to use the LLM.")

    if st.button(f"Label {len(target)} reviews", disabled=target.empty):
        recs = target[["review_id", "source", "store_id", "review_date", "review_text"]].astype(str).assign(
            period=target["period"].values).to_dict("records")
        if method == options[0]:
            if not labeler.llm_available(api_key):
                st.error("No API key yet.")
                st.stop()
            bar = st.progress(0.0, text="Labeling in batches of 10…")
            try:
                new_aspects, new_flags, problems = labeler.label_with_llm(
                    recs, api_key=api_key or None, model=model, progress=bar.progress)
            except Exception as e:
                st.error(f"AI call failed: {e}")
                st.stop()
            core.save_labels(new_aspects, new_flags, "llm")
        else:
            new_aspects, new_flags, problems = labeler.label_with_rules(recs)
            core.save_labels(new_aspects, new_flags, "rules")
        st.session_state["label_problems"] = problems
        st.rerun()

    problems = st.session_state.get("label_problems", [])
    if problems:
        with st.expander(f"{len(problems)} validation notes from the last run"):
            st.write("\n".join(f"- {p}" for p in problems))

    if labeled:
        table = (aspects.merge(reviews[["review_id", "review_text"]], on="review_id")
                 .rename(columns={"quote": "evidence"}))
        st.dataframe(table, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button("Download labels (CSV)", table.to_csv(index=False), "review_aspects.csv")
        if c2.button("Clear all labels"):
            core.clear_labels()
            st.rerun()

    with st.expander("Prompt (copied from the Dify Classify Reviews node)"):
        st.code(labeler.SYSTEM_PROMPT + "\n\n" + labeler.USER_PROMPT, language="text")

if not labeled:
    for tab in (tab_dash, tab_compare):
        with tab:
            st.info("No labels yet. Label reviews in the Labeling tab first.")

# ---------------------------------------------------------------- dashboard

if labeled:
    with tab_dash:
        st.subheader("Customer feedback summary")
        period_name = st.selectbox("Period", ["Before", "After", "All dates"])
        scope_reviews = {"Before": before_reviews, "After": after_reviews, "All dates": reviews_f}[period_name]
        m = core.summary_metrics(scope_reviews, aspects, flags)
        c = st.columns(4)
        c[0].metric("Valid reviews", m["valid_reviews"])
        c[1].metric("Negative-review rate", pct(m["negative_review_rate"]),
                    help="Reviews with at least one negative aspect / valid reviews")
        c[2].metric("Positive feedback rate", pct(m["positive_feedback_rate"]),
                    help="Reviews with at least one positive aspect / valid reviews")
        c[3].metric("Needs manual review", m["manual_review"],
                    help="Flagged by the model, failed validation, or a food-safety screening candidate")

        safety = core.safety_table(scope_reviews, aspects, flags)
        if not safety.empty:
            st.error(f"Food-safety screening: {len(safety)} candidate review(s). Check these first. "
                     "Candidates are pending human verification, not confirmed incidents.")
            st.dataframe(safety[["review_id", "review_date", "review_text", "detection"]], hide_index=True,
                         width="stretch")

        level = st.radio("Group issues by", ["subcategory", "category"], horizontal=True)
        issues = core.issue_table(scope_reviews, aspects, level)
        issues = issues[issues["negative_reviews"] > 0]
        if issues.empty:
            st.success("No negative issues in this period.")
        else:
            st.markdown("**Top complaints** (unique reviews with a negative mention)")
            hbar(issues, "negative_reviews", "Reviews with a negative mention")
            st.dataframe(
                issues[["issue", "negative_reviews", "complaint_rate", "mentioning_reviews", "aspect_negative_rate"]],
                hide_index=True, width="stretch",
                column_config={
                    "complaint_rate": st.column_config.NumberColumn("Complaint rate", format="percent"),
                    "aspect_negative_rate": st.column_config.NumberColumn("Aspect-negative rate", format="percent"),
                })
            st.caption("A review can carry several labels, so issue totals can exceed the review count.")

            st.markdown("**Evidence**")
            pick = st.selectbox("Show reviews behind", issues["issue"])
            row = issues[issues["issue"] == pick].iloc[0]
            ev = core.evidence(scope_reviews, aspects, row["category"],
                               None if level == "category" else row["subcategory"])
            st.dataframe(ev[["review_id", "review_date", "quote", "review_text"]].rename(columns={"quote": "evidence"}),
                         hide_index=True, width="stretch")

        manual = scope_reviews[scope_reviews["review_id"].isin(core.manual_review_ids(scope_reviews, aspects, flags))]
        if not manual.empty:
            with st.expander(f"{len(manual)} reviews for the manager to read by hand"):
                st.dataframe(manual[["review_id", "review_date", "review_text"]], hide_index=True,
                             width="stretch")

    # ------------------------------------------------------------ before vs after

    with tab_compare:
        st.subheader("Before vs after")
        st.caption(f"Before: {before[0]} to {before[1]} ({len(before_reviews)} reviews) · "
                   f"After: {after[0]} to {after[1]} ({len(after_reviews)} reviews)")
        c1, c2 = st.columns(2)
        level_c = c1.radio("Compare by", ["subcategory", "category"], horizontal=True, key="cmp_level")
        threshold = c2.slider("Treat changes smaller than this as 'no clear change' (pp)", 1.0, 10.0, 3.0, 0.5)
        cmp = core.compare_periods(before_reviews, after_reviews, aspects, level_c, threshold_pp=threshold)
        if cmp.empty:
            st.info("No negative issues in either period.")
        else:
            hbar(cmp, "change_pp", "Change in complaint rate (percentage points; green = fewer complaints)", signed=True)
            st.dataframe(
                cmp[["issue", "complaint_rate_before", "complaint_rate_after", "change_pp", "result"]],
                hide_index=True, width="stretch",
                column_config={
                    "complaint_rate_before": st.column_config.NumberColumn("Before", format="percent"),
                    "complaint_rate_after": st.column_config.NumberColumn("After", format="percent"),
                    "change_pp": st.column_config.NumberColumn("Change (pp)", format="%+.1f"),
                })
        st.info("A before-and-after difference does not show that an action caused the change. "
                "Other changes in the same period can also move these numbers.")

        st.markdown(f"**Trend of top complaints** ({freq_name.lower()}, % of reviews)")
        tr = core.trend(reviews_f, aspects, FREQUENCIES[freq_name])
        if tr.empty:
            st.caption("Not enough labeled data for a trend.")
        else:
            st.line_chart(tr)

# ---------------------------------------------------------------- actions

with tab_actions:
    st.subheader("Action register")
    st.caption("Decision status and implementation status are kept separate: "
               "accepting a suggestion does not mean the restaurant carried it out.")
    actions = core.load_actions()
    edited = st.data_editor(
        actions, num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "issue_category": st.column_config.SelectboxColumn("Issue category", options=CATEGORIES),
            "decision_status": st.column_config.SelectboxColumn("Decision", options=core.DECISION_STATUSES),
            "implementation_status": st.column_config.SelectboxColumn(
                "Implementation", options=core.IMPLEMENTATION_STATUSES),
        })
    c1, c2 = st.columns(2)
    if c1.button("Save action register"):
        core.save_actions(edited)
        st.success("Saved.")
    rate = core.action_completion_rate(edited)
    c2.metric("Action completion rate", pct(rate), help="Completed actions / all actions")

    if labeled:
        st.markdown("**Follow-up for each action's issue**")
        cmp_all = core.compare_periods(before_reviews, after_reviews, aspects, "subcategory")
        follow = edited.merge(cmp_all, how="left",
                              left_on=["issue_category", "issue_subcategory"],
                              right_on=["category", "subcategory"])
        follow["result"] = follow["result"].fillna("Insufficient Data")
        # Only actions that were actually carried out are evaluated (spec 4.1 / 5.1).
        not_done = ~follow["implementation_status"].isin(["Completed", "In Progress"])
        follow.loc[not_done, "result"] = "Not implemented yet - not evaluated"
        st.dataframe(follow[["action_id", "issue_subcategory", "implementation_status",
                             "complaint_rate_before", "complaint_rate_after", "change_pp", "result"]],
                     hide_index=True, width="stretch",
                     column_config={
                         "complaint_rate_before": st.column_config.NumberColumn("Before", format="percent"),
                         "complaint_rate_after": st.column_config.NumberColumn("After", format="percent"),
                         "change_pp": st.column_config.NumberColumn("Change (pp)", format="%+.1f"),
                     })
        st.caption("Results are evaluated against the action's actual start date and scope. "
                   "Several simultaneous actions make attribution harder.")
