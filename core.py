"""Data access and deterministic metrics for the ReviewLens Streamlit app.

Formulas follow Member 1's spec (sections 1.3 and 5.2). All numbers are computed
here in code; the LLM only produces labels.
"""

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

from taxonomy import SAFETY_CATEGORY, keyword_safety_matches

HERE = Path(__file__).parent
REVIEWS_DB = HERE / "data" / "reviewlens.db"      # Member 2's file, read-only
STATE_DB = HERE / "data" / "app_state.db"         # labels + action register written by this app

# Demo observation periods from Member 2's README (inclusive dates).
DEFAULT_PERIODS = {
    "Before (2026-11-17 to 11-30)": (date(2026, 11, 17), date(2026, 11, 30)),
    "After (2026-12-01 to 12-14)": (date(2026, 12, 1), date(2026, 12, 14)),
}

ASPECT_COLUMNS = ["review_id", "category", "subcategory", "sentiment", "quote", "method"]
FLAG_COLUMNS = ["review_id", "needs_manual_review", "safety_alert", "method"]

ACTION_COLUMNS = [
    "action_id", "issue_category", "issue_subcategory", "original_recommendation",
    "decision_status", "decision_rationale", "actual_action", "owner", "scope",
    "planned_start", "actual_start", "planned_review", "implementation_status", "notes", "kpi",
]
DECISION_STATUSES = ["Accepted", "Modified", "Rejected", "Deferred"]
IMPLEMENTATION_STATUSES = ["Planned", "In Progress", "Completed", "Paused", "Cancelled"]

# v2 tables use the Dify-aligned label format (Title Case names, capitalized sentiment).
T_ASPECTS, T_FLAGS, T_ACTIONS = "review_aspects_v2", "review_flags_v2", "actions_v2"


# ------------------------------------------------------------------ storage

def load_reviews(db_path=REVIEWS_DB):
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql("SELECT * FROM reviews", con)
    df["review_date"] = pd.to_datetime(df["review_date"]).dt.date
    df["period"] = df["review_date"].map(period_of)
    return df.sort_values(["review_date", "review_id"]).reset_index(drop=True)


def period_of(d):
    """Same period rule as the Dify Process Reviews node."""
    (b0, b1), (a0, a1) = DEFAULT_PERIODS.values()
    return "Before" if b0 <= d <= b1 else "After" if a0 <= d <= a1 else "Other"


def _state(db_path=STATE_DB):
    con = sqlite3.connect(db_path)
    for t, cols in ((T_ASPECTS, ASPECT_COLUMNS), (T_FLAGS, FLAG_COLUMNS), (T_ACTIONS, ACTION_COLUMNS)):
        con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({', '.join(c + ' TEXT' for c in cols)})")
    return con


def load_labels(db_path=STATE_DB):
    """Returns (aspects, flags)."""
    with _state(db_path) as con:
        aspects = pd.read_sql(f"SELECT * FROM {T_ASPECTS}", con)
        flags = pd.read_sql(f"SELECT * FROM {T_FLAGS}", con)
    for c in ("needs_manual_review", "safety_alert"):
        flags[c] = flags[c].astype(str).isin(["1", "True", "true"])
    return aspects, flags


def save_labels(aspects, flags, method, db_path=STATE_DB):
    """Replace labels for the reviews in `flags` (re-labeling a review overwrites it)."""
    f = pd.DataFrame(flags, columns=FLAG_COLUMNS[:-1])
    if f.empty:
        return
    a = pd.DataFrame(aspects, columns=ASPECT_COLUMNS[:-1])
    a["method"] = f["method"] = method
    for c in ("needs_manual_review", "safety_alert"):
        f[c] = f[c].astype(int)
    with _state(db_path) as con:
        ids = [(i,) for i in f["review_id"].unique()]
        con.executemany(f"DELETE FROM {T_ASPECTS} WHERE review_id = ?", ids)
        con.executemany(f"DELETE FROM {T_FLAGS} WHERE review_id = ?", ids)
        a.to_sql(T_ASPECTS, con, if_exists="append", index=False)
        f.to_sql(T_FLAGS, con, if_exists="append", index=False)


def clear_labels(db_path=STATE_DB):
    with _state(db_path) as con:
        con.execute(f"DELETE FROM {T_ASPECTS}")
        con.execute(f"DELETE FROM {T_FLAGS}")


def load_actions(db_path=STATE_DB):
    with _state(db_path) as con:
        df = pd.read_sql(f"SELECT * FROM {T_ACTIONS}", con)
    if df.empty:
        df = pd.DataFrame(SEED_ACTIONS, columns=ACTION_COLUMNS)
        save_actions(df, db_path)
    return df


def save_actions(df, db_path=STATE_DB):
    with _state(db_path) as con:
        con.execute(f"DELETE FROM {T_ACTIONS}")
        df[ACTION_COLUMNS].astype(str).to_sql(T_ACTIONS, con, if_exists="append", index=False)


# Prepared demo records (spec 4.2 / 8.1 allow records prepared in advance).
SEED_ACTIONS = [
    ["A-001", "Packaging", "Leakage",
     "Try sealed containers for liquid dishes and check lids before handoff",
     "Modified", "Only soups and sauce-based dishes, to limit packaging cost",
     "Switched soups and sauce dishes to sealed containers", "Kitchen lead", "Soups and sauce-based dishes",
     "2026-12-01", "2026-12-01", "2026-12-15", "Completed", "Demo record", "Packaging / Leakage complaint rate"],
    ["A-002", "Order Accuracy", "Missing Items",
     "Use a packing checklist and check orders twice at peak hours",
     "Accepted", "", "Packing checklist taped at the handoff counter", "Shift manager", "All orders",
     "2026-12-01", "2026-12-02", "2026-12-15", "In Progress", "Demo record", "Order Accuracy / Missing Items complaint rate"],
    ["A-003", "Delivery Experience", "Late Delivery",
     "Improve peak-hour preparation and pickup handoff; test self-pickup",
     "Deferred", "Check platform rules on self-pickup discounts first", "", "Owner", "Dinner peak",
     "2026-12-08", "", "2026-12-22", "Planned", "Demo record", "Delivery Experience / Late Delivery complaint rate"],
]


# ------------------------------------------------------------------ metrics
# Definitions match the Dify Aggregate Results node:
# - every valid aspect counts, including Other / Unclear
# - complaint rate = unique reviews with a Negative mention of the issue / all valid reviews
# - aspect-negative rate = Negative mentions / reviews mentioning the issue

def in_period(reviews, start, end):
    return reviews[(reviews["review_date"] >= start) & (reviews["review_date"] <= end)]


def _scope(reviews, aspects):
    return aspects[aspects["review_id"].isin(reviews["review_id"])]


def safety_table(reviews, aspects, flags):
    """AI safety flags + negative Safety & Hygiene aspects + keyword screening (as in Dify)."""
    ids = set(reviews["review_id"])
    ai = set(flags.loc[flags["safety_alert"] & flags["review_id"].isin(ids), "review_id"])
    labs = _scope(reviews, aspects)
    ai |= set(labs.loc[(labs["category"] == SAFETY_CATEGORY) & (labs["sentiment"] == "Negative"), "review_id"])
    rows = []
    for _, r in reviews.iterrows():
        kw = keyword_safety_matches(r["review_text"])
        if r["review_id"] in ai or kw:
            src = (["AI Classification"] if r["review_id"] in ai else []) + (["Keyword Screening"] if kw else [])
            rows.append(dict(review_id=r["review_id"], review_date=r["review_date"], review_text=r["review_text"],
                             detection=" + ".join(src), keyword_categories=", ".join(kw)))
    return pd.DataFrame(rows, columns=["review_id", "review_date", "review_text", "detection", "keyword_categories"])


def manual_review_ids(reviews, aspects, flags):
    ids = set(reviews["review_id"])
    manual = set(flags.loc[flags["needs_manual_review"] & flags["review_id"].isin(ids), "review_id"])
    return manual | set(safety_table(reviews, aspects, flags)["review_id"])


def summary_metrics(reviews, aspects, flags):
    """Headline numbers for one set of reviews."""
    labs = _scope(reviews, aspects)
    n = len(reviews)
    neg = labs.loc[labs["sentiment"] == "Negative", "review_id"]
    pos = labs.loc[labs["sentiment"] == "Positive", "review_id"]
    return {
        "valid_reviews": n,
        "labeled_reviews": flags["review_id"].isin(reviews["review_id"]).sum(),
        "negative_review_rate": neg.nunique() / n if n else None,
        "positive_feedback_rate": pos.nunique() / n if n else None,
        "mixed_reviews": len(set(neg) & set(pos)),
        "manual_review": len(manual_review_ids(reviews, aspects, flags)),
    }


def issue_table(reviews, aspects, level="subcategory"):
    """One row per issue: unique negative reviews, complaint rate, aspect-negative rate."""
    keys = ["category"] if level == "category" else ["category", "subcategory"]
    labs = _scope(reviews, aspects)
    n = len(reviews)
    cols = keys + ["issue", "negative_reviews", "positive_reviews", "mentioning_reviews",
                   "complaint_rate", "aspect_negative_rate"]
    if labs.empty or n == 0:
        return pd.DataFrame(columns=cols)
    g = labs.groupby(keys)
    out = pd.concat([
        labs[labs["sentiment"] == "Negative"].groupby(keys)["review_id"].nunique().rename("negative_reviews"),
        labs[labs["sentiment"] == "Positive"].groupby(keys)["review_id"].nunique().rename("positive_reviews"),
        g["review_id"].nunique().rename("mentioning_reviews"),
    ], axis=1).fillna(0).astype(int).reset_index()
    out["issue"] = out["category"] if level == "category" else out["category"] + " / " + out["subcategory"]
    out["complaint_rate"] = out["negative_reviews"] / n
    out["aspect_negative_rate"] = out["negative_reviews"] / out["mentioning_reviews"]
    return out[cols].sort_values(["negative_reviews", "mentioning_reviews"], ascending=False).reset_index(drop=True)


def evidence(reviews, aspects, category, subcategory=None, sentiment="Negative"):
    labs = _scope(reviews, aspects)
    labs = labs[labs["category"] == category]
    if subcategory:
        labs = labs[labs["subcategory"] == subcategory]
    if sentiment:
        labs = labs[labs["sentiment"] == sentiment]
    return labs.merge(reviews[["review_id", "review_date", "store_id", "review_text"]], on="review_id")


def compare_periods(before_reviews, after_reviews, aspects, level="subcategory",
                    min_reviews=30, threshold_pp=3.0):
    """Before/after complaint rates in percentage points with a simple classification.

    The classification rule is a demo convention, not a statistical test:
    - insufficient data: either period has fewer than `min_reviews` valid reviews
    - no clear change: |change| < threshold_pp
    A before/after difference does not show that an action caused the change.
    """
    keys = ["category"] if level == "category" else ["category", "subcategory"]
    cols = keys + ["issue", "negative_reviews", "complaint_rate"]
    b = issue_table(before_reviews, aspects, level)[cols]
    a = issue_table(after_reviews, aspects, level)[cols]
    out = b.merge(a, on=keys + ["issue"], how="outer", suffixes=("_before", "_after")).fillna(0)
    out["change_pp"] = (out["complaint_rate_after"] - out["complaint_rate_before"]) * 100
    enough = len(before_reviews) >= min_reviews and len(after_reviews) >= min_reviews

    def classify(change):
        if not enough:
            return "Insufficient Data"
        if abs(change) < threshold_pp:
            return "No Clear Change"
        return "Improved" if change < 0 else "Worsened"

    out["result"] = out["change_pp"].map(classify)
    out = out[(out["negative_reviews_before"] > 0) | (out["negative_reviews_after"] > 0)]
    return out.sort_values("change_pp").reset_index(drop=True)


def assign_period(dates, days):
    """Bucket dates into consecutive windows of `days` days starting at the earliest date.
    days=None groups by calendar month."""
    d = pd.to_datetime(pd.Series(dates))
    if days is None:
        return d.dt.to_period("M").dt.start_time.dt.date
    start = d.min()
    offset = ((d - start).dt.days // days) * days
    return (start + pd.to_timedelta(offset, unit="D")).dt.date


def trend(reviews, aspects, days=7, top_n=5):
    """Complaint rate (% of reviews) per period for the top issues."""
    if reviews.empty:
        return pd.DataFrame()
    r = reviews.copy()
    r["bucket"] = assign_period(r["review_date"].values, days).values
    totals = r.groupby("bucket")["review_id"].nunique()
    labs = aspects[aspects["sentiment"] == "Negative"].merge(r[["review_id", "bucket"]])
    if labs.empty:
        return pd.DataFrame()
    labs["issue"] = labs["category"] + " / " + labs["subcategory"]
    top = labs.groupby("issue")["review_id"].nunique().nlargest(top_n).index
    counts = (labs[labs["issue"].isin(top)].groupby(["bucket", "issue"])["review_id"]
              .nunique().unstack(fill_value=0).reindex(totals.index, fill_value=0))
    return counts.div(totals, axis=0) * 100


def action_completion_rate(actions):
    if actions.empty:
        return None
    return (actions["implementation_status"] == "Completed").mean()
