"""Cleaning, weekly feature building, models and evaluation helpers for the priority-queue project."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 7
SEM_ORDER = ["Winter 2026", "Spring 2026", "Fall 2026"]
TRAIN_SEMS, VAL_SEM, TEST_SEM = ["Winter 2026"], "Spring 2026", "Fall 2026"
WEEKS = list(range(0, 9))             # k = number of weeks of semester data available (0 = pre-semester)
CAPACITY_PER_WEEK = 100               # extra priority calls the team can add each week (about 5% of the list)

MAJOR_MAP = {"business": "Business", "bus.": "Business", "stem": "STEM", "education": "Education",
             "educ.": "Education", "health": "Health", "arts & humanities": "Arts & Humanities",
             "arts and humanities": "Arts & Humanities", "agriculture": "Agriculture", "ag": "Agriculture",
             "undeclared": "Undeclared", "undecided": "Undeclared"}
YEAR_MAP = {"fr": "Freshman", "freshman": "Freshman", "soph": "Sophomore", "sophomore": "Sophomore",
            "jr": "Junior", "junior": "Junior", "sr": "Senior", "senior": "Senior"}
YEAR_NUM = {"Freshman": 0, "Sophomore": 1, "Junior": 2, "Senior": 3}
STATIC_NUM = ["prior_gpa", "has_prior_gpa", "credits_start", "year_num", "tier_num",
              "prior_unreached_count", "prior_referrals", "prior_attempts_avg"]
CREDIT_NUM = ["credits_now", "credits_dropped"]
CANVAS_NUM = ["canvas_mean", "canvas_last", "canvas_trend"]
GPA_NUM = ["gpa_now", "gpa_change"]
CAT = ["major_clean"]


# ----------------------------------------------------------------------------- cleaning
def load_and_clean(students_path, weekly_path, calls_path):
    raw = pd.read_csv(students_path)
    log = {"raw_rows": int(len(raw)), "raw_major_labels": int(raw["major"].nunique()),
           "raw_year_labels": int(raw["year_in_school"].nunique()),
           "raw_first_gen_labels": int(raw["first_gen"].nunique(dropna=False)),
           "missing_prior_gpa": int(raw["prior_gpa"].isna().sum())}
    df = raw.drop_duplicates(subset=["student_id", "semester"]).copy()
    log["duplicates_removed"] = int(len(raw) - len(df))
    df["major_clean"] = df["major"].str.strip().str.lower().map(MAJOR_MAP)
    df["year_clean"] = df["year_in_school"].str.strip().str.lower().map(YEAR_MAP)
    df["first_gen_clean"] = (df["first_gen"].fillna("").str.strip().str.upper().str[:1]
                             .map({"Y": "Yes", "N": "No"}).fillna("Unknown"))
    assert df["major_clean"].notna().all() and df["year_clean"].notna().all()
    log["clean_major_labels"], log["clean_year_labels"] = int(df["major_clean"].nunique()), int(df["year_clean"].nunique())
    df["year_num"] = df["year_clean"].map(YEAR_NUM)
    df["tier_num"] = df["tier"].str.extract(r"Tier (\d)").astype(int)
    df["has_prior_gpa"] = df["prior_gpa"].notna().astype(int)
    log["not_enrolled_removed"] = int((df["enrolled"] == 0).sum())
    log["enrolled_rows"] = int((df["enrolled"] == 1).sum())
    df = df[df["enrolled"] == 1].copy()
    df["y"] = df["below_2"].astype(int)
    df["early"] = (df["contact_group"] == "early").astype(int)
    df = df.sort_values(["semester", "student_id"]).reset_index(drop=True)
    weekly = pd.read_csv(weekly_path)
    calls = pd.read_csv(calls_path)
    return df, weekly, calls, log


# ----------------------------------------------------------------------------- weekly features
def weekly_matrices(df, weekly):
    """Wide arrays [n_students, 13] aligned to the rows of df (so features for week k never see week k+1)."""
    key = df[["student_id", "semester"]].copy()
    key["row"] = np.arange(len(key))
    w = weekly.merge(key, on=["student_id", "semester"], how="inner")
    shape = (len(df), 13)
    mats = {}
    for col in ["gpa_to_date", "canvas_logins", "credits"]:
        m = np.full(shape, np.nan)
        m[w["row"].values, w["week"].values - 1] = w[col].values
        mats[col] = m
    return mats


def features_at_week(df, mats, k):
    """Features known after k weeks of the semester. k=0 is the pre-semester score (history/tiers only)."""
    X = df[STATIC_NUM + CAT].copy()
    if k >= 1:
        can = mats["canvas_logins"][:, :k]
        X["canvas_mean"] = np.nanmean(can, axis=1)
        last = pd.DataFrame(can).ffill(axis=1).iloc[:, -1].values
        X["canvas_last"] = last
        if k >= 3:
            X["canvas_trend"] = np.nanmean(can[:, -2:], axis=1) - np.nanmean(can[:, :2], axis=1)
        else:
            X["canvas_trend"] = 0.0
        cr = mats["credits"][:, k - 1]
        X["credits_now"], X["credits_dropped"] = cr, df["credits_start"].values - cr
    if k >= 2:
        g = pd.DataFrame(mats["gpa_to_date"][:, :k]).ffill(axis=1).iloc[:, -1].values
        X["gpa_now"] = g
        X["gpa_change"] = g - df["prior_gpa"].values
    return X


def numeric_cols(k):
    cols = list(STATIC_NUM)
    if k >= 1:
        cols += CANVAS_NUM + CREDIT_NUM
    if k >= 2:
        cols += GPA_NUM
    return cols


def _pre(num_cols):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])


def logistic(num_cols, C=0.3):
    return Pipeline([("pre", _pre(num_cols)), ("m", LogisticRegression(C=C, max_iter=2000))])


def boosting(num_cols, depth=3, lr=0.05, iters=150):
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num_cols),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("m", HistGradientBoostingClassifier(
        max_depth=depth, learning_rate=lr, max_iter=iters, l2_regularization=1.0, random_state=SEED))])


# ----------------------------------------------------------------------------- evaluation helpers
def ap_auc(y, s):
    return float(average_precision_score(y, s)), float(roc_auc_score(y, s))


def bootstrap_ap(y, s, n=300, seed=SEED):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        vals.append(average_precision_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def recall_precision_top(y, s, frac):
    y, s = np.asarray(y), np.asarray(s)
    m = max(1, int(round(frac * len(y))))
    idx = np.argsort(-s, kind="stable")[:m]
    return float(y[idx].sum() / y.sum()), float(y[idx].mean())


def queue_coverage(scores_by_week, y, capacity=CAPACITY_PER_WEEK, weeks=8):
    """Weekly priority queue. Scores made after week k choose who gets the priority calls in week k+1.
    Returns cumulative share of struggling students already in the queue and queue precision, per call week."""
    n = len(y)
    flagged = np.zeros(n, bool)
    cov, prec, size = [], [], []
    for call_week in range(1, weeks + 1):
        s = np.where(flagged, -np.inf, scores_by_week[call_week - 1])
        idx = np.argsort(-s, kind="stable")[:capacity]
        flagged[idx] = True
        cov.append(float(y[flagged].sum() / y.sum()))
        prec.append(float(y[flagged].mean()))
        size.append(int(flagged.sum()))
    return np.array(cov), np.array(prec), np.array(size), flagged
