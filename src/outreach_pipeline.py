"""Cleaning, leakage-safe feature building, models and evaluation helpers."""
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 7
NUM = ["gpa", "year_num", "prior_semesters_on_list", "prior_unreachable_count",
       "prior_unreachable_rate", "last_unreachable", "prior_attempts_avg", "has_history"]
CAT = ["major_clean"]
SENS = ["first_gen_clean", "demographic_group"]
TEXT = "prior_comments"
TRAIN_SEMS, VAL_SEMS, TEST_SEMS = list(range(0, 6)), [6], [7, 8]

MAJOR_MAP = {"business": "Business", "bus.": "Business", "stem": "STEM", "education": "Education",
             "educ.": "Education", "health": "Health", "arts & humanities": "Arts & Humanities",
             "arts and humanities": "Arts & Humanities", "agriculture": "Agriculture", "ag": "Agriculture",
             "undeclared": "Undeclared", "undecided": "Undeclared"}
YEAR_MAP = {"fr": "Freshman", "freshman": "Freshman", "soph": "Sophomore", "sophomore": "Sophomore",
            "jr": "Junior", "junior": "Junior", "sr": "Senior", "senior": "Senior"}
YEAR_NUM = {"Freshman": 0, "Sophomore": 1, "Junior": 2, "Senior": 3}


# ----------------------------------------------------------------------------- cleaning
def load_and_clean(path):
    raw = pd.read_csv(path)
    log = {"raw_rows": int(len(raw)),
           "raw_major_labels": int(raw["major"].nunique()),
           "raw_year_labels": int(raw["year_in_school"].nunique()),
           "raw_first_gen_labels": int(raw["first_gen"].nunique(dropna=False)),
           "missing_gpa": int(raw["gpa"].isna().sum()),
           "missing_first_gen": int(raw["first_gen"].isna().sum())}
    df = raw.drop_duplicates(subset=["student_id", "semester"]).copy()
    log["duplicates_removed"] = int(len(raw) - len(df))
    df["major_clean"] = df["major"].str.strip().str.lower().map(MAJOR_MAP)
    df["year_clean"] = df["year_in_school"].str.strip().str.lower().map(YEAR_MAP)
    df["first_gen_clean"] = (df["first_gen"].str.strip().str.upper().str[0]
                             .map({"Y": "Yes", "N": "No"}).fillna("Unknown"))
    assert df["major_clean"].notna().all() and df["year_clean"].notna().all()
    log["clean_major_labels"] = int(df["major_clean"].nunique())
    log["clean_year_labels"] = int(df["year_clean"].nunique())
    log["clean_rows"] = int(len(df))
    df["year_num"] = df["year_clean"].map(YEAR_NUM)
    df["y"] = (df["refused_or_unreached"] == "Yes").astype(int)
    return df.sort_values(["student_id", "sem_idx"]).reset_index(drop=True), log


# ----------------------------------------------------------------------------- features
def build_features(df, n_comments=3):
    """History features use ONLY earlier semesters of the same student (no leakage)."""
    df = df.copy()
    g = df.groupby("student_id")
    prior = g.cumcount()
    df["prior_semesters_on_list"] = prior
    df["has_history"] = (prior > 0).astype(int)
    df["prior_unreachable_count"] = g["y"].cumsum() - df["y"]
    df["prior_unreachable_rate"] = (df["prior_unreachable_count"] / prior.where(prior > 0)).fillna(0)
    df["last_unreachable"] = g["y"].shift(1).fillna(0)
    att = g["attempts"].cumsum() - df["attempts"]
    df["prior_attempts_avg"] = (att / prior.where(prior > 0)).fillna(0)
    comments = []
    for _, sub in g:
        c = sub["comment"].tolist()
        comments += [" . ".join(c[max(0, i - n_comments):i]) for i in range(len(c))]
    df["prior_comments"] = comments
    return df


def temporal_split(df):
    return (df[df.sem_idx.isin(TRAIN_SEMS)].copy(), df[df.sem_idx.isin(VAL_SEMS)].copy(),
            df[df.sem_idx.isin(TEST_SEMS)].copy())


# ----------------------------------------------------------------------------- models
def preprocessor(use_text=True, use_sens=False, dense=False, svd_k=25, text_col=TEXT):
    parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), CAT)]
    if use_sens:
        parts.append(("sens", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), SENS))
    if use_text:
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=400, stop_words="english")
        step = tf if not dense else Pipeline([("tfidf", tf), ("svd", TruncatedSVD(svd_k, random_state=0))])
        parts.append(("text", step, text_col))
    return ColumnTransformer(parts)


def logistic(C=1.0, **kw):
    return Pipeline([("prep", preprocessor(dense=False, **kw)),
                     ("clf", LogisticRegression(C=C, max_iter=3000))])


def boosting(depth=4, lr=0.06, **kw):
    return Pipeline([("prep", preprocessor(dense=True, **kw)),
                     ("clf", HistGradientBoostingClassifier(max_depth=depth, learning_rate=lr, max_iter=200,
                                                            l2_regularization=1.0, random_state=SEED))])


def ap(y, s):
    return float(average_precision_score(y, s))


def tune(builder, grid, tr, va, feats):
    best = (-1, None, None)
    for params in grid:
        m = builder(**params).fit(tr[feats], tr["y"])
        score = ap(va["y"], m.predict_proba(va[feats])[:, 1])
        if score > best[0]:
            best = (score, params, m)
    return best


# ----------------------------------------------------------------------------- evaluation
def best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.nanargmax(f1))])


def threshold_metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"threshold": float(thr), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": float(prec), "recall": float(rec),
            "f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
            "flagged_share": float(pred.mean())}


def recall_at_top(y, s, share=0.20):
    order = np.argsort(-s, kind="stable")
    k = int(round(share * len(y)))
    return float(np.asarray(y)[order][:k].sum() / max(np.sum(y), 1))


def bootstrap(y, s, thr, n=500, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    out = {"ap": [], "auc": [], "f1": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        out["ap"].append(average_precision_score(y[i], s[i]))
        out["auc"].append(roc_auc_score(y[i], s[i]))
        out["f1"].append(threshold_metrics(y[i], s[i], thr)["f1"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def summarize(name, y_val, s_val, y_test, s_test, probabilistic=True, ci=True):
    thr = best_f1_threshold(y_val, s_val)
    m = {"model": name, "ap": ap(y_test, s_test), "auc": float(roc_auc_score(y_test, s_test)),
         "recall_at_top20": recall_at_top(y_test, s_test), "val_ap": ap(y_val, s_val)}
    m.update(threshold_metrics(y_test, s_test, thr))
    if probabilistic:
        m["brier"] = float(brier_score_loss(y_test, s_test))
    if ci:
        m["ci"] = bootstrap(y_test, s_test, thr)
    return m


def fairness_table(df_test, scores, thr, col):
    rows = []
    for level, sub in df_test.assign(score=scores).groupby(col):
        y, pred = sub["y"].values, (sub["score"].values >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        rows.append({"attribute": col, "group": level, "n": len(sub), "base_rate": float(y.mean()),
                     "flagged_rate": float(pred.mean()),
                     "recall_tpr": tp / max(tp + fn, 1), "false_positive_rate": fp / max(fp + tn, 1),
                     "precision": tp / max(tp + fp, 1)})
    return pd.DataFrame(rows)
