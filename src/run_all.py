"""Run the whole project: clean -> analysis (early vs late contact) -> weekly risk model -> queue simulation
-> fairness and leakage checks -> figures + results files.  All data is synthetic."""
import json, os, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss
sys.path.insert(0, os.path.dirname(__file__))
import priority_pipeline as pp
import plots
warnings.filterwarnings("ignore")

ROOT = os.path.join(os.path.dirname(__file__), "..")
P = lambda *a: os.path.join(ROOT, *a)
os.makedirs(P("figures"), exist_ok=True); os.makedirs(P("results"), exist_ok=True)

df, weekly, calls, clean_log = pp.load_and_clean(P("data", "synthetic_students.csv"),
                                                 P("data", "synthetic_weekly.csv"), P("data", "synthetic_calls.csv"))
mats = pp.weekly_matrices(df, weekly)
R = {"cleaning": clean_log}
tr_mask = df.semester.isin(pp.TRAIN_SEMS).values
va_mask = (df.semester == pp.VAL_SEM).values
te_mask = (df.semester == pp.TEST_SEM).values
trva_mask = tr_mask | va_mask
y = df["y"].values
R["data"] = {"rows": int(len(df)), "students": int(df.student_id.nunique()),
             "fail_rate": float(y.mean()), "fail_rate_by_semester": df.groupby("semester")["y"].mean().round(3).to_dict(),
             "n_train": int(tr_mask.sum()), "n_val": int(va_mask.sum()), "n_test": int(te_mask.sum()),
             "test_fail_rate": float(y[te_mask].mean())}
print("clean:", clean_log, "\ndata:", R["data"])

# ============================================================ PART A: does early contact go with better results?
A = {}
grp = df.groupby("contact_group").agg(n=("y", "size"), fail_rate=("y", "mean"), mean_gpa=("final_gpa_w13", "mean"),
                                      sd_gpa=("final_gpa_w13", "std")).reindex(["early", "late", "never"])
A["groups"] = grp.round(4).reset_index().to_dict("records")
ct = pd.crosstab(df.contact_group, df.y).reindex(["early", "late", "never"])
chi2, pval, dof, _ = stats.chi2_contingency(ct)
A["chi2"] = {"chi2": float(chi2), "dof": int(dof), "p": float(pval),
             "cramers_v": float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))}
g = {k: df.loc[df.contact_group == k, "final_gpa_w13"].values for k in ["early", "late", "never"]}
f, pf = stats.f_oneway(g["early"], g["late"], g["never"])
t, pt = stats.ttest_ind(g["early"], g["late"], equal_var=False)
sp = np.sqrt((g["early"].var(ddof=1) + g["late"].var(ddof=1)) / 2)
A["anova"] = {"F": float(f), "p": float(pf)}
A["ttest_early_vs_late"] = {"t": float(t), "p": float(pt), "diff": float(g["early"].mean() - g["late"].mean()),
                            "cohens_d": float((g["early"].mean() - g["late"].mean()) / sp)}
# raw vs adjusted: what survives once we compare students who looked alike at week 3?
d3 = df.copy()
d3["prior_gpa_f"] = d3.prior_gpa.fillna(d3.prior_gpa.median())
d3["canvas_w1_3"] = np.nanmean(mats["canvas_logins"][:, :3], axis=1)
d3["late"] = (d3.contact_group == "late").astype(int)
d3["never"] = (d3.contact_group == "never").astype(int)
covs = ["prior_gpa_f", "has_prior_gpa", "credits_start", "tier_num", "year_num", "canvas_w1_3"]
Xraw = sm.add_constant(d3[["late", "never"]].astype(float))
Xadj = sm.add_constant(d3[["late", "never"] + covs].astype(float).fillna(d3[covs].median()))
lo_raw = sm.Logit(d3.y, Xraw).fit(disp=0)
lo_adj = sm.Logit(d3.y, Xadj).fit(disp=0)
ols_adj = sm.OLS(d3.final_gpa_w13, Xadj).fit()
ols_raw = sm.OLS(d3.final_gpa_w13, Xraw).fit()
ci = lambda m, v: [float(x) for x in np.exp(m.conf_int().loc[v])]
A["logit"] = {v: {"raw_or": float(np.exp(lo_raw.params[v])), "raw_ci": ci(lo_raw, v),
                  "adj_or": float(np.exp(lo_adj.params[v])), "adj_ci": ci(lo_adj, v), "adj_p": float(lo_adj.pvalues[v])}
              for v in ["late", "never"]}
A["ols"] = {v: {"raw_coef": float(ols_raw.params[v]), "adj_coef": float(ols_adj.params[v]),
                "adj_ci": [float(x) for x in ols_adj.conf_int().loc[v]], "adj_p": float(ols_adj.pvalues[v])}
            for v in ["late", "never"]}
A["ols"]["adj_r2"] = float(ols_adj.rsquared)
# when are strugglers first reached under the current process?
st = df[df.y == 1]
A["strugglers_first_contact"] = {"median_week": float(st.first_contact_week.median()),
                                 "share_by_week3": float((st.first_contact_week <= 3).mean()),
                                 "share_by_week6": float((st.first_contact_week <= 6).mean()),
                                 "share_after_week6": float((st.first_contact_week > 6).mean()),
                                 "share_never": float(st.first_contact_week.isna().mean())}
# call timing
cl = calls[calls.channel == "call"].copy()
cl["block"] = pd.cut(cl.hour, [8, 11, 16, 20], labels=["Morning 9-11", "Afternoon 12-16", "Evening 17-20"])
tb = cl.groupby("block", observed=True).reached.agg(["size", "mean"])
c2, p2, _, _ = stats.chi2_contingency(pd.crosstab(cl.block, cl.reached))
A["call_timing"] = {"by_block": tb.round(4).reset_index().to_dict("records"), "chi2": float(c2), "p": float(p2),
                    "n_calls": int(len(cl))}
heat = cl.groupby(["weekday", "hour"]).reached.mean().unstack()
R["part_a"] = A
print("PART A", json.dumps(A, indent=1)[:2500])

# ============================================================ PART B: weekly risk model
Xk = {k: pp.features_at_week(df, mats, k) for k in pp.WEEKS}
cand = [("Logistic C=0.1", lambda nc: pp.logistic(nc, 0.1)), ("Logistic C=0.3", lambda nc: pp.logistic(nc, 0.3)),
        ("Logistic C=1", lambda nc: pp.logistic(nc, 1.0)),
        ("Boosting d2", lambda nc: pp.boosting(nc, depth=2, lr=0.05, iters=120)),
        ("Boosting d3", lambda nc: pp.boosting(nc, depth=3, lr=0.05, iters=150))]
val_rows = []
for name, mk in cand:
    aps = []
    for k in range(1, 9):
        nc = pp.numeric_cols(k)
        m = mk(nc).fit(Xk[k][nc + pp.CAT][tr_mask], y[tr_mask])
        aps.append(pp.ap_auc(y[va_mask], m.predict_proba(Xk[k][nc + pp.CAT][va_mask])[:, 1])[0])
    val_rows.append({"model": name, "mean_val_ap_weeks_1_8": float(np.mean(aps))})
val_df = pd.DataFrame(val_rows).sort_values("mean_val_ap_weeks_1_8", ascending=False)
best_name = val_df.iloc[0]["model"]
mk_best = dict(cand)[best_name]
print(val_df.round(4).to_string(index=False), "\nchosen:", best_name)
R["model_selection"] = {"validation": val_df.round(4).to_dict("records"), "chosen": best_name,
                        "train": "Winter 2026", "validation": "Spring 2026", "test": "Fall 2026"}

# refit on Winter + Spring, score Fall at every week
models, scores = {}, {}
yt = y[te_mask]
for k in pp.WEEKS:
    nc = pp.numeric_cols(k)
    models[k] = mk_best(nc).fit(Xk[k][nc + pp.CAT][trva_mask], y[trva_mask])
    scores[k] = models[k].predict_proba(Xk[k][nc + pp.CAT][te_mask])[:, 1]
te_df = df[te_mask].reset_index(drop=True)
prior_med = df.loc[trva_mask, "prior_gpa"].median()
rule_gpa, rule_tier = {}, {}
for k in pp.WEEKS:
    base = (Xk[k]["gpa_now"] if k >= 2 else df["prior_gpa"].fillna(prior_med))
    rule_gpa[k] = (-base[te_mask].fillna(prior_med)).values
    rule_tier[k] = df.loc[te_mask, "tier_num"].values + 1e-3 * rule_gpa[0]  # tier first, GPA breaks ties
rows = []
for k in pp.WEEKS:
    ap, auc = pp.ap_auc(yt, scores[k])
    lo_, hi_ = pp.bootstrap_ap(yt, scores[k])
    r20, p20 = pp.recall_precision_top(yt, scores[k], 0.20)
    rows.append({"week": k, "model_ap": ap, "model_auc": auc, "ap_lo": lo_, "ap_hi": hi_,
                 "recall_top20": r20, "precision_top20": p20,
                 "gpa_rule_ap": pp.ap_auc(yt, rule_gpa[k])[0], "tier_rule_ap": pp.ap_auc(yt, rule_tier[k])[0],
                 "no_skill_ap": float(yt.mean())})
wk = pd.DataFrame(rows)
wk.round(4).to_csv(P("results", "weekly_accuracy.csv"), index=False)
R["weekly_accuracy"] = wk.round(4).to_dict("records")
print(wk.round(3).to_string(index=False))

# ---- queue simulation on Fall
cap = pp.CAPACITY_PER_WEEK
cov_m, prec_m, size_m, flag_m = pp.queue_coverage([scores[k] for k in range(0, 8)], yt, cap)
cov_g, prec_g, _, _ = pp.queue_coverage([rule_gpa[k] for k in range(0, 8)], yt, cap)
cov_t, prec_t, _, _ = pp.queue_coverage([rule_tier[0]] * 8, yt, cap)
rs = np.random.default_rng(pp.SEED)
cov_r = np.mean([pp.queue_coverage([rs.random(len(yt)) for _ in range(8)], yt, cap)[0] for _ in range(200)], axis=0)
fc = te_df.first_contact_week.values
cov_cur = np.array([float(((fc[yt == 1] <= w)).mean()) for w in range(1, 9)])
Q = {"capacity_per_week": cap, "n_students": int(len(yt)), "n_struggling": int(yt.sum()),
     "model_coverage": cov_m.round(4).tolist(), "model_precision": prec_m.round(4).tolist(),
     "queue_size": size_m.tolist(), "gpa_rule_coverage": cov_g.round(4).tolist(),
     "tier_rule_coverage": cov_t.round(4).tolist(), "random_coverage": cov_r.round(4).tolist(),
     "current_process_reached": cov_cur.round(4).tolist()}
R["queue"] = Q
pd.DataFrame({"week": range(1, 9), "queue_size": size_m, "model": cov_m, "gpa_rule": cov_g, "tier_only": cov_t,
              "random_order": cov_r, "current_process_reached": cov_cur}).round(4).to_csv(P("results", "queue_coverage.csv"), index=False)
print("QUEUE", {k: (v if not isinstance(v, list) else v[:6]) for k, v in Q.items()})

# ---- threshold table at week 3 + calibration
K = 3
thr = []
for t_ in [0.3, 0.4, 0.5, 0.6]:
    fl = scores[K] >= t_
    thr.append({"threshold": t_, "flagged_share": float(fl.mean()), "precision": float(yt[fl].mean()) if fl.any() else 0.0,
                "recall": float(yt[fl].sum() / yt.sum())})
R["thresholds_week3"] = thr
R["brier_week3"] = float(brier_score_loss(yt, scores[K]))

# ---- ablation at week 3 and leakage check
Xte3 = Xk[K][te_mask]
groups = {"Pre-semester only (history + tier)": pp.STATIC_NUM,
          "+ credits": pp.STATIC_NUM + pp.CREDIT_NUM,
          "+ Canvas activity": pp.STATIC_NUM + pp.CREDIT_NUM + pp.CANVAS_NUM,
          "+ weekly GPA (all week-3 signals)": pp.numeric_cols(3)}
abl = []
for name, nc in groups.items():
    m = mk_best(nc).fit(Xk[K][nc + pp.CAT][trva_mask], y[trva_mask])
    abl.append({"features": name, "ap": pp.ap_auc(yt, m.predict_proba(Xte3[nc + pp.CAT])[:, 1])[0]})
leak = Xk[K].copy()
leak["gpa_w13"] = mats["gpa_to_date"][:, 12]
leak["canvas_all"] = np.nanmean(mats["canvas_logins"], axis=1)
nc_leak = pp.numeric_cols(K) + ["gpa_w13", "canvas_all"]
m_leak = mk_best(nc_leak).fit(leak[nc_leak + pp.CAT][trva_mask], y[trva_mask])
leak_ap = pp.ap_auc(yt, m_leak.predict_proba(leak[nc_leak + pp.CAT][te_mask])[:, 1])[0]
abl.append({"features": "LEAKY: uses week-13 GPA (not allowed)", "ap": leak_ap})
R["ablation_week3"] = abl
print("ABLATION", abl)

# ---- permutation importance (week 3)
nc3 = pp.numeric_cols(3)
pi = permutation_importance(models[3], Xte3[nc3 + pp.CAT], yt, scoring="average_precision", n_repeats=15, random_state=pp.SEED)
imp = pd.DataFrame({"feature": nc3 + pp.CAT, "ap_drop": pi.importances_mean, "sd": pi.importances_std}).sort_values("ap_drop", ascending=False)
imp.round(4).to_csv(P("results", "permutation_importance_week3.csv"), index=False)
R["importance_week3"] = imp.head(8).round(4).to_dict("records")

# ---- fairness audit (cumulative queue after 4 call weeks, built from weeks 0-3 scores)
cov4, _, _, flag4 = pp.queue_coverage([scores[k] for k in range(0, 4)], yt, cap, weeks=4)
audit = []
for col in ["first_gen_clean", "demographic_group"]:
    for lvl, sub in te_df.groupby(col):
        idx = sub.index.values
        yy, ff = yt[idx], flag4[idx]
        audit.append({"attribute": col, "group": lvl, "n": int(len(idx)), "flagged_rate": float(ff.mean()),
                      "recall": float(ff[yy == 1].mean()) if (yy == 1).any() else None,
                      "false_alarm_rate": float(ff[yy == 0].mean())})
aud = pd.DataFrame(audit)
aud.round(4).to_csv(P("results", "fairness_audit.csv"), index=False)
R["fairness"] = audit
rng = np.random.default_rng(pp.SEED)
fgm = te_df.first_gen_clean.values
gaps = []
for _ in range(500):
    i = rng.integers(0, len(yt), len(yt))
    yy, ff, gg = yt[i], flag4[i], fgm[i]
    a_, b_ = (yy == 1) & (gg == "Yes"), (yy == 1) & (gg == "No")
    if a_.sum() and b_.sum():
        gaps.append(ff[a_].mean() - ff[b_].mean())
base_gap = flag4[(yt == 1) & (fgm == "Yes")].mean() - flag4[(yt == 1) & (fgm == "No")].mean()
R["fairness_gap_first_gen"] = {"gap": float(base_gap), "ci": [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]}
fa = aud[aud.attribute == "demographic_group"]
R["fairness_max_false_alarm_gap"] = float(fa.false_alarm_rate.max() - fa.false_alarm_rate.min())

# ---- cold start
new = (te_df.tier_num == 0).values
R["cold_start_week3"] = {"new_students_ap": pp.ap_auc(yt[new], scores[3][new])[0], "n_new": int(new.sum()),
                         "with_history_ap": pp.ap_auc(yt[~new], scores[3][~new])[0], "n_hist": int((~new).sum())}
# first-gen / group never enter the model; show it does not need them
R["model_features_week3"] = nc3 + pp.CAT

# ============================================================ figures
D = dict(df=df, weekly=weekly, mats=mats, heat=heat, wk=wk, Q=Q, thr=thr, abl=abl, imp=imp, aud=aud, A=A, R=R,
         yt=yt, s3=scores[3], te_df=te_df)
plots.make_all(D, P("figures"))
json.dump(R, open(P("results", "metrics.json"), "w"), indent=1, default=float)
pd.DataFrame(A["groups"]).to_csv(P("results", "contact_timing_groups.csv"), index=False)
print("done")
