"""Run the whole project: clean -> features -> train -> evaluate -> figures + results files."""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
sys.path.insert(0, os.path.dirname(__file__))
import outreach_pipeline as op
import plots

ROOT = os.path.join(os.path.dirname(__file__), "..")
P = lambda *a: os.path.join(ROOT, *a)

df, clean_log = op.load_and_clean(P("data", "synthetic_outreach_raw.csv"))
df = op.build_features(df)
tr, va, te = op.temporal_split(df)
FEATS = op.NUM + op.CAT + [op.TEXT]
FEATS_S = FEATS + op.SENS
print("rows train/val/test:", len(tr), len(va), len(te))

models, scores = {}, {}

# 1) baselines
scores["No-skill baseline (flag everyone)"] = (np.zeros(len(va)), np.zeros(len(te)))
scores["Rule: unreachable last time"] = (va["last_unreachable"].values, te["last_unreachable"].values)

# 2) tuned learned models
s_lr, p_lr, m_lr = op.tune(lambda C: op.logistic(C=C, use_text=False), [{"C": c} for c in [0.03, 0.1, 0.3, 1, 3]], tr, va, FEATS)
models["Logistic regression (history + profile)"] = (m_lr, FEATS, p_lr)
s_lt, p_lt, m_lt = op.tune(lambda C: op.logistic(C=C, use_text=True), [{"C": c} for c in [0.03, 0.1, 0.3, 1, 3]], tr, va, FEATS)
models["Logistic regression + past comments"] = (m_lt, FEATS, p_lt)
grid = [{"depth": d, "lr": l} for d in (3, 5) for l in (0.05, 0.1)]
s_gb, p_gb, m_gb = op.tune(lambda depth, lr: op.boosting(depth=depth, lr=lr, use_text=True), grid, tr, va, FEATS)
models["Gradient boosting + past comments"] = (m_gb, FEATS, p_gb)
s_gs, p_gs, m_gs = op.tune(lambda depth, lr: op.boosting(depth=depth, lr=lr, use_text=False), grid, tr, va, FEATS)
models["Gradient boosting (history + profile)"] = (m_gs, FEATS, p_gs)
for name, (m, f, _) in models.items():
    scores[name] = (m.predict_proba(va[f])[:, 1], m.predict_proba(te[f])[:, 1])

rows = []
for name, (sv, st) in scores.items():
    probabilistic = name in models
    rows.append(op.summarize(name, va["y"].values, sv, te["y"].values, st, probabilistic=probabilistic))
learned = [r for r in rows if r["model"] in models]
best = max(learned, key=lambda r: r["val_ap"])          # choose on VALIDATION, report on TEST
best_name = best["model"]
print("best model (by validation AP):", best_name)
sv_best, st_best = scores[best_name]
thr = best["threshold"]

# 3) extra analyses on the chosen model
cold = te["has_history"].values == 0
subsets = {"all test rows": np.ones(len(te), bool), "students with history": ~cold, "new students (no history)": cold}
cold_start = {k: {"n": int(m.sum()), "ap": op.ap(te["y"].values[m], st_best[m]),
                  "base_rate": float(te["y"].values[m].mean())} for k, m in subsets.items()}

# leakage demonstration + ablations (all logistic, same C as the comments model)
C = p_lt["C"]
def fit_eval(pipe, feats, tr_=tr, te_=te):
    pipe.fit(tr_[feats], tr_["y"]); return op.ap(te_["y"], pipe.predict_proba(te_[feats])[:, 1])
tr_l, te_l = tr.assign(leaky_comment=tr["comment"]), te.assign(leaky_comment=te["comment"])
leaky = op.Pipeline([("prep", op.preprocessor(dense=False, text_col="leaky_comment")),
                     ("clf", op.LogisticRegression(C=C, max_iter=3000))])
ablation = [
    ("History + profile only", op.ap(te["y"], scores["Logistic regression (history + profile)"][1]), "usable"),
    ("+ past comments", op.ap(te["y"], scores["Logistic regression + past comments"][1]), "usable"),
    ("+ first-gen and group", fit_eval(op.logistic(C=C, use_text=True, use_sens=True), FEATS_S), "usable"),
    ("LEAKY: current comment (not allowed)", fit_eval(leaky, FEATS + ["leaky_comment"], tr_l, te_l), "leak"),
]

# permutation importance on chosen model
pi = permutation_importance(models[best_name][0], te[FEATS], te["y"], scoring="average_precision",
                            n_repeats=5, random_state=0, n_jobs=1)
nice = {"gpa": "GPA", "year_num": "Year in school", "prior_semesters_on_list": "Semesters on list",
        "prior_unreachable_count": "Past unreachable count", "prior_unreachable_rate": "Past unreachable rate",
        "last_unreachable": "Unreachable last time", "prior_attempts_avg": "Past call attempts",
        "has_history": "Has history", "major_clean": "Major", "prior_comments": "Past comments"}
imp = pd.DataFrame({"feature": [nice[c] for c in FEATS], "importance": pi.importances_mean}).sort_values(
    "importance", ascending=False)

# top comment phrases from the logistic model with text
prep = m_lt.named_steps["prep"]
names = prep.get_feature_names_out()
coef = pd.Series(m_lt.named_steps["clf"].coef_[0], index=names)
words = coef[[n.startswith("text__") for n in names]]
words.index = [i.replace("text__", "") for i in words.index]
def top_phrases(w, k=6):
    cand = sorted(w.items(), key=lambda t: (-abs(t[1]), -len(t[0])))[:30]
    kept = []
    for ph, val in cand:
        if any(ph in q or q in ph for q, _ in kept):
            continue
        kept.append((ph, val))
        if len(kept) == k:
            break
    return pd.Series(dict(kept))
words_pos = top_phrases(words[words > 0]).sort_values(ascending=False)
words_neg = top_phrases(words[words < 0]).sort_values()

# fairness audit (main model has NO first-gen / group features)
te_f = te.copy()
fair = [op.fairness_table(te_f, st_best, thr, "first_gen_clean"), op.fairness_table(te_f, st_best, thr, "demographic_group")]
fair[0] = fair[0][fair[0]["group"] != "Unknown"]
fair_all = pd.concat(fair)
gaps = {}
for t in fair:
    attr = t["attribute"].iloc[0]
    gaps[attr] = {"recall_gap": float(t["recall_tpr"].max() - t["recall_tpr"].min()),
                  "false_positive_gap": float(t["false_positive_rate"].max() - t["false_positive_rate"].min()),
                  "flagged_rate_gap": float(t["flagged_rate"].max() - t["flagged_rate"].min())}

# bootstrap interval for the first-gen recall gap (is the gap distinguishable from noise?)
rng = np.random.default_rng(1)
tt = te_f.assign(score=st_best)
tt = tt[tt.first_gen_clean.isin(["Yes", "No"])]
gap_boot = []
for _ in range(1000):
    b = tt.sample(len(tt), replace=True, random_state=int(rng.integers(1e9)))
    rec = b[b.y == 1].groupby("first_gen_clean")["score"].apply(lambda x: (x >= thr).mean())
    gap_boot.append(rec["Yes"] - rec["No"])
gaps["first_gen_clean"]["recall_gap_signed_yes_minus_no"] = float(
    tt[(tt.y == 1) & (tt.first_gen_clean == "Yes")]["score"].ge(thr).mean()
    - tt[(tt.y == 1) & (tt.first_gen_clean == "No")]["score"].ge(thr).mean())
gaps["first_gen_clean"]["recall_gap_ci95"] = [float(np.percentile(gap_boot, 2.5)), float(np.percentile(gap_boot, 97.5))]

# 4) figures
F = lambda n: P("figures", n)
plots.data_overview(df, F("fig01_data_overview.png"))
plots.model_comparison(rows, float(te["y"].mean()), F("fig02_model_comparison.png"), best_name)
top3 = sorted(learned, key=lambda r: -r["val_ap"])[:3]
plots.pr_curves([(r["model"], te["y"].values, scores[r["model"]][1]) for r in top3], float(te["y"].mean()), F("fig03_precision_recall.png"))
plots.confusion(best, F("fig04_confusion_matrix.png"))
plots.calibration(te["y"].values, st_best, F("fig05_calibration.png"))
plots.gains(te["y"].values, st_best, F("fig06_priority_gains.png"))
plots.importance(imp.head(8), words_pos, words_neg, F("fig07_importance.png"))
plots.fairness(fair, F("fig08_fairness_audit.png"))
plots.ablation(ablation, F("fig09_ablation_and_leakage.png"))

# 5) results files
os.makedirs(P("results"), exist_ok=True)
pd.DataFrame([{k: v for k, v in r.items() if k != "ci"} | {"ap_ci_low": r["ci"]["ap"][0], "ap_ci_high": r["ci"]["ap"][1]}
              for r in rows]).to_csv(P("results", "model_comparison.csv"), index=False)
fair_all.to_csv(P("results", "fairness_audit.csv"), index=False)
imp.to_csv(P("results", "permutation_importance.csv"), index=False)
pd.concat([words_pos.rename("weight").to_frame().assign(direction="unreachable"),
           words_neg.rename("weight").to_frame().assign(direction="reachable")]).to_csv(P("results", "top_comment_phrases.csv"))
metrics = {"data": {"raw_rows": clean_log["raw_rows"], "clean_rows": len(df), "students": int(df.student_id.nunique()),
                    "semesters": int(df.sem_idx.nunique()), "unreachable_rate": float(df["y"].mean()),
                    "train_rows": len(tr), "val_rows": len(va), "test_rows": len(te),
                    "train_rate": float(tr.y.mean()), "val_rate": float(va.y.mean()), "test_rate": float(te.y.mean())},
           "cleaning": clean_log, "best_model": best_name, "best_params": models[best_name][2],
           "models": rows, "cold_start": cold_start, "ablation": [{"name": n, "ap": v, "kind": k} for n, v, k in ablation],
           "fairness_gaps": gaps, "importance": imp.head(8).to_dict("records"),
           "top_phrases": {"unreachable": words_pos.round(3).to_dict(), "reachable": words_neg.round(3).to_dict()}}
json.dump(metrics, open(P("results", "metrics.json"), "w"), indent=2)
print(json.dumps({k: metrics[k] for k in ["best_model", "best_params"]}, indent=1))
for r in rows:
    print(f'{r["model"]:42s} AP={r["ap"]:.3f} AUC={r["auc"]:.3f} P={r["precision"]:.2f} R={r["recall"]:.2f} F1={r["f1"]:.2f} top20={r["recall_at_top20"]:.2f}')
print("cold:", cold_start); print("ablation:", ablation); print("gaps:", gaps)
