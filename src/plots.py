"""Figure helpers. Palette: blue / orange / aqua (validated categorical slots 1-3) + neutral grays."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LIGHT, INK, INK2, GRID = "#9a9a9a", "#d9d9d9", "#191919", "#666666", "#e6e6e6"
NOTE = "Synthetic data: illustration of the method, not real student results"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": LIGHT,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 100,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def _save(fig, path):
    fig.text(0.01, 0.005, NOTE, fontsize=7.5, color=INK2, ha="left", va="bottom")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def data_overview(D, path):
    df = D["df"]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7))
    bins = np.linspace(0, 4, 33)
    ax[0].hist(df.final_gpa_w13, bins=bins, color=BLUE, alpha=0.85)
    ax[0].axvline(2.0, color=ORANGE, lw=2)
    ax[0].text(1.95, ax[0].get_ylim()[1] * 0.92, "2.0 line", color=ORANGE, ha="right", fontsize=9)
    ax[0].set_xlabel("Week-13 GPA"); ax[0].set_ylabel("Students"); ax[0].set_title("Where students finish")
    r = df.groupby("semester")["y"].mean().reindex(["Winter 2026", "Spring 2026", "Fall 2026"]) * 100
    ax[1].bar(range(3), r.values, color=BLUE, width=0.55)
    for i, v in enumerate(r.values):
        ax[1].text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    ax[1].set_xticks(range(3), ["Winter", "Spring", "Fall"]); ax[1].set_ylim(0, 40)
    ax[1].set_ylabel("Finish below 2.0 (%)"); ax[1].set_title("About 3 in 10 struggle"); ax[1].grid(axis="x", visible=False)
    weeks = list(range(1, 14))
    for lab, val, col in [("Finished 2.0 or above", 0, BLUE), ("Finished below 2.0", 1, ORANGE)]:
        sub = df[df.y == val]
        share = [(sub.first_contact_week == w).sum() / len(sub) * 100 for w in weeks]
        ax[2].step(weeks, share, where="mid", color=col, lw=2.2, label=lab)
    ax[2].axvline(6.5, color=GRAY, lw=1, ls="--")
    ax[2].text(6.7, 0.6, "week 6", fontsize=8.5, color=INK2)
    ax[2].set_xlabel("Week of first successful contact"); ax[2].set_ylabel("% of students")
    ax[2].set_title("Today, strugglers are reached late"); ax[2].legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax[2].set_ylim(0, 14)
    fig.tight_layout(); _save(fig, path)


def contact_timing(D, path):
    A = D["A"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.1, 1, 1.15]})
    gr = pd.DataFrame(A["groups"]).set_index("contact_group")
    labs = ["Early\n(by week 6)", "Late\n(after week 6)", "Never"]
    fr = gr.fail_rate.values * 100
    err = np.array([_wilson(r * n, n) for r, n in zip(gr.fail_rate, gr.n)]) * 100
    ax[0].bar(range(3), fr, color=[BLUE, ORANGE, GRAY], width=0.55)
    ax[0].errorbar(range(3), fr, yerr=[fr - err[:, 0], err[:, 1] - fr], fmt="none", ecolor=INK, capsize=4, lw=1.3)
    for i, v in enumerate(fr):
        ax[0].text(i + 0.3, v + 1.5, f"{v:.0f}%", fontsize=9.5, color=INK)
    ax[0].set_xticks(range(3), labs, fontsize=8.5); ax[0].set_ylabel("Finished below 2.0 (%)"); ax[0].set_ylim(0, 80)
    ax[0].set_title("Raw: later contact, more struggles"); ax[0].grid(axis="x", visible=False)
    ax[1].bar(range(3), gr.mean_gpa.values, color=[BLUE, ORANGE, GRAY], width=0.55)
    for i, v in enumerate(gr.mean_gpa.values):
        ax[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9.5, color=INK)
    ax[1].set_xticks(range(3), labs, fontsize=8.5); ax[1].set_ylim(0, 3.2); ax[1].set_ylabel("Average week-13 GPA")
    ax[1].set_title("Average GPA by contact timing"); ax[1].grid(axis="x", visible=False)
    L = A["logit"]
    ys = [1.0, 0.0]
    for y_, key, name in zip(ys, ["late", "never"], ["Late vs early", "Never vs early"]):
        for off, kind, col, lab in [(0.13, "raw", GRAY, "Raw"), (-0.13, "adj", BLUE, "Adjusted")]:
            o, lo, hi = L[key][f"{kind}_or"], *L[key][f"{kind}_ci"]
            ax[2].errorbar(o, y_ + off, xerr=[[o - lo], [hi - o]], fmt="o", color=col, ms=6, capsize=3, lw=1.6,
                           label=lab if key == "late" else None)
            ax[2].text(hi * 1.12, y_ + off, f"{o:.1f}", va="center", fontsize=8.5, color=INK)
    ax[2].axvline(1, color=INK2, lw=1)
    ax[2].set_xscale("log"); ax[2].set_xticks([0.5, 1, 2, 4, 8, 16], ["0.5", "1", "2", "4", "8", "16"])
    ax[2].set_yticks(ys, ["Late vs early", "Never vs early"]); ax[2].set_ylim(-0.6, 1.6); ax[2].set_xlim(0.7, 30)
    ax[2].set_xlabel("Odds ratio of finishing below 2.0 (log scale)"); ax[2].set_title("Part of the gap is just engagement")
    ax[2].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout(); _save(fig, path)


def weekly_signals(D, path):
    df, weekly = D["df"], D["weekly"]
    m = weekly.merge(df[["student_id", "semester", "y"]], on=["student_id", "semester"])
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for a_, col, ttl, yl in [(ax[0], "canvas_logins", "Canvas logins per week", "Average logins"),
                             (ax[1], "gpa_to_date", "GPA to date", "Average GPA so far"),
                             (ax[2], "credits", "Credits enrolled", "Average credits")]:
        for val, c, lab in [(0, BLUE, "Finish 2.0 or above"), (1, ORANGE, "Finish below 2.0")]:
            g = m[m.y == val].groupby("week")[col].mean()
            a_.plot(g.index, g.values, color=c, lw=2.2, label=lab)
        a_.axvline(3, color=GRAY, lw=1, ls="--"); a_.axvline(6, color=GRAY, lw=1, ls="--")
        a_.set_xlabel("Week of semester"); a_.set_ylabel(yl); a_.set_title(ttl)
    ax[0].legend(frameon=False, fontsize=8.5)
    ax[2].set_ylim(10, 15)
    ax[0].text(3.1, ax[0].get_ylim()[0] + 0.15, "wk 3", fontsize=8, color=INK2)
    ax[0].text(6.1, ax[0].get_ylim()[0] + 0.15, "wk 6", fontsize=8, color=INK2)
    fig.tight_layout(); _save(fig, path)


def call_timing(D, path):
    h = D["heat"]
    fig, ax = plt.subplots(1, 1, figsize=(8.2, 3.8))
    im = ax.imshow(h.values * 100, aspect="auto", cmap="Blues", vmin=15, vmax=60)
    ax.set_xticks(range(h.shape[1]), [f"{int(x)}:00" for x in h.columns], fontsize=8)
    ax.set_yticks(range(6), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.values[i, j] * 100
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 40 else INK)
    ax.grid(False); ax.set_title("Share of calls that reach the student (%), by weekday and hour")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.outline.set_visible(False)
    fig.tight_layout(); _save(fig, path)


def calibration(D, path):
    yt, s = D["yt"], D["s3"]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.9))
    fp, mp = calibration_curve(yt, s, n_bins=8, strategy="quantile")
    ax[0].plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1.2); ax[0].plot(mp, fp, color=BLUE, lw=2.2, marker="o", ms=5)
    ax[0].set_xlabel("Predicted risk (week 3)"); ax[0].set_ylabel("Share who actually finished below 2.0")
    ax[0].set_title("Calibration: 40% risk means about 40%"); ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1)
    ax[0].text(0.62, 0.14, f"Brier score {D['R']['brier_week3']:.3f}", fontsize=9, color=INK2)
    bins = np.linspace(0, 1, 26)
    ax[1].hist(s[yt == 0], bins=bins, color=BLUE, alpha=0.8, label="Finished 2.0 or above")
    ax[1].hist(s[yt == 1], bins=bins, color=ORANGE, alpha=0.8, label="Finished below 2.0")
    ax[1].set_xlabel("Predicted risk (week 3)"); ax[1].set_ylabel("Students"); ax[1].set_title("Risk scores separate the two groups")
    ax[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); _save(fig, path)


def queue_coverage(D, path):
    Q = D["Q"]
    w = np.arange(1, 9)
    fig, ax = plt.subplots(1, 1, figsize=(8.6, 4.3))
    ax.plot(w, np.array(Q["model_coverage"]) * 100, color=BLUE, lw=2.8, marker="o", ms=5, label="Priority queue (weekly risk model)")
    ax.plot(w, np.array(Q["gpa_rule_coverage"]) * 100, color=AQUA, lw=2, marker="o", ms=4, label="Simple rule: lowest GPA first")
    ax.plot(w, np.array(Q["tier_rule_coverage"]) * 100, color=GRAY, lw=2, marker="o", ms=4, label="Tier from past history only")
    ax.plot(w, np.array(Q["random_coverage"]) * 100, color=LIGHT, lw=2, ls="--", label="Random order, same call capacity")
    ax.plot(w, np.array(Q["current_process_reached"]) * 100, color=ORANGE, lw=2.8, marker="s", ms=5, label="Today: students actually reached")
    for k in (4, 6):
        ax.text(k - 0.12, Q["model_coverage"][k - 1] * 100 + 3.5, f"{Q['model_coverage'][k-1]*100:.0f}%", color=BLUE, fontsize=9, fontweight="bold")
        ax.text(k + 0.1, Q["current_process_reached"][k - 1] * 100 - 6, f"{Q['current_process_reached'][k-1]*100:.0f}%", color=ORANGE, fontsize=9, fontweight="bold")
    ax.set_xlabel("Week of semester"); ax.set_ylabel("Students who finish below 2.0 and are already\nin the priority queue / already reached (%)")
    ax.set_title(f"Same effort ({Q['capacity_per_week']} extra priority calls per week), earlier help", loc="left")
    ax.set_ylim(0, 100); ax.set_xticks(w); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); _save(fig, path)


def accuracy_by_week(D, path):
    wk = D["wk"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax[0].fill_between(wk.week, wk.ap_lo, wk.ap_hi, color=BLUE, alpha=0.18, lw=0)
    ax[0].plot(wk.week, wk.model_ap, color=BLUE, lw=2.8, marker="o", ms=5, label="Weekly risk model")
    ax[0].plot(wk.week, wk.gpa_rule_ap, color=AQUA, lw=2, marker="o", ms=4, label="Rule: lowest GPA so far")
    ax[0].plot(wk.week, wk.tier_rule_ap, color=GRAY, lw=2, marker="o", ms=4, label="Tier only (history)")
    ax[0].axhline(wk.no_skill_ap.iloc[0], color=ORANGE, lw=1.8, ls="--")
    ax[0].text(0.1, wk.no_skill_ap.iloc[0] + 0.015, "no skill (random order)", color=ORANGE, fontsize=8.5)
    for k in (0, 3, 6):
        ax[0].text(k, wk.model_ap[k] + 0.03, f"{wk.model_ap[k]:.2f}", ha="center", color=BLUE, fontsize=9, fontweight="bold")
    ax[0].set_xlabel("Weeks of semester data used (0 = before the semester starts)"); ax[0].set_ylabel("Average precision (Fall 2026)")
    ax[0].set_title("Accuracy rises every week"); ax[0].set_ylim(0.0, 1.0); ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[0].set_xticks(range(0, 9))
    ax[1].plot(wk.week, wk.model_auc, color=BLUE, lw=2.8, marker="o", ms=5)
    ax[1].axhline(0.5, color=ORANGE, lw=1.8, ls="--"); ax[1].text(0.1, 0.51, "chance", color=ORANGE, fontsize=8.5)
    ax[1].set_ylim(0.45, 1.0); ax[1].set_xticks(range(0, 9)); ax[1].set_xlabel("Weeks of semester data used")
    ax[1].set_ylabel("ROC-AUC (Fall 2026)"); ax[1].set_title("Ranking quality by week")
    fig.tight_layout(); _save(fig, path)


def importance_ablation(D, path):
    imp, abl = D["imp"].head(8).iloc[::-1], D["abl"]
    nice = {"canvas_mean": "Canvas logins (average)", "canvas_last": "Canvas logins (latest week)",
            "canvas_trend": "Canvas trend", "gpa_now": "GPA to date", "gpa_change": "GPA vs prior GPA",
            "prior_gpa": "Prior GPA", "credits_start": "Credits at start", "credits_now": "Credits now",
            "credits_dropped": "Credits dropped", "tier_num": "Outreach tier", "prior_unreached_count": "Times unreached before",
            "prior_referrals": "Times referred before", "prior_attempts_avg": "Past attempts needed", "has_prior_gpa": "Has prior GPA",
            "year_num": "Year in school", "major_clean": "Major"}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1, 1.15]})
    ax[0].barh([nice.get(f, f) for f in imp.feature], imp.ap_drop, color=BLUE, height=0.6)
    ax[0].set_xlabel("Drop in average precision when the feature is shuffled"); ax[0].set_title("What drives the week-3 risk score")
    ax[0].grid(axis="y", visible=False)
    names = [a["features"].replace(" (all week-3 signals)", "").replace(": uses week-13 GPA (not allowed)", ": week-13 GPA") for a in abl]
    cols = [BLUE] * (len(abl) - 1) + [ORANGE]
    ax[1].barh(names[::-1], [a["ap"] for a in abl][::-1], color=cols[::-1], height=0.6)
    for i, a in enumerate(abl[::-1]):
        ax[1].text(a["ap"] + 0.01, i, f"{a['ap']:.2f}", va="center", fontsize=9, color=INK)
    ax[1].set_xlim(0, 1.12); ax[1].set_xlabel("Average precision at week 3 (Fall 2026)"); ax[1].grid(axis="y", visible=False)
    ax[1].set_title("Each signal adds value; the leak looks great and is cheating")
    fig.tight_layout(); _save(fig, path)


def fairness_audit(D, path):
    aud = D["aud"].copy()
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for a_, attr, ttl in [(ax[0], "first_gen_clean", "First-generation status"), (ax[1], "demographic_group", "Anonymized group")]:
        sub = aud[(aud.attribute == attr) & (aud.n >= 50)]
        x = np.arange(len(sub)); wdt = 0.26
        a_.bar(x - wdt, sub.flagged_rate * 100, wdt, color=BLUE, label="Flagged (any student)")
        a_.bar(x, sub.recall * 100, wdt, color=AQUA, label="Struggling students caught")
        a_.bar(x + wdt, sub.false_alarm_rate * 100, wdt, color=ORANGE, label="Flagged but did not struggle")
        a_.set_xticks(x, [f"{g}\n(n={n})" for g, n in zip(sub.group, sub.n)], fontsize=8.5)
        a_.set_ylabel("%"); a_.set_title(ttl); a_.grid(axis="x", visible=False); a_.set_ylim(0, 70)
    ax[0].legend(frameon=False, fontsize=8, loc="upper right")
    g = D["R"]["fairness_gap_first_gen"]
    ax[0].text(0.02, 0.95, f"Catch-rate gap (yes minus no): {g['gap']*100:.1f} pts\n95% interval {g['ci'][0]*100:.1f} to {g['ci'][1]*100:.1f}",
               transform=ax[0].transAxes, fontsize=8.5, color=INK2, va="top")
    fig.tight_layout(); _save(fig, path)


def make_all(D, out):
    data_overview(D, os.path.join(out, "fig01_data_overview.png"))
    contact_timing(D, os.path.join(out, "fig02_contact_timing.png"))
    weekly_signals(D, os.path.join(out, "fig03_weekly_signals.png"))
    call_timing(D, os.path.join(out, "fig04_call_timing.png"))
    calibration(D, os.path.join(out, "fig05_calibration.png"))
    queue_coverage(D, os.path.join(out, "fig06_queue_coverage.png"))
    accuracy_by_week(D, os.path.join(out, "fig07_accuracy_by_week.png"))
    fairness_audit(D, os.path.join(out, "fig08_fairness_audit.png"))
    importance_ablation(D, os.path.join(out, "fig09_importance_ablation.png"))
