"""Figure helpers. Palette: blue / orange / aqua (validated categorical slots 1-3) + neutral grays."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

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


def data_overview(df, path):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    r = df.groupby("sem_idx")["y"].mean() * 100
    labels = df.drop_duplicates("sem_idx").sort_values("sem_idx")["semester"].str.replace(" 20", " '")
    ax[0].plot(range(len(r)), r.values, color=BLUE, lw=2, marker="o", ms=5)
    ax[0].set_xticks(range(len(r)), labels, rotation=45, ha="right", fontsize=8)
    ax[0].set_ylim(0, 30); ax[0].set_ylabel("Unreachable students (%)"); ax[0].set_title("Rate by semester")
    order = ["Freshman", "Sophomore", "Junior", "Senior"]
    y = df.groupby("year_clean")["y"].mean().reindex(order) * 100
    ax[1].bar(order, y.values, color=BLUE, width=0.55)
    for i, v in enumerate(y.values):
        ax[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8.5, color=INK)
    ax[1].set_ylim(0, 30); ax[1].set_title("Rate by year in school"); ax[1].grid(axis="x", visible=False)
    bins = np.linspace(1, 4, 25)
    for lab, val, col in [("Reached", 0, BLUE), ("Unreachable", 1, ORANGE)]:
        ax[2].hist(df.loc[df.y == val, "gpa"].dropna(), bins=bins, color=col, density=True, histtype="step",
                   lw=2.2, label=lab)
    ax[2].set_xlabel("GPA"); ax[2].set_ylabel("Density"); ax[2].set_title("GPA by outcome")
    ax[2].set_ylim(0, 1.0); ax[2].legend(frameon=False, loc="upper left")
    fig.tight_layout(); _save(fig, path)


def model_comparison(rows, prevalence, path, best_name):
    rows = sorted(rows, key=lambda r: r["ap"])
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    for i, r in enumerate(rows):
        c = BLUE if r["model"] == best_name else LIGHT
        lo, hi = r["ci"]["ap"] if "ci" in r else (r["ap"], r["ap"])
        ax.barh(i, r["ap"], color=c, height=0.55)
        ax.plot([lo, hi], [i, i], color=INK2, lw=1.2)
        ax.text(max(hi, r["ap"]) + 0.01, i, f'{r["ap"]:.3f}', va="center", fontsize=9, color=INK)
    ax.axvline(prevalence, color=ORANGE, lw=1.5, ls="--")
    ax.text(prevalence + 0.005, -0.62, f"chance = {prevalence:.2f}", color=ORANGE, fontsize=8.5)
    ax.set_ylim(-0.75, len(rows) - 0.4)
    ax.set_yticks(range(len(rows)), [r["model"] for r in rows]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average precision on test semesters (line = 95% bootstrap interval; blue = chosen on validation data)")
    ax.set_xlim(0, max(r["ap"] for r in rows) + 0.12); ax.set_title("Model comparison")
    fig.tight_layout(); _save(fig, path)


def pr_curves(curves, prevalence, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for (name, y, s), c in zip(curves, [BLUE, ORANGE, AQUA]):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=c, lw=2, label=name)
    ax.axhline(prevalence, color=GRAY, ls="--", lw=1.2, label="No skill (prevalence)")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02); ax.set_xlim(0, 1)
    ax.set_title("Precision-recall curves (test semesters)"); ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.tight_layout(); _save(fig, path)


def confusion(m, path):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.1)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() * 0.5 else INK)
    ax.set_xticks([0, 1], ["Predicted\nreachable", "Predicted\nunreachable"])
    ax.set_yticks([0, 1], ["Actually\nreachable", "Actually\nunreachable"])
    ax.set_title(f"Confusion matrix (threshold {m['threshold']:.2f})")
    for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout(); _save(fig, path)


def calibration(y, s, path):
    frac, mean = calibration_curve(y, s, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 0.8], [0, 0.8], color=GRAY, ls="--", lw=1.2, label="Perfect calibration")
    ax.plot(mean, frac, color=BLUE, lw=2, marker="o", ms=6, label="Model")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed share unreachable")
    ax.set_title("Calibration"); ax.legend(frameon=False)
    fig.tight_layout(); _save(fig, path)


def gains(y, s, path, share=0.20):
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(y[order]) / y.sum()
    x = np.arange(1, len(y) + 1) / len(y)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot(x, cum, color=BLUE, lw=2, label="Model ranking")
    ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1.2, label="Random order")
    k = int(share * len(y)) - 1
    ax.scatter([x[k]], [cum[k]], color=ORANGE, zorder=5, s=40)
    ax.annotate(f"Top {int(share*100)}% of students\ncatches {cum[k]*100:.0f}% of the unreachable",
                (x[k], cum[k]), xytext=(0.32, 0.30), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2))
    ax.set_xlabel("Share of students reviewed first"); ax.set_ylabel("Share of unreachable students found")
    ax.set_title("Priority list gains"); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); _save(fig, path)


def importance(imp, words_pos, words_neg, path):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    imp = imp.sort_values("importance")
    ax[0].barh(imp["feature"], imp["importance"], color=BLUE, height=0.55)
    ax[0].set_xlabel("Drop in average precision when shuffled"); ax[0].set_title("What the model relies on")
    ax[0].grid(axis="y", visible=False)
    labels = list(words_neg.index[::-1]) + list(words_pos.index)
    vals = list(words_neg.values[::-1]) + list(words_pos.values)
    cols = [BLUE] * len(words_neg) + [ORANGE] * len(words_pos)
    ax[1].barh(range(len(vals)), vals, color=cols, height=0.55)
    ax[1].set_yticks(range(len(vals)), labels, fontsize=8.5); ax[1].axvline(0, color=INK2, lw=0.8)
    ax[1].set_xlabel("Logistic regression weight"); ax[1].grid(axis="y", visible=False)
    ax[1].set_title("Past-comment phrases", pad=22)
    ax[1].text(0.5, 1.02, "orange: more likely unreachable   |   blue: more likely reachable",
               transform=ax[1].transAxes, ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(); _save(fig, path)


def fairness(tabs, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 2]})
    for ax, tab, title in zip(axes, tabs, ["First-generation status", "Demographic group (anonymized)"]):
        x = np.arange(len(tab)); w = 0.36
        ax.bar(x - w / 2, tab["recall_tpr"] * 100, w, color=BLUE, label="Recall (unreachable students caught)")
        ax.bar(x + w / 2, tab["false_positive_rate"] * 100, w, color=ORANGE, label="False alarm rate")
        for i, (a, b) in enumerate(zip(tab["recall_tpr"] * 100, tab["false_positive_rate"] * 100)):
            ax.text(i - w / 2, a + 1, f"{a:.0f}", ha="center", fontsize=8.5)
            ax.text(i + w / 2, b + 1, f"{b:.0f}", ha="center", fontsize=8.5)
        ax.set_xticks(x, [f"{g}\n(n={n:,})" for g, n in zip(tab["group"], tab["n"])])
        ax.set_ylim(0, 100); ax.set_title(title); ax.grid(axis="x", visible=False)
        ax.set_ylabel("%")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.22))
    fig.tight_layout(); _save(fig, path)


def ablation(items, path):
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    items = sorted(items, key=lambda t: t[1])
    for i, (name, v, kind) in enumerate(items):
        ax.barh(i, v, color={"usable": BLUE, "leak": ORANGE}[kind], height=0.55)
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(items)), [t[0] for t in items]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average precision on test semesters"); ax.set_xlim(0, 1.08)
    ax.set_title("What each feature group adds, and what leakage would look like")
    fig.tight_layout(); _save(fig, path)
