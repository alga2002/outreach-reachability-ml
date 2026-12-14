"""Generate 100% synthetic data that mimics a student-outreach program (no real students).

Three semesters (Winter, Spring, Fall 2026), about 2,000 referred students each.
Tables written to data/:
  synthetic_students.csv  one row per student per semester (profile, tier, contact summary, outcome)
  synthetic_weekly.csv    one row per enrolled student per week (GPA to date, Canvas logins, credits)
  synthetic_calls.csv     one row per outreach attempt (week, weekday, hour, reached)

Planted on purpose (so the analysis has something to find, and so it can be checked honestly):
  * hidden "ability" and "engagement" traits drive GPA, Canvas activity and how easy a student is to reach
  * engaged students are also reached earlier (a confounder: early contact and good results overlap)
  * early contact adds a modest bump to final GPA, larger for students who would otherwise struggle
  * evenings are slightly better call times
  * about 30% of enrolled students end below a 2.0 GPA
The messy labels (major spelling, year, first-gen codes, duplicate rows) are there to give the cleaning step real work.
"""
import os
import numpy as np
import pandas as pd

SEED = 42
SEMESTERS = ["Winter 2026", "Spring 2026", "Fall 2026"]
N_POOL, N_PER_SEM, TARGET_FAIL = 4300, 2000, 0.30
rng = np.random.default_rng(SEED)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

sigmoid = lambda x: 1 / (1 + np.exp(-x))

# ------------------------------------------------------------------ student pool (fixed traits)
ability = rng.normal(0, 1, N_POOL)
engage = 0.4 * ability + np.sqrt(1 - 0.16) * rng.normal(0, 1, N_POOL)
reach_ease = 0.7 * engage + 0.3 * rng.normal(0, 1, N_POOL)          # higher = easier to reach
first_gen = rng.random(N_POOL) < 0.32
ability = ability - 0.12 * first_gen                                   # small real-world-like gap
group = rng.choice(list("ABCD"), N_POOL, p=[0.55, 0.20, 0.15, 0.10])  # anonymized, audit-only
majors = ["Business", "STEM", "Education", "Health", "Arts & Humanities", "Agriculture", "Undeclared"]
major = rng.choice(majors, N_POOL, p=[0.22, 0.24, 0.14, 0.14, 0.10, 0.08, 0.08])
major_eff = {"STEM": -0.10, "Health": -0.04, "Undeclared": -0.08}
year0 = rng.choice(4, N_POOL, p=[0.34, 0.27, 0.22, 0.17])
has_hist_base = rng.random(N_POOL) < 0.75

rows = []
for s_idx, sem in enumerate(SEMESTERS):
    ids = rng.choice(N_POOL, N_PER_SEM, replace=False)
    rows.append(pd.DataFrame({"pool": ids, "sem_idx": s_idx, "semester": sem}))
S = pd.concat(rows, ignore_index=True)
n = len(S)
p = S["pool"].values
a, e, r = ability[p], engage[p], reach_ease[p]
S["student_id"] = ["S" + str(10000 + i) for i in p]
S["year_num"] = np.clip(year0[p] + (S.sem_idx.values >= 2) * (rng.random(n) < 0.3), 0, 3)
S["credits_start"] = np.clip(np.round(rng.normal(13.2, 2.4, n)), 6, 19).astype(int)

# ------------------------------------------------------------------ pre-semester history ("tiers")
has_hist = has_hist_base[p]
S["prior_gpa"] = np.where(has_hist, np.clip(2.9 + 0.38 * a + 0.08 * e + rng.normal(0, 0.60, n), 0.6, 4.0), np.nan).round(2)
S["prior_referrals"] = np.where(has_hist, 1 + rng.poisson(1.0, n), 0)
S["prior_unreached_count"] = np.where(has_hist, rng.poisson(np.clip(0.9 * np.exp(-0.7 * r), 0, 6)), 0)
S["prior_unreached_count"] = np.minimum(S["prior_unreached_count"], S["prior_referrals"])
S["prior_attempts_avg"] = np.where(has_hist, np.clip(3.0 - 1.1 * r + rng.normal(0, 0.8, n), 1, 7), 0).round(1)
tier = np.select([~has_hist, S["prior_unreached_count"] == 0, S["prior_unreached_count"] == 1],
                 ["Tier 0: new", "Tier 1: easy to reach", "Tier 2: sometimes hard"], "Tier 3: hard to reach")
S["tier"] = tier

# ------------------------------------------------------------------ enrollment
S["enrolled"] = (rng.random(n) > np.clip(0.085 - 0.03 * e, 0.02, 0.2)).astype(int)

# ------------------------------------------------------------------ outreach process (current practice: roughly random order)
start_w = rng.choice(np.arange(1, 11), n, p=[.17, .15, .13, .11, .09, .08, .07, .07, .07, .06])
ATT_MAX, FAIL_AFTER = 6, 6
call_rows, first_w, channel, attempts = [], np.zeros(n, int), np.array(["none"] * n, dtype=object), np.zeros(n, int)
HOUR_EFF = {h: (0.55 if h >= 17 else (-0.30 if h <= 11 else 0.0)) for h in range(9, 21)}
DAY_EFF = {0: 0.0, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.0, 5: -0.3}
for i in range(n):
    w, k, done = start_w[i], 0, False
    while w <= 13 and k < ATT_MAX and not done:
        hr, wd = int(rng.integers(9, 21)), int(rng.integers(0, 6))
        pr = sigmoid(-0.55 + 1.05 * r[i] + HOUR_EFF[hr] + DAY_EFF[wd])
        ok = rng.random() < pr
        call_rows.append((S.student_id[i], S.semester[i], w, wd, hr, "call", int(ok)))
        k += 1
        if ok:
            first_w[i], channel[i], done = w, "call", True
        w += 1
    if not done and w <= 13:                                        # failed contact -> home visit
        ok = rng.random() < (0.45 + 0.1 * np.clip(r[i], -1, 1))
        call_rows.append((S.student_id[i], S.semester[i], w, 2, 14, "visit", int(ok)))
        k += 1
        if ok:
            first_w[i], channel[i], done = w, "visit", True
    attempts[i] = k
S["attempts"], S["first_contact_week"], S["contact_channel"] = attempts, np.where(first_w > 0, first_w, np.nan), channel
S["contact_group"] = np.select([first_w == 0, first_w <= 6], ["never", "early"], "late")
early = (first_w > 0) & (first_w <= 6)

# ------------------------------------------------------------------ final GPA (week 13) with calibrated intercept
noise = rng.normal(0, 0.50, n)
shock = rng.normal(0, 0.65, n)          # things that happen mid-semester; invisible in the first weeks
major_term = np.array([major_eff.get(m, 0.0) for m in major[p]])
base_rest = (0.42 * a + 0.18 * e - 0.06 * (S.credits_start.values - 13) - 0.18 * (S.credits_start.values >= 16)
             + major_term + noise + shock)


def final_gpa(c):
    raw = c + base_rest
    bump = early * np.where(raw < 2.5, 0.25, 0.10)                   # early contact helps most if at risk
    return np.clip(raw + bump, 0.0, 4.0)


enr = S.enrolled.values == 1
lo, hi = 1.0, 4.5
for _ in range(60):
    mid = (lo + hi) / 2
    share = (final_gpa(mid)[enr] < 2.0).mean()
    lo, hi = (mid, hi) if share > TARGET_FAIL else (lo, mid)
final = final_gpa((lo + hi) / 2)
S["final_gpa_w13"] = np.where(enr, final.round(2), np.nan)
S["below_2"] = np.where(enr, (final < 2.0).astype(int), np.nan)

# ------------------------------------------------------------------ weekly table
fail = final < 2.0
drop_wk = np.where(enr & (rng.random(n) < np.where(fail, 0.16, 0.04)), rng.integers(3, 10, n), 0)
start_prior = np.where(has_hist, S.prior_gpa.fillna(3.0), 3.0 + 0.2 * a + rng.normal(0, 0.4, n))
weekly = []
for w in range(1, 14):
    mix = np.exp(-(w - 1) / 3.5)
    visible = final - shock * (1 - min(1.0, (w - 1) / 11))          # the shock shows up gradually
    gpa_w = visible + (start_prior - visible) * mix + rng.normal(0, 0.85 / np.sqrt(w), n)
    lam = np.exp(1.75 + 0.40 * e + 0.12 * (final - shock - 2.8) - 0.03 * w - 0.025 * w * fail)
    canvas = rng.poisson(lam).astype(float)
    canvas[rng.random(n) < 0.02] = np.nan
    cred = S.credits_start.values - 3 * ((drop_wk > 0) & (w >= drop_wk))
    df_w = pd.DataFrame({"student_id": S.student_id, "semester": S.semester, "week": w,
                         "gpa_to_date": np.where(w >= 2, np.clip(gpa_w, 0, 4).round(2), np.nan),
                         "canvas_logins": canvas, "credits": cred})
    weekly.append(df_w[enr])
W = pd.concat(weekly, ignore_index=True)

# ------------------------------------------------------------------ add realistic mess to the student table, then save
yr_lab = {0: ["Freshman", "freshman", "Fr", "FR"], 1: ["Sophomore", "sophomore", "Soph"],
          2: ["Junior", "junior", "Jr"], 3: ["Senior", "senior", "Sr"]}
maj_alt = {"Business": ["Business", "business", " Business ", "Bus."], "STEM": ["STEM", "Stem", "stem"],
           "Education": ["Education", "Educ.", "education"], "Health": ["Health", "health"],
           "Arts & Humanities": ["Arts & Humanities", "Arts and Humanities"], "Agriculture": ["Agriculture", "Ag"],
           "Undeclared": ["Undeclared", "undecided"]}
S["major"] = [rng.choice(maj_alt[m]) for m in major[p]]
S["year_in_school"] = [rng.choice(yr_lab[y]) for y in S.year_num]
fg = np.where(first_gen[p], "Y", "N")
S["first_gen"] = [rng.choice([v, v, v, "Yes" if v == "Y" else "No", "" if rng.random() < 0.05 else v]) for v in fg]
S["demographic_group"] = group[p]
cols = ["student_id", "semester", "sem_idx", "major", "year_in_school", "first_gen", "demographic_group",
        "credits_start", "prior_gpa", "prior_referrals", "prior_unreached_count", "prior_attempts_avg", "tier",
        "enrolled", "attempts", "first_contact_week", "contact_channel", "contact_group", "final_gpa_w13", "below_2"]
out = S[cols]
dups = out.sample(frac=0.01, random_state=1)
out = pd.concat([out, dups], ignore_index=True).sample(frac=1, random_state=2).reset_index(drop=True)
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
out.to_csv(os.path.join(ROOT, "data", "synthetic_students.csv"), index=False)
W.to_csv(os.path.join(ROOT, "data", "synthetic_weekly.csv"), index=False)
pd.DataFrame(call_rows, columns=["student_id", "semester", "week", "weekday", "hour", "channel", "reached"]) \
    .to_csv(os.path.join(ROOT, "data", "synthetic_calls.csv"), index=False)
print(f"students {len(out):,} rows | weekly {len(W):,} | calls {len(call_rows):,}")
print("enrolled share %.3f | fail share (enrolled) %.3f" % (enr.mean(), fail[enr].mean()))
print(pd.Series(S.contact_group).value_counts(normalize=True).round(3).to_dict())
