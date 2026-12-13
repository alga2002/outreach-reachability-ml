"""Generate a fully SYNTHETIC student-outreach dataset.

No real student information is used anywhere. The generator mimics the *shape*
of an outreach team's semester lists (about 1,900 students per list, 9 semesters,
free-text agent comments, a few messy values) so the modeling pipeline can be
built, tested and shared publicly.

Every number reported in this repository is computed on this synthetic data and
reflects the rules coded below, not real student behavior.
"""
import hashlib
import numpy as np
import pandas as pd

SEED = 42
N_POOL = 7000
SEMESTERS = ["Winter 2024", "Spring 2024", "Fall 2024",
             "Winter 2025", "Spring 2025", "Fall 2025",
             "Winter 2026", "Spring 2026", "Fall 2026"]
LIST_SIZE = (1800, 2050)
TARGET_RATE = 0.20          # share of students unreachable per semester
MAJORS = ["Business", "STEM", "Education", "Health", "Arts & Humanities", "Agriculture", "Undeclared"]
YEARS = ["Freshman", "Sophomore", "Junior", "Senior"]

UNREACH = ["No answer after several calls", "Left voicemail, no reply", "Asked not to be contacted again",
           "Number disconnected or wrong", "Did not respond to email or text", "Hung up after introduction",
           "Said they are too busy to talk", "Declined the outreach"]
REACHED = ["Spoke with student, doing well", "Student was friendly and shared plans for next semester",
           "Reached on the second call", "Student asked about registration help",
           "Talked about class schedule and work hours", "Student thanked us for calling",
           "Needs follow up on tutoring options", "Student is considering a major change"]
RELUCTANT = ["Said please email instead of calling", "Short call, student seemed reluctant",
             "Prefers not to talk by phone", "Asked us to check back much later", "Student sounded uninterested"]
ENGAGED = ["Student eager to talk and asked many questions", "Wants us to call again next month",
           "Asked for tutoring contact info", "Very positive call"]
NEUTRAL = ["Follow up next week", "Called during class time", "Sent email", "Checked with advisor",
           "Updated list", "Waiting for reply"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _simulate(b0, rng, students):
    """Run the semester loop once for a given intercept. Returns a DataFrame."""
    n = len(students)
    listed_prev = np.zeros(n, dtype=bool)
    last_unreach = np.zeros(n)
    rows = []
    for t, sem in enumerate(SEMESTERS):
        w = 1 + 2.5 * listed_prev + 1.5 * (students["gpa_base"].values < 2.6)
        k = int(rng.integers(*LIST_SIZE))
        idx = rng.choice(n, size=k, replace=False, p=w / w.sum())
        gpa = np.clip(students["gpa_base"].values[idx] + rng.normal(0, 0.2, k), 1.0, 4.0)
        year = np.minimum(3, students["start_year"].values[idx] + t // 3)
        major = students["major"].values[idx]
        logit = (b0
                 + 0.9 * (2.9 - gpa)
                 - 0.85 * students["resp"].values[idx]
                 + 0.30 * (major == "Undeclared") - 0.20 * (major == "Health")
                 + 0.25 * (year == 0)
                 + 0.50 * last_unreach[idx])
        unreach = rng.random(k) < _sigmoid(logit)
        attempts = 1 + rng.poisson(1.2 + 1.5 * unreach)
        for j, i in enumerate(idx):
            rows.append((students["student_id"].values[i], t, sem, gpa[j], major[j], YEARS[year[j]],
                         students["first_gen"].values[i], students["group"].values[i],
                         int(attempts[j]), int(unreach[j]), float(students["resp"].values[i])))
        listed_prev = np.zeros(n, dtype=bool)
        listed_prev[idx] = True
        last_unreach[idx] = unreach.astype(float)
    cols = ["student_id", "sem_idx", "semester", "gpa", "major", "year_in_school", "first_gen",
            "demographic_group", "attempts", "unreachable", "resp"]
    return pd.DataFrame(rows, columns=cols)


def _comment(unreach, resp, rng):
    """Agent note. Mostly reflects the outcome, plus hints about the student's attitude (hidden trait)."""
    u = rng.random()
    if unreach:
        pool = UNREACH if u < 0.70 else NEUTRAL if u < 0.90 else REACHED
        if resp < -0.4 and rng.random() < 0.20:
            pool = RELUCTANT
    else:
        pool = REACHED if u < 0.65 else NEUTRAL if u < 0.90 else UNREACH
        if resp < -0.4 and rng.random() < 0.35:
            pool = RELUCTANT
        elif resp > 0.4 and rng.random() < 0.35:
            pool = ENGAGED
    return pool[rng.integers(len(pool))]


def _make_messy(df, rng):
    """Add the kind of mess real exports have, so the cleaning step has work to do."""
    df = df.copy()
    n = len(df)
    df["gpa"] = df["gpa"].round(2)
    df.loc[rng.random(n) < 0.04, "gpa"] = np.nan
    major_var = {"Business": ["business", " Business ", "Bus.", "BUSINESS"],
                 "STEM": ["Stem", "STEM ", "stem"],
                 "Education": ["education", "Educ."],
                 "Health": ["health ", "HEALTH"],
                 "Arts & Humanities": ["Arts and Humanities", "arts & humanities"],
                 "Agriculture": ["agriculture", "Ag"],
                 "Undeclared": ["undeclared", "Undecided"]}
    for m, variants in major_var.items():
        mask = (df["major"] == m) & (rng.random(n) < 0.12)
        df.loc[mask, "major"] = rng.choice(variants, mask.sum())
    year_var = {"Freshman": ["Fr", "freshman", "FR"], "Sophomore": ["Soph", "sophomore"],
                "Junior": ["Jr", "junior"], "Senior": ["Sr", "senior"]}
    for y, variants in year_var.items():
        mask = (df["year_in_school"] == y) & (rng.random(n) < 0.10)
        df.loc[mask, "year_in_school"] = rng.choice(variants, mask.sum())
    fg = df["first_gen"].map({1: "Yes", 0: "No"}).astype(object)
    mask = rng.random(n) < 0.15
    fg[mask] = fg[mask].map({"Yes": "Y", "No": "N"})
    fg[rng.random(n) < 0.02] = np.nan
    df["first_gen"] = fg
    dup = df.sample(frac=0.01, random_state=1)
    return pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=2).reset_index(drop=True)


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    ids = [hashlib.sha1(f"synthetic-{seed}-{i}".encode()).hexdigest()[:8] for i in range(N_POOL)]
    first_gen = (rng.random(N_POOL) < 0.32).astype(int)
    students = pd.DataFrame({
        "student_id": ids,
        "first_gen": first_gen,
        "group": rng.choice(list("ABCD"), N_POOL, p=[0.55, 0.20, 0.15, 0.10]),
        "gpa_base": np.clip(rng.normal(2.95, 0.5, N_POOL) - 0.12 * first_gen, 1.0, 4.0),
        "major": rng.choice(MAJORS, N_POOL, p=[0.20, 0.18, 0.14, 0.14, 0.12, 0.08, 0.14]),
        "start_year": rng.integers(0, 4, N_POOL),
        "resp": rng.normal(0, 1, N_POOL),          # hidden "how responsive is this student" trait
    })
    # calibrate the intercept so ~TARGET_RATE of listed students end up unreachable
    lo, hi = -4.0, 1.0
    for _ in range(14):
        mid = (lo + hi) / 2
        rate = _simulate(mid, np.random.default_rng(seed + 1), students)["unreachable"].mean()
        lo, hi = (mid, hi) if rate < TARGET_RATE else (lo, mid)
    df = _simulate((lo + hi) / 2, np.random.default_rng(seed + 2), students)
    df["comment"] = [_comment(u, r, rng) for u, r in zip(df["unreachable"], df["resp"])]
    df = df.drop(columns="resp")
    df["refused_or_unreached"] = df["unreachable"].map({1: "Yes", 0: "No"})
    df = df.drop(columns="unreachable")
    return _make_messy(df, rng)


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic_outreach_raw.csv"
    d = generate()
    d.to_csv(out, index=False)
    print(f"wrote {out}: {len(d):,} rows, {d.student_id.nunique():,} students, "
          f"{(d.refused_or_unreached=='Yes').mean():.1%} unreachable")
