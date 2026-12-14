# Data dictionary (synthetic)

## synthetic_students.csv (one row per student per semester)
| Column | Meaning |
|---|---|
| student_id, semester, sem_idx | random study ID and term |
| major, year_in_school, first_gen | raw, messy labels (cleaned in the pipeline) |
| demographic_group | anonymized group A-D, audit only, never a model input |
| credits_start | credits at the start of the semester |
| prior_gpa | GPA entering the semester (missing for new students) |
| prior_referrals, prior_unreached_count, prior_attempts_avg | outreach history before this semester |
| tier | Tier 0 new / 1 easy / 2 sometimes hard / 3 hard to reach (built from history) |
| enrolled | 0 if the student was on the list but not taking classes |
| attempts, first_contact_week, contact_channel, contact_group | what actually happened (early = by week 6, late, never) |
| final_gpa_w13, below_2 | outcome (week-13 GPA stands in for the final GPA) |

## synthetic_weekly.csv (one row per enrolled student per week, weeks 1-13)
| Column | Meaning |
|---|---|
| gpa_to_date | GPA so far (available from week 2) |
| canvas_logins | logins that week (about 2% missing) |
| credits | credits enrolled that week |

## synthetic_calls.csv (one row per attempt)
| Column | Meaning |
|---|---|
| week, weekday (0=Mon), hour | when the attempt happened |
| channel | call or visit |
| reached | 1 if the student was reached |
