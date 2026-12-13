# Data dictionary (synthetic_outreach_raw.csv)

| Column | Type | Description |
|---|---|---|
| student_id | text | Random 8-character hash (synthetic) |
| sem_idx | int | Semester order, 0 = oldest |
| semester | text | Semester label |
| gpa | float | GPA, about 4% missing |
| major | text | Major, written inconsistently on purpose |
| year_in_school | text | Freshman to Senior, inconsistent labels on purpose |
| first_gen | text | Yes / No / Y / N / blank |
| demographic_group | text | Anonymized group A to D (not real categories) |
| attempts | int | Contact attempts that semester |
| comment | text | Agent note written at the end of that semester (describes the outcome, so never used as a feature for the same semester) |
| refused_or_unreached | text | Target: Yes if the student ended the semester refused or unreached |

About 1% of rows are duplicates, on purpose.
