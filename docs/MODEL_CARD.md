# Model card: weekly student risk score

**Purpose.** Rank students on an outreach list by the chance that they finish the semester below a 2.0 GPA, so staff can decide who gets an earlier call. It is a planning aid, not a decision about a student.

**Data.** 100% synthetic (see `src/generate_synthetic_data.py`). 5,465 enrolled student-semesters across Winter, Spring and Fall 2026.

**Model.** Logistic C=0.1, one model per week (0 to 8 weeks of data). Inputs: prior GPA, credits, year, major, outreach tier and history, and from week 1 Canvas activity, credits dropped and, from week 2, GPA to date. No demographic fields.

**Evaluation.** Train Winter, choose on Spring, test once on Fall. Average precision after week 0 / 3 / 6: 0.50 / 0.61 / 0.85 (random order 0.32). Calibration at week 3: Brier 0.174.

**Intended use.** Order calls and schedule second attempts. Not for denying services, discipline, or labeling students.

**Known limits.** Synthetic data, three semesters, week-13 GPA as a stand-in for final GPA, weaker for new students, no causal claim about outreach.

**Fairness.** Group fields excluded from the model and audited each semester. Queue catch-rate gap for first-generation students: 2.7 points (95% interval -6.4 to 11.4).

**Monitoring.** Each semester: calibration, group gaps, share of the queue reached within a week, and the outcome of students not in the queue. Keep a random sample of calls independent of the score.
