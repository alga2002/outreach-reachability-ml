# Model Card: Outreach Reachability Score (synthetic-data demo)

**Task.** Binary classification: will a listed student be flagged refused or unreached this semester?
**Model.** Gradient boosting + past comments (parameters {'depth': 3, 'lr': 0.1}), trained on semesters 1 to 6, tuned on semester 7, tested on semesters 8 to 9.
**Inputs.** GPA, major, year in school, history from earlier semesters (counts, last outcome, call attempts) and the last three earlier comments. No names, contact details or demographics.
**Output.** A probability between 0 and 1, used to rank students for planning.

## Performance (test semesters, synthetic data)
Average precision 0.373 (95% interval 0.337 to 0.409); ROC-AUC 0.699; at threshold 0.20: precision 0.32, recall 0.59.

## Intended use
Prioritizing and planning outreach. Not for deciding who receives services, and not for individual judgments.

## Out of scope
Any decision that reduces help for a student; use outside the team that owns the data; use on a different population without re-validation.

## Fairness
First-generation status and demographic group are excluded from the model and used only in an audit. Recall gap (first-gen vs not): 6.5 points (95% interval -0.9 to 13.6). Largest false-alarm gap across anonymized groups: 6.9 points.

## Caveats
All results come from synthetic data with planted effects. New students without history are predicted less reliably. Re-validate every semester and watch for feedback loops.
