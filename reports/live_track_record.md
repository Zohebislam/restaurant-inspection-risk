# Live Track Record

The model in `models/gradient_boosting.joblib` is frozen. Every week it scores each active restaurant, and the scores are committed to this repo before any of those restaurants are inspected. When an inspection result shows up later, it is compared to the score saved earlier.

- **Prediction runs:** 8 (Nov 12, 2026 to Dec 28, 2026)
- **Restaurants scored in the latest run:** 9,106
- **Inspections checked against an earlier prediction:** 201 (53 failed)

## Did higher-risk restaurants fail more often?

| Risk tier when predicted | Inspections | Failed | Failure rate |
|---|---|---|---|
| High | 52 | 23 | 44.2% |
| Medium | 63 | 12 | 19.0% |
| Low | 86 | 18 | 20.9% |

High = top 20% of scores in that week's run, medium = next 30%, low = bottom 50%.

## Model vs. the simple rule

The simple rule flags a restaurant if it failed its last routine inspection. It flagged **31** of the checked inspections and caught **13** failures. The model's top **31** scores caught **15**.

- **ROC AUC:** 0.649
- **Average days between prediction and inspection:** 3.5

## How to check this yourself

Each file in `live/snapshots/` is named for the day it was made. The git history shows when it was committed. `live/outcomes.csv` lists every checked inspection with its date, its result, and the snapshot its score came from. The snapshot date is always before the inspection date.
