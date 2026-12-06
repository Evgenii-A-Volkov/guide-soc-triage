# Test column for the remaining learners (LR, L1-LR, XGBoost, extra trees, decision tree, Isolation Forest) - note

Committed before the run of `python -m src.final extra`, with ledger row 23 in `docs/test_set_use.md`.

## 1. Why

The course report's model table (HW10) asks for a test column for every model. The official test was scored for the
tuned and untuned LightGBM and the random forest in stage 2 (ledger row 3); the other learners of the CV table
(`results/models_summary.csv`) have CV numbers only. This step adds their calibration-slice and official-test
columns. It is **post hoc**: the test set has been read many times since (ledger rows 3-22), the model choice was
made on CV long ago (tuned LightGBM, ledger row 3), and nothing here is used for any selection or for any other step.

## 2. What runs

`python -m src.final extra` -> `results/final_extra.csv` / `.json`, `data/processed/final/{calib,test}__<model>__
{blind,plain}.npy`. Exactly the stage-2 recipe of `src.final` (feature set base + all memory; training rows =
train-proper with the official out-of-fold memory table; scored rows with blind and plain memory; the lookup's plain
score as the comparator, paired bootstrap with alert-component and organization clusters, 1,000 re-samples; the
same test slices), for the models `lr`, `lr_l1`, `xgb`, `et`, `dt` of `src.models.make_model`. L1-LR is fitted on a
150,000-incident sample of train-proper (seed of `src.config`), as in its CV row; every other model on all
train-proper incidents. The Isolation Forest row is its CV recipe (`src.models.run_iforest`: fit on the non-TP
train-proper incidents, anomaly score as a TP score), scored by TP-vs-rest ROC-AUC on the calibration slice and the
test, next to the tuned LightGBM's P(TP) on the same rows (saved predictions). Model file sizes are recorded; no run
times are written to the results.

The registered files (`results/final_test.*`, `final_calib.*`) are not touched.

## 3. Reading

Descriptive only. The table states for every row: "post hoc (ledger row 23), not used for selection". Read before
this note (stage 2): the LightGBM models score higher on the test than in CV (untuned blind 0.9454 on the test vs
0.928 CV). Expected, not a test: each new model's test-minus-CV difference is within 0.02 of LightGBM's; a model
outside that band is flagged and its gap reported.

## 4. Test use

Ledger row 23 (post hoc).
