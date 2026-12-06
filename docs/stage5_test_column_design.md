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

## 5. Results (post hoc, ledger row 23; not used for any selection; adopted after the claim check)

Refitted on all of train-proper by the stage-2 recipe and scored with blind memory, the five learners that had CV
numbers only reach official-test macro-F1 0.943 (XGBoost), 0.941 (extra trees), 0.932 (decision tree), 0.928
(logistic regression) and 0.927 (L1 logistic regression, fitted on a 150,000-incident sample as in its CV row), next
to 0.945 / 0.943 / 0.943 for untuned LightGBM, tuned LightGBM and the random forest (stage 2); no paired test separates
the tree learners. Every learner scores higher on the test than in CV: +0.015 for the three tree learners and +0.008
for the two linear ones, against +0.018 for untuned LightGBM. Each gap lies within the 0.02 band set before the run (a
sanity check, not a test). The calibration slice, which is development data, shows the same gaps (+0.015 / +0.008 /
+0.019), so the gap comes with refitting on all of train-proper rather than with the test rows; why linear models gain
about half as much is not read. Under the stage-2 comparison rule (blind-memory model against the plain-memory lookup,
which also sees same-component references the model is blinded to), XGBoost (+0.016, organization interval [+0.007,
+0.031]) and extra trees (+0.014 [+0.005, +0.028]) are above the lookup. Logistic regression (+0.001 [-0.007,
+0.015]), L1 logistic regression (-0.001 [-0.008, +0.013]) and the decision tree (+0.004 [-0.005, +0.020]; its
alert-component interval [+0.002, +0.007] excludes 0) are not separated from it by the organization interval. With
the same memory visibility on both sides every learner is above the lookup: plain/plain +0.017 to +0.029,
organization intervals above 0; blind/blind +0.017 to +0.033, alert-component intervals above 0. The Isolation Forest,
fitted on non-TP incidents as in CV, ranks true positives with TP-vs-rest ROC-AUC 0.777 on the test (0.780
calibration slice, 0.770 CV), against 0.994 for tuned LightGBM's P(TP) on the same rows.

Table for the report: "Official-test column for all learners (post hoc, ledger row 23; not used for selection; all
slice, n = 303,220)". Rows: LR, L1-LR (150k sample), XGBoost, extra trees, decision tree (`final_extra`); LightGBM
untuned, LightGBM tuned (selected on CV, ledger row 3), random forest (`final_test` / `final_calib`); lookup plain and
blind (comparators). Columns: CV OOF macro-F1 +- fold std (`models_summary.csv`); calibration macro-F1, blind; test
macro-F1, blind [component CI]; test - CV; test macro-F1, plain; registered delta (blind model - plain lookup)
[component CI] [organization CI]; plain/plain delta [organization CI]; blind/blind delta [component CI]; model file
size (joblib, compress=3): LR 16.8 KB, L1-LR 16.6 KB, DT 192 KB, XGB 3.5 MB, ET 99.4 MB, LightGBM 7.5 MB, tuned 5.6
MB, RF 90.2 MB. Footnotes: (a) this size measure differs from the CV table's (uncompressed pickle); (b) the LR CV value
comes from a manual run outside `run_all` (418 input columns, 6 of them all-NaN and dropped by the imputer); (c) the
Isolation Forest on its own line (TP-AUC 0.780 / 0.777 / 0.770 calibration / test / CV against tuned LightGBM 0.994 /
0.994 / 0.989 CV untuned base+memory; its 2.6 MB is an uncompressed pickle). The test slices (shares_alert,
duplicate, memory_free, unseen) stay out of this table; if shown, the shares_alert L1-LR registered-pairing component
interval is below 0 (-0.0067 [-0.0131, -0.0006]; blind/blind +0.0346 [+0.0271, +0.0425]).
