# Trained models

The model files are not stored in git. They are rebuilt from the data with one command, after the earlier pipeline
steps (see the main README):

```
python -m src.final calib
```

This fits the final models on all of train-proper and saves them here:

| file | model | size |
|---|---|---|
| `final_lgbm_tuned.joblib` | tuned LightGBM, the selected model | 5.6 MB |
| `final_lgbm.joblib` | LightGBM before tuning | 7.5 MB |
| `final_rf.joblib` | random forest | 90.2 MB |

The sizes are also recorded in `results/final_calib.json`. `src/explain.py` loads these files for the feature
importance step.
