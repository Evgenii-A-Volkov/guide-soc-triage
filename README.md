# SOC Incident Triage on Microsoft GUIDE

Team GradSoccer (Mainul Kabir and Evgenii Volkov), CSCI 5089: Intro to Data Science, New Mexico Tech.

## What this project is about

Security operations centers (SOCs) get far more incidents than their analysts can review. Using Microsoft's public
GUIDE dataset, we predict the grade of each incident: TruePositive (a real attack), BenignPositive or FalsePositive.
This is three-class classification, scored by macro-F1. We then ask how such a model would hold up in a SOC that
serves many organizations.

We look at three questions:

1. **The incident or its history?** How much of the grade comes from the incident itself, and how much from how the
   same organization graded similar incidents before (we call this "memory")?
2. **Late labels and new organizations.** What happens when grades arrive late, or when an organization was never
   seen in training?
3. **Auto-closing.** Can the model close false alarms on its own while keeping the share of real attacks among the
   closed incidents under a set target?

What we found (details in the course report):

- Memory matters far more than the choice of model. Macro-F1 goes from 0.683 with the incident's content alone to
  0.928 with memory, and seven different learners land within about 0.01 of each other.
- On the official test set, tuned LightGBM reaches 0.943, against 0.927 for a lookup of the organization's usual grade.
- For organizations never seen in training, macro-F1 falls to about 0.56.
- Auto-closing at a 1% target closes 76.9% of test incidents and misses 3.6% of all attacks. The guarantee holds when
  single incidents are re-drawn, but breaks in 35% of draws when whole organizations are re-drawn.

The project proposal is in `docs/GradSoccer.pdf`.

## What's in the repository

```
README.md          this file
requirements.txt   pinned library versions (Python 3.12)
data/raw/          the original Kaggle CSVs (not in git, see "Get the data")
data/processed/    files built by the pipeline (not in git)
data/external/     one small table from the EpiTA project (see its README)
notebooks/         the EDA notebook, 01_eda.ipynb
src/               all pipeline code; src/run_all.py runs every step in order
tests/             unit tests (pytest)
models/            trained models (not in git; models/README.md says how to rebuild them)
results/           figures, tables and the numbers of every step (JSON / CSV)
docs/              proposal, design notes, the test-set use ledger and the full list of pipeline steps
```

## Setup

You need Python 3.12.

```
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data

The data is the [Microsoft Security Incident Prediction (GUIDE)](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction)
dataset on Kaggle (license CDLA-2.0, as listed on Kaggle; we downloaded it on 2026-10-27). Download the archive from
that page and unzip the three CSVs into `data/raw/`:

| file | size | content |
|---|---|---|
| GUIDE_Train.csv | 2.43 GB | training data, one row per piece of evidence |
| GUIDE_Test.csv | 1.09 GB | test data, same format |
| GUIDE_Test_Queue_Rankings.csv | 136 KB | expert priority ranks of some test incidents |

A quick picture of the data: the training file has 9,516,837 evidence rows in 730,778 incidents, and the test file has
4,147,992 rows in 303,220 incidents. Among labeled training incidents, 49.0% are BenignPositive, 30.4% FalsePositive
and 20.6% TruePositive. Most test organizations (4,054 of 4,400) also appear in the training data.

## Run it

Run everything from the repository root. One command rebuilds every result from the raw CSVs:

```
python -m src.run_all                   # the whole pipeline
python -m src.run_all --from features   # or restart from a later step
python -m pytest                        # the tests on their own
```

The random seed is fixed (`SEED = 42` in `src/config.py`) and all paths are relative to the repository. Every step is
also a normal command, `python -m src.<module> [subcommand]`, so you can run one step at a time. The steps fall
into five groups:

1. **Data.** `build_data` loads the CSVs into a DuckDB database, `verify_data` checks the data facts, `clean` drops
   unlabeled training incidents and duplicate rows, `features` builds incident-level features, and `splits` makes the
   cross-validation folds and the other splits. The EDA notebook makes the data figures.
2. **Models and memory (question 1).** `baselines` (lookup rules), `memory_sets` (memory features), `models`
   (5-fold cross-validation of seven learners), `tune` (Optuna for LightGBM), `final` (fits the final models and
   scores them on the test set), `explain` (feature importance), plus `entity_lookup` (stronger counting rules) and
   `combiner` (a model given only the counting rule's grade counts).
3. **Late labels and new organizations (question 2).** `label_delay` and `temporal` (labels that arrive days late),
   `org_protocol` (organizations held out of training), `few_labels` (a new organization with a few labels of its
   own), plus readouts in `by_slice`, `comparator`, `tenant_readouts` and `stage2_summary`.
4. **Auto-closing (question 3).** `auto_close` (the guarantee and the registered test run), then `group_close`,
   `cluster_close`, `partition_robustness`, `tenant_certificate` and `frontier` (variants and checks of that guarantee),
   and `lifecycle` and `novelty` (switching closing on per organization, and a novelty gate).
5. **Extra checks and report figures.** `check_nested`, `check_mismatch` and `check_memorization` (sanity checks of the
   memory features),
   `public_pipelines` (two public GUIDE pipelines run on our splits), `influence` (do a few organizations drive the
   results?), and `course_figures` and `stage4_figures` (figures and tables of the report).

Two runs are not part of `run_all`: `python -m src.models cv lr base+memory` (one extra row in
`results/models_summary.csv`) and `python -m src.lifecycle test_run` (a registered test run, done once by hand).

Every command with its subcommands and output files is listed in `docs/pipeline_steps.md`.

## How we evaluate

Models are chosen by 5-fold cross-validation on the labeled training data, minus a held-back calibration slice.
Incidents that share an alert always stay in the same fold, so they never sit on both sides of a split. Memory
features only use grades an incident is allowed to see (from other folds). Each final model was scored on the official
test set once, and every use of test labels is recorded in `docs/test_set_use.md`.

## Where the results are

- `results/figures/`: all figures (PNG)
- `results/course_tables/`: tables used in the report (CSV)
- `results/*.json`, `results/*.csv`: the numbers from each step (`docs/pipeline_steps.md` says which step writes which file)

## Hardware and software

| item | value |
|---|---|
| computer | desktop PC |
| CPU / RAM | Intel Core i7-13700KF (16 cores, 24 threads), 64 GB |
| GPU | NVIDIA T1000 8 GB |
| OS | Windows 11 Pro |
| language and libraries | Python 3.12.10; versions in `requirements.txt` |

## References

- Freitas, S., Kalajdjieski, J., Gharib, A., & McCann, R. (2024). *AI-Driven Guided Response for Security Operation
  Centers with Microsoft Copilot for Security.* arXiv:2407.09017. https://arxiv.org/abs/2407.09017
  (Its 0.87 F1 is for Microsoft's internal model evaluated by region, not a benchmark on GUIDE.)
- Freitas, S., Gharib, A., & Magenheim, M. (2026). *Adaptive Incident Prioritization for Security Operations at Scale.*
  arXiv:2607.16963. https://arxiv.org/abs/2607.16963
- Yang, G., Luo, C., & Tan, K. (2026). *EpiTA: Episodic Adaptation for Few-Label Security Incident Triage in Newly
  Onboarded Organizations.* Zenodo 24560767. https://github.com/yangguizheng/EpiTA
- Kaggle dataset: https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction
