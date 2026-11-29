# SOC Incident Triage on Microsoft GUIDE

Team GradSoccer: Mainul Kabir, Evgenii Volkov.

Security Operations Centers receive far more incidents than analysts can review. The goal of this project is to predict
the triage grade of an incident (TruePositive / BenignPositive / FalsePositive) from its evidence, using Microsoft's
GUIDE dataset, and to evaluate the model the way a SOC would use it: honest train/test splits, calibrated
probabilities, safe auto-closing of false positives, and ranking of analyst queues.
Proposal: `docs/GradSoccer.pdf`.

## Repository layout

```
README.md          this file: setup and exact commands to reproduce the results
requirements.txt   pinned library versions (Python 3.12)
data/raw/          original Kaggle CSVs (not in git, see "Data" below)
data/processed/    DuckDB database and Parquet files built by src/build_data.py (not in git)
notebooks/         exploration and EDA notebooks
src/               data build, verification, features, training and evaluation code
models/            trained models (large binaries are not committed)
results/           figures, metric tables, logs
docs/              proposal and project documents
```

## Setup

```
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## Data

Source: [Microsoft Security Incident Prediction (GUIDE)](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction)
on Kaggle, license CDLA-2.0 (as listed on Kaggle), downloaded 2026-10-27.
Download the archive from that page and unzip the three CSVs into `data/raw/`:

| file | size | content |
|---|---|---|
| GUIDE_Train.csv | 2.43 GB | evidence-level training data (70%) |
| GUIDE_Test.csv | 1.09 GB | evidence-level test data (30%), with Kaggle `Usage` = Public / Private |
| GUIDE_Test_Queue_Rankings.csv | 136 KB | expert priority ranks of test incidents inside SOC queues (OrgId, IncidentId, QueueRank) |

## Reproduce

All commands run from the repository root. Paths are relative to the repository, the random seed is fixed in `src/config.py`.

```
python -m src.build_data     # CSV -> data/processed/guide.duckdb + Parquet (about 1-3 min)
python -m src.verify_data    # checks the data facts below, writes results/data_checks.txt
```

`build_data` reads the CSVs with an explicit schema and does not drop or change any rows. It creates the evidence-level
tables `train`, `test`, `queue` and a base table `incidents` (one row per incident: label, number of evidence rows,
alerts and detectors, first/last timestamp, Kaggle `Usage`, expert `QueueRank`).

## Data facts (verified on the data; size, overlap, label, duplicate, time and queue facts are asserted by `src/verify_data.py`)

- **Incident key = (OrgId, IncidentId)**: IncidentId repeats across organizations.
  Train: 9,516,837 evidence rows, 730,778 incidents. Test: 4,147,992 rows, 303,220 incidents.
- **Train and test incidents are disjoint**, but 4,054 of the 4,400 test organizations appear in train, and 40% of the
  test (OrgId, AlertId) pairs also occur in train (an alert can belong to several incidents: 295,643 such alerts in train).
- IncidentGrade is constant inside an incident. Test is fully labeled; 23,670 train incidents (3.2%, 0.54% of rows) have no label.
- Class balance among labeled train incidents: **BenignPositive 49.0%, FalsePositive 30.4%, TruePositive 20.6%**.
  By evidence rows: BP 43.4%, TP 35.1%, FP 21.5% (TP incidents have more evidence rows).
- Placeholder values stand for "no entity" instead of NULL, e.g. DeviceId 98799 (96.2% of rows), Sha256 138268 (92.3%),
  IpAddress 360606 (77.1%), AccountSid 441377 (76.3%), Url 160396 (92.8%).
- Real NULLs: ActionGrouped/ActionGranular 99.4%, ThreatFamily 99.2%, EmailClusterId 99.0%, AntispamDirection 98.1%,
  Roles 97.7%, SuspicionLevel 84.8%, LastVerdict 76.5%, MitreTechniques 57.5% (1,193 combinations, e.g. `T1078;T1078.004`).
- ActionGrouped/ActionGranular are labels of a different task (remediation) and are never used as features.
- Text fields: Category (20 values), EntityType (33), EvidenceRole (2), MitreTechniques, ThreatFamily, LastVerdict,
  SuspicionLevel. AlertTitle, DetectorId and all entity fields are anonymized integers.
- Time: 2023-11-20 to 2024-06-17, but 91% of train rows fall in June 2024; a time-based split by June days is possible.
- Duplicates (all columns except Id): 22,559 rows in train, 104 in test.
- Organizations are very unequal: median 7 incidents, 99th percentile 2,314, maximum 28,522; the top 10 organizations hold 20% of incidents.
- Queue rankings: 499 organizations with exactly 20 incidents each (ranks 1-20), all 9,980 incidents are in test and none
  in train; BP 5,486, FP 2,279, TP 2,215. The mean rank is almost the same for all classes (10.4-10.5).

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
- Freitas, S., Gharib, A., & Magenheim, M. (2026). *Adaptive Incident Prioritization for Security Operations at Scale.*
  arXiv:2607.16963. https://arxiv.org/abs/2607.16963
- Kaggle dataset: https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction

Note on the first paper: its 0.87 F1 refers to Microsoft's internal model evaluated by region, not to a benchmark on GUIDE.
