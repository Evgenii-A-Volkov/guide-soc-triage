# Two public GUIDE pipelines re-run on our folds, with and without identifiers and memory - design

Committed before the run of `src/public_pipelines.py`. Train-file data only (official CV folds, organization protocol
draws 0-2, the calibration slice, Shrey's own temporal split of the train file); no test label is read.

Version 2: an independent plan review asked for changes; they are applied: Baklizi's encoding corrected, arms renamed
by what they contain, the calibration column restored as Baklizi's reproduction, three organization draws for the
key arms, the organization-protocol identifier expectation stated against Baklizi's published gain with a cause
readout, numeric criteria, Shrey's fidelity tightened.

## 1. Why

The report places our content-only LightGBM (official CV macro-F1 0.683) next to published GUIDE models, and our
memory ladder (0.683 -> 0.901 keys -> 0.928 memory, H1) says the gap to a lookup is memory. A reviewer can answer
that our content-only model is simply weak. Re-running public pipelines on our folds removes that objection, and
running them with identifiers and with our memory features tests whether "memory decides" holds for other people's
feature engineering too. Until this item is done the report makes no comparative claim about published models.

## 2. The two pipelines (read at the commits below, nothing of theirs executed)

**Shrey1418/soc-alert-triage** (github, commit 1b924c2; README, `src/soc_triage/features/aggregate.py`,
`encoders.py`, `chunked.py`, `time_features.py`, `models/train.py`, `split.py`, `configs/base.yaml`):
- Incident-level, 3-class. Aggregation per (OrgId, IncidentId) of the train file's rows: evidence-row count, nunique
  of AlertId / DetectorId / AlertTitle, start / end time; nunique of 14 entity columns (read as strings, so sentinels
  count); number of distinct MITRE techniques (';' split); shares of the global top-12 values of Category,
  EntityType, EvidenceRole, SuspicionLevel, LastVerdict, ResourceType, OSFamily (columns with more than 50 distinct
  values skipped; denominator = all non-null values of the incident); duration in minutes, start hour, day of week,
  weekend flag; dominant AlertTitle and DetectorId (mode, ties to the smallest value) target-encoded per class,
  (sum 1[y = c] + 20 prior_c) / (n + 20), out of fold (StratifiedKFold 5, shuffle, seed 42; random by incident, so a
  training row's encoding can see alert-sharing neighbours - their design, kept) on the fit part, refitted on the
  whole fit part for the early-stopping and scored rows, unseen -> prior. OrgId dropped.
- Model: LightGBM multiclass, 2,000 trees, learning rate 0.05, 63 leaves, min_child_samples 20, subsample 0.8 (freq
  1), colsample 0.8, seed 42, early stopping 50 rounds on a validation split; no class weights; argmax.
- Published: temporal 70 / 15 / 15 split of the train file by incident start (494,976 / 106,066 / 106,066 incidents;
  train BP / FP / TP 50.7 / 27.6 / 21.7%, README lines 15-19), test macro-F1 0.788; ablation without the six
  target-encoding columns 0.700 (README; no results file).

**moh1984/soc-triage-audit** (Baklizi et al.; github, commit 2bf7925; `15_guide_v2.py` with `12_guide_audit.py`
lines 34-162 and `13_guide_robust.py` lines 32-47):
- Evidence-row level, binary TP vs rest; incident score = maximum of its rows' probabilities.
- Feature sets: content = 17 context columns (DetectorId, AlertTitle, Category, MitreTechniques, EntityType,
  EvidenceRole, ThreatFamily, ResourceType, Roles, OSFamily, OSVersion, AntispamDirection, SuspicionLevel,
  LastVerdict, CountryCode, State, City) + hour + rows per (OrgId, AlertId) (counted after ungraded rows are dropped);
  clean = content + 20 entity-ID columns; all = clean + OrgId, Id, IncidentId, AlertId.
- Encoding (`encode()`, lines 90-102): **every feature except hour and rows-per-alert - numeric columns and IDs
  included** - is coded by a top-255 vocabulary (NaN -> its own key), the rest -> 255, all passed to LightGBM as
  categorical features (line 135). The vocabulary is built on the 1,000,000-row training sample (`fit_score` samples,
  then encodes). OrgId prior: row-weighted training TP rate per OrgId, (TP rows + 10 prior) / (rows + 10), unseen ->
  prior, maximum over the incident's rows (a constant within an incident).
- Model: LightGBM binary, 400 trees, learning rate 0.05, 63 leaves, subsample 0.8 (freq 1), colsample 0.8,
  max_cat_to_onehot 8, seeds 0 / 1 / 2, each fit on a random 1,000,000-row sample of the training rows; no early
  stopping. The model-seed spread is small (official std 0.0002-0.0009, `results/guide_v2/summary.csv`); in their
  organization hold-out seed s also picks draw s, so its 0.753 / 0.711 / 0.693 is mostly draw-to-draw.
- Published incident TP-vs-rest ROC-AUC (`results/guide_v2/summary.csv`, 3-seed mean): official all 0.9695, clean
  0.846, content 0.820, OrgId prior 0.951; organization hold-out all 0.719 +- 0.031, clean 0.597, content 0.603 (all
  above content in every draw: 0.753 / 0.598, 0.711 / 0.597, 0.693 / 0.614). Open question in our records (LOG
  2026-11-30): where the organization hold-out gain of "all" comes from with OrgId unseen (IncidentId values repeat
  across organizations: their `id_sharing.csv`, 59% of rows carry a multi-organization IncidentId; Id is one value per
  incident; giant incidents: on the raw train rows the 255 largest incidents hold 22.6% of rows and about 48% of TP
  rows, in 32 organizations).

## 3. Re-implementation (`src/public_pipelines.py`)

Rows: the raw train file (`data/processed/train.parquet`, the official train rows before our cleaning, as both
pipelines use it), restricted to labeled train-proper and calibration-slice incidents; an assert checks that the
row-to-incident join reproduces the official fold sizes (`results/splits.json`). Folds: official CV (fold_official,
alert-component groups); organization protocol draws 0-2 (fold_org[_s1/_s2]) for the key arms; the calibration
slice (fit on all train-proper, score the calibration slice: by incident, alerts shared with training, as the
official split - the reproduction setting for Baklizi, reading calibration labels, no test label). Everything
fitted on the training part only: target encodings, top-N vocabularies, OrgId prior, early-stopping split.
Label-free counts (rows per alert, top-12 category values) are counted on all labeled train-proper + calibration
rows (they read no label; Baklizi counted rows per alert on train + test pooled, Shrey the top-12 on the whole file).

Fidelity deviations, declared now: Shrey's early-stopping part is the latest 15% (by incident start) of each training
part, with the target-encoding maps fitted on the remaining 85% and applied unchanged to the early-stopping part and
the scored rows, no refit after early stopping (as train.py lines 46-56, 124); the tree count is then chosen on later
data inside a time-mixed CV training part. Baklizi: one model seed (0) per fit (their model-seed std is 0.0002-0.0009);
Id has one value per incident, so its top-255 codes are training incidents that a scored fold never contains.

Arms (names state what they are):
- Shrey: **S1 content-only** (their ablation: without the six target-encoding columns); **S0 as published** (S1 +
  target encodings of the dominant detector / title = global label memory across organizations); **S2 S0 +
  organization prior** (OrgId target-encoded by the same scheme = organization memory; under the organization
  protocol every scored incident gets the prior, so S2 there moves only through how the model learned to use it);
  **S3 S0 + our memory** (`memory_nested<k>` / `memory_orgnested<k>`, as `src.models`); **S1m S1 + our memory**
  (symmetric with B4).
- Baklizi: **B0 content**; **B1 clean**; **B2 all** (raw identifiers); **B3 OrgId prior**; **B4 content + our
  memory** (incident-level memory joined to every row).
- 3-class adaptation of Baklizi (ours, declared): the same row features, LightGBM multiclass, incident probabilities
  = mean of its rows' probabilities, argmax: B0m and B4m, official CV only; B0m's TP-AUC next to B0's (max) shows
  what the mean aggregation changes.

Where each arm runs:
- official CV (5 folds): all arms;
- calibration slice (one fit each): S0, S1, B0, B1, B2, B3 (Baklizi's reproduction setting) and our ladder's
  existing calibration numbers (`results/final_calib.csv`);
- organization protocol, draws 0-2: S1, S0, S2, S3, B0, B2, B4 (B1, B3 dropped there: published clean 0.597 vs
  content 0.603; the OrgId prior is 0.5 by construction);
- Shrey fidelity: S0 and S1 on its own temporal 70 / 15 / 15 split of the train file (train-file labels only, the
  calibration slice included);
- cause readout (organization draw 0): B2 without Id, without IncidentId, without AlertId, without OrgId (4 arms),
  and B0 with rows weighted 1 / rows-per-incident (the giant-incident hypothesis).

Readouts per arm, protocol and slice: incident TP-vs-rest ROC-AUC (all arms; Baklizi's metric; Shrey and Bm arms from
3-class P(TP), Bm from the mean aggregation), 3-class macro-F1 and log-loss (Shrey and Bm arms); fold mean +- std;
paired differences with an organization-cluster bootstrap (1,000) for the pairs listed now: S1 - our LightGBM base,
B0 - our base (TP-AUC), S0 - S1, S2 - S0, S3 - S0, S1m - S1, B2 - B0, B4 - B0, S3 - our base+memory, B4 - our
base+memory (TP-AUC); per organization draw and the three-draw mean.

Fidelity checks (scored):
- Shrey: the split reproduces 494,976 / 106,066 / 106,066 incidents and the README's train class shares (to 0.1
  point); S0 within 0.01 of 0.788 and S1 within 0.01 of 0.700. Otherwise the gap is reported and every Shrey arm is
  labelled "our re-implementation of".
- Baklizi (calibration slice): B0 / B1 / B2 / B3 TP-AUC within 0.02 of 0.820 / 0.846 / 0.9695 / 0.951 (their official
  test numbers; the calibration slice is a different 10% of incidents of the same design, and their vocabulary /
  counts saw the test file: a looser band). Otherwise reported as a gap.

## 4. Expectations (written before the run; scored after, not tests)

- "Our content model is weak?" (the reason for this item): on official CV, S1 macro-F1 within 0.02 of our LightGBM
  base (0.683) and B0 TP-AUC within 0.02 of our base's (0.841).
- Official CV, memory and identifiers: S0 - S1 > +0.05 macro-F1 (their own ablation: +0.088); S2 - S0 > 0 with the
  organization interval excluding 0; B2 - B0 >= +0.05 TP-AUC with the interval excluding 0 (published official gap
  +0.15); B4 - B0 and S3 - S0 intervals above 0.
- Consistency checks (not findings): S3 and S1m within 0.01 macro-F1 of our base+memory (0.928); B4 TP-AUC within
  0.01 of our base+memory's.
- Organization protocol (three-draw mean; an expectation counts as met only if it holds in at least 2 of 3 draws):
  B2 - B0 TP-AUC > 0 with the interval excluding 0 (Baklizi's +0.116 is the prior to beat); our memory helps the TP
  ranking: B4 - B0 and S3 - S0 TP-AUC intervals above 0 (our own record: base 0.701 vs base+memory 0.720, +0.013 with
  the interval including 0, so this may fail); S2 - S0 within +-0.02 macro-F1.
- Cause readout: if B2's gain over B0 shrinks by at least half when IncidentId (or Id) is removed, the gain is read as
  coming from incident identifiers shared across organizations / giant incidents, not organization signal; if the
  1 / rows weighting removes most of B2 - B0, it is read as giant-incident absorption; otherwise unread.

## 5. How the results are used

One table in the report (our ladder next to both pipelines' arms, official CV, calibration slice and organization
protocol) and the related-work sentence: "re-implemented on our folds, the published pipelines' content-only arms
(S1, B0) score ... like our content-only LightGBM, and with our memory features they reach ...". The comparative
claim is made only against these re-runs, named as re-implementations; S0 is called "with global label memory",
never "without memory".

## 6. Test use

None. The calibration slice and the train file's own temporal split read train-file labels only.

## 7. Run record

First fidelity run (S0 on Shrey's temporal split): macro-F1 0.9024 against the published 0.788. Cause found in the
code before any other step ran: the organization identifier, added to the incident table for S2's target encoding,
entered every Shrey arm as a raw numeric feature (Shrey drops OrgId). Fixed (`shrey_matrix` drops it; a test checks
that no identifier column remains), the queue stopped, every Shrey number of that run discarded, and the steps rerun
from `fidelity`. The label-free tables of `features` are unaffected.

## 8. Results and adopted wording (after the claim check)

`results/public_pipelines.json`; every number pooled out of fold (official CV, organization draws) or on the
calibration slice; every arm is "our re-implementation of". No test label is read.

**Fidelity (met).** Shrey: split sizes exact, train shares 0.5068 / 0.2763 / 0.2169 vs 0.507 / 0.276 / 0.217, S0
0.7876 vs 0.788 and S1 0.7005 vs 0.700. Baklizi on the calibration slice: B0 / B1 / B2 / B3 TP-AUC 0.812 / 0.839 /
0.969 / 0.952 vs the published official-split 0.820 / 0.846 / 0.9695 / 0.951 (all within 0.008). Descriptive, not
pre-registered: on the organization protocol B0 scores 0.61-0.63 vs the published content 0.603, B2 0.708-0.714 vs
"all" 0.719.

**Related-work sentence (adopted).** Re-implemented on our folds (official CV, pooled out-of-fold), the published
pipelines' content-only arms score at or below our content-only LightGBM. Shrey's incident aggregates without target
encodings reach macro-F1 0.667 vs 0.683 (-0.015 [-0.032, -0.002]). Baklizi et al.'s evidence-row model reaches incident
TP-AUC 0.790 vs 0.841 (-0.051 [-0.114, -0.013]). With our memory features they reach our base+memory model: macro-F1
0.928 (S1m) and 0.931 (S3, with global label memory) vs 0.928. Both re-implementations reproduce their published
numbers: Shrey's 0.788 / 0.700 on its own temporal split, and Baklizi's four official-split AUCs within 0.008 on our
calibration slice.

**Organization protocol (adopted).** On unseen organizations (three draws), Baklizi's identifier gain reappears (B2 -
B0 TP-AUC +0.085 to +0.100, intervals above 0 in 3 of 3). However, B2 (0.708-0.714) only reaches the level of
incident-level content models (our base 0.701-0.711, Shrey's S1 0.692-0.695). On draw 0, the content arm with rows
weighted by 1 / rows-per-incident reaches 0.717 without any identifier, and removing any single identifier keeps 93-99%
of the gap. This is consistent with identifiers absorbing giant incidents in row-level training rather than carrying
organization signal (one draw; B2 itself not reweighted; identifiers removed one at a time). Our memory features add no
detectable TP ranking on unseen organizations (S3 - S0 intervals include 0 in 3/3; B4 vs our base+memory -0.004 to
-0.009, intervals include 0). Shrey's organization target encoding adds +0.143 macro-F1 on official CV but costs
0.11-0.15 macro-F1 on unseen organizations, where it is a constant; its TP-AUC change is not significant. Not to be
written: "identifiers help on new organizations" without the "only reaches the content-model level" clause; "memory
helps on new organizations" from B4 - B0.

**Scorecard (section 4).** Met: S1 within 0.02 of our base (point; S1 is lower, interval excludes 0); S0 - S1 > 0.05
(+0.100 [0.081, 0.124]); S2 - S0 > 0 (+0.143 [0.118, 0.175]); B2 - B0 >= 0.05 (+0.170 [0.126, 0.240]; published
+0.150); B4 - B0 and S3 - S0 above 0 (official); consistency S3 / S1m within 0.01 of base+memory (+0.003 [0.0006,
0.0061] / +0.0001); organization B2 - B0 > 0 (3/3). Failed: B0 within 0.02 of our base (-0.051, lower in every fold);
consistency B4 within 0.01 TP-AUC (-0.019 [-0.038, -0.001]); organization "memory helps the TP ranking" (S3 - S0
includes 0 in 3/3); organization S2 - S0 within +-0.02 macro-F1 (-0.153 / -0.114 / -0.132). Cause rule: clause 1
(single identifier removal halves the gap) not met; clause 2 (1 / rows weighting removes most of the gap) met - a fair
test that B0's row-weighted training holds it down, not that B2's gain comes through the same mechanism (redundant
identifiers, the 20 entity-ID columns and a coincidence of level are not excluded).

**Report table.** Rows: our base, our base+memory, S1, S0, S2, S3, S1m, B0, B1, B2, B3, B4, B0m, B4m. Columns: official
CV TP-AUC pooled (fold std), macro-F1 (fold std) for the 3-class arms; calibration slice TP-AUC (published value in
parentheses for B0-B3), macro-F1 for S0 / S1; organization protocol TP-AUC per draw or three-draw mean (range),
macro-F1 for the 3-class arms. A second table: the pre-listed paired differences with organization intervals.
Footnotes: every arm is "our re-implementation of"; Baklizi arms are binary (TP-AUC only) and use one model seed;
label-free counts are computed on all labeled rows; B4m vs our base+memory (0.988 vs 0.989) is descriptive (not
pre-listed, no interval); organization-protocol fold std is 0.03-0.12.

Unread causes: B4 below our base+memory on official CV (the loss sits in folds 0 / 1 / 4 and in incidents with more
than 5 rows; max aggregation suspected, B4m with the same features reaches 0.988); B0's official deficit (-0.051,
uniform across folds); S2's macro-F1 collapse on unseen organizations without a TP-AUC change; B2's gain mechanism.
Descriptive, not pre-listed: S0 - S1 is +0.100 on official CV but +0.015 / -0.056 / -0.043 on the organization
protocol (intervals include 0 in 2/3), cause unread.

## 9. Post hoc cause readouts (rules written before computing; `python -m src.public_pipelines cause2`)

Train-file labels only; results added to `results/public_pipelines.json` under `cause2`.
1. **B2's gain on unseen organizations (draw 0, all five folds).** B2w (B2 with rows weighted 1 / rows-per-incident),
   B2 without {Id, IncidentId, AlertId} jointly, and B1 (clean). Reading: "the identifiers add nothing beyond
   giant-incident absorption" if |B2w - B0w| <= 0.01 TP-AUC; "they carry more" if B2w - B0w > 0.01; otherwise (B2w
   below B0w by more than 0.01) unread.
2. **B4 below our base+memory (official fold 0).** B4 refitted on fold 0 with its row scores kept; incident scores by
   max (as B4) and by mean. Reading: "max aggregation" if the mean-aggregated TP-AUC is within 0.005 of our
   base+memory on fold 0 while the max-aggregated one is at least 0.02 below; otherwise unread.
3. **B0's official deficit (official fold 0).** B0w (1 / rows-per-incident weights) on fold 0. Reading: "row weighting"
   if B0w closes at least half of B0's fold-0 TP-AUC deficit to our base; otherwise unread.
4. **S2's macro-F1 collapse on unseen organizations (saved predictions, 3 draws).** Predicted-class shares of S2 and
   S0 against the true shares. Reading: "S2 predicts one grade for new organizations" if S2's most-predicted class share
   exceeds S0's by at least 0.15 in 3 of 3 draws; otherwise unread.

## 10. Cause readouts: results and adopted wording (after the claim check)

`results/public_pipelines.json`, key `cause2`. These readouts are post hoc (rules in section 9, committed before
computing) and use train-file labels only; they are point estimates from one model seed, without intervals. This
section replaces the "Unread causes" paragraph of section 8 and corrects its organization-protocol paragraph and
scorecard as listed at the end.

1. **B2's gain on unseen organizations (draw 0).** B2w 0.712 vs B0w 0.717 (-0.005; rule band +-0.01): the reading is
   met. On draw 0, the identifiers add nothing beyond what 1 / rows-per-incident weighting gives. B2 without Id,
   IncidentId and AlertId jointly (content + 20 entity IDs + OrgId) reaches 0.710 vs B2 0.708, while B1 (content +
   entity IDs) reaches 0.618 vs B0 0.617. Under this protocol no scored organization occurs in training, so every
   scored row carries the same OrgId code (the rare-value code 255). Yet OrgId alone carries the whole gain, as do the
   incident identifiers without OrgId (section 8: 0.702). The gain therefore comes from how identifiers reshape
   training: high-volume organizations and incidents get codes of their own, and new organizations fall into the bucket
   learned from rare ones. It does not come from information about the scored organization. This holds for one draw;
   the draw-0 organization interval of B2 - B0, [0.031, 0.156], is wider than the rule band.
2. **B4 below our base+memory (official fold 0).** Max 0.954, mean 0.954, ours 0.990. The reading is not met, and max
   aggregation is ruled out: mean aggregation changes the score by +0.0003. Descriptively, B4m reaches 0.990 on fold 0
   (computed from saved predictions, not in the results file). B4m uses the same rows, features, sample and seed with mean aggregation and a 3-class
   objective. The deficit therefore sits in the binary TP-vs-rest fit (the objective, or 400 trees vs 3 x 400); the
   cause is unread.
3. **B0's official deficit (official fold 0).** B0 0.782, B0w 0.873, our base 0.853. The reading "row weighting" is
   met: B0w closes 127% of the deficit. B0w is above our content-only base on fold 0 (+0.019) and on organization draw
   0 (0.717 vs 0.701). This rests on one fold and one draw, without an interval. B0w is trained for TP vs rest and
   scored by TP-AUC, while our base is a 3-class model, so the comparison favours B0w's objective.
4. **S2 on unseen organizations (three draws).** The reading "S2 predicts one grade" is not met: S2's most-predicted
   share (FalsePositive 0.59-0.64) is below S0's (BenignPositive 0.68-0.71) in 3 of 3 draws. Measured: S2 moves the
   majority prediction from BenignPositive to FalsePositive. Its BP / FP / TP shares are 0.21-0.27 / 0.59-0.64 /
   0.13-0.15, against true 0.49 / 0.30 / 0.21 and S0's 0.68-0.71 / 0.21-0.24 / 0.08-0.09. A shift between BP and FP
   changes the argmax and macro-F1 but not the ranking by P(TP), which is consistent with the unchanged TP-AUC. The
   cause is unread. Descriptive, not pre-listed: an unseen organization receives exactly the prior encoding, which in
   training (shrinkage m = 20) marks organizations with few incidents. Train-proper incidents of organizations with
   fewer than 20 incidents are BP / FP / TP 0.20 / 0.59 / 0.21 (15,825 incidents), against 0.54 / 0.27 / 0.19 in
   organizations with 1,000 or more (computed from the train-proper table, not in the results file).

**Adopted wording.**
- Organization protocol, replacing "This is consistent with identifiers absorbing giant incidents in row-level training
  rather than carrying organization signal (one draw; B2 itself not reweighted; identifiers removed one at a time).":
  "On draw 0 the identifier gain is a training effect, not organization signal. The content arm with rows weighted by
  1 / rows-per-incident reaches 0.717 without any identifier, and weighting B2 the same way adds nothing (0.712). OrgId
  alone carries the gain (content + entity IDs + OrgId 0.710 vs 0.618 without it), although every scored organization
  is new and receives the same OrgId code (one draw, point estimates)."
- Shrey's organization target encoding, appended: "...where it is a constant: it moves the majority prediction from
  BenignPositive to FalsePositive (FalsePositive share 0.59-0.64 vs a true 0.30), while its TP ranking does not change
  significantly."
- Related work, appended after the Baklizi sentence: "Its deficit is a training choice. With rows weighted by 1 /
  rows-per-incident, the same features reach TP-AUC 0.873 vs our 0.853 on official fold 0 (post hoc, one fold), and a
  3-class row-level adaptation reaches macro-F1 0.691 vs 0.683. Our content-only model is thus no weaker than these
  re-implementations, but it is not the best content-only TP ranking."
- Not to be written: "identifiers add nothing" without "on draw 0"; "B4 is lower because of max aggregation";
  "row-weighted Baklizi beats our model" without "one fold, post hoc"; "S2 predicts one class".

**Corrections to section 8.** (a) The "Unread causes" paragraph is superseded by items 1-4. The descriptive S0 - S1
sentence stays, still unread. (b) In the organization-protocol paragraph, the caveat "(one draw; B2 itself not
reweighted; identifiers removed one at a time)" becomes "(one draw)". (c) In the scorecard, the clause "redundant
identifiers, the 20 entity-ID columns and a coincidence of level are not excluded" becomes "the entity-ID columns are
excluded (B1 0.618 vs B0 0.617); the identifiers are redundant (OrgId alone, or the incident identifiers without OrgId,
each carry the gain); B2w ~ B0w shows the two effects do not add (draw 0)". (d) The related-work sentence stays, with
the clause above appended.

## 11. Follow-up runs (rules written before computing; `python -m src.public_pipelines followup <part>`)

Three runs that test, on more folds and draws, readings that sections 8 and 10 rest on one fold or one draw. An
independent plan review of the first draft asked for interval-based readings, direct paired tests, more arms and a
localized B4 readout; they are included below.

Common rules:
- Train-file labels only. Results go to `results/public_pipelines_followup.json`; predictions go under
  `data/processed/public/`.
- Intervals are organization-cluster bootstraps with 1,000 re-samples: `auc_pair` for TP-AUC, `paired_bootstrap` for
  macro-F1, as in section 3.
- Every pair below is added post hoc; none is in section 3's pre-listed set.
- Pooled out-of-fold AUC mixes five models' score scales. So every pair also reports its within-fold paired
  differences: the mean and the number of folds out of 5 with the pooled sign. A reading counts as "met" only if
  pooled and within-fold agree, i.e. the same sign in at least 4 of 5 folds; otherwise it is marked "pooled only".
- One model seed (0) unless stated, and the wording says so.

1. **Row-weighted content arms on all five official folds (part `official`).**

   Arms (weights 1 / rows-per-incident, as in section 9 item 3):
   - B0w: binary, scored by the maximum over the incident's rows;
   - B0mw: 3-class, scored by the mean;
   - B0mw-max: the same B0mw fit, scored by the maximum of its row P(TP). This is the same-aggregation partner of B0w.

   Seed spread: B0w and B0mw on fold 0 with seeds 1 and 2. The seed draws both the 1M-row sample and the model.
   Saved and reused: B0, B0m, S1, our base (the untuned content-only LightGBM).

   Pairs:
   - TP-AUC: B0w - our base, B0mw - our base, B0mw-max - our base, B0w - B0mw-max (the direct objective test), and
     B0w - B0 with the per-fold share of B0's deficit to our base that B0w closes;
   - macro-F1: B0mw - our base, B0m - our base, S1 - our base.

   Readings:
   (a) Section 10's clause "it is not the best content-only TP ranking", from B0w - our base:
       - kept with the five-fold numbers if the interval lies above 0;
       - "ties our content-only base in TP ranking" if the interval lies within +-0.02;
       - "not distinguishable from our base (point, interval)" if it otherwise includes 0;
       - "ranks TP below our content-only base" if it lies below 0.
   (b) Objective. These two readings are not exclusive; both are reported:
       - "needs the binary objective" if the B0w - B0mw-max interval lies above 0;
       - "the advantage does not depend on the binary objective" if the B0mw-max - our base interval or the
         B0mw - our base interval lies above 0.
       If neither holds, the objective caveat reads "the role of the objective is not separated (five folds)".
   (c) Section 10's sentence "Our content-only model is thus no weaker than these re-implementations" becomes "no
       weaker in macro-F1". It is kept if no 3-class content-only arm (S1, B0m, B0mw) exceeds our base in macro-F1
       with an interval above 0; otherwise it is restated with that arm and its difference.
   (e) Section 10's "Its deficit is a training choice" stays if the B0w - B0 interval lies above 0 and B0w closes at
       least half of B0's deficit in at least 4 of 5 folds; otherwise it is restated.

   Whatever the readings, section 10's fold-0 numbers ("0.873 vs our 0.853 on official fold 0") are replaced by the
   pooled five-fold numbers with intervals.

   Expectation, written now: the B0 - our base interval is about 0.1 wide, so (a) will most likely read "not
   distinguishable" and (b) will separate nothing.

   Stated with the readings:
   - B0mw fits 3 x 400 trees against B0w's 400;
   - our base is untuned, while B0w uses Baklizi's published parameters.

   Reproduction check: B0w on fold 0 within 0.002 of 0.8726.
2. **Identifier gain on unseen organizations (parts `draw0`, `draw1`, `draw2`).**

   Arms, every fold of each organization draw: B0w, B2w, B1, and B2-ids (B2 without Id, IncidentId and AlertId:
   content + entity IDs + OrgId). B0 and B2 come from the saved section-8 predictions. Draw 0 is refitted too, with a
   reproduction check: within 0.002 of 0.717 / 0.7117 / 0.618 / 0.7097. Seed noise: B0w and B2w on draw 1 with seed 1
   (sample and model).

   Label-free check, per draw and fold: the share of scored rows whose code is not the rare-value code 255, for OrgId,
   Id, IncidentId and AlertId. The plan review found it to be about 0 for all four on two draws. If it is at most 0.001
   everywhere, "no information about the scored organization reaches the model through identifiers" is stated as a
   fact by construction. The model readings then test only the mechanism.

   Readings per draw. G = B2 - B0, the identifier gain of section 8.
   (a) Weighted identifiers, from the B2w - B0w interval:
       - "add nothing beyond row weighting" if its upper end is below 0.5 G;
       - "carry more" if its lower end is above 0;
       - otherwise "not separable".
   (b) OrgId, from the share (B2-ids - B1) / G:
       - "OrgId carries the gain" if it is >= 0.8;
       - "carries at least half" if it is between 0.5 and 0.8;
       - "does not carry most of it" below 0.5.
       Also reported: B1 - B0 with its interval. Correction (c) of section 10 rests on B1 ~ B0.
   (d) Weighted content, from the share (B0w - B0) / G and the B0w - B2 interval:
       - "weighted content reaches the identifier level" if the share is >= 0.8 and the B0w - B2 interval includes 0
         or lies above it;
       - otherwise "falls short", with the share.
   (c) Descriptive: B0w - our base, with its interval. This compares a binary TP objective with our 3-class model.

   Across draws: draw 0 generated the hypothesis, so replication is counted on draws 1 and 2. Each sentence of
   section 10's adopted wording gets its own count: (d) for the first sentence, (a) for the second, (b) for the third.
   - 2 of 2: the sentence says "in three organization draws".
   - 1 of 2: it names the draws where it holds and the one where it fails.
   - 0 of 2: it says "on draw 0 only; not replicated on draws 1-2".
   "One model seed" stays in the wording. Correction (c)'s redundancy clause (the incident identifiers without OrgId,
   0.702) stays labelled draw 0.
3. **Localized readout of B4's deficit (official folds 0 and 2; part `b4`).**

   Facts from the saved predictions (plan review):
   - B4 matches B4m on folds 2 and 3, and loses on folds 0, 1 and 4;
   - 95-97% of each losing fold's AUC loss against B4m sits in 5 organizations;
   - on fold 0, OrgId 41 (519 incidents, 514 TP; 98.5% TP in training) gets a median TP-incident score of 0.000 from
     B4 and 1.000 from B4m.
   "The binary objective" is therefore not a candidate general cause, and that reading is dropped. The reference is
   B4m on the same fold (same sample, rows and seed; fold 0 0.9899).

   Fits, all on fold 0 unless stated:
   - B4 binary, seed 0, to 1,200 trees; predictions are read at 400 (the reproduction, within 0.002 of 0.9537), 800
     and 1,200 trees;
   - B4m, seed 0, read at 134 iterations (402 trees, equal total tree count) and at 400 (reproduction of 0.9899);
   - B4 binary at 400 trees with seed 1 (sample and model);
   - the same staged B4 fit on fold 2 (400 reproduces 0.9904). This shows whether more trees hurt where binary
     already matches.

   Readouts:
   - per-organization AUC loss against B4m on folds 0, 1 and 4 (saved predictions);
   - OrgId 41's median TP-incident score for every fit and read;
   - per-feature contributions (LightGBM `pred_contrib`) of the 400-tree seed-0 B4 on OrgId 41's scored rows;
   - the log-odds gap = mean over those rows of logit(B4m row P(TP)) - B4's raw score;
   - the number of OrgId 41 and DetectorId 32 rows in the 1M sample, with their TP share, and DetectorId 32's code;
   - memory-feature means of OrgId 41's scored rows against its sample rows.

   Readings:
   - "the sample": the seed-1 fit gives OrgId 41 a TP median above 0.5 and fold-0 TP-AUC within 0.005 of B4m;
   - "the tree count": the 1,200-tree read is within 0.005 of B4m and gives OrgId 41 a TP median above 0.5;
   - "a single feature drives OrgId 41's scores": one feature's mean contribution is at most -0.5 x the log-odds gap;
   - otherwise unread.

   Any cause wording says "on fold 0 (folds 0, 1, 4 lose; 95-97% of the loss in 5 organizations)".

## 12. Follow-up results and adopted wording (after the claim checks)

Results: `results/public_pipelines_followup.json` (rules of section 11, committed before computing; train-file labels
only; no test label is read).

3. **B4's deficit (localized readout, official folds 0 and 2; post hoc, one model seed per fit).**

   Where B4 loses to B4m (per-fold TP-AUC, from saved predictions):

   | Fold | B4 | B4m |
   |---|---|---|
   | 0 | 0.953 | 0.990 |
   | 1 | 0.956 | 0.988 |
   | 2 | 0.990 | 0.987 |
   | 3 | 0.989 | 0.990 |
   | 4 | 0.963 | 0.986 |

   B4 loses on folds 0, 1 and 4, not on folds 2 and 3. The loss is decomposed by pair counts, attributed to the TP
   incident's organization:
   - in each losing fold, 95-97% of the loss sits in 5 organizations, and 94-96% in two: OrgId 41 and 49 on fold 0,
     OrgId 8 and 49 on folds 1 and 4;
   - these three organizations are 96.5-98.6% TP;
   - in each losing fold, B4 scores hundreds of their TP incidents below 0.01. On fold 0 that is 477 of OrgId 41's and
     461 of OrgId 49's; B4m scores 210 TP incidents below 0.01, across all organizations.

   OrgId 41 on fold 0:
   - B4 gives its TP incidents a median score of 0.000; B4m gives 1.000.
   - On its 9,414 scored rows, B4's mean raw log-odds are at most -128. That is 149 below B4m's log-odds, which are
     clipped at 1 - 1e-9.
   - Three memory features push the log-odds down most: mean contributions -54, -52 and -39. No single feature reaches
     half of the gap.
   - The inputs are not shifted. The memory-feature means of these rows match those of OrgId 41's 5,736
     training-sample rows (99.8% TP), and DetectorId 32 carries the same code in both.

   Tree count, which does not matter:

   | Fit | 400 trees | 800 trees | 1,200 trees |
   |---|---|---|---|
   | B4, fold 0 | 0.9537 | 0.9537 | 0.9536 |
   | B4, fold 2 | 0.9904 | 0.9905 | 0.9904 |

   On fold 0, OrgId 41's median stays 0.000 at every tree count. B4m at an equal total tree count (134 iterations)
   reaches 0.9901.

   A refit with seed 1, changing the sample and the model seed together, scores 0.9872 on fold 0 against B4m's 0.9899.
   OrgId 41's median there is 0.9999. The pre-written reading "the sample" is met.

   Read with this one replicate: on fold 0 (folds 0, 1, 4 lose; 95-97% of the loss in 5 organizations), B4's deficit
   is an unstable binary fit. With seed 0 it collapses on one or two near-pure-TP organizations in 3 of 5 folds. The
   3-class fit on the same samples does not collapse, and neither does a seed-1 refit on fold 0. Unread:
   - whether the sample or the model seed matters;
   - whether the objective's role is to make such collapses possible;
   - why the fit produces such extreme scores on rows like its own training rows.

   Folds 1 and 4 were not refitted.

   **Correction to section 10 item 2.** In place of its last clause, "the cause is unread"; the section-8 scorecard
   line stays: "...the cause is localized (section 12 item 3). B4's official deficit (-0.019 [-0.038, -0.001]) sits in
   one or two near-pure-TP organizations in each losing fold (folds 0, 1, 4), whose TP incidents the binary fit scores
   near 0; folds 2 and 3 do not lose. On fold 0 a seed-1 refit (sample and model seed changed together) does not
   collapse (0.987 vs B4m 0.990). One replicate; the mechanism is unread." Not to be written: "seed-specific", "not
   the objective", "one organization" for fold 0, "near -150".

## 13. Post hoc: why the binary B4 fit collapses (rules written before computing; `python -m src.public_pipelines followup b4why`)

Section 12 item 3 leaves the mechanism unread.

The collapse is specific to B4. An independent plan review counted, from the saved official predictions, TP incidents
scored below 0.01 in near-pure-TP organizations (>= 95% TP, >= 100 incidents). Baklizi's own feature sets (B0-B3) use
the same binary objective, no leaf regularization and seed 0, and they have 0-16 such incidents per fold. B4 has
618-938 on folds 0, 1 and 4. So Baklizi et al.'s published numbers are not in question here.

The regime studied is a binary LightGBM with default leaf regularization (`lambda_l2 = 0`, `min_sum_hessian_in_leaf =
1e-3`), combined with near-separating organization-memory features. The candidate mechanism: on a near-pure leaf the
hessian p(1-p) is close to 0, so the leaf value -G / H can become extreme. Our own LightGBM models use `reg_lambda = 1`.
Train-file labels only. An independent plan review asked for a leaf-level readout, a seed control, a one-sided rule and
narrower wording; they are included.

Fits (B4 features, binary, 400 trees, Baklizi's parameters unless stated):
- F0: fold 0, seed 0, sample and model (a refit, which must reproduce 0.9537 within 0.002);
- R0, R1, R4: folds 0, 1 and 4, seed 0, with `reg_lambda = 1` (our models' setting);
- M1-M4: fold 0, sample seed 0, model seeds 1-4, unregularized. This is the collapse rate under a re-rolled fit path.

Collapse count: TP incidents of OrgIds 8, 41 and 49 scored below 0.01, summed. It is reported for every fit, and next
to B4's and B4m's saved predictions.

Readouts and readings:
- (a) F0's median score on OrgId 41's training-sample rows (in-sample) and on its scored rows:
  - "a fit failure, not a generalization failure" if the in-sample median is below 0.5;
  - otherwise "a generalization failure".
- (b) Leaf level, F0. Take the tree whose leaf contributions lower OrgId 41's scored rows' mean raw score the most. In
  it, take the leaf holding most of those rows, and report:
  - its value (stored after the 0.05 learning rate);
  - its weight (the sum of hessians) and its count;
  - the number of non-TP training-sample rows in it.

  Also reported: the minimum and maximum leaf value over all trees, and the mean raw score of OrgId 41's scored rows
  at iterations 1, 10, 50, 100, 200 and 400. Reading: "a near-zero-hessian leaf" if that leaf's weight is below 1 and
  its stored value is at most -1 (about -20 before the learning rate).
- (c) "reg_lambda = 1 removes the collapse on folds 0, 1, 4 (one seed each)" if, in 3 of 3 folds, R is not below
  B4m by more than 0.005 (one-sided) and R's collapse count is at most B4m's.
- (d) M1-M4:
  - the number of model seeds whose fit collapses (OrgId 41's TP median below 0.5);
  - "changing the model seed alone (sample fixed) does / does not remove the collapse on fold 0", from M1. M1 and the
    seed-1 refit of section 12 share model seed 1.
- Cause wording. "Unregularized near-zero-hessian leaves cause the collapse" is written only if all three hold:
  - (c) is met;
  - (b) reads "a near-zero-hessian leaf";
  - at least 2 of M1-M4 collapse, so that a recovery is not explained by re-rolling the fit path.

  Otherwise only the descriptive (c) sentence is written.
- Objective clause. If (c) is met, section 12's "whether the objective's role is to make such collapses possible" is
  restated: "with reg_lambda = 1 the binary fit matches the 3-class fit on folds 0, 1, 4 (one seed each). The binary
  objective alone does not produce the collapse (B0-B3, same setup, do not collapse). Why the unregularized 3-class
  fit stays milder is unread (B4m is not immune: 76 and 56 such incidents on folds 2 and 4)."

## 14. Results of section 13 (post hoc; after the claim check)

Results: `results/public_pipelines_followup.json`, part `b4why` (rules of section 13, committed before computing;
train-file labels only).

F0 reproduces B4 on fold 0: TP-AUC 0.9537 (saved B4 predictions: 0.9534) and 938 collapsed TP incidents, the same
count as the saved predictions (OrgId 41: 477, OrgId 49: 461).

**(a) Generalization failure.** The fit scores OrgId 41's training-sample rows at a median of 0.9999 and its scored
rows at 0.000. The reading is "a generalization failure".

**(b) A near-zero-hessian leaf.** The mean raw score of OrgId 41's 9,414 scored rows is +7.6 at iteration 200 and
-137.9 at 400. Tree 207 alone lowers it by 146.8 on average, about the whole drop. In that tree, 9,212 of the 9,414
rows fall in one leaf:
- its stored value is -150, about -3,000 before the 0.05 learning rate;
- its hessian sum is 0.001, LightGBM's `min_sum_hessian_in_leaf` floor (1e-3);
- it was built from 38 bagged rows;
- 50 of the 1M training-sample rows route to it, all non-TP.

The reading "a near-zero-hessian leaf" is met. Over all trees, stored leaf values range from -2,770 (a different leaf)
to +100.

**(c) reg_lambda = 1.** With our models' setting, reg_lambda = 1, the binary fit matches B4m:

| Fold | TP-AUC, reg_lambda = 1 | TP-AUC, B4m | Collapsed, reg_lambda = 1 | Collapsed, B4m | Collapsed, B4 |
|---|---|---|---|---|---|
| 0 | 0.9899 | 0.9899 | 0 | 0 | 938 |
| 1 | 0.9885 | 0.9880 | 0 | 0 | 856 |
| 4 | 0.9878 | 0.9856 | 2 | 55 | 618 |

The reading "reg_lambda = 1 removes the collapse on folds 0, 1, 4 (one seed each)" is met.

**(d) Model seeds.** With the sample fixed, unregularized fits with model seeds 1-4 do not collapse on fold 0: TP-AUC
0.9897-0.9899, OrgId 41's TP median 0.9999-1.000, 0 collapsed incidents. So changing the model seed alone (sample
fixed) removes the collapse on fold 0, where 1 of 5 model seeds collapses (seed 0). Other seeds were not tried on
folds 1 and 4, where seed 0 also collapses.

The pre-written cause wording needs at least 2 of the 4 seeds to collapse. None does, so it is not written.
Re-rolling the seed alone also removes the collapse on fold 0, so (c) does not separate the effect of regularization
from a change of fit path.

**Two inferences from (b), not measured.**
- **The leaf's rows were confidently wrong.** Without an L2 term, a leaf's value before the learning rate is -G/H.
  For a non-TP row the gradient is p and the hessian p(1-p), where p is the TP probability after the earlier trees. A
  value of -3,000 at H = 0.001 needs G ~ 3. Rows with p near 0 add about as much to G as to H. So at least 3 of the 38
  rows must have p >= 0.999: non-TP rows that trees 0-206 scored as near-certain TP.
- **Scored and training rows take different paths.** All 50 rows in the leaf are non-TP, and OrgId 41 is 99.8% TP. So
  at most about 11 of its 5,736 training-sample rows can reach this leaf, against 9,212 of its 9,414 scored rows. Its
  scored and training rows therefore differ on at least one split on the path. Their memory rate features match, but
  their count features do not (correction below).

Which rows and which split are involved is unread.

**Section 12 item 3's unread points become:**
- **Sample or model seed:** on fold 0 the model seed alone matters (4 of 4 other model seeds do not collapse; one
  sample).
- **The objective:** with reg_lambda = 1 the binary fit matches the 3-class fit on folds 0, 1 and 4 (one seed each).
  The binary objective alone does not produce the collapse: B0-B3, with the same setup, do not collapse. Why the
  unregularized 3-class fit stays milder is unread (B4m is not immune: 76 and 56 such incidents on folds 2 and 4).
- **The extreme scores:** on fold 0, OrgId 41's extreme scores come from one leaf at the hessian floor (tree 207). Why
  its scored rows reach a leaf that its training rows do not reach is unread.

**Practical note.** In one unregularized binary LightGBM fit (lambda_l2 = 0) with our organization-memory features, a
single leaf at the hessian floor took a value of about -3,000 before the learning rate. It drove 9,212 scored rows of a
99.8%-TP organization to near 0. A positive L2 penalty bounds such values: with reg_lambda = 1, a leaf's value before
the learning rate cannot exceed its row count in size (38 here). With reg_lambda = 1, as in our models, no collapse
occurred on the three affected folds (one fit each). On fold 0, four other unregularized model seeds did not collapse
either.

Not to be written: "rare", "regularization prevents / removes the cause", "memory features let ... collapse", "rows
that earlier trees score near 0", "the extreme scores come from one leaf" without "on fold 0, OrgId 41", or the cause
sentence.

**Correction to section 12 item 3.** The section-12 sentence "The inputs are not shifted. The memory-feature means of
these rows match those of OrgId 41's 5,736 training-sample rows" is wrong for the count features. Its source
(`followup_b4.json`, `memory_means_orgid41`) shows the rate features matching but the counts shifted:

| Feature | Scored | Training sample |
|---|---|---|
| m_orgsig_n_log | 7.48 | 7.21 |
| m_detset_n_log | 7.58 | 7.28 |
| m_ent_account_n_log | 3.20 | 2.89 |
| m_ent_account_keys_hit | 18.6 | 15.1 |

The count shift is about log(4/3): under nested memory, training rows count references in three folds and scored rows
in four. This shift is part of the design and was recorded when the memory was built (the count features shift at
scoring time; matched vs mismatched memory was checked with `src/check_mismatch.py`). On m_orgsig_n_log, 92.7% of
OrgId 41's fold-0 incidents lie above the maximum of its 2,135 training incidents. Corrected sentence: "Rate features
match; count features of the scored rows are shifted by about log(4/3), the nested-memory reference count (92.7% of
OrgId 41's fold-0 incidents above its training maximum on m_orgsig_n_log). DetectorId 32 carries the same code in
both." 

## 15. Post hoc: which rows and which split (rules written before computing; `python -m src.public_pipelines followup b4path`)

Section 14 leaves two inferences unmeasured. The second one, that OrgId 41's scored and training rows take different
paths, meets a recorded asymmetry. Under nested memory, training rows count references in three folds and scored rows
in four, so the count features shift at scoring time. `src/check_mismatch.py` built `memory_matched<k>.parquet`
(fold-k incidents with memory from three of the four training folds) and found the shift harmless on average for our
regularized model. This section measures whether it routes OrgId 41 into leaf 207-L9. It explains a cause; the nested
design is not reopened. An independent plan review asked for the counterfactual, conditional pass rates, a sufficiency
condition for (i), a join check and a leaf-identity assert; they are included.

**Refit identity.** One F0 refit: fold 0, seed 0. It must reproduce:
- 938 collapsed incidents;
- leaf 207-L9 with stored value -150 (+-0.01), count 38 and weight 0.001, holding 9,212 OrgId 41 scored rows.

If any of these fails, the run records it and the readouts below are void.

**Join check.** For every row of `baklizi_rows.parquet`, (OrgId, IncidentId) must equal the incident table's
(OrgId, IncidentId) at its `inc` index. Any mismatch reads "a row-to-incident join bug".

Readouts and readings:
- **(i) The leaf's rows.** For the 50 training-sample rows in 207-L9, report:
  - their TP probability after trees 0-206, their labels and their OrgIds;
  - G50 = the sum of p and H50 = the sum of p(1-p) over the non-TP rows.

  Reading "confirmed" if all three hold:
  - at least 3 rows have p >= 0.999;
  - G50 >= 2.9;
  - the summed hessian of the p >= 0.999 rows is <= 0.001.

  Otherwise "not confirmed".
- **(ii) The path.** The ancestor splits of 207-L9, from the model dump. A row reaches an ancestor node if LightGBM's
  own leaf assignment (`pred_leaf`) puts it in a leaf of that node's subtree. The hand evaluator of split directions
  only describes the splits; its agreement with `pred_leaf` must be exactly 1.0 for both groups, or the descriptions
  are void.

  For each split, separately for OrgId 41's training-sample and scored rows: the conditional pass rate (among the rows
  reaching the node, the share that follows the path) and the split's share of the total log(c_scored / c_train).
  - A split is "diverging" if its training conditional rate is <= 0.5 and its scored rate is >= 0.9.
  - If one diverging split carries more than half of the total log ratio, it is named. Otherwise the reading is
    "several splits", and the per-feature readings apply to each diverging split.
  - Per-feature readings: "a content feature" (Baklizi content column or hour); "a row-count feature"
    (`n_rows_alert`); "a memory feature" (memory column). For a memory feature, the value quantiles for training and
    scored rows and the share of scored rows above the training maximum are reported.
- **(iii) Counterfactual (same F0 model).** Fold 0's scored rows are re-scored twice:
  - (a) with every memory column swapped for `memory_matched0.parquet`, i.e. 3-fold memory as a training row of the
    same incident would get it;
  - (b) with only the memory columns among the diverging splits swapped.

  For each: the share of OrgId 41's scored rows reaching 207-L9, OrgId 41's TP-incident median, and the collapse
  count for OrgIds 8, 41 and 49 on fold 0. Readings:
  - "the nested count offset routes OrgId 41 into the leaf" if (b) drops the leaf share to <= 0.1 and the median to
    >= 0.5;
  - "3-fold memory as a whole" if (a) does so but (b) does not. This also removes information, so it is not the offset
    alone;
  - otherwise unread.

Optional descriptive: for content columns on the path, the share of vocabulary code 255 among training and scored rows.

## 16. Results of section 15, and two descriptive checks (`python -m src.public_pipelines followup b4extra`)

The claim check of section 15 ran two read-only checks in scratch. Before the report quotes them, they are recorded by
a descriptive readout with no fits and train-file labels only:
- OrgId 41's fold-0 values of m_ent_file_fp_min under nested and under 3-fold matched memory, and the nested / matched
  ratio over fold-0 incidents whose matched value is below 0.01;
- our own out-of-fold predictions (base+memory, untuned and tuned): per fold, the TP incidents scored below 0.01 in
  organizations that are at least 95% TP and have at least 100 incidents, and OrgId 41's fold-0 TP median.

**Results of section 15 (post hoc; after the claim check).** Results: `results/public_pipelines_followup.json`, parts
`b4path` and `b4extra`.

The refit reproduces leaf 207-L9 exactly: value -150, count 38, weight 0.001, 9,212 OrgId 41 scored rows, 938
collapsed incidents. The row-to-incident join is correct for all 9,465,497 rows.

**(i) The leaf's rows.** The 50 training-sample rows routed to the leaf all belong to OrgId 3, and none is TP. Four of
them had a TP probability >= 0.999 after trees 0-206 (G50 = 4.00, H50 = 0.0011). So the section-14 inference is
confirmed on these 50 rows; which 38 of them were in the bag is not recorded.

**(ii) Where the paths part.** OrgId 41's training and scored rows part at one split, on the memory feature
m_ent_file_fp_min (the lowest smoothed FP rate over the incident's file entities), threshold 0.00158.
- None of its 5,736 training-sample rows follows the path there, against 97.9% (9,212 of 9,414) of its scored rows.
- From the minimum to the 95th percentile, its training rows carry 0.0020-0.0021 and its scored rows 0.0015.
- This follows from the smoothing. A key's FP rate is (n_FP + 10 x 0.304) / (n + 10), which for a key with no FP
  references is 3.04 / (n + 10). The values therefore correspond to about 1,500 references (three training folds) and
  about 2,000 (four), a ratio of about 3/4.
- The 3-fold memory of `memory_matched0` gives these rows 0.00204-0.0021, the training values. Over all 12,941 fold-0
  incidents whose matched value is below 0.01, nested / matched has a median of 0.751 (5th-95th percentile
  0.728-0.791).

**(iii) Counterfactual.** Re-scoring with only this column swapped to the 3-fold memory of `memory_matched0`:
- none of OrgId 41's scored rows reaches the leaf;
- OrgId 41's TP median rises to 0.9999;
- fold-0 TP-AUC rises from 0.954 to 0.988 (B4m 0.990), with 2 collapsed incidents.

The pre-written reading "the nested count offset routes OrgId 41 into the leaf" is met.

On fold 0 (seed 0), the collapse therefore involves three conditions:
- the nested-memory reference shift, which moves a zero-count smoothed rate across a split threshold;
- a leaf holding non-TP rows of another organization, 4 of which earlier trees scored as near-certain TP;
- no L2 term, so the leaf's value reaches about -3,000.

Only the first was tested by a counterfactual, and only on this fitted model. Unregularized fits with model seeds 1-4
do not collapse, so these conditions do not produce the collapse in general. With lambda_l2 = 1, a leaf with the same
rows would have a value of about -3 before the learning rate.

**Correction to section 14** (and to its corrected sentence on section 12). The sentence "Rate features match" holds
for the means only. A smoothed rate whose class count is zero, or equal to its reference count, moves with the
reference count: as about 1 / references, or 1 - 1 / references. Under nested memory such rates therefore shift as
well as the counts. Section 14's practical note says "With reg_lambda = 1, as in our models". Our untuned LightGBM uses
reg_lambda = 1, but the tuned one uses 0.046 (`results/tune_lgbm.json`), so the note reads "With reg_lambda = 1, as in
our untuned LightGBM".

**Our pipeline.** The final model is trained on memory from four of five folds and scored on test rows with all five.
So the same shift applies (ratio about 4/5), to these rates as well as to the counts.
- In nested CV, `check_mismatch` found scoring with 4-fold memory better than with 3-fold matched memory: macro-F1
  difference -0.0038 [-0.0046, -0.0029], base+memory. That net figure also contains the information that matching
  removes.
- Our models are multiclass LightGBM with an L2 term: reg_lambda = 1 untuned, 0.046 tuned.
- Their out-of-fold predictions, untuned and tuned alike, have 0 / 1 / 0 / 0 / 2 TP incidents per fold scored below
  0.01 in the 44 organizations that are at least 95% TP and have at least 100 incidents (about 26,200 TP incidents per
  fold). OrgId 41's fold-0 TP median is 0.9999.
- The effect per organization was not read.

Not to be written: "needs", "the cause", "restores", "a smoothed rate near 0" without the zero-count condition, "for
our own models (reg_lambda = 1)".

## 17. Follow-up results: item 1 (after the claim check)

1. **Row-weighted content arms on all five official folds.** These are post hoc pairs, one model seed per fit. On fold
   0 the spread over three seeds, with sample and model changed together, is B0w 0.873-0.875 and B0mw 0.878-0.879.

   Weighting rows by 1 / rows-per-incident lifts Baklizi et al.'s content features in every fold. B0w reaches TP-AUC
   0.868 against B0's 0.790 (+0.078 [0.043, 0.136]) and closes 127-167% of B0's per-fold deficit to our base. Section
   10's "Its deficit is a training choice" is kept on five folds.

   Against our untuned content-only LightGBM (TP-AUC 0.841, macro-F1 0.683):
   - B0w: +0.027 [0.008, 0.044] TP-AUC;
   - the 3-class weighted arm B0mw: +0.030 [0.012, 0.047] TP-AUC and +0.028 [0.008, 0.048] macro-F1 (0.711);
   - each difference has the same sign in all five folds; the per-fold macro-F1 differences are +0.009 to +0.037
     (`official_macro_f1_per_fold`).

   The advantage does not depend on the binary objective. B0mw scored by the maximum is also above our base (+0.027
   [0.009, 0.045], all five folds), and B0w and B0mw-max differ by -0.0004 [-0.0010, 0.0001].

   The expectation written before the run, that the comparison would not separate, was wrong.

   Why B0mw scores above our base is unread: row-level training, Baklizi's published parameters against our untuned
   defaults, and 3 x 400 trees are not separated. Unweighted, the same 3-class arm B0m does not differ from our base in
   macro-F1 (+0.008 [-0.013, 0.031]).

   **Replacement for section 10's sentence** "Our content-only model is thus no weaker than these re-implementations,
   but it is not the best content-only TP ranking":
   "Re-implemented as published, both pipelines' content-only arms score at or below our content-only model. Our
   3-class adaptation of Baklizi et al.'s row-level LightGBM, with rows weighted by 1 / rows-per-incident, scores above
   it on official CV (post hoc, one model seed per fit): macro-F1 0.711 vs 0.683 (+0.028 [0.008, 0.048]) and TP-AUC
   0.871 vs 0.841 (+0.030 [0.012, 0.047]), in all five folds. Unweighted, the binary arm ranks TP below our model
   (0.790) and the 3-class arm ties it in macro-F1. Our content-only model is therefore not the strongest content-only
   baseline we ran. The memory results do not change: base+memory scores 0.928, and the memory gain over the keys does
   not use the content-only model. Against the stronger content-only arm, the content-to-memory gap is 0.217 instead of
   0.245 macro-F1. Whether row weighting also lifts a memory model is not tested."

   Stated with it: B0mw fits 3 x 400 trees against B0w's 400. Our base is untuned, while B0w and B0mw use the published
   parameters.

   **Corrections to section 10.**
   - In item 3, "the comparison favours B0w's objective" is superseded by reading (b).
   - In the not-to-be-written list, '..."one fold, post hoc"' becomes '..."post hoc, one model seed per fit, against
     our untuned base"'.

## 18. Post hoc: why B0mw scores above our content-only model - parameters or geography codes? (rules written before computing; `python -m src.public_pipelines followup baseparams`)

Section 17 leaves unread why B0mw (macro-F1 0.711) scores above our untuned content-only model (0.683). An independent
plan review of the first draft asked for the changes included here. It dropped the tree count as a candidate, since
both fit 3 x 400 trees. It also named a candidate the draft missed: B0mw's content columns include top-255 codes of
CountryCode, State and City. Under official CV an organization's incidents fall in several folds, so these codes can
act as organization proxies, which in our taxonomy is memory, not content.

The candidates:
- the LightGBM parameters. Ours: 127 leaves, colsample 0.5, L2 1, min_child_samples 50. Baklizi's: 63, 0.8, 0, 20.
- the representation: row-level training with 1 / rows-per-incident weights and categorical codes;
- the geography codes as organization proxies.

Arms, five official folds; one model seed each:
- **T:** our tuned LightGBM settings on our content-only features (`lgbm_tuned`, tuned for base+memory on a flat
  surface; it also changes the iteration count);
- **P:** Baklizi's parameters, multiclass, on our content-only features;
- **G:** B0mw without CountryCode, State and City.

T and P are refitted by `src.models.run_cv`; their rows in `results/models_cv.csv` are post hoc, and they are added
as `run_all` steps before `models summary`.

Readouts: macro-F1 per fold and pooled; TP-AUC; paired organization intervals against our base and against B0mw. Let
gap = B0mw - our base (0.028 macro-F1).

Readings:
- **Parameters.** Let best be the better of T and P, chosen on the same CV, a mild selection effect stated with it.
  - "our content-only model was held back by its parameters" if best closes >= 70% of the gap and the interval of
    best - B0mw includes 0;
  - "neither of two fixed settings closes 30% of the gap; parameters not excluded" if best closes < 30% and the
    interval of best - B0mw lies below 0;
  - otherwise "partly, the rest unread".
- **Geography.** Let retained = (G - our base) / gap.
  - "the lift rests on the geography codes" if retained <= 0.3 and the interval of B0mw - G lies above 0;
  - "not the geography codes" if retained >= 0.7;
  - otherwise "partly".
- **Ladder.** If the parameter reading is the first one, the H1 ladder is shown twice, with our settings and with the
  better ones; one rung is never swapped alone. Under the geography reading, section 17's "content-only" label for
  B0mw is restated as "content plus geography codes".

TP-AUC differences are reported next to each macro-F1 reading.

## 19. Follow-up results: item 2 (after the claim check)

2. **Identifier gain on unseen organizations, three draws** (post hoc pairs; one model seed per fit).

   **Label-free check.** No scored row carries a non-rare OrgId code: the folds are organization-disjoint, so this
   holds by construction. No scored row carries a non-rare Id or AlertId code either (measured). At most 0.08% carry a
   non-rare IncidentId code (0.01-0.08% per fold); these are incident numbers that also occur in training
   organizations. So no information about a scored organization reaches the model through identifier codes. This was
   checked for the seed-0 training samples; the seed-1 refits on draw 1 were not checked.

   Draw 0 reproduces section 10: B0w 0.717, B2w 0.712, B1 0.618, B2-ids 0.710. G = B2 - B0 is 0.091 / 0.100 / 0.085
   (draws 0 / 1 / 2). It is positive in 14 of 15 folds: +0.001 on draw 0 fold 4, -0.007 on draw 2 fold 3.

   (a) **Weighting B2.**

   | Draw | B2w - B0w | Upper end as a share of G | Folds with the pooled sign |
   |---|---|---|---|
   | 0 | -0.005 [-0.037, 0.026] | 0.29 | 3 of 5 |
   | 1 | +0.004 [-0.033, 0.034] | 0.34 | 1 of 5 |
   | 2 | -0.002 [-0.037, 0.032] | 0.38 | 3 of 5 |

   The upper end lies below 0.5 G in every draw. Weighting B2 by 1 / rows-per-incident adds no detectable gain over
   B0w, and a gain of half the identifier gain or more is excluded. Pooled only: the per-fold differences range from
   -0.053 to +0.057, and on draw 2 fold 1 (+0.057) the difference exceeds half that fold's gain (0.054).

   (b) **OrgId.** (B2-ids - B1) / G = 1.01 / 0.97 / 0.92. B2-ids - B1 is +0.092 [0.031, 0.165] / +0.097 [0.034,
   0.172] / +0.078 [0.032, 0.137], positive in 5 of 5 folds in every draw. Per fold it ranges from +0.001 to +0.205;
   the +0.001 is draw 1 fold 0, whose gain is 0.029. OrgId carries the gain. B1 - B0 is +0.001 / +0.006 / +0.007, with
   intervals including 0 (upper ends at most 0.32 G): the entity-ID columns do not carry it.

   (d) **Weighted content.** (B0w - B0) / G = 1.10 / 1.01 / 1.09. B0w - B2 is +0.009 [-0.020, 0.038] / +0.002 [-0.027,
   0.031] / +0.008 [-0.022, 0.036]. Weighted content reaches the identifier level. This is met on draw 0 (B0w - B2
   positive in 4 of 5 folds) and pooled only on draws 1 and 2 (3 and 2 of 5). B0w is below B2 in 6 of 15 folds (down to
   -0.042), and B0w - B0 is positive in 15 of 15 folds.

   Each reading holds on both new draws. (a) holds on the pooled intervals only in every draw, and so does (d) on draws
   1 and 2. The within-fold sign rule cannot confirm a no-difference reading.

   Seed noise on draw 1 (sample and model seed 1): B2w moves from 0.716 to 0.710 and B0w stays at 0.712; B2w - B0w is
   -0.002 [-0.042, 0.032].

   The training mechanism is unread. It is either the down-weighting of giant incidents, or the rare-organization code
   under which every new organization is scored.

   Descriptive: B0w - our base is +0.016 / +0.001 / +0.011, with intervals including 0 (a binary TP objective against
   our 3-class model).

**Replacement for section 10's organization-protocol wording:**

"In three organization draws, the identifier gain on unseen organizations comes from how the identifiers shape
training, not from information about the scored organization (one model seed per fit). No scored row carries a
non-rare OrgId code (the folds are organization-disjoint), and at most 0.08% carry a non-rare code of any identifier.
Yet OrgId by itself carries the gain: content + entity IDs + OrgId over content + entity IDs is +0.078 to +0.097 TP-AUC,
with intervals above 0 and positive in 15 of 15 folds. The content arm with rows weighted by 1 / rows-per-incident
reaches the same level without any identifier (TP-AUC 0.717 / 0.712 / 0.721 vs B2 0.708 / 0.711 / 0.714; pooled only on
draws 1-2, below B2 in 6 of 15 folds). Weighting B2 the same way adds no detectable gain (B2w - B0w intervals include 0
and exclude half the identifier gain; pooled only). Whether the gain works through down-weighting giant incidents or
through the rare-organization code under which every new organization is scored is unread."

**Correction (c) of section 10, scorecard clause:** "the entity-ID columns do not carry the gain (B1 - B0 +0.001 /
+0.006 / +0.007, intervals include 0; three draws); the identifiers are redundant (OrgId alone, or the incident
identifiers without OrgId, each carry the gain; the latter on draw 0 only); B2w ~ B0w (three draws, pooled only)."

**Section 10 "Not to be written", first entry replaced by:**
- "identifiers add nothing"; write "no detectable gain; half the gain excluded";
- "the identifiers act as row weighting" or "the gain is giant-incident absorption"; the mechanism is unread;
- "OrgId adds +0.08 to +0.10 in every fold".

## 20. Results of section 18 (after the claim check)

Post hoc; one model seed per fit; five official folds.

**Parameters.** Neither parameter arm moves our content-only model toward B0mw:

| Arm on our content-only features | Macro-F1 | vs our base, macro-F1 | vs our base, TP-AUC | Folds lower |
|---|---|---|---|---|
| T: settings tuned for base+memory (`lgbm_tuned`: 3 x 1000 trees, learning rate 0.032, 37 leaves) | 0.677 | -0.005 [-0.008, -0.003] | -0.004 [-0.006, -0.002] | 5 of 5 |
| P: Baklizi et al.'s parameters (3 x 400 trees, as our base) | 0.680 | -0.003 [-0.005, -0.001] | -0.001 [-0.002, 0.000] | 5 of 5 |

The better of the two is P, chosen on the same CV (a mild selection effect). It is 0.031 below B0mw: P - B0mw
-0.031 [-0.052, -0.011], TP-AUC -0.031 [-0.047, -0.014], 5 of 5 folds. It closes -10% of the gap. Reading: "neither of
two fixed settings closes 30% of the gap; parameters not excluded".

**Geography.** Removing the geography codes (CountryCode, State, City) from B0mw leaves its macro-F1 unchanged: 0.7107
vs 0.7106, B0mw - G -0.0001 [-0.0017, 0.0016], with mixed signs across folds. It lowers TP-AUC by 0.0035 [0.0018,
0.0064], about one eighth of the TP-AUC gap. Without them the arm stays above our base by +0.028 [0.009, 0.048]
macro-F1 and +0.027 [0.008, 0.044] TP-AUC, in 5 of 5 folds. Reading: "not the geography codes".

**Section 17's cause becomes:** the advantage of the row-weighted 3-class arm over our content-only model is not its
geography codes, and neither of two parameter settings closes it; parameters are not excluded. What remains is unread.
The arm differs from our model in several untested ways:
- row-level training with 1 / rows-per-incident weights (unweighted, the arm ties our base);
- top-255 categorical codes of detector, alert title, technique string, OS version and threat family, against our
  incident-level counts and indicators;
- hour of day;
- a rows-per-alert count taken across incidents and folds (in 40% of rows it includes other incidents' rows);
- averaging row predictions per incident instead of aggregating features first.

**For H1:** "Our content-only model scores 0.683. A row-level, row-weighted 3-class model of Baklizi et al.'s content
columns without geography codes reaches 0.711 (post hoc, one seed; its rows-per-alert input counts rows across
incidents)."

## 21. Post hoc: the rows-per-alert count and the hour (rules written before computing; `python -m src.public_pipelines followup alertcount`)

Section 20 names `n_rows_alert` as a candidate the earlier rules missed. It counts the rows of the same (OrgId,
AlertId) pair on all labeled train-file rows, so in 40% of rows it includes rows of other incidents, across folds. It
uses no label, but it is alert recurrence across incidents, close to what our project calls memory; our content-only
base has nothing like it. The hour of day is the second column our base lacks by design.

Arms, five official folds, one model seed each, the G code path (3-class, rows weighted 1 / rows-per-incident, mean
aggregation, no geography codes):
- G-a: G without `n_rows_alert`;
- G-h: G without `hour`.

Readouts: macro-F1 and TP-AUC, pooled and per fold, paired organization intervals against G and against our base.
Let gap = G - our base (+0.028 macro-F1). For X in {G-a, G-h}, retained(X) = (X - our base) / gap.

Readings, per arm:
- "the column carries the lift" if retained <= 0.3 and the interval of G - X lies above 0;
- "not the column" if retained >= 0.7;
- otherwise "partly".

If `n_rows_alert` carries the lift, section 17's and section 20's "content-only" label for the arm is restated as
"content plus cross-incident alert recurrence", and the H1 sentence of section 20 is restated.

**Amendments before the run (independent plan review).**

New arms:
- **G-w:** G with `n_rows_alert` replaced by the within-incident count, rows per (incident, AlertId). Dropping the column
  in G-a removes both the within-incident part, which is content, and the cross-incident part, which is memory-like.
- **G-ah:** G without both `n_rows_alert` and `hour`. The two columns could stand in for each other.

Label of G, whatever the result: G's inputs include a rows-per-alert count taken across incidents and folds. So
sections 17 and 20 call it "Baklizi et al.'s content columns plus a rows-per-alert count taken across incidents", not
"content-only". The run decides only whether the 0.711 survives without that input.

Seed check: if an arm's retained share lies within 0.2 of 0.3 or 0.7, the arm is refitted with model seed 1 (sample
fixed). If the two seeds give different readings, the reading is "seed-sensitive" and no wording follows.

Restatement and H1 rules:
- **G-a reads "the column carries the lift" and G-w reads "the column carries the lift" or "partly" against G:** the
  cross-incident part carries it. The arm is called "content plus cross-incident alert recurrence", and the H1 sentence
  gives our content-only model 0.683 next to G-a's macro-F1 as the row-level figure without alert recurrence.
- **G-a reads "the column carries the lift" but G-w reads "not the column":** the within-incident count suffices.
  The H1 sentence cites G-w's macro-F1 as the row-level content-only figure.
- **G-a reads "partly":** the H1 sentence cites both G (0.711, with the cross-incident count) and G-a (without it).
- **G-a reads "not the column" and the G-a - our base interval lies above 0:** the H1 sentence cites G-a's macro-F1 as
  the row-level content-only figure.

## 22. Post hoc: how the identifier gain works on unseen organizations (rules written before computing; `python -m src.public_pipelines followup rareorg`)

Section 19 leaves the mechanism unread. Two candidates:
- **(R) organization rarity.** Every new organization is scored under the code that training gives only rare
  organizations.
- **(W) incident size.** Training stops over-weighting giant incidents.

An independent plan review found that, in these data, the rare / frequent organization split is largely the small /
giant incident split. Rare organizations' training rows sit in incidents with a median of about 12 rows, frequent
ones' in about 250-290. So a rarity flag alone cannot separate R from W. The arms below include a size-matched control.

Arms: three organization draws, five folds each, one model seed, binary, unweighted, Baklizi's parameters, the same
1M-row sample and seed as the saved B0 / B2-ids, B1 = content + entity IDs:
- **B0o:** B0 + OrgId. This is the clean target: the OrgId gain without entity IDs.
- **B0r:** B0 + one binary column, "this row's OrgId code is not the rare-value code" (OrgId itself dropped). Every
  scored row has 0.
- **B0s:** B0 + one binary column, "this row's incident has at least T rows". T is set per fold on the training
  sample so that the 0 side holds the same row share as B0r's 0 side. Every scored row is forced to 0.

G'' = B0o - B0 is the OrgId gain over content.

Readings, per draw, then 2 of 3 draws:
- **The split.**
  - "a rare / frequent organization split reproduces the OrgId gain" if (B0r - B0) / G'' >= 0.7, the B0r - B0
    interval lies above 0 and the B0o - B0r interval includes 0;
  - "not reproduced" if the upper end of the B0r - B0 interval lies below 0.5 G'';
  - otherwise "partly". A shortfall of B0r against B0o may reflect that full OrgId codes can group the rare code with
    mid-size organizations, which one flag cannot.
- **R against W.**
  - "incident size suffices (W)" if the B0r - B0s interval includes 0 and (B0s - B0) / G'' >= 0.7;
  - "organization rarity adds beyond incident size (R)" if the B0r - B0s interval lies above 0 and
    (B0r - B0s) / G'' >= 0.3;
  - otherwise "the rare / frequent split and incident size are not separable".
- **Seed check.** As in section 21: if a share lies within 0.2 of 0.3 or 0.7, that arm is refitted with model seed 1.
  If the reading changes, it is "seed-sensitive".

Descriptive, no new fits: B0r - B0 and G'' broken down by the scored organization's incidents (below vs above the
median), from the saved predictions. R predicts a gain concentrated in small scored organizations; W predicts it
spread across sizes. Any link to section 10 item 4 (new organizations look like small ones) waits for this breakdown.

## 23. Results of section 21 (post hoc; one model seed per fit; five official folds; after the claim check)

Results: `results/public_pipelines_followup.json`, part `alertcount`. Seed check: G-w was refitted with model seed 1;
the other arms lay outside the window (G-h by 0.007), so they were not refitted.

| Arm | Macro-F1 | Against our base (0.683) | Against G (0.711) | Retained share | Reading |
|---|---|---|---|---|---|
| G-a: without the rows-per-alert count | 0.668 | -0.015 [-0.054, 0.015], lower in 5 of 5 folds; TP-AUC -0.012 [-0.038, 0.010] | 0.043 [0.023, 0.069] below | -0.52 | "the column carries the lift" |
| G-h: without the hour | 0.708 | - | G - G-h +0.003 [-0.002, 0.009] | 0.91 | "not the column" |
| G-ah: without both | 0.666 | as G-a | - | - | - |
| G-w: count within the incident (rows per incident and AlertId) | 0.699 | +0.016 [-0.006, 0.037], higher in 4 of 5 folds; TP-AUC +0.015 [-0.005, 0.030] | 0.012 [0.005, 0.022] below, 5 of 5 folds | 0.57 | "partly" |

Without the rows-per-alert count, the row-weighted arm does not score above our content-only model. Model seed 1 gives
G-w the same reading (0.699, retained 0.58).

The count therefore acts in two parts.
- **Within the incident.** Counting the alert's rows inside the incident (content) lifts the arm from 0.668 to 0.699
  (descriptive), to a level not separated from our base.
- **Across incidents.** Counting the same alert's rows in other incidents adds +0.012 [0.005, 0.022]. This is the only
  part of the lift separated from noise.

The cross-incident count is taken over all labeled train-file rows, so it also counts rows of later incidents and of
other scored incidents. It uses no label, but a deployed system could count only past rows. Whether a past-only count
keeps the +0.012 is not tested.

By the rule of section 21 (G-a carries the lift, G-w partly), the arm is named "Baklizi et al.'s content columns plus
cross-incident alert recurrence".

**H1 sentence** (replaces section 20's "For H1"): "Our content-only model scores 0.683. A row-level, row-weighted
3-class model of Baklizi et al.'s content columns scores 0.668 without a rows-per-alert count (-0.015 [-0.054, 0.015]
against ours) and 0.699 with the count taken within the incident (+0.016 [-0.006, 0.037]). It scores 0.711 (+0.028
[0.009, 0.048]) only with the count taken across incidents and folds, a label-free form of alert recurrence (post hoc,
one model seed per fit). No content-only arm we ran is detectably above our content-only model. The part of the
row-level arm's lift that is separated from noise (+0.012 [0.005, 0.022]) needs alert recurrence across incidents."

**Corrections to earlier sections.**
- **Section 17's replacement sentence.**
  - After "Baklizi et al.'s row-level LightGBM", insert ", whose inputs include a rows-per-alert count taken across
    incidents and folds,".
  - "Our content-only model is therefore not the strongest content-only baseline we ran." becomes: "Without that count
    it does not score above our content-only model (0.668, -0.015 [-0.054, 0.015]); with the count taken within the
    incident it scores 0.699 (+0.016 [-0.006, 0.037]), not separated from ours (section 23)."
  - "Against the stronger content-only arm, the content-to-memory gap is 0.217 instead of 0.245 macro-F1." becomes:
    "Against the within-incident arm (0.699), the content-to-memory gap is 0.229 instead of 0.245 (point estimates; the
    two content arms are not separated)."
- **Section 20's cause paragraph.** "What remains is unread. The arm differs ... untested ways:" and its list become:
  "Section 23 reads it: the advantage rests on the rows-per-alert count, not the hour. Without the count the arm does
  not score above our base. With a within-incident count it is not separated from our base. The separated remainder
  (+0.012 [0.005, 0.022]) needs rows of the same alert in other incidents. Unread: why the arm without the count is
  lower in 5 of 5 folds, and how much of the within-incident lift comes from row weighting, top-255 codes or prediction
  averaging."
- **Section 19's replacement wording.** After "reaches the same level without any identifier", add: "(its inputs include
  the rows-per-alert count taken across incidents, in organization draws across the scored organization's own
  incidents; its role there is not tested)". Section 22's arms carry the same input. This is disclosed when section
  22's results are read; its rule is not changed.

## 24. Results of section 22 (post hoc; one model seed per fit; three organization draws; after the claim check)

Results: `results/public_pipelines_followup.json`, part `rareorg`. "Rare" means an OrgId code outside the 255 most frequent
organizations of the training sample (13-16% of training rows per fold); every scored row carries it. G'' = B0o - B0 =
0.089 / 0.093 / 0.081 TP-AUC (draws 0 / 1 / 2).

**The split.** The rarity flag B0r reaches 1.06 / 1.04 / 1.09 of G''. B0r - B0 is +0.094 [0.040, 0.161] / +0.096
[0.037, 0.170] / +0.089 [0.047, 0.147]; B0o - B0r is -0.005 [-0.015, 0.003] / -0.003 [-0.014, 0.006] / -0.008 [-0.019,
0.004]. Reading, 3 of 3 draws: "a rare / frequent organization split reproduces the OrgId gain".

**R against W.** The size flag B0s ("the row's incident has at least T rows", T = 4-5 set on the training sample, every
scored row set to 0) reaches 1.00 / 0.88 / 0.89 of G''. B0r - B0s is +0.005 [-0.017, 0.027] / +0.014 [-0.017, 0.044] /
+0.016 [-0.005, 0.038], with the pooled sign in 2 of 5 folds in each draw. Reading, 3 of 3 draws: "incident size
suffices (W)".
- **Seed check.** B0s's shares on draws 1-2 lay in the window. Refitted with model seed 1 they are 0.87 / 0.93, and the
  reading recomputed with the refits is unchanged. B0r's shares lay outside the window.
- **What the intervals leave open.** The upper ends of B0r - B0s are 0.30 / 0.47 / 0.47 of G''. An addition of
  organization rarity beyond incident size of up to about half the gain is not excluded.

**Matching (observed after the run; descriptive).** Incident sizes are integers, so the cut cannot always hit the 14%
target:
- In 4 of 15 folds (draw 0 fold 1, draw 1 fold 3, draw 2 folds 1-2), T = 4 put 7-8% of training rows on the 0 side
  (incidents of at most 3 rows). In the other 11 folds, T = 5 put 12-15%.
- B0s's shortfall sits in those 4 folds. There B0s - B0 is +0.007 to +0.013 against a G'' of +0.067 to +0.116 in the
  same folds, and B0r - B0s is +0.064 to +0.103.
- In the other 11 folds, B0r - B0s ranges from -0.041 to +0.014 (mean -0.014 in each draw).

The size flag's effect therefore depends on where the cut lies.

**What this shows.** An arm with no organization information reaches 0.88-1.00 of the OrgId gain on unseen
organizations, not detectably below the rarity flag. That arm is a training-only flag for incidents of at least T rows,
with every scored row placed on the small-incident side.
- Not read: how the model uses the flag, and how far the two flags agree on training rows.
- Not tested: whether placing every scored row on the small side is needed, as opposed to giving scored rows their own
  size.
- All arms carry the rows-per-alert count taken across incidents. In organization draws it counts across the scored
  organization's own incidents (section 23). Its role here is not tested.

**Descriptive, by the scored organization's number of incidents (no intervals).** Organizations at or below the median
hold 6,378 of 636,397 scored incidents (1.0%):

| Scored incidents in | B0r - B0 | B0o - B0 |
|---|---|---|
| Organizations at or below the median (1.0%) | +0.245 to +0.252 | +0.244 to +0.252 |
| The other organizations (99.0%) | +0.086 to +0.093 | +0.078 to +0.090 |

Section 22 wrote that R predicts a gain concentrated in small organizations and W a gain spread across sizes. The gain
is about three times larger in small organizations, but it is at full size in the large ones. B0s was not broken down
this way and the per-group B0 level is not reported, so the breakdown does not separate R from W.

**Replacement for section 19's last sentence** ("Whether the gain works through down-weighting giant incidents or
through the rare-organization code ... is unread."): "Organization rarity is not required. A training-only
incident-size flag, with every scored row on the small-incident side and no organization information, reaches
0.88-1.00 of the OrgId gain (section 24; three draws, one model seed; rarity adding up to about half the gain is not
excluded). Two label-free uses of incident size thus reach the OrgId level: weighting rows by 1 / rows-per-incident, and
this flag. How the model uses incident size is unread."

**Added to section 10's "Not to be written" list:**
- "the model learns a small-incident branch";
- "the gain is the down-weighting of giant incidents";
- "organization rarity plays no role";
- "the size flag matches the rarity flag in every fold".
