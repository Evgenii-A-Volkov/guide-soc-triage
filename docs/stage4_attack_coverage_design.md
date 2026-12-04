# Stage 4, (g): attack-level coverage of missed TPs - definition (frozen before any coverage number)

Question. A TP incident that is auto-closed and never audited is a missed TP. Was the same attack still in front of an
analyst through another incident? GUIDE has no attack id, so "same attack" is approximated by a shared rare entity in a
time window. The readout is DESCRIPTIVE and an ORACLE readout (it uses analyst grades a deployed SOC would not see). It
never supports "the real risk is lower": a linked missed TP is still an incident no analyst looked at; at best an
analyst handled a related one and did not necessarily connect them.

Nothing below was computed before this note was committed. Inputs already known when writing it: the number of missed
TPs of each policy (stage 3, LIFECYCLE), the shared-alert statistic (45.2% of train TPs share an (OrgId, AlertId) with
another TP incident, LOG 2026-12-02), the shape of the tables (evidence rows, placeholder ids already NULL), and that at
alpha 1% on test organization 85 carries 45 of the selected monitor's 67 missed TPs. Plan reviewed by the observer
(LOG "OBSERVER PLAN REVIEW (g)"); changes 1-9 of that review are written in below.

## 1. Objects

- Evaluated set E: the incidents a readout runs on (section 3). Links are searched ONLY inside E (a neighbor outside E,
  e.g. a train incident for a test readout, does not count). E is a sample of the incidents of the same events (test E
  is about a third of them; the development streams exclude the test split and the calibration slice), so every linked
  share is LOWER than it would be in a full stream and depends on how dense E is: development and test shares must not
  be compared with each other.
- Policy P on E gives per incident: closed (auto-closed) and audited (closed but graded by a random audit).
  Handled = not closed, or audited. Missed TP = TP and closed and not audited.
- Entity values: every non-NULL value of the 22 entity columns of the 8 entity families used by memory
  (src/memory.py FAMILIES: account AccountSid / AccountUpn / AccountObjectId / AccountName; device DeviceId /
  DeviceName; file Sha256 / FileName / FolderPath; ip IpAddress; url Url; mail NetworkMessageId; cloud_app
  ApplicationId / ApplicationName / OAuthApplicationId / ResourceIdName; registry RegistryKey / RegistryValueName /
  RegistryValueData), from any evidence row of the incident (Impacted and Related). A value matches only the same
  column (ids of different columns are different spaces).
- Rare value: (OrgId, column, value) appears in at most max(20, 1% of the organization's non-TP train incidents)
  distinct NON-TP incidents of that organization in the train split. Computed on train (development) only. For
  readouts on train this uses grades of E itself (acceptable: the readout is an oracle readout anyway). A value not
  seen in train is rare; on test this can admit a value that is common in test but absent from train, so the share of
  links resting ONLY on values unseen in train is reported. Non-TP incidents only, so that an attacked entity is not
  made "common" by its own burst; the filter removes entities common in the organization's benign traffic.
- Time link at window w: the intervals [first_seen - w, last_seen + w] of i and [first_seen, last_seen] of j overlap.
  w in {6, 24, 72} hours; PRIMARY w = 24 h.
- Link(i, j, w): i != j, same OrgId, both in E, at least one shared rare entity value, time link at w.
- Sibling: j in the same alert component as i (splits.parquet component_all: incidents chained by a shared
  (OrgId, AlertId), transitively, over train and test). Sibling links are EXCLUDED from the primary readout (this only
  removes links: conservative) and reported as their own tier.

## 2. The quantity

- PRIMARY: "linked to a handled TP (rare entity, +-w h)": there is a j with Link(i, j, w), j not a sibling of i, j TP,
  j handled under P. In numbers, tables and figure labels it is always called that; "covered" appears only as a section
  title. Never a "net / effective / adjusted" missed count; linked TPs are never subtracted from missed TPs.
- Split of the primary linked count: by how j was handled (j never closed vs j audited; an audited j is audit luck),
  and by timing (some linking j with first_seen before i's first_seen vs only after).
- Tier "sibling only": not primary-linked, but a TP handled sibling exists.
- Secondary, WEAK (close to saturated in busy organizations): a non-sibling linked j handled with any grade.
- Ceiling (policy-free): a non-sibling linked TP j, handled or not.
- Also reported: missed TPs with no entity value at all, with no rare value, and the share of primary links that rest
  only on values unseen in train.
- CHANCE LEVEL (placebo): the same primary link computed for incidents the same policy closed correctly (non-TP,
  closed, not audited; seeded sample of 10,000 if more). The missed-TP linked share is always shown next to the placebo
  share. In R0, the same for a sample of the non-TP incidents of E, and the ratio P(TP neighbor | TP) / P(TP neighbor |
  non-TP).
- Organization concentration: every share given as counts first and as a pair, all organizations / without
  organization 85; on test also without the nine organizations of known development events (the TEST SENTENCE
  stratum); the number of organizations contributing linked missed TPs. Organization-cluster bootstrap 95% intervals
  (1,000 draws, seed 0) are shown but are UNINFORMATIVE when one organization carries most of the missed TPs.

## 3. Readouts

R0 (policy-free redundancy) on E = the development streams (the 636,397 incidents of R2-development), so that R0 is the
ceiling of R2-development on the same E: share of TP incidents with a ceiling neighbor (non-sibling TP) and with a TP
sibling at w = 6 / 24 / 72 h, and the same for non-TP incidents (chance level). Effort cap: seeded samples of 20,000 TP
and 20,000 non-TP incidents (seed 0).

R1 (stage 3): the registered policy "ltt model blind", alpha 1% (thresholds of results/auto_close.json; 0.1% and 0.5%
secondary) on the official test incidents, E = official test. Scores = the stage-3 official test scores
(src.auto_close.official_scores). Guard: closed and TPs closed equal results/auto_close.json exactly.

R2 (LIFECYCLE), alpha 1% and 5%, iteration-1 closed loop and the selected monitor (eps 5%, m = 1, law bets), by the
registered run's code path (src.lifecycle c_main: test_folds -> within-organization chain scores -> simulate with seed
0, development grids); only these four runs:
- development, E = the development streams (636,397 incidents), mode "train" = the dry run c_devcheck. Guard: for
  every band without a stratum suffix, missed_tps, switched_on, closed_share and switched_off, and the known-dev-event
  records (org, on_day, off_day, closed, tpc, tp_hidden), equal results/lifecycle_c_devcheck.json (no per-organization
  development table exists; band "n 0+" = selected 175 / 1,129, iteration 1 295 / 2,298). Study B's real-stream
  numbers (178 / 1,212; 295 / 2,307) differ only by the within-day tie-order seed (LOG).
- official test, E = the test streams (302,701 incidents). DISCLOSURE: the test labels were already read by the
  registered run; this is a post-hoc descriptive re-derivation of its per-incident closes (same code, grids, scores,
  seed; src/lifecycle.py unchanged since the run), not a new test, and no expectation scored on it is a confirmation.
  Guard: per organization closed, tpc, tp_hidden, audited, on_day and off_day equal results/lifecycle_test_orgs.csv.gz
  (primary pool; selected 67 / 410, iteration 1 107 / 675).
- Organization 85 reported on its own (development and test).
All guards abort before any number is written; the run refuses a modified tracked file and records the git commit.

Departure from the re-plan (LOG 1554, "covering set fixed = P(TP) above the largest grid lambda"): every readout now has
a concrete policy, so the covering set is the incidents actually handled under it; R0 uses the policy-free ceiling.

## 4. Expectations (written before any number; descriptive, scored RIGHT / WRONG for honesty only)

- X1: at 24 h, a TP handled sibling exists for at least 30% of the missed TPs of R1.
- X2: the PRIMARY linked share among missed TPs is below 50% at 24 h in R1 and in R2 (test, alpha 1%).
- X3: the PRIMARY linked share rises with the window (6 < 24 < 72 h) in every readout.
- X4: in R2 the selected monitor's missed TPs are linked at least as often as iteration 1's. If RIGHT, the split by
  organization says whether it comes from organization 85 or from the rest.
- X5: the missed-TP linked share is above the placebo share in R1 and in R2-test at alpha 1%.

## 5. Wording rules

"Linked to a handled TP (rare entity, +-w h)"; never "detected", "caught", "covered" in a number, "the attack was
handled", "the real risk is lower", "safe". Oracle readout. Entity sharing is a proxy for the same attack
(pseudonymised ids, noised timestamps: obfuscation, not differential privacy). A claim check by the observer comes
before any number goes into the report or the progress page.

## 6. Output and effort

src/attack_coverage.py (`python -m src.attack_coverage`), results/attack_coverage.json, tests for the link logic on a
synthetic table, run_all step after the lifecycle steps, README step 28. Links are computed only from the evaluated
query sets (missed TPs, placebo samples, R0 samples), never over all pairs. Budget: the bounded addition (R1 + R2) half a
day, the whole of (g) one day; on overrun, drop the 6 / 72 h windows before the placebo.
