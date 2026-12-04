# Stage 4, LIFECYCLE: registered test run - scored results

The run followed docs/stage4_lifecycle_test_preregistration.md and was run once (`python -m src.lifecycle test_run`,
ONCE, 688 s, git head 0bbd1f9 = pushed, clean tree; results/lifecycle_test.json + lifecycle_test_orgs.csv.gz): 302,701
test incidents, 3,982 orgs, 190 >= 300. The pre-registration file is unchanged; this file holds the scoring of its
section 5 and the result wordings. Wordings are copied verbatim from the project's research journal (not part of the repository) (hard line breaks
removed).

## 1. Expectations T1-T8 (scored)

Recorded scoring: T1 RIGHT, T2 RIGHT, T3 RIGHT, T4 RIGHT (all four intervals below 0), T5 RIGHT, T6 RIGHT, T7 RIGHT, T8
RIGHT (descriptive). Same events re-sampled: robustness, not new events.

- T1 RIGHT. alpha 1% primary (60 >= 30 switched on in the >= 300 test band): betting open 60 / 190 on (31.6%), median
  535 graded labels, min would-be-closed at switch-on 255; check: min elig_at_on 255 primary / 257 past-only, min graded
  labels 295; peeking goes below the floor, min 230.
- T2 RIGHT. TP share among closed (>= 300) 0.159% [0.048, 0.380], without stratum 0.074% [0.030, 0.130].
- T3 RIGHT. Holm all orgs: betting 1 / 59 closing, global open 14 / 1,835, global closed 22.
- T4 RIGHT (all four intervals below 0). alpha 1%: PRIMARY selected minus iteration-1 closed loop, missed per 1,000: all
  -0.132 [-0.243, -0.048]; without stratum -0.079 [-0.151, -0.023]; without stratum + dev burst orgs -0.077 [-0.149,
  -0.020]. alpha 5%: PRIMARY -0.876 [-1.332, -0.517] (without stratum -0.824 [-1.322, -0.437]). Missed TPs (all orgs):
  iteration-1 closed 107, selected 67, open 86; workload 836 vs 820 / 1,000; closed share 17.3 vs 18.0%.
- T5 RIGHT. Betting 60 switched on. Peeking 65, Bonferroni 39 (878 labels), fixed-n 41 (768).
- T6 RIGHT. Past-only pool 59. Primary pool: 60 of 190.
- T7 RIGHT. 5%: betting 145 / 190 (76%), 0.488% [0.267, 0.741]; global open all orgs 2.72% (Holm 82), global closed
  5.66% (Holm 187; >= 300 band 4.47% [2.33, 7.75]); selected all orgs 0.394%.
- T8 RIGHT (descriptive). Org 85 (test): 1% selected on day 6, OFF day 11, closed 251, 49 TP closed, 45 missed, 19
  audits; open loop 43 missed; 5% on day 4, not off, 49 missed.

Remarks recorded when the scoring was checked: (i) the PRIMARY sign was nearly built in (the selected monitor closes
almost a subset of iteration 1's closes; at 1% only 10 orgs change and none gets worse - 85 / 18 / 109 give -10 / -8 /
-6; at 5% 55 change, none worse, org 52 gives -57 of -265) -> report it as a SIZE and a PRICE, not as "the monitor
helps"; (ii) 1% carried by few orgs: org 85 = 45 of 67 missed; (iii) T2 / T7 bars loose; point estimates matched the
thinned predictions (31.6 vs 30%; 0.159 vs 0.16%; -0.13 vs -0.095). Weakening facts: TP loss after switch-on on test,
open loop: 24.2% (86 / ~356) vs 16.2% dev (without stratum 12.1% vs 9.1%); org 85 on test: selected 45 missed vs open
loop 43 (closed-loop cost), switch-off saved 10 of 40 (dev 32 of 48), at 5% never stopped (the single Holm-significant
org under the selected monitor); global closed 5% all orgs 5.66% [4.00, 7.64] covers alpha -> the failure is per
organization (187 Holm vs 1), NOT pooled; global vs betting = different operating point (global open 1%: closes 55.8% at
0.47%, 799 missed, 14 orgs over; betting closes 17.9% at 0.16%, 86 missed): report both columns. Workload premium on
test +1.9% / +7.9% (dev +3.7% / +12%).

## 2. Headline (development and test)

> "On GUIDE's 17-day development streams (train split only), an anytime-valid betting test per organization (alpha 1%,
> delta 0.1) switched auto-closing on for 119 of the 350 organizations with at least 300 incidents (34%). After
> switch-on they closed incidents at a pooled TP share of 0.14% [org-cluster 95% 0.05, 0.33]. This is an oracle readout
> from analyst grades a deployed SOC would not see. The test guarantees only that an organization whose TP probability
> is at least alpha at every step is switched on with probability at most 10%; it does not cover changes after
> switch-on. One organization-wide burst after switch-on carried half of the closed TPs. A failure analysis done after
> the fact traced the extra misses to closed incidents no longer feeding memory. A second iteration, specified on
> development data after that failure was known, added three things: closing only detector sets graded before switch-on,
> 5% random audits, and a switch-off test with a bet grid fixed from a data-free law. It cut missed TPs on the
> development streams by 40% / 47% (alpha 1% / 5%) at +3.7% / +12% analyst workload. One pre-registered run on the
> official test split repeated every registered expectation. That split re-samples incidents of the same organizations,
> days and events, so the run shows robustness to incident re-sampling, not to new events."

## 3. Test sentence

> "In the single registered run on the official test incidents, about half the development volume, 60 of 190
> organizations with at least 300 test incidents switched on at alpha 1% (31.6%). They closed at a pooled TP share of
> 0.16% [0.05, 0.38], or 0.07% [0.03, 0.13] without the nine organizations of known development events (oracle readout).
> The selected monitor missed 67 TPs vs 107 for the iteration-1 closed loop: -0.13 per 1,000 incidents [-0.24, -0.05],
> and -0.08 [-0.15, -0.02] without those organizations. At 5% it missed 410 vs 675: -0.88 [-1.33, -0.52]. The cut came
> from 10 / 55 organizations, and no organization missed more. The price was 15.5 / 48 more analyst-handled incidents
> per 1,000 (836 vs 820; 657 vs 608), about 117 / 55 per TP not missed. Of the TPs that arrived after switch-on in
> switched-on organizations, the monitor still closed without audit 18.8% at 1% (5.9% without the known-event
> organizations) and 7.0% at 5% (3.6%). Organization 85 repeated its development burst. It switched on at the minimum
> evidence the test allows (255 labels, day 6), was switched off on day 11 (the day after the burst, the earliest a
> monitor can act when grades are visible the next day), and still had 45 of its 49 closed TPs missed. That is two
> thirds of all missed TPs at 1%. At 5% it was not switched off (49 missed)."

## 4. Qualifiers

> grades assumed visible the day after an incident's last day; 17-day window; per-org step-wise guarantee; post hoc =
> failure analysis (a)-(e), detector v2, trigger what-if, forecast split, iteration 2 designed after org 85 was known;
> org 85's test switch-off is NOT independent evidence (designed after it, same event re-sampled); the only evidence on
> new bursts is the dev injection study. Never "safe", "validated", "confirmed on unseen data", "significantly better",
> "guaranteed TP share <= 1%"; say "held under incident re-sampling".
