# Friday designation freshness audit

**Measured:** archive frozen at 2026-12-18T15:00:08+00:00. Command: .tools/uv.exe run --no-sync
python scripts/lead64_freshness_audit.py --as-of 2026-12-18T15:00:08+00:00.

**Inferred decision:** no audited source has demonstrated a fresh final Friday team report at a
Friday cutoff. Capture time dates the fetch, not the report. Retain the kickoff guard and defer
an earlier freshness cutoff pending source-native evidence. This is a provenance finding, not a
signal closure or an estimate of predictive value.

## Fixed protocol and denominators

Protocol saved in docs/lanes/lead64-friday-designations.md before measurement. One descriptive
audit; zero outcome looks, fits, selected parameters, or folds. In-sample/out-of-sample gaps and
probability_positive do not apply to this timestamp/identity census. No signal is rejected for
an interval crossing zero.

All available captures through the freeze are inventoried. Tables use report season 2026; bulk
historical seasons are counted separately. Weekday is Eastern capture weekday. Weekly key:
season/week/team/player. Headline key: URL/player, with no official report week. Inactive key:
team/player; the parser's caller-assigned week is not source-native evidence. Rows include blank
game statuses. All weeks in a cumulative release remain separate keys.

First means a nonblank designation without one in the preceding capture, including the initial
local baseline and blank-to-status changes; it is not publication time. Changed and Same require
a nonblank designation in consecutive captures. Cleared is status-to-blank. Practice separately
counts practice-status changes on matched rows. Reappearance after an absent row is separate in
scratch output. Same/(Changed+Same) has a descriptive 95% Wilson interval; repeated captures are
correlated, so these are not independent-game intervals. Unchanged does not itself mean stale.

## Source and capture coverage

| Source | Captures/pages | First capture UTC | Last capture UTC | Empty | Rows with native update field | Official report-to-capture lag |
| --- | --- | --- | --- | --- | --- | --- |
| NBC Sports headlines | 588 | 2026-09-10T02:52:33.878893+00:00 | 2026-12-18T13:00:52.740676+00:00 | 2 | 88075 | unknown; n=0 official pairs |
| NFL.com inactives | 183 | 2026-09-06T15:35:20+00:00 | 2026-12-18T00:35:45+00:00 | 183 | 0 | unknown; n=0 official pairs |
| NFL.com weekly | 3 | 2026-08-21T22:34:01+00:00 | 2026-08-25T19:42:02+00:00 | 3 | 0 | unknown; n=0 official pairs |
| RotoWire inactives | 133 | 2026-09-24T18:46:17+00:00 | 2026-12-18T00:35:45+00:00 | 37 | 0 | unknown; n=0 official pairs |
| nflverse | 234 | 2026-08-26T12:28:53+00:00 | 2026-12-18T14:01:06+00:00 | 2 | 0 | unknown; n=0 official pairs |
| Sportradar | 0 | -- | -- | -- | -- | no local snapshot |

**Measured:** other-season weekly row observations: NFL.com weekly: 17,483; nflverse:
21,230,853. NFL.com has historical backfill and empty current-season attempts. Historical
date_modified and fetch times cannot measure current Friday latency.

## Designation transitions by source and weekday

**Measured:** capture-row observations, not unique players or games. Missing weekdays have no
archived capture for that source.

| Source | ET weekday | Captures | Rows | First | Changed | Same | Cleared | Practice | Same share, 95% Wilson |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NBC Sports headlines | Monday | 84 | 13795 | 42 | 0 | 13753 | 0 | 0 | 13753/13753 (100.0%; 95% 100.0-100.0%) |
| NBC Sports headlines | Tuesday | 28 | 4723 | 52 | 0 | 4671 | 0 | 0 | 4671/4671 (100.0%; 95% 99.9-100.0%) |
| NBC Sports headlines | Wednesday | 85 | 13779 | 50 | 0 | 13729 | 0 | 0 | 13729/13729 (100.0%; 95% 100.0-100.0%) |
| NBC Sports headlines | Thursday | 124 | 14191 | 17 | 0 | 14174 | 0 | 0 | 14174/14174 (100.0%; 95% 100.0-100.0%) |
| NBC Sports headlines | Friday | 86 | 13101 | 177 | 0 | 12922 | 0 | 0 | 12922/12922 (100.0%; 95% 100.0-100.0%) |
| NBC Sports headlines | Saturday | 81 | 12401 | 85 | 0 | 12316 | 0 | 0 | 12316/12316 (100.0%; 95% 100.0-100.0%) |
| NBC Sports headlines | Sunday | 100 | 16085 | 26 | 0 | 16059 | 0 | 0 | 16059/16059 (100.0%; 95% 100.0-100.0%) |
| NFL.com inactives | Monday | 6 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| NFL.com inactives | Tuesday | 1 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| NFL.com inactives | Wednesday | 41 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| NFL.com inactives | Thursday | 51 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| NFL.com inactives | Saturday | 26 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| NFL.com inactives | Sunday | 58 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| NFL.com weekly | Tuesday | 2 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| NFL.com weekly | Friday | 1 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| RotoWire inactives | Tuesday | 1 | 0 | 0 | 0 | 0 | 0 | 0 | not estimable (n=0) |
| RotoWire inactives | Wednesday | 12 | 4 | 3 | 0 | 1 | 0 | 0 | 1/1 (100.0%; 95% 20.7-100.0%) |
| RotoWire inactives | Thursday | 43 | 265 | 52 | 0 | 106 | 0 | 0 | 106/106 (100.0%; 95% 96.5-100.0%) |
| RotoWire inactives | Saturday | 24 | 393 | 15 | 0 | 341 | 0 | 0 | 341/341 (100.0%; 95% 98.9-100.0%) |
| RotoWire inactives | Sunday | 53 | 5426 | 675 | 0 | 3822 | 0 | 0 | 3822/3822 (100.0%; 95% 99.9-100.0%) |
| nflverse | Monday | 1 | 734 | 0 | 0 | 285 | 0 | 0 | 285/285 (100.0%; 95% 98.7-100.0%) |
| nflverse | Tuesday | 7 | 2525 | 0 | 0 | 1067 | 0 | 0 | 1067/1067 (100.0%; 95% 99.6-100.0%) |
| nflverse | Wednesday | 53 | 98008 | 16 | 0 | 42002 | 0 | 1 | 42002/42002 (100.0%; 95% 100.0-100.0%) |
| nflverse | Thursday | 46 | 107602 | 139 | 0 | 42270 | 1 | 71 | 42270/42270 (100.0%; 95% 100.0-100.0%) |
| nflverse | Friday | 48 | 122474 | 52 | 0 | 47475 | 0 | 890 | 47475/47475 (100.0%; 95% 100.0-100.0%) |
| nflverse | Saturday | 50 | 98379 | 1656 | 0 | 40427 | 0 | 1098 | 40427/40427 (100.0%; 95% 100.0-100.0%) |
| nflverse | Sunday | 29 | 64829 | 152 | 22 | 27950 | 11 | 98 | 27950/27972 (99.9%; 95% 99.9-99.9%) |

**Measured:** nflverse has 494,551 current-season row observations, 0 nonnull date_modified
values. New-week repeated designations among keys with an observed designated immediately
preceding week: 512/759 (67.5%; 95% 64.0-70.7%). Recurrence across report weeks does not prove
the previous report was reused.

## Friday nflverse capture detail

**Measured:** counts below include each week separately; blank-status practice rows are not
final game designations. Current-week Friday counts may be lower than cumulative totals. These
fetch clocks do not measure official publication lag.

| Capture ET | Game designations by report week |
| --- | --- |
| 2026-09-11T06:00:42-04:00 | W1: 8 |
| 2026-09-11T16:30:33-04:00 | W1: 8 |
| 2026-09-18T06:00:25-04:00 | W1: 61; W2: 6 |
| 2026-09-18T09:00:05-04:00 | W1: 61; W2: 6 |
| 2026-09-18T16:31:38-04:00 | W1: 61; W2: 6 |
| 2026-09-25T06:00:39-04:00 | W1: 61; W2: 105; W3: 12 |
| 2026-09-25T09:00:53-04:00 | W1: 61; W2: 105; W3: 12 |
| 2026-09-25T16:30:49-04:00 | W1: 61; W2: 105; W3: 12 |
| 2026-10-02T06:00:53-04:00 | W1: 61; W2: 105; W3: 119; W4: 9 |
| 2026-10-02T09:00:28-04:00 | W1: 61; W2: 105; W3: 119; W4: 9 |
| 2026-10-02T16:30:50-04:00 | W1: 61; W2: 105; W3: 119; W4: 9 |
| 2026-10-09T06:00:53-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 9 |
| 2026-10-09T09:00:06-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 9 |
| 2026-10-09T16:30:05-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 9 |
| 2026-10-16T06:00:58-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 6 |
| 2026-10-16T09:00:11-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 6 |
| 2026-10-16T16:30:19-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 6 |
| 2026-10-23T06:00:55-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 15 |
| 2026-10-23T09:00:22-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 15 |
| 2026-10-23T16:30:39-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 15 |
| 2026-10-30T06:00:50-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 12 |
| 2026-10-30T09:00:34-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 12 |
| 2026-10-30T16:30:33-04:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 12 |
| 2026-11-06T06:00:29-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 7 |
| 2026-11-06T09:00:59-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 7 |
| 2026-11-06T16:30:36-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 7 |
| 2026-11-06T20:00:21-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 7 |
| 2026-11-13T06:01:00-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 9 |
| 2026-11-13T09:00:18-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 9 |
| 2026-11-13T16:30:05-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 18 |
| 2026-11-13T20:00:27-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 18 |
| 2026-11-20T06:00:46-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 15 |
| 2026-11-20T09:01:12-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 15 |
| 2026-11-20T16:30:13-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 15 |
| 2026-11-20T20:00:50-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 15 |
| 2026-11-27T06:00:19-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 46 |
| 2026-11-27T09:00:34-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 46 |
| 2026-11-27T16:30:55-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 46 |
| 2026-11-27T20:00:11-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 46 |
| 2026-12-04T06:00:56-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 7 |
| 2026-12-04T09:00:30-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 7 |
| 2026-12-04T16:30:40-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 7 |
| 2026-12-04T20:00:13-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 7 |
| 2026-12-11T06:00:53-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 160; W14: 5 |
| 2026-12-11T09:00:29-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 160; W14: 5 |
| 2026-12-11T16:30:10-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 160; W14: 5 |
| 2026-12-18T06:00:32-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 160; W14: 122; W15: 31 |
| 2026-12-18T09:01:06-05:00 | W1: 61; W2: 105; W3: 119; W4: 138; W5: 178; W6: 181; W7: 153; W8: 132; W9: 154; W10: 171; W11: 143; W12: 155; W13: 160; W14: 122; W15: 31 |

| Report week | Last Friday capture ET | Friday / latest designation counts |
| --- | --- | --- |
| 1 | 2026-09-11T16:30:33-04:00 | 8 / 61 |
| 2 | 2026-09-18T16:31:38-04:00 | 6 / 105 |
| 3 | 2026-09-25T16:30:49-04:00 | 12 / 119 |
| 4 | 2026-10-02T16:30:50-04:00 | 9 / 138 |
| 5 | 2026-10-09T16:30:05-04:00 | 9 / 178 |
| 6 | 2026-10-16T16:30:19-04:00 | 6 / 181 |
| 7 | 2026-10-23T16:30:39-04:00 | 15 / 153 |
| 8 | 2026-10-30T16:30:33-04:00 | 12 / 132 |
| 9 | 2026-11-06T20:00:21-05:00 | 7 / 154 |
| 10 | 2026-11-13T20:00:27-05:00 | 18 / 171 |
| 11 | 2026-11-20T20:00:50-05:00 | 15 / 143 |
| 12 | 2026-11-27T20:00:11-05:00 | 46 / 155 |
| 13 | 2026-12-04T20:00:13-05:00 | 7 / 160 |
| 14 | 2026-12-11T16:30:10-05:00 | 5 / 122 |
| 15 | 2026-12-18T09:01:06-05:00 | 31 / 31 |

**Measured:** the last Friday run is around 16:30 ET in each observed week. Later Friday
coverage is unmeasured. This comparison uses the latest weekly count as a reference, not
independently verified official completeness.

## Source-native clock evidence and Friday trust

| HTML source | Archived pages | Pages with timestamp markers |
| --- | --- | --- |
| NFL.com inactives | 183 | 0 |
| NFL.com weekly | 56 | 0 |
| RotoWire inactives | 133 | 0 |

**Measured:** marker scan checks datePublished/dateModified, article publish/modify metadata,
time elements, last-updated labels, report date/time and publication time. Matches retain
bounded context in scratch output. Generic navigation dates do not date a team report. This scan
does not establish the absence of every possible date-like string.

| Source | Trusted fresh at Friday cutoff? | Limitation |
| --- | --- | --- |
| nflverse weekly | Not demonstrated | Native season/week identity, but no verified official report time or final-report revision identity |
| NFL.com weekly | Not demonstrated | Week/season URL; current attempts empty; backfill cannot measure Friday arrival |
| NFL.com inactives | No Friday-designation evidence | A different release; archived primary pages lack usable current inactive rows |
| RotoWire inactives | Not demonstrated | No native list date/week/game identity; parser assigns season/week |
| Headline archive | Provisional news only | lastmod is editorial modification, not team-report publication or a complete designation list |
| Sportradar | Unmeasured | No local injury snapshots |

**Read:** scripts/nflverse_injuries_ingest.py:117 stores fetch time and row schema;
scripts/ingest_nflcom_injuries.py:188 stores requested week and fetch time;
src/nfl_ats/inactives_capture.py:231 injects caller season/week. None establishes an official
team publication clock. Official-report-to-capture lag has n=0 verified pairs for every source:
median/range/interval are not estimable. No fetch/lastmod proxy is substituted.

## Scheduler corroboration

**Measured:** 364 distinct snapshot stamps in relevant completion/skip lines; 490/1141 audited
source captures match a stamp. Events span 2026-09-06 15:35:20+00:00 to 2026-12-18
14:01:06+00:00. These include manual reruns, not unique publications. Missing log matches do not
invalidate manifests; successful fetches do not prove freshness.

| Job family | ET weekday | OK | Failures | SKIP |
| --- | --- | --- | --- | --- |
| inactives | Monday | 6 | 0 | 0 |
| inactives | Saturday | 26 | 0 | 0 |
| inactives | Sunday | 53 | 0 | 0 |
| inactives | Thursday | 50 | 0 | 0 |
| inactives | Wednesday | 15 | 0 | 0 |
| injury_news | Friday | 85 | 0 | 0 |
| injury_news | Monday | 84 | 0 | 0 |
| injury_news | Saturday | 78 | 0 | 0 |
| injury_news | Sunday | 97 | 0 | 0 |
| injury_news | Thursday | 124 | 0 | 0 |
| injury_news | Tuesday | 28 | 0 | 0 |
| injury_news | Wednesday | 82 | 0 | 0 |
| nflverse_injuries | Friday | 47 | 0 | 0 |
| nflverse_injuries | Saturday | 46 | 0 | 0 |
| nflverse_injuries | Sunday | 28 | 0 | 0 |
| nflverse_injuries | Thursday | 46 | 0 | 0 |
| nflverse_injuries | Tuesday | 5 | 0 | 0 |
| nflverse_injuries | Wednesday | 42 | 0 | 0 |

## Season-ending IR question

**Measured:** injury archive data/raw/nflverse_injuries/20261218T140102Z/injuries.parquet joined
to roster archive data/players/raw/20261218T141541Z/weekly_rosters.parquet by
season/week/team/GSIS ID, regular season only. Denominator is limited to season/weeks present in
the injury archive; 0 missing roster IDs excluded; LA/JAC/WSH aliases normalized. RES is a
reserve code, not an explicit season-ending-IR flag.

| Week | Roster code | Player-weeks | In weekly injury report, 95% Wilson |
| --- | --- | --- | --- |
| 1 | RES | 266 | 7/266 (2.6%; 95% 1.3-5.3%) |
| 1 | ACT | 1536 | 122/1536 (7.9%; 95% 6.7-9.4%) |
| 2 | RES | 253 | 6/253 (2.4%; 95% 1.1-5.1%) |
| 2 | ACT | 1536 | 175/1536 (11.4%; 95% 9.9-13.1%) |
| 3 | RES | 279 | 19/279 (6.8%; 95% 4.4-10.4%) |
| 3 | ACT | 1536 | 206/1536 (13.4%; 95% 11.8-15.2%) |
| 4 | RES | 300 | 16/300 (5.3%; 95% 3.3-8.5%) |
| 4 | ACT | 1536 | 216/1536 (14.1%; 95% 12.4-15.9%) |
| 5 | RES | 289 | 32/289 (11.1%; 95% 8.0-15.2%) |
| 5 | ACT | 1445 | 235/1445 (16.3%; 95% 14.5-18.3%) |
| 6 | RES | 273 | 26/273 (9.5%; 95% 6.6-13.6%) |
| 6 | ACT | 1344 | 262/1344 (19.5%; 95% 17.5-21.7%) |
| 7 | RES | 271 | 25/271 (9.2%; 95% 6.3-13.3%) |
| 7 | ACT | 1344 | 239/1344 (17.8%; 95% 15.8-19.9%) |
| 8 | RES | 253 | 19/253 (7.5%; 95% 4.9-11.4%) |
| 8 | ACT | 1345 | 228/1345 (17.0%; 95% 15.0-19.1%) |
| 9 | RES | 293 | 31/293 (10.6%; 95% 7.6-14.6%) |
| 9 | ACT | 1440 | 243/1440 (16.9%; 95% 15.0-18.9%) |
| 10 | RES | 277 | 30/277 (10.8%; 95% 7.7-15.0%) |
| 10 | ACT | 1344 | 234/1344 (17.4%; 95% 15.5-19.5%) |
| 11 | RES | 255 | 25/255 (9.8%; 95% 6.7-14.1%) |
| 11 | ACT | 1249 | 215/1249 (17.2%; 95% 15.2-19.4%) |
| 12 | RES | 312 | 24/312 (7.7%; 95% 5.2-11.2%) |
| 12 | ACT | 1537 | 233/1537 (15.2%; 95% 13.5-17.0%) |
| 13 | RES | 284 | 22/284 (7.7%; 95% 5.2-11.4%) |
| 13 | ACT | 1344 | 240/1344 (17.9%; 95% 15.9-20.0%) |
| 14 | RES | 305 | 19/305 (6.2%; 95% 4.0-9.5%) |
| 14 | ACT | 1440 | 240/1440 (16.7%; 95% 14.8-18.7%) |
| 15 | RES | 342 | 29/342 (8.5%; 95% 6.0-11.9%) |
| 15 | ACT | 1675 | 300/1675 (17.9%; 95% 16.1-19.8%) |

**Measured:** all overlapping archived seasons' reserve-coded report inclusion: 6776/68367
(9.9%; 95% 9.7-10.1%). This is same-week co-occurrence, not an exclusion policy or timestamped
IR transition.

| Season-ending headline match | First locally seen UTC | Roster / injury-row presence |
| --- | --- | --- |
| Jake Tonges | 2026-09-16T20:01:15.821511+00:00 | W1 ACT: absent; W2 RES: absent; W3 RES: absent; W4 RES: absent; W5 RES: absent; W6 RES: absent; W7 RES: absent; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Avonte Maddox | 2026-09-21T16:22:53.389818+00:00 | W1 ACT: absent; W2 ACT: absent; W3 RES: absent; W4 RES: absent; W5 RES: absent; W7 RES: absent; W8 RES: absent; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Zach Bako-Bewele | 2026-09-22T20:01:22.203536+00:00 | W1 ACT: present; W2 ACT: present; W3 INA: present; W4 RES: absent; W5 RES: absent; W6 RES: absent; W7 RES: absent; W8 RES: absent; W9 RES: absent; W10 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Jaxson Dart | 2026-09-23T16:21:22.186971+00:00 | W1 ACT: absent; W2 ACT: absent; W3 RES: present; W4 RES: absent; W5 RES: absent; W6 RES: absent; W7 RES: absent; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Leo Chenal | 2026-09-28T16:24:38.013648+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: present; W4 RES: absent; W5 RES: absent; W6 RES: absent; W8 RES: absent; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Durham Smythe | 2026-10-06T20:01:11.696495+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: present; W5 RES: present; W6 RES: absent; W7 RES: absent; W8 RES: absent; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W14 RES: absent; W15 RES: absent |
| Braxton Berrios | 2026-10-07T04:01:07.978539+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 RES: absent; W6 RES: absent; W7 RES: absent; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Tom Kennedy | 2026-10-12T20:01:25.995883+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W7 RES: absent; W8 RES: absent; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Tremaine Edmunds | 2026-10-24T00:01:59.962173+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W7 RES: present; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Daron Payne | 2026-10-31T17:31:21.385522+00:00 | W1 ACT: present; W2 ACT: present; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W8 INA: present; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Jimmy Rolder | 2026-11-03T01:01:09.949543+00:00 | W1 INA: present; W2 INA: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 RES: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Jaylen Watson | 2026-11-05T01:01:37.736616+00:00 | W1 ACT: present; W2 ACT: absent; W3 ACT: absent; W4 INA: present; W5 ACT: present; W6 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 RES: present; W10 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Gracen Halton | 2026-11-09T01:00:51.883753+00:00 | W1 ACT: present; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: present; W7 ACT: absent; W9 ACT: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Gardner Minshew | 2026-11-10T01:01:28.005938+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 ACT: absent; W10 RES: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W15 RES: absent |
| Aidan Hutchinson | 2026-11-16T17:29:27.575141+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W7 ACT: absent; W8 ACT: present; W9 ACT: absent; W10 ACT: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Jordan Phillips | 2026-11-18T01:01:17.534319+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 ACT: absent; W10 ACT: absent; W11 RES: absent; W12 RES: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Drake Maye | 2026-11-20T21:02:08.575731+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: present; W5 ACT: present; W6 ACT: present; W7 ACT: present; W8 ACT: present; W9 ACT: present; W10 ACT: present; W12 INA: present; W13 INA: present; W14 INA: present; W15 ACT: present |
| Terrance Ferguson | 2026-11-23T21:01:32.294302+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: present; W4 RES: present; W5 RES: absent; W6 RES: absent; W7 RES: absent; W8 RES: absent; W9 RES: present; W10 RES: present; W12 RES: present; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Skyler Gill-Howard | 2026-11-24T21:01:29.257907+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 ACT: absent; W10 ACT: absent; W11 ACT: absent; W12 RES: present; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Bill Murray | 2026-11-28T09:01:15.182270+00:00 | W1 INA: absent; W2 INA: absent; W3 INA: absent; W4 INA: absent; W5 INA: absent; W6 INA: absent; W7 INA: absent; W8 INA: absent; W9 INA: absent; W10 ACT: absent; W12 ACT: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Deshaun Watson | 2026-11-30T21:01:07.756788+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 INA: present; W10 ACT: absent; W12 ACT: absent; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Jackson Powers-Johnson | 2026-12-01T01:00:57.324495+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 INA: present; W5 ACT: present; W6 ACT: absent; W7 ACT: absent; W8 ACT: present; W9 ACT: absent; W10 ACT: absent; W11 ACT: absent; W12 RES: present; W14 RES: absent; W15 RES: absent |
| Chimere Dike | 2026-12-04T17:15:40.269511+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W7 ACT: absent; W8 ACT: absent; W10 ACT: absent; W11 ACT: absent; W12 ACT: absent; W13 RES: present; W14 RES: absent; W15 RES: absent |
| Drew Lock | 2026-12-04T21:01:35.281873+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: present; W7 INA: present; W8 INA: present; W9 ACT: present; W10 ACT: present; W12 ACT: present; W13 RES: absent; W14 RES: absent; W15 RES: absent |
| Jadarian Price | 2026-12-05T21:01:41.589097+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: present; W4 RES: present; W5 RES: absent; W6 RES: absent; W7 RES: absent; W8 ACT: present; W9 ACT: absent; W10 ACT: absent; W12 ACT: absent; W13 INA: present; W14 RES: absent; W15 RES: absent |
| Anthony Bradford | 2026-12-06T01:01:25.047732+00:00 | W1 ACT: present; W2 INA: present; W3 RES: absent; W4 RES: absent; W5 RES: absent; W6 RES: absent; W7 ACT: present; W8 ACT: present; W9 ACT: present; W10 ACT: present; W12 ACT: present; W13 INA: present; W14 RES: absent; W15 RES: absent |
| Jadarian Price | 2026-12-06T01:01:25.047732+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: present; W4 RES: present; W5 RES: absent; W6 RES: absent; W7 RES: absent; W8 ACT: present; W9 ACT: absent; W10 ACT: absent; W12 ACT: absent; W13 INA: present; W14 RES: absent; W15 RES: absent |
| Andrew Van Ginkel | 2026-12-08T21:01:19.532762+00:00 | W1 ACT: absent; W2 ACT: present; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 ACT: present; W10 ACT: absent; W11 ACT: present; W12 ACT: absent; W13 ACT: absent; W14 INA: present; W15 RES: absent |
| David Montgomery | 2026-12-09T17:27:53.885016+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 INA: present; W7 INA: present; W9 INA: present; W10 INA: present; W11 ACT: present; W12 ACT: present; W13 ACT: present; W14 RES: absent; W15 RES: absent |
| Tucker Kraft | 2026-12-14T13:00:53.690627+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 ACT: absent; W10 ACT: absent; W12 ACT: absent; W13 ACT: absent; W14 ACT: absent; W15 RES: absent |
| Devin Bush | 2026-12-14T17:39:48.741739+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 ACT: absent; W11 ACT: absent; W12 ACT: absent; W13 ACT: absent; W14 ACT: absent; W15 RES: absent |
| Tucker Kraft | 2026-12-14T21:01:10.967160+00:00 | W1 ACT: absent; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W7 ACT: absent; W8 ACT: absent; W9 ACT: absent; W10 ACT: absent; W12 ACT: absent; W13 ACT: absent; W14 ACT: absent; W15 RES: absent |
| Sauce Gardner | 2026-12-15T01:01:14.015059+00:00 | W1 ACT: absent; W2 ACT: present; W3 ACT: present; W4 ACT: absent; W5 ACT: absent; W6 ACT: absent; W7 INA: present; W8 ACT: present; W9 ACT: absent; W10 ACT: absent; W11 INA: present; W12 ACT: present; W14 ACT: absent; W15 RES: present |
| Jonathan Greenard | 2026-12-16T01:01:46.514147+00:00 | W1 INA: present; W2 INA: present; W3 ACT: present; W4 ACT: present; W5 INA: present; W6 ACT: present; W7 ACT: present; W8 ACT: present; W9 ACT: present; W11 ACT: present; W12 ACT: present; W13 ACT: present; W14 ACT: present; W15 RES: absent |
| Bryan Hudson | 2026-12-17T21:00:57.427458+00:00 | W1 ACT: present; W2 ACT: absent; W3 ACT: absent; W4 ACT: absent; W5 ACT: present; W6 ACT: absent; W7 ACT: absent; W9 ACT: absent; W10 ACT: absent; W11 ACT: absent; W12 ACT: absent; W13 ACT: absent; W14 ACT: present; W15 ACT: present |

**Measured:** examples require an explicit season-ending headline phrase, exact normalized
roster-name match and local first capture before the roster snapshot. Headlines are **reported**
news, not independently verified medical/transaction evidence. Earlier weeks are context, not
evidence of when IR began. **Inferred:** intentional nflverse exclusion of season-ending IR
remains unresolved. RES does not identify that population, roster snapshots do not timestamp its
transitions, and omission cannot establish publisher intent. Do not treat absence as
healthy/available or necessarily a data defect.

## Proposed cutoff rule (not implemented)

For configured Friday cutoff F in Eastern time, accept a Sunday-game final designation only when
an archived source-native record names the intended team and game/week, identifies the final
report/revision, and supplies a timezone-qualified official report time R such that R <= capture
C <= F < kickoff. The report date must be the intended game's final-report day; use the actual
reporting calendar for other game days. An authoritative final-report identity without a
publication clock needs separate validation, absent from this archive.

Missing/inconsistent identity or time means freshness unknown; retain previously authorized
behavior. Never silently reuse last week's status or turn missing into available. An unchanged
payload may be valid when independently dated for this report. First appearance only bounds
local availability. No fixed maximum age in hours is supported by n=0 official-time pairs. Keep
the kickoff guard; do not impose a narrower cutoff or serve headline-only statuses.

## Reproduction and limits

The script reads local manifests, captured payloads, weekly rosters and scheduler logs only.
Inactive replay is diagnostic; no capture-store or served-card writes. Input hashes, capture
coverage, clock candidates, transition counters, headline evidence and scheduler counts are
saved to tests/scratch/codex/lead64_freshness_audit.json. No prediction rows or outcomes read.
Scratch output is not a committed data artifact.

**Measured:** parser/input warnings: 2. data\raw\injury_news\20260819T191639Z\manifest.json: no
current.parquet; data\raw\injury_news\20260917T080042Z\manifest.json: no current.parquet
