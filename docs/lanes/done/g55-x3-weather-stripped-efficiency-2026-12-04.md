# G55-X3 Weather-stripped rolling efficiency, college first

## Goal
Unit 1 of idea X3 (docs/lanes/w6-new-ideas-2026-12-04.md, Next 3): past wind and rain lower a team's per-play numbers and read as weakness. Strip each past game's fitted weather effect from season-to-date efficiency, screen the gap college-first in the XLG-14 harness, and give a survivor exactly one pre-declared NFL served look later. Zero crossing closes nothing; one fitted probability selects every side; no flip rule.

## Source (2026-12-04)
- Policy entry `open_meteo_historical_archive` appended to config/source_policies.json (same format as `open_meteo_historical_forecast`; JSON parse checked). **Read** 2026-12-04: archive-api.open-meteo.com/robots.txt is `User-agent: * / Disallow: /` (documented API use only, no crawl); terms: non-commercial, under 10,000 calls a day, 5,000 an hour, 600 a minute, CC BY 4.0. Pull: ERA5 archive, hourly `wind_speed_10m` (km/h) and `precipitation` (mm), UTC. Cache data/raw/open_meteo_cfb/ (gitignored by `data/raw/**`), never refetched.
- Venue coordinates and dome flags: CFBD `/venues`, one call, 854 venues, data/raw/cfbd_venues/venues_20261204.json (CFBD is the repo's college API, src/nfl_ats/cfb.py:51).
- Plan (**measured**, `scripts/g55_x3_weather.py plan`, artifacts/g55_x3/plan.json, plan.parquet, blocks.parquet): 10,850 regular-season games in play-by-play, 2012-19 and 2021-25; outdoor 10,417, dome 381, no coordinates 51, start time unknown 1 (dome flag missing at 50, treated outdoor). 198 outdoor venues. Game window = kickoff hour to kickoff + 3.32 h: shortest-half location of 8,964 wallclock spans (q25 3.26 h, q75 23.1 h shows date-stamp contamination, so the plain median 3.55 h is not used).
- Batching: 14-day blocks anchored at each season's first kickoff; one multi-location request per (block, season), 107 requests, 9,085 venue-blocks. Pacing after each request = max(1 s, locations x 3600/5000 s), the terms' hourly limit; stops on 429.

## Declaration (2026-12-04 12:35 -05:00, before the weather fit ran or any cover outcome was joined)
- Mechanism: weather hits both offences in a game, so a team's net rating moves through play mix (wind costs passing more than rushing) and through offence-only reads. Hypothesis sign positive for both constructions (numbers dragged down by weather mean the opener and base underrate the team); the survivor rule is sign-free.
- Weather fit: per play type (pass, rush), team-game offensive EPA per play on intercept, game-window mean wind, game-window precipitation, the offence's EPA per play in its other games that season and the defence's EPA allowed in its other games that season; play-count weights; outdoor games with weather only; game-clustered standard errors. Leave-one-season-out: season s shifts use coefficients fitted on the other 12 seasons.
- Amendment (same day, before any outcome read; no clock stamp, tool cap): shifts are measured against typical weather, not calm air. Shift = b_wind x (wind - mean wind) + b_rain x (rain - mean rain), means over outdoor games of the other 12 seasons; dome games are calm and dry (wind 0, rain 0, so a positive shift); unknown weather shift 0.
- Constructions (team value from strictly earlier weeks of the same season, 0 with no prior game, home minus away): (1) `wx_net_strip` = stripped minus raw season-to-date net EPA per play (offence minus defence allowed); (2) `wx_off_strip` = stripped minus raw season-to-date offensive EPA per play.
- Harness: `xlg14_family_screen.cfb_frame` (opener input and grade), `xlg14_luck_family.read_candidate` offset add-one per SD, no intercept, LOSO, 200 within-season shuffles, harness seed with stream 33; as-of check at 5 cutoffs gates the screen.
- Survivor: held-out log-loss gain at or above the 95th percentile of its own matched null AND the same coefficient sign in both season halves (2012-18 / 2019, 2021-25).
- Family `g55_x3_weather_stripped_cfb`. Looks: 2 gating reads, 6 recorded cells (2 x accuracy, log loss, Brier), 4 half coefficients, 3 control reads. A no-information family passes one gate about 1 - .95^2 = 9.75% of the time (**inferred**). Detectable (**read**, docs/lanes/xlg-harness-power-2026-11-14.md via the xlg-14 lane): .08-.11 logit per SD four times in five.
- A survivor earns one NFL look later (MOD-36 `games()`, served `out_of_season_home_probability`, opener grade), declared before it runs. Not now.

## State (2026-12-04 17:22 -05:00, W16; unit complete, nothing running, 0 processes left)
- Pull complete (**measured**, artifacts/g55_x3/pull.log, pull_retry.log): all 9,085 venue-blocks cached (105 requests 15:28-17:15, exit 0; 3 network failures retried 17:16). Open-Meteo use today at most about 9,500 of 10,000; no 429.
- Weather fit (**measured**, fit.json): 10,417 outdoor games. EPA per play per km/h wind: pass -0.00229 (se 0.00042; 13 LOSO folds -0.00240 to -0.00210), rush -0.00002 (se 0.00028; folds -0.00013 to +0.00013). Per mm rain: pass -0.00674 (se 0.00160; folds -0.00768 to -0.00585), rush -0.00413 (se 0.00095; folds -0.00448 to -0.00368).
- Build (**measured**, build.json): 21,700 team-games, 86.6% nonzero; SD net 0.00158, offence 0.00587 EPA per play; correlation 0.085; as-of max difference 6.9e-18 at 5 cutoffs, passes.
- Screen, run once (**measured**, screen.log, summary.json; 8,925 games, both teams valued in all; correlation with base logit 0.015 / 0.006):

| construction | changed, record | accuracy pts [interval] P+ / null pct | log-loss gain [interval] P+ / null pct | coef per SD; folds; halves |
|---|---|---|---|---|
| wx_net_strip | 261, 126-135 | -0.101 [-0.471, +0.235] 0.284 / 41.0 | -0.000098 [-0.000240, +0.000043] 0.074 / 32.0 | +0.0120; 12/13; +0.0206 / -0.0017 |
| wx_off_strip | 127, 58-69 | -0.123 [-0.370, +0.134] 0.166 / 29.3 | -0.000187 [-0.000267, -0.000106] 0.000 / 4.5 | +0.0028; 9/13; -0.0239 / +0.0398 |

- Brier gain: net -0.000049 [-0.000119, +0.000021] P+ 0.074 pct 32.0; offence -0.000093 [-0.000133, -0.000053] P+ 0.000 pct 4.0. Controls: base acc 50.476 ll 0.693998; constant 50.723 / 0.693108; base+intercept 50.398 / 0.694029.
- Survivor rule: neither passes (log-loss percentiles 32.0 and 4.5 < 95; half signs disagree in both). No NFL look is earned. Full-data coefficients +0.012 and +0.003 per SD sit in the declared positive direction and far below the detectable .08-.11 (**read**, power lane). The offence log-loss and Brier losses lie inside their matched nulls (the null ll band is [-0.000186, +0.000059], so a no-information column costs about this much); the fitted sign is not wrong, so this does not refute the mechanism.
- Recorded (**measured**, `weak-signals record --batch artifacts/g55_x3/weak_signals_batch.json`, exit 0): 6 cells, all `unresolved_below_power`, league cfb, category environment, registry/weak_signals/g55_x3_weather_stripped_cfb.json. `weak-signals pool --league nfl --effect-units accuracy_points` ran once, exit 0 (cfb cells are outside that pool).

## Tried
- One venue per call, 14-day windows (7,875 calls): too slow (about 6 s per call); replaced by multi-location block requests.
- Declared college screen of both constructions: no survivor (table above).

## Next
1. Lane is finished; the orchestrator can move it to docs/lanes/done/. No NFL look (no survivor).
2. Any later X3 unit is a new declaration, for example a direct per-game weather term or a pass-share mechanism. The pass wind effect is real and stable across folds; the stripping construction did not carry it to covers.

## Open
- Whether the opener already prices the weather in past results: not measured directly here (**inferred** from correlations of 0.015 and 0.006 with the base logit, which say the term is nearly orthogonal to the base, not that the market priced it).

## ROADMAP update (for the orchestrator)
2026-12-04: MOD-63 / G55-X3 unit 1 done. Open-Meteo ERA5 college pull complete (9,085 venue-blocks); fitted wind cost on pass EPA -0.0023 per km/h (13 LOSO folds -0.0024 to -0.0021), rain -0.0067 pass / -0.0041 rush per mm. Declared college screen, family `g55_x3_weather_stripped_cfb`: wx_net_strip log-loss null percentile 32.0, P+ 0.074, half signs differ; wx_off_strip percentile 4.5, P+ 0.000, half signs differ; no survivor, so no NFL look. 6 cells recorded `unresolved_below_power`.
