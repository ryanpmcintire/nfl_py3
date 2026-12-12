# ATS consensus forward study

## Goal

Improve opener ATS picks without assuming an accuracy limit. Compare the
[frozen challenger](../ats_consensus_forward.md) on future pool decisions.
Serve the owner-approved challenger and preserve both original comparisons.

## State

**Measured** on December 12. The challenger is active on every open Week 14
game. The generated site and both cards matched 14 of 14 pregame predictions,
with ten displayed changes and no side changes. Thursday remained locked.
Both studies now use the [isolated runner](../ats_consensus_forward.md#study-commands-after-promotion).

**Measured** on December 12, 2026. The [registration](../../registry/studies/ats_consensus_forward_2026.json)
covers 78 games. The first capture at 16:34 Eastern covered 14 of 14 open
Week 14 games, ten historical books per game, all before the Sunday 12:45
deadline. No backfill. The first file's SHA-256 over canonical JSON is
`c255d41297c7a2f45085868dd6c02b1b8deae0f95897d606ce1f74c835f6e9f0`.
The ledger is local under `artifacts/prospective/ats_consensus_forward_2026`.

## Tried

**Measured** with the commands below, prefixed by
`.\.tools\uv.exe run --no-sync`. The two fitted probabilities reproduced
independently within 2e-16 and all 140 book observations preceded capture.
A 267-game 2025 arithmetic check reproduced all four historical summaries.
The score gate returned only coverage. All six scheduler dry runs left a
single file. MANUAL-RUN OK applies to the six MANUAL-DRY-RUN entries below.

```text
python scripts/ats_consensus_forward.py enroll --dry
python scripts/ats_consensus_forward.py enroll
python scripts/ats_consensus_forward.py capture
python scripts/run_dec12_study.py freeze
python scripts/run_dec12_study.py ats-consensus status
python scripts/run_dec12_study.py independent-validation status
python scripts/activate_ats_consensus.py
python scripts/activate_ats_consensus.py --activate
nfl-ats publish-predictions --no-board
nfl-ats publish-board
python scripts/capture_scheduler.py --once
python scripts/capture_scheduler.py --status --brief
python scripts/capture_scheduler.py --run-job ats_consensus_wed_1925 --dry
python scripts/capture_scheduler.py --run-job ats_consensus_thu_1952 --dry
python scripts/capture_scheduler.py --run-job ats_consensus_fri_1240 --dry
python scripts/capture_scheduler.py --run-job ats_consensus_sat_1040 --dry
python scripts/capture_scheduler.py --run-job ats_consensus_sun_0848 --dry
python scripts/capture_scheduler.py --run-job ats_consensus_sun_1227 --dry
python scripts/capture_scheduler.py --health
ruff format --check scripts/ats_consensus_forward.py scripts/capture_scheduler.py
ruff check scripts/ats_consensus_forward.py scripts/capture_scheduler.py
pytest -q tests --ignore=tests/scratch
ruff format --check .
ruff check .
mypy src
nfl-ats handoff
nfl-ats handoff --check
```

**Measured** after restart, code and schedule current. All active feeds
fresh. Health still fails with 50 pre-existing unacknowledged windows.
The one new Saturday window closed before enrollment and is acknowledged.
All changed scripts pass Ruff and 1,645 tests passed. The ten independent
validation jobs also returned MANUAL-DRY-RUN OK via the scheduler. Repository
format, lint and type checks still report issues elsewhere.

## Next

Check coverage after scheduled captures. Once all games are final, run
`score` and record each result in the weak-signal registry before adjudication.
Check the full paired record, uncertainty, calibration and week stability.
Retire these six scheduler entries once the study ends.

## Open

Only five weeks. Never tune using interim results. Investigate source,
schedule or recipe mismatches without silently replacing the commitment.
A failed capture can leave an older valid observation in force. A game with
no valid observation blocks scoring. No live change follows automatically.
