from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import smtplib
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
UV = REPO / ".tools" / ("uv.exe" if sys.platform == "win32" else "uv")
SCHEDULER_ROLE = os.environ.get("NFL_ATS_SCHEDULER_ROLE", "primary")
CAPTURE_JOB_PREFIXES: tuple[str, ...] = (
    "odds_",
    "player_props_",
    "public_betting_",
    "injuries_",
    "sportradar_injuries_",
    "nflverse_injuries_",
    "player_snapshot_",
    "injury_news_",
    "inactives_",
    "referee_assignments_",
    "pfr_transactions_",
    "player_arrests_",
    "airnow_",
)
POSIX_EQUIVALENTS: dict[str, list[str]] = {
    "odds_capture.ps1": ["nfl-ats", "odds-ingest", "--markets", "spreads,h2h,totals"],
    "public_betting_capture.ps1": [
        "python",
        str(REPO / "scripts" / "public_betting_live_capture.py"),
    ],
}
STATE_PATH = REPO / "data" / "scheduler_state.json"
LOG_PATH = REPO / "data" / "scheduler_log.txt"
HEARTBEAT_PATH = REPO / "data" / "scheduler_heartbeat.json"
POLL_SECONDS = 60
HEARTBEAT_STALE_AFTER_SECONDS = POLL_SECONDS * 3

READ_ONLY_SCRIPT = True
READ_ONLY_EXCEPTIONS: dict[int, str] = {
    1322: "STATE_PATH.parent.mkdir -- STATE_PATH == REPO / 'data' / 'scheduler_state.json'",
    1324: "tmp is STATE_PATH's own .tmp sibling (atomic replace), same tree",
    1351: "HEARTBEAT_PATH.parent.mkdir -- REPO / 'data' / 'scheduler_heartbeat.json'",
    1365: "tmp is HEARTBEAT_PATH's own .tmp sibling (atomic replace), same tree",
    1474: "LOG_PATH.parent.mkdir -- LOG_PATH == REPO / 'data' / 'scheduler_log.txt'",
}

DAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}

if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
from nfl_ats.capture_freshness import (  # noqa: E402
    SourceFreshness,
    any_unexpected_missing,
    compute_freshness,
    render_table,
)


@dataclass(frozen=True)
class Job:
    name: str
    day: str
    at: str
    grace_minutes: int
    command: list[str]
    enabled: bool
    why: str
    season_guarded: bool = True
    dedupe_dir: str = ""
    dedupe_minutes: int = 0
    added_on: str = ""
    catch_up: bool = False
    requires: tuple[str, ...] = ()
    retry_backoff_minutes: int = 0
    max_retries: int = 0


def _ps(script: str) -> list[str]:
    if sys.platform != "win32":
        return [str(UV), "run", "--no-sync", *POSIX_EQUIVALENTS[script]]
    return [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(REPO / "scripts" / script),
    ]


def _cli(*args: str) -> list[str]:
    return [str(UV), "run", "--no-sync", "nfl-ats", *args]


INJURY_CAPTURE = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    str(REPO / "scripts" / "ingest_nflcom_injuries.py"),
    "--current",
]

SPORTRADAR_INJURY_CAPTURE = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    str(REPO / "scripts" / "capture_sportradar_injuries.py"),
]
SPORTRADAR_INJURY_CAPTURE_ENABLED = bool(os.environ.get("SPORTRADAR_API_KEY"))

LINEUP_CAPTURE = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    str(REPO / "scripts" / "refresh_lineup_forecast.py"),
]

ESPN_ODDS_CAPTURE = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    str(REPO / "scripts" / "capture_espn_pickcenter.py"),
]

PRIVATE_SUNDAY_ODDS_CAPTURE = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    str(REPO / "scripts" / "capture_private_sunday_odds.py"),
]

DEADLINE_ODDS_CAPTURE = [*PRIVATE_SUNDAY_ODDS_CAPTURE, "--max-age-minutes", "1"]

SUNDAY_EARLY_LAST_CALL_AT = "12:40"
SUNDAY_TAPE_END_AT = "12:25"
CARD_CHECK_SLOTS: tuple[tuple[str, str], ...] = (
    ("tue", "12:45"),
    ("wed", "12:20"),
    ("wed", "18:20"),
    ("wed", "19:20"),
    ("thu", "12:00"),
    ("thu", "15:05"),
    ("thu", "15:30"),
    ("thu", "19:20"),
    ("fri", "12:45"),
    ("fri", "13:35"),
    ("fri", "15:20"),
    ("fri", "19:05"),
    ("sat", "10:35"),
    ("sat", "12:20"),
    ("sat", "15:55"),
    ("sat", "19:20"),
    ("sun", "08:35"),
    ("sun", "10:05"),
    ("sun", "12:00"),
    ("sun", "12:50"),
    ("sun", "15:05"),
    ("sun", "15:40"),
)

ODDS_TAPE_CAPTURE = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    str(REPO / "scripts" / "capture_odds_tape.py"),
]

LEAD64_FRESHNESS_SCRIPT = (REPO / "scripts" / "lead64_freshness_audit.py").as_posix()

LEAD64_FRESHNESS_AUDIT = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    "-c",
    "import runpy, sys; from datetime import UTC, datetime; "
    f"sys.argv = [{LEAD64_FRESHNESS_SCRIPT!r}, '--as-of', "
    "datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')]; "
    f"runpy.run_path({LEAD64_FRESHNESS_SCRIPT!r}, run_name='__main__')",
]

MOD25_WFJ_FORWARD_AUTO = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    "-c",
    "import sys; sys.path.insert(0, 'scripts'); "
    "import forward_terms_week, mod25_wfj_forward; "
    "mod25_wfj_forward.record_week(forward_terms_week.resolve_week('auto'))",
]

MOD27_POOL_OFFSET_FORWARD_AUTO = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    "-c",
    "import sys; sys.path.insert(0, 'scripts'); "
    "import forward_terms_week, mod27_pool_offset_observed; "
    "mod27_pool_offset_observed.forward(forward_terms_week.resolve_week('auto'))",
]

LEAD61_PROBE_ONLY_ON = "2026-11-05"

LEAD61_PROBE_ON_DATE = [
    str(UV),
    "run",
    "--no-sync",
    "python",
    "-c",
    "import runpy, sys; from datetime import datetime; "
    "from zoneinfo import ZoneInfo; "
    f"sys.exit(0) if datetime.now(ZoneInfo('America/New_York')).date().isoformat() != "
    f"{LEAD61_PROBE_ONLY_ON!r} else None; "
    f"sys.argv = ['probe', '--repeat-minutes', '70']; "
    f"runpy.run_path({(REPO / 'scripts' / 'probe_bovada_live_periods.py').as_posix()!r}, "
    "run_name='__main__')",
]


def _sportradar_injury_job(day: str, at: str, report: str) -> Job:
    return Job(
        f"sportradar_injuries_{day}",
        day,
        at,
        240,
        SPORTRADAR_INJURY_CAPTURE,
        SPORTRADAR_INJURY_CAPTURE_ENABLED,
        f"Sportradar {report}; enabled only with SPORTRADAR_API_KEY.",
        dedupe_dir="data/raw/sportradar_injuries",
        dedupe_minutes=300,
        added_on="2026-09-02",
    )


def _nflverse_injuries_job(day: str, at: str = "06:00", *, suffix: str = "") -> Job:
    return Job(
        f"nflverse_injuries_{day}{suffix}",
        day,
        at,
        180,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "nflverse_injuries_ingest.py"),
        ],
        True,
        "2026-09-08: measured that no job in this file EVER captured injury data into "
        "the model pipeline -- the NFL.com jobs (injuries_wed/thu/fri/sat) are paused by "
        "MKT-09 source policy and sportradar_injuries_* are disabled without a paid key, "
        "so the active card's injury input was frozen at whatever snapshot a session "
        "built by hand. This bulk-ingests the nflverse injuries release (a public GitHub "
        "release asset, not NFL.com, so MKT-09 does not apply) that "
        "specialist_absence_fade_refresh_overlay.latest_nflverse_injuries_snapshot reads. "
        "06:00 ET clears every same-day consumer with hours to spare (earliest same-day "
        "deadline: refresh_sun 10:00 ET); catch_up=True because a late run is still a "
        "valid, un-mislabelled bulk snapshot, matching player_arrests_tue's own reasoning. "
        "2026-09-12: the _0900 variant exists because the release is regenerated upstream "
        "in the morning (measured last-modified Fri 12:12 UTC and Sat 11:35 UTC), after "
        "the 06:00 pull and eight hours before the 16:30 one, so Friday's game-status "
        "designations for the Sunday slate reached the card only by hand at 09:41 ET "
        "Saturday; 09:00 lands after the regeneration and before refresh_sat (10:30) and "
        "the noon lineups refit.",
        dedupe_dir="data/raw/nflverse_injuries",
        dedupe_minutes=240 if not suffix else 60,
        added_on="2026-09-08" if not suffix else "2026-09-12",
        catch_up=True,
    )


def _nflverse_injuries_pm_job(day: str) -> Job:
    return Job(
        f"nflverse_injuries_{day}_pm",
        day,
        "16:30",
        120,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "nflverse_injuries_ingest.py"),
        ],
        True,
        "2026-09-09: the 06:00 capture runs BEFORE the league publishes that day's own "
        "report, so every same-day consumer reads yesterday's. Measured on Week 1 "
        "Wednesday: the 06:00 ET capture (data/raw/nflverse_injuries/20260909T100005Z) "
        "held 11 2026 rows -- NE and SEA only, published Tuesday for the Wednesday "
        "opener -- while the 16:10 ET capture (20260909T201039Z) held 29, adding SF and "
        "LA for the Thursday game. The 12:00 lineups_wed refit therefore scored SF at LA "
        "with an all-zero injury block on the very day both teams filed. This second "
        "same-day pass lands after the afternoon filings and before the evening refit. "
        "catch_up=True for the same reason the 06:00 job carries it: a late bulk "
        "snapshot is still a valid, un-mislabelled one.",
        dedupe_dir="data/raw/nflverse_injuries",
        dedupe_minutes=120,
        added_on="2026-09-09",
        catch_up=True,
    )


def _player_snapshot_pm_job(day: str) -> Job:
    return Job(
        f"player_snapshot_{day}_pm",
        day,
        "16:45",
        120,
        _cli(
            "player-ingest",
            "--injury-start-season",
            "2009",
            "--injury-end-season",
            "2026",
            "--roster-start-season",
            "2009",
            "--roster-end-season",
            "2026",
            "--snap-start-season",
            "2013",
            "--snap-end-season",
            "2025",
            "--include-postseason",
            "--timestamp-fallback",
            "week_proxy",
        ),
        True,
        "2026-09-09: the consumed half of nflverse_injuries_<day>_pm. Measured the same "
        "day with this exact argv: the 06:28 ET snapshot 20260909T102833Z recorded "
        "n_proxy_rows_per_season 2026=11, the 17:52 ET snapshot 20260909T215234Z "
        "recorded 29, and rebuilding the weak_stack table on the newer one moved SF at "
        "LA from an exactly-zero injury block to -0.140 points of predicted residual and "
        "the SF pick from 55.58% to 56.01%. 16:45 ET is 15m after its capture "
        "counterpart, matching the 06:00/06:15 spacing.",
        dedupe_dir="data/players/raw",
        dedupe_minutes=120,
        added_on="2026-09-09",
        catch_up=True,
    )


def _player_snapshot_job(day: str, at: str = "06:15", *, suffix: str = "") -> Job:
    return Job(
        f"player_snapshot_{day}{suffix}",
        day,
        at,
        180,
        _cli(
            "player-ingest",
            "--injury-start-season",
            "2009",
            "--injury-end-season",
            "2026",
            "--roster-start-season",
            "2009",
            "--roster-end-season",
            "2026",
            "--snap-start-season",
            "2013",
            "--snap-end-season",
            "2025",
            "--include-postseason",
            "--timestamp-fallback",
            "week_proxy",
        ),
        True,
        "2026-09-08: the second half of closing the same injury-data gap its "
        "nflverse_injuries_<day> counterpart closes -- this is what weekly-run's "
        "--refresh-player-data (every lineups_* job, and implicitly every refresh-picks "
        "pass that reads the active card's feature table) actually consumes. "
        "--timestamp-fallback week_proxy (ENG-39) is required: nflverse's 2025+ injuries "
        "release omits date_modified entirely, so the plain default ('drop') zeroes the "
        "injury block for every 2025+ game -- this is the exact argv the 2026-09-08 "
        "manual snapshot (20260908T192720Z) used to put the season's first non-zero "
        "injury cells on the SEA/NE opener. KNOWN, BY-DESIGN LIMIT (not a scheduler "
        "defect): canonicalize_injuries's week_proxy timestamp is "
        "INJURY_PROXY_HOURS_BEFORE_KICKOFF (24h) before that team's own kickoff, and "
        "prediction_safety's lineage check correctly refuses a snapshot whose "
        "effective_timestamp is still in the future -- so a proxied row is not actually "
        "usable by weekly-run's margin-predict step until 24h before its own game's "
        "kickoff, regardless of how early this job runs (measured 2026-09-08: lineups_sat "
        "FAIL(2), 'lineage effective_timestamp is after the prediction timestamp', for "
        "exactly this reason on the Wednesday opener). 06:15 ET (5m after "
        "nflverse_injuries_<day>, avoiding same-tick contention rather than any real "
        "dependency) clears every same-day consumer with hours to spare. catch_up=True: "
        "a late run is still a valid snapshot, matching player_arrests_tue. The _0915 "
        "variant rebuilds from the 09:00 pull (see nflverse_injuries_<day>_0900).",
        dedupe_dir="data/players/raw",
        dedupe_minutes=240 if not suffix else 60,
        added_on="2026-09-08" if not suffix else "2026-09-12",
        catch_up=True,
    )


def _injury_news_job(day: str, at: str = "16:00") -> Job:
    suffix = "" if at == "16:00" else "_" + at.replace(":", "")
    return Job(
        f"injury_news_{day}{suffix}",
        day,
        at,
        120,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "ingest_injury_news.py"),
            "--fresh-snapshot",
        ],
        True,
        "2026-09-09: docs/follow_news_gate.md's served F3p veto reads "
        "load_news_sources/follow_news_for_game (injury_signal_refresh_tilt.py), whose "
        "ProFootballTalk fallback is the ONLY reader for the live 2026 season -- the "
        "official nflverse injury rows carry no date_modified this season "
        "(_season_has_readable_official_rows is False) -- and this bulk PFT scrape "
        "(ingest_injury_news.py) had never been scheduled, so the veto reads no news "
        "and never fires live. --fresh-snapshot (added this session, mirrors "
        "ingest_transaction_news.py's ENG-32 pattern) copies every prior month's "
        "parquet forward with zero network requests and force-refetches only the "
        "current month; without it a scheduled run would fetch the current month "
        "once and then skip it forever. 16:00 ET clears before nflverse_injuries_"
        "<day>_pm (16:30) and lineups_thu_pm (17:00), the consumers the news reader "
        "sits ahead of. catch_up=False: a late bulk headline pull past this window is "
        "still useful but is no longer the timely same-day read this slot is for. "
        "2026-09-10: measured that the hub page lists ~28 links spanning ~12 hours "
        "(5 injury-relevant) and that the source's monthly sitemap stops at 202606, "
        "so a once-a-day pull lost about half of each week's articles with no "
        "archive to backfill them. The pull now runs every four hours Tuesday "
        "16:00 through Monday; each run fetches only articles not already on disk.",
        dedupe_dir="data/raw/injury_news",
        dedupe_minutes=120,
        added_on="2026-09-09" if at == "16:00" else "2026-09-10",
        catch_up=False,
    )


def _inactives_capture(slot: str) -> list[str]:
    return [
        str(UV),
        "run",
        "--no-sync",
        "python",
        str(REPO / "scripts" / "capture_inactives.py"),
        "--current",
        "--slot",
        slot,
    ]


def _december_study(study: str) -> list[str]:
    return [
        str(UV),
        "run",
        "--no-sync",
        "python",
        str(REPO / "scripts" / "run_dec12_study.py"),
        study,
        "capture",
    ]


SCHEDULE: tuple[Job, ...] = (
    *(
        Job(
            f"independent_validation_{day}_{at.replace(':', '')}",
            day,
            at,
            60,
            _december_study("independent-validation"),
            True,
            "Capture frozen combined and raw probabilities for the declared future cohort; "
            "retain the last eligible observation before the normal pool lock.",
            added_on="2026-09-28",
        )
        for day, at in (
            *((day, "12:10") for day in DAYS),
            ("thu", "19:55"),
            ("sun", "08:50"),
            ("sun", "12:50"),
        )
    ),
    *(
        Job(
            f"mod24_forward_log_{day}_{at.replace(':', '')}",
            day,
            at,
            60,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "mod24_forward_log.py"),
            ],
            True,
            "Log the frozen MOD-23 man/zone challenger's pregame picks beside the served "
            "model for the MOD-24 forward study.",
            added_on="2026-10-01",
        )
        for day, at in (("thu", "19:00"), ("sun", "11:00"))
    ),
    *(
        Job(
            f"armb_forward_log_{day}_{at.replace(':', '')}",
            day,
            at,
            60,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "armb_forward_log.py"),
            ],
            True,
            "Log the frozen MOD-23 unit-6 arm B model-alone pick and the four-term card with arm "
            "B substituted beside the served model for the forward study.",
            added_on="2026-10-16",
        )
        for day, at in (("thu", "19:10"), ("sun", "11:10"))
    ),
    *(
        Job(
            f"pool_move_log_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "pool_relative_move_forward_log.py"),
            ],
            True,
            "Log the pool-relative move challenger's side beside the served card before each "
            "pick deadline for the MOD-27 forward study.",
            added_on="2026-11-02",
        )
        for day, at, grace in (
            ("tue", "14:30", 90),
            ("wed", "18:45", 60),
            ("thu", "15:30", 60),
            ("sat", "10:50", 40),
            ("sat", "12:45", 10),
            ("sun", "10:20", 60),
            ("sun", "12:55", 4),
            ("sun", "15:45", 14),
        )
    ),
    *(
        Job(
            f"lead99_llm_read_{view}_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "lead99_llm_read.py"),
                "run",
                "--view",
                view,
            ],
            True,
            "LEAD-99 forward log: a blind sharp-style LLM read of every game against the pool "
            "line, frozen prompt and model, recorded before each game's deadline. The Tuesday "
            "view follows the lock; deadline views follow each inactives drop. The Tuesday "
            "view requires weekly_lock and keeps its window open until 23:30 ET: on "
            "2026-10-27 and 2026-11-10 the board was read after 13:30, the 30-minute window "
            "found no captured week, and that week's Tuesday view was lost. A manual "
            "--run-job weekly_lock the same day satisfies the requirement.",
            added_on="2026-10-20",
            requires=requires,
        )
        for view, day, at, grace, requires in (
            ("tuesday", "tue", "13:30", 600, ("weekly_lock",)),
            ("deadline", "thu", "18:00", 30, ()),
            ("deadline", "sun", "08:40", 30, ()),
            ("deadline", "sun", "11:40", 30, ()),
            ("deadline", "sun", "14:45", 30, ()),
        )
    ),
    *(
        Job(
            f"draftcap_forward_log_{day}_{at.replace(':', '')}",
            day,
            at,
            60,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "draftcap_forward_log.py"),
            ],
            True,
            "Log the frozen MOD-23 unit-10 arm B starter draft-capital model-alone pick beside the "
            "same-pipeline base and the served model for the forward study.",
            added_on="2026-10-18",
        )
        for day, at in (("thu", "19:15"), ("sun", "11:15"))
    ),
    *(
        Job(
            f"mod25_forward_q_{day}_{at.replace(':', '')}",
            day,
            at,
            60,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "mod25_forward_q.py"),
            ],
            True,
            "Log the frozen synthetic-distilled challenger's pregame picks beside the served "
            "model for the MOD-25 forward study.",
            added_on="2026-10-02",
        )
        for day, at in (("thu", "19:05"), ("sun", "11:05"))
    ),
    *(
        Job(
            f"beat_reporters_{day}",
            day,
            "07:30",
            120,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "mod24_u9_beat.py"),
                "capture",
            ],
            True,
            "Timestamped NFL beat-reporter posts from Bluesky for the MOD-24 new-information "
            "study.",
            added_on="2026-10-01",
        )
        for day in DAYS
    ),
    *(
        Job(
            (
                f"travel_interruptions_{day}"
                if at == "08:00"
                else f"travel_interruptions_{day}_{at.replace(':', '')}"
            ),
            day,
            at,
            120,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "capture_travel_interruptions.py"),
            ],
            True,
            "Timestamped travel-interruption mentions in NFL beat-reporter posts, cross-checked "
            "with FAA delay status, kept as a forward-only log.",
            added_on="2026-11-03",
        )
        for day, at in (
            *((day, "08:00") for day in DAYS if day != "mon"),
            ("sun", "10:00"),
        )
    ),
    Job(
        "xlg12_score_sun",
        "sun",
        "20:00",
        120,
        [str(UV), "run", "--no-sync", "python", str(REPO / "scripts" / "xlg12_weekly.py"), "score"],
        True,
        "Score finished frozen college forward rows (v1 and v2) at the opener; idempotent.",
        season_guarded=False,
        added_on="2026-11-03",
        catch_up=True,
    ),
    Job(
        "xlg12_freeze_tue",
        "tue",
        "12:00",
        360,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "xlg12_weekly.py"),
            "freeze",
        ],
        True,
        "Capture college openers, ingest, build features and freeze the next unplayed week "
        "(v1 and v2, opener as model input) before its first kickoff; never re-freezes.",
        season_guarded=False,
        added_on="2026-11-03",
        catch_up=True,
    ),
    *(
        Job(
            f"lead106_forward_{view}_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "lead106_injury_language.py"),
                "forward",
                "--view",
                view,
            ],
            True,
            "LEAD-106 forward log: frozen-prompt read of each listed player's injury wording "
            "(play probability) after the final injury report, written before kickoff.",
            added_on="2026-11-03",
        )
        for view, day, at, grace in (
            ("thursday", "thu", "17:30", 120),
            ("sunday", "sat", "18:00", 360),
        )
    ),
    *(
        Job(
            f"lead108_forward_pregame_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "lead108_forward.py"),
                "pregame",
            ],
            True,
            "LEAD-108 forward log: frozen read-weighted expected-lineup term on the card "
            "probability, written before kickoff from the LEAD-106 reads.",
            added_on="2026-11-16",
        )
        for day, at, grace in (
            ("thu", "18:15", 90),
            ("sat", "18:45", 360),
        )
    ),
    *(
        Job(
            f"card_terms_{day}_{at.replace(':', '')}",
            day,
            at,
            30,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "card_term_recorder.py"),
            ],
            True,
            "Card-term recorder: per-game served probability split into its fitted terms for "
            "every card game, appended after each card refresh.",
            added_on="2026-11-16",
            catch_up=True,
        )
        for day, at in CARD_CHECK_SLOTS
    ),
    *(
        Job(
            f"pm_gap_pregame_{slot}_{day}_{at.replace(':', '')}",
            day,
            at,
            30,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "prediction_market_gap.py"),
                "pregame",
                "--slot",
                slot,
            ],
            True,
            "Prediction-market gap forward log: frozen term from prediction-market win prices "
            "against the book line, written before kickoff.",
            added_on="2026-11-16",
        )
        for slot, day, at in (
            ("tue", "tue", "12:30"),
            ("deadline", "thu", "19:45"),
            ("deadline", "sat", "15:45"),
            ("deadline", "sun", "12:30"),
            ("deadline", "sun", "15:45"),
        )
    ),
    *(
        Job(
            f"mos_fetch_{day}_{at.replace(':', '')}",
            day,
            at,
            20,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "mos_fetch.py"),
            ],
            True,
            "Fetch the newest GFS and MEX forecast bulletins for this week's open-air games "
            "before each card refresh, so served weather follows the training rule.",
            added_on="2026-11-16",
        )
        for day, at in (
            ("tue", "11:55"),
            ("wed", "12:10"),
            ("wed", "18:10"),
            ("thu", "14:55"),
            ("thu", "19:10"),
            ("fri", "12:35"),
            ("fri", "13:25"),
            ("fri", "15:10"),
            ("fri", "18:55"),
            ("sat", "10:25"),
            ("sat", "12:10"),
            ("sun", "08:25"),
            ("sun", "09:55"),
            ("sun", "11:50"),
            ("sun", "12:40"),
            ("sun", "14:55"),
            ("sun", "15:30"),
        )
    ),
    *(
        Job(
            f"pool_number_price_{day}_{at.replace(':', '')}",
            day,
            at,
            20,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "pool_number_price.py"),
                "capture",
            ],
            True,
            "Capture alternate-spread ladders (Bovada) and Kalshi spread strikes so the "
            "market's probability at each pool number is known before the pick deadline.",
            added_on="2026-11-16",
        )
        for day, at in (
            ("thu", "19:30"),
            ("sat", "12:00"),
            ("sun", "09:15"),
            ("sun", "12:50"),
            ("sun", "15:45"),
        )
    ),
    *(
        Job(
            f"prop_market_{sub}_{day}_{at.replace(':', '')}",
            day,
            at,
            20,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "prop_market.py"),
                sub,
            ],
            True,
            "Player-prop forward log: capture props and team totals before each deadline and "
            "write the parameter-free prop-versus-totals diagnostic; graded Tuesday.",
            added_on="2026-11-16",
        )
        for sub, day, at in (
            ("pregame", "thu", "19:30"),
            ("pregame", "sat", "12:00"),
            ("pregame", "sun", "09:15"),
            ("pregame", "sun", "12:50"),
            ("pregame", "sun", "15:45"),
            ("score", "tue", "09:10"),
        )
    ),
    *(
        Job(
            f"card_fidelity_{day}_{at.replace(':', '')}",
            day,
            at,
            30,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "card_fidelity_check.py"),
            ],
            True,
            "Card fidelity check: recompute every open card game and compare side, shown "
            "percentage and input freshness with the card, ledger and term recorder; notifies "
            "on a disagreement.",
            added_on="2026-11-16",
        )
        for day, at in CARD_CHECK_SLOTS
    ),
    *(
        Job(
            f"pooled_stack_{sub}_{day}_{at.replace(':', '')}",
            day,
            at,
            30,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "pooled_stack_forward.py"),
                sub,
            ],
            True,
            "Pooled-stack forward log: frozen 2020-25 stack of as-of signals on the card "
            "probability, written after each card refresh and graded Tuesday.",
            added_on="2026-11-16",
        )
        for sub, day, at in (
            ("pregame", "wed", "12:20"),
            ("pregame", "wed", "18:20"),
            ("pregame", "thu", "15:05"),
            ("pregame", "thu", "19:20"),
            ("pregame", "fri", "19:05"),
            ("pregame", "sat", "10:35"),
            ("pregame", "sat", "19:20"),
            ("pregame", "sun", "10:05"),
            ("pregame", "sun", "12:50"),
            ("pregame", "sun", "15:40"),
            ("score", "tue", "09:15"),
        )
    ),
    *(
        Job(
            f"exchange_move_{sub}_{day}_{at.replace(':', '')}",
            day,
            at,
            30,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "exchange_move.py"),
                sub,
            ],
            True,
            "Exchange-move forward log: frozen Tuesday-to-deadline prediction-exchange move "
            "term beside the served move, written before kickoff and graded Tuesday.",
            added_on="2026-11-16",
        )
        for sub, day, at in (
            ("pregame", "thu", "19:45"),
            ("pregame", "sat", "15:45"),
            ("pregame", "sun", "12:30"),
            ("pregame", "sun", "15:45"),
            ("score", "tue", "09:05"),
        )
    ),
    *(
        Job(
            f"nfelo_forward_{sub}_{day}_{at.replace(':', '')}",
            day,
            at,
            120,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "nfelo_forward.py"),
                sub,
            ],
            True,
            "nfelo forward log: capture nfelo's posted margins with commit time, then the "
            "frozen term on the card probability before kickoff.",
            added_on="2026-11-16",
        )
        for sub, day, at in (
            ("capture", "wed", "09:00"),
            ("pregame", "wed", "09:05"),
            ("capture", "sat", "09:00"),
            ("pregame", "sat", "09:05"),
            ("score", "tue", "13:40"),
        )
    ),
    Job(
        "pm_gap_score_tue",
        "tue",
        "09:00",
        360,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "prediction_market_gap.py"),
            "score",
        ],
        True,
        "Prediction-market gap forward log: grade settled forward rows against the served card.",
        added_on="2026-11-16",
    ),
    *(
        Job(
            f"lead112_forward_pregame_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "lead112_forward.py"),
                "pregame",
            ],
            True,
            "LEAD-112 forward log: frozen Wednesday-to-Friday practice-status change term on "
            "the card probability, written before kickoff.",
            added_on="2026-11-16",
        )
        for day, at, grace in (
            ("thu", "17:00", 90),
            ("fri", "20:30", 600),
        )
    ),
    *(
        Job(
            f"team_hfa_forward_log_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "team_hfa_forward.py"),
                "log",
                "--season",
                "2026",
                "--week",
                "auto",
            ],
            True,
            "Team home edge forward log (post-hoc): frozen term beside the served card, "
            "written before kickoff; never changes a side.",
            requires=("weekly_lock",) if day == "tue" else (),
            added_on="2026-11-21",
        )
        for day, at, grace in (("tue", "14:00", 360), ("sun", "12:15", 30))
    ),
    Job(
        "mkt25_forward_tue",
        "tue",
        "18:30",
        240,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "mkt25_forward_log.py"),
            "--season",
            "2026",
        ],
        True,
        "MKT-25 forward log: opener-revision rows from the Tuesday Splash opener before "
        "the week's first kickoff, declared for Weeks 14-18 on 2026-12-04; exits 2 until "
        "the Tuesday board capture lands, so hourly retries carry it into Wednesday.",
        added_on="2026-12-04",
        retry_backoff_minutes=60,
        max_retries=24,
    ),
    *(
        Job(
            f"lead108_mixture_forward_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "lead108_mixture_forward.py"),
                "log",
            ],
            True,
            "LEAD-108 forward log: unfitted read-weighted and ladder-weighted injury scenario "
            "mixtures on the card probability, written before kickoff from the LEAD-106 reads.",
            added_on="2026-11-21",
        )
        for day, at, grace in (("thu", "18:30", 90), ("sat", "19:00", 360), ("sun", "09:40", 60))
    ),
    *(
        Job(
            f"mkt24_holiday_forward_log_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "mkt24_holiday_forward.py"),
                "log",
            ],
            True,
            "MKT-24 forward log: pool line, Tuesday opener and served side for holiday "
            "games before each pick deadline; no-op in weeks without one.",
            added_on="2026-11-21",
        )
        for day, at, grace in (("tue", "21:00", 180), ("wed", "20:30", 120))
    ),
    Job(
        "per13_forward_refresh_tue",
        "tue",
        "14:20",
        360,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "per13_forward.py"),
            "refresh",
        ],
        True,
        "PER-13: weekly seed-lock and elimination probabilities from the newest schedule "
        "snapshot, stamped as of the run, for the frozen Week 17-18 resting-hazard term.",
        requires=("weekly_lock",),
        added_on="2026-11-21",
    ),
    *(
        Job(
            f"per13_forward_log_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "per13_forward.py"),
                "log",
                "--week",
                "auto",
            ],
            True,
            "PER-13 forward log: frozen resting-hazard term for Weeks 17-18 beside the served "
            "card, written before kickoff; skips outside the declared window.",
            requires=("weekly_lock",) if day == "tue" else (),
            added_on="2026-11-21",
        )
        for day, at, grace in (("tue", "14:30", 360), ("sat", "11:00", 120), ("sun", "10:30", 60))
    ),
    *(
        Job(
            f"sim29_forward_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "sim29_forward.py"),
                "log",
                "--week",
                "auto",
                "--workers",
                "6",
            ],
            True,
            "SIM-29 forward log: simulated lineup draws from the LEAD-106 reads, written "
            "before kickoff; skips outside Weeks 12-18.",
            added_on="2026-11-21",
        )
        for day, at, grace in (("thu", "19:00", 60), ("sat", "20:30", 600))
    ),
    *(
        Job(
            f"lead101_market_excluded_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "lead101_market_excluded.py"),
                "run",
            ],
            True,
            "LEAD-101 market-excluded arm: frozen read of the week's deadline packet with the "
            "market block removed, written before kickoff; scored after Week 18.",
            added_on="2026-11-21",
        )
        for day, at, grace in (("thu", "19:15", 60), ("sun", "09:30", 60))
    ),
    *(
        Job(
            f"ui33_scenarios_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "ui33_scenario_producer.py"),
                "--week",
                "auto",
            ],
            True,
            "UI-33: after a card refresh, recompute each open game's served probability with "
            "the starting quarterback in and out; the board shows a line only when the side "
            "would change and the file matches the active model and card.",
            added_on="2026-11-21",
        )
        for day, at, grace in (
            ("thu", "19:40", 45),
            ("sat", "16:10", 60),
            ("sat", "19:35", 60),
            ("sun", "08:50", 40),
            ("sun", "10:20", 40),
        )
    ),
    Job(
        "lead112_forward_score_tue",
        "tue",
        "13:30",
        360,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "lead112_forward.py"),
            "score",
        ],
        True,
        "LEAD-112 forward log: grade settled forward rows against the served card.",
        added_on="2026-11-16",
    ),
    Job(
        "lead108_forward_score_tue",
        "tue",
        "13:25",
        360,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "lead108_forward.py"),
            "score",
        ],
        True,
        "LEAD-108 forward log: grade settled forward rows against the served card.",
        added_on="2026-11-16",
    ),
    Job(
        "mod54_forward_tue",
        "tue",
        "12:55",
        90,
        [str(UV), "run", "--no-sync", "python", str(REPO / "scripts" / "mod54_forward_log.py")],
        True,
        "MOD-54 forward log: the mirrored-row base model's pregame home cover probabilities "
        "for the current week, written before kickoff (forward-only candidate).",
        requires=("weekly_lock",),
        added_on="2026-11-03",
    ),
    *(
        Job(
            f"served_terms_check_{day}",
            day,
            at,
            60,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "check_served_terms.py"),
            ],
            True,
            "Fails loudly when a served probability term (pool-line offset anchor or line-move "
            "input) is silent for the live week.",
            requires=("weekly_lock",) if day == "tue" else (),
            added_on="2026-11-10",
        )
        for day, at in (("tue", "12:50"), ("thu", "18:30"), ("sun", "09:15"))
    ),
    Job(
        "pool_standing_check_tue",
        "tue",
        "21:30",
        120,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "check_pool_standing.py"),
        ],
        True,
        "Fails loudly when the pool standing files are behind the last settled week; the "
        "Tuesday refresh is normally done by evening, after the Monday game settles and the "
        "lock has run.",
        added_on="2026-11-14",
    ),
    *(
        Job(
            f"thanksgiving_total_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "thanksgiving_total.py"),
                "--games",
                "2026_12_CHI_DET,2026_12_PHI_DAL,2026_12_KC_BUF",
                "--only-on",
                only_on,
                "--out",
                str(REPO / "artifacts" / "thanksgiving_total" / "2026_week12.json"),
            ],
            True,
            "Owner side pot 2026: all three Thanksgiving picks right plus the closest combined "
            "final score. Recomputes the combined-score guess from the newest totals and the "
            "card's current sides, after the Wednesday evening refresh and after the Thursday "
            "inactives refresh before the 1:00 PM kickoff, and pushes it to the owner. Exits "
            "without work on any other date.",
            added_on="2026-11-24",
        )
        for day, at, grace, only_on in (
            ("wed", "18:40", 60, "2026-11-25"),
            ("thu", "12:10", 30, "2026-11-26"),
        )
    ),
    Job(
        "forward_ledger_tue",
        "tue",
        "13:15",
        105,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "forward_weekly.py"),
        ],
        True,
        "Rebuild the matched forward ledger over fully settled weeks, then rerun the "
        "evidence monitor and the online stacker on it, once the weekly lock has loaded "
        "the Monday result. Research only, never served. A partly settled week is skipped.",
        requires=("weekly_lock",),
        added_on="2026-11-14",
    ),
    *(
        Job(
            f"lead105_tiebreak_total_read_{label}_{day}_{at.replace(':', '')}",
            day,
            at,
            30,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "lead105_tiebreak_total_read.py"),
                "run",
                *flags,
            ],
            True,
            "LEAD-105 forward log: a blind language read of the total points in the week's "
            "last game, the pool tiebreak game, frozen prompt and model, recorded with the "
            "market total and the served tiebreaker total. The game-day reads follow the "
            "19:00 odds capture and run only when the last game kicks off that day; the "
            "Sunday 15:05 read precedes the 16:00 pool deadline. Nothing is recorded after "
            "kickoff.",
            added_on="2026-11-14",
        )
        for label, day, at, flags in (
            ("gameday", "mon", "19:10", ("--game-day-only",)),
            ("gameday", "sun", "19:10", ("--game-day-only",)),
            ("deadline", "sun", "15:05", ()),
        )
    ),
    *(
        Job(
            f"schedule_snapshot_{day}",
            day,
            at,
            30,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "capture_schedule_snapshot.py"),
            ],
            True,
            "ENG-58: daily nflverse schedule snapshot so a mid-week kickoff move reaches "
            "the forward-log kickoff guards (scripts/live_kickoff.py).",
            added_on="2026-11-03",
            catch_up=True,
        )
        for day, at in (*((d, "09:00") for d in DAYS if d != "sun"), ("sun", "08:00"))
    ),
    *(
        Job(
            f"lead101_delta_read_{view}_{day}_{at.replace(':', '')}",
            day,
            at,
            30,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "lead101_delta_read.py"),
                "run",
                "--view",
                view,
            ],
            True,
            "LEAD-101 forward log: a no-web LLM read of only the news captured after the "
            "Tuesday freeze, forecasting each game's home-spread move to the deadline line, "
            "frozen prompt and model, recorded before the deadline.",
            added_on="2026-11-03",
        )
        for view, day, at in (("thursday", "thu", "18:30"), ("sunday", "sun", "11:30"))
    ),
    Job(
        "prospective_scorecard_tue",
        "tue",
        "09:30",
        20,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "prospective_scorecard_2026.py"),
        ],
        True,
        "Weekly scorecard of the 2026 prospective record of the served picks.",
        added_on="2026-11-03",
        catch_up=True,
    ),
    Job(
        "prospective_score_tue",
        "tue",
        "09:40",
        30,
        [
            str(UV),
            "run",
            "--no-sync",
            "nfl-ats",
            "prospective-score",
            "--features",
            "data/processed/game_features.parquet",
            "--start-season",
            "2026",
            "--bootstrap-samples",
            "1000",
        ],
        True,
        "Weekly prospective score of the 2026 served picks against the market with a "
        "bootstrap interval.",
        added_on="2026-11-03",
        catch_up=True,
    ),
    Job(
        "build_staff_state_tue",
        "tue",
        "07:45",
        30,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "build_staff_state.py"),
        ],
        True,
        "Rebuild the coordinator staff-state table after the Tuesday coordinator ingest so "
        "in-season staff changes are visible to the change-validation writer.",
        requires=("coordinators_tue",),
        added_on="2026-11-03",
    ),
    Job(
        "per07_staff_state_tue",
        "tue",
        "07:55",
        30,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "per07_write_change_validation.py"),
        ],
        True,
        "Write a stamped change-validation file from the rebuilt staff-state table so the "
        "first-game-back overlay sees an in-season coordinator change before the noon lock.",
        requires=("build_staff_state_tue",),
        added_on="2026-11-03",
    ),
    Job(
        "forward_terms_tue",
        "tue",
        "12:35",
        105,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "forward_terms_week.py"),
            "--week",
            "auto",
        ],
        True,
        "Freeze the SKY-03, SKY-04 and ENV-02 forward predictions for the coming week after "
        "the weekly lock and before the 14:20 lock window closes. Research only, never "
        "served. A failed odds capture blanks only the SKY-04 term.",
        requires=("weekly_lock",),
        added_on="2026-11-03",
    ),
    Job(
        "mod25_wfj_forward_tue",
        "tue",
        "12:50",
        90,
        MOD25_WFJ_FORWARD_AUTO,
        True,
        "Log the joint-engine distilled student's pregame picks for the coming week beside "
        "the served model, after the weekly lock and before the 14:20 lock window closes. "
        "Research only, never served.",
        requires=("weekly_lock",),
        added_on="2026-11-03",
    ),
    Job(
        "mod27_pool_offset_forward_tue",
        "tue",
        "13:05",
        60,
        MOD27_POOL_OFFSET_FORWARD_AUTO,
        True,
        "Log the pool-offset challenger's pick changes for the coming week beside the served "
        "card, after the weekly lock and before the 14:20 lock window closes. Research only, "
        "never served.",
        requires=("weekly_lock",),
        added_on="2026-11-03",
    ),
    Job(
        "nflverse_injuries_fri_2000",
        "fri",
        "20:00",
        180,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "nflverse_injuries_ingest.py"),
        ],
        True,
        "Evening snapshot of the nflverse injuries release: the Friday game-status report "
        "was first seen only at the Saturday morning snapshot, so this one catches it "
        "the night it is published.",
        dedupe_dir="data/raw/nflverse_injuries",
        dedupe_minutes=60,
        added_on="2026-11-03",
    ),
    Job(
        "lead64_freshness_fri",
        "fri",
        "10:00",
        120,
        LEAD64_FRESHNESS_AUDIT,
        True,
        "Friday audit of whether captured injury designations are fresh before kickoff, "
        "stamped with the run time.",
        added_on="2026-11-03",
    ),
    *(
        Job(
            f"prediction_markets_{day}_{at.replace(':', '')}",
            day,
            at,
            45,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "mod24_u8_markets.py"),
                "capture",
            ],
            True,
            "Snapshot Kalshi and Polymarket NFL game prices for the MOD-24 new-information "
            "study; the Tuesday 12:00 run marks the pool freeze.",
            added_on="2026-10-01",
        )
        for day, at in (
            ("tue", "12:00"),
            ("wed", "12:00"),
            ("thu", "12:00"),
            ("thu", "19:30"),
            ("fri", "12:00"),
            ("sat", "12:00"),
            ("sun", "09:15"),
            ("sun", "11:30"),
            ("sun", "12:45"),
            ("sun", "15:30"),
            ("mon", "19:30"),
        )
    ),
    *(
        Job(
            f"lineups_{day}",
            day,
            "14:30" if day == "tue" else "12:00",
            180,
            LINEUP_CAPTURE,
            True,
            "Current depth-chart starters for the static This Week lineup panel.",
            dedupe_dir="artifacts/lineups",
            dedupe_minutes=180,
            added_on="2026-09-03",
        )
        for day in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
    ),
    Job(
        "odds_tue_open",
        "tue",
        "12:05",
        180,
        _ps("odds_capture.ps1"),
        False,
        "Tuesday opener: the grade the pool settles on. The pool's spreads lock "
        "at 12:00 ET (owner, 2026-09-08: 'Spreads lock: Tue 12:00 PM'), so this "
        "is the first capture of the day and lands just after that lock -- it IS "
        "the line the pool grades on. Nothing captures odds earlier on a Tuesday: "
        "the week's opener is the EARLIEST Tuesday quote per book. Wide grace -- "
        "the locked line does not move, so a late capture is still the opener.",
        season_guarded=False,
        dedupe_dir="data/market/raw",
        dedupe_minutes=90,
    ),
    Job(
        "splash_board_tue",
        "tue",
        "12:05",
        15,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "check_splash_board.py"),
        ],
        True,
        "Does data/splash hold a validated capture of the board the pool grades "
        "on for the week the 12:20 lock is about to record? The board is a HAND "
        "read -- capture_splash_lines.py converts text someone copied off the "
        "page, nothing scrapes the site -- so the one manual step in the whole "
        "lock day had no job watching it. Measured 2026-09-09: with only Week 1 "
        "captured, a Week 2 lock spends ~8 minutes refitting and then fails "
        "closed on pool_line_source because three served games carry "
        "whole-number nflverse lines. This asks the same question in a second, "
        "at 12:05, and weekly_lock requires it. Retries every 3 minutes inside "
        "the 15-minute window so a board read that lands at 12:10 still clears "
        "the 12:20 lock; if it lands later, capture it and run "
        "--run-job weekly_lock by hand.",
        added_on="2026-09-09",
        catch_up=False,
        retry_backoff_minutes=3,
        max_retries=4,
    ),
    Job(
        "weekly_lock",
        "tue",
        "12:20",
        120,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "scheduled_weekly_lock.py"),
        ],
        True,
        "Lock-day paper forecast, formed on the line the pool locked at noon. "
        "Runs only for an actual scheduled game week, after the 12:05 opener "
        "and the 12:05 pool-board check both succeed, and closes at 14:20; "
        "picks are due at each game's own kickoff (Sunday 4 PM ET cap), so a "
        "lock after noon costs nothing.",
        added_on="2026-09-02",
        requires=("splash_board_tue",),
    ),
    Job(
        "paired_wind_tue",
        "tue",
        "12:05",
        15,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "capture_paired_wind_forecast.py"),
            "--phase",
            "tuesday",
        ],
        True,
        "Archive GFS and extended-range MEX wind separately at the frozen-line "
        "checkpoint. Deadline captures reuse each product's exact Tuesday valid "
        "time. Actual post-response timestamps exclude late receipts; no catch-up "
        "because a later forecast cannot replace the Tuesday observation.",
        season_guarded=True,
        added_on="2026-09-29",
        catch_up=False,
    ),
    *(
        Job(
            f"paired_wind_{day}_{at.replace(':', '')}",
            day,
            at,
            15,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "capture_paired_wind_forecast.py"),
                "--phase",
                "deadline",
            ],
            True,
            "Collect the same GFS/MEX products and exact valid times as Tuesday "
            "within 90 minutes of each pick deadline. Slots cover the scheduled "
            "kickoff clusters, including early overseas games and the Sunday "
            "16:00 ET cap for late Sunday and Monday games. The collector skips "
            "games outside their window and marks post-deadline receipts ineligible; "
            "catch-up cannot recover a missed forecast observation.",
            season_guarded=True,
            added_on="2026-09-29",
            catch_up=False,
        )
        for day, at in (
            ("tue", "18:50"),
            ("wed", "18:50"),
            ("thu", "11:45"),
            ("thu", "15:15"),
            ("thu", "19:05"),
            ("fri", "11:45"),
            ("fri", "13:45"),
            ("fri", "15:15"),
            ("fri", "18:50"),
            ("sat", "15:45"),
            ("sat", "18:50"),
            ("sun", "08:15"),
            ("sun", "11:45"),
            ("sun", "14:45"),
        )
    ),
    Job(
        "airnow_tue_checkpoint",
        "tue",
        "11:40",
        15,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "capture_airnow_hourly.py"),
        ],
        True,
        "No-auth EPA hourly AQI file capture immediately before the Tuesday-noon "
        "research checkpoint. AirNow normally publishes each UTC hour at ~:35; "
        "the capture intentionally selects the latest completed observation hour.",
        dedupe_dir="data/raw/airnow_hourly",
        dedupe_minutes=50,
        added_on="2026-09-02",
    ),
    Job(
        "odds_wed_opener",
        "wed",
        "18:00",
        90,
        _ps("odds_capture.ps1"),
        False,
        "Pre-Wednesday-opener line, ~2h before an 8:20 kickoff; also the "
        "first post-Tuesday line every ordinary week.",
        season_guarded=False,
        dedupe_dir="data/market/raw",
        dedupe_minutes=90,
        added_on="2026-09-07",
    ),
    Job(
        "odds_thu_tnf",
        "thu",
        "18:00",
        90,
        _ps("odds_capture.ps1"),
        False,
        "Pre-TNF, ~2h before an 8:15 kickoff.",
        season_guarded=False,
        dedupe_dir="data/market/raw",
        dedupe_minutes=90,
    ),
    Job(
        "odds_sat",
        "sat",
        "12:00",
        180,
        _ps("odds_capture.ps1"),
        False,
        "Saturday state of the board.",
        season_guarded=False,
        dedupe_dir="data/market/raw",
        dedupe_minutes=90,
    ),
    *(
        Job(
            name,
            day,
            at,
            90,
            _ps("odds_capture.ps1"),
            False,
            "2026-09-12: there was no capture between odds_thu_tnf (Thu 18:00) and odds_sat "
            "(Sat 12:00), a 42-hour hole across the Friday injury designations that move "
            "lines the most; ATL at PIT went from -3.5 to -6 in it and both Friday's 13:30 "
            "last call and Saturday's 07:29 pass re-decided on Thursday's lines. Each of "
            "these lands just before a refresh pass that reads it.",
            season_guarded=False,
            dedupe_dir="data/market/raw",
            dedupe_minutes=60,
            added_on="2026-09-12",
        )
        for name, day, at in (
            ("odds_fri_1230", "fri", "12:30"),
            ("odds_fri_1800", "fri", "18:00"),
            ("odds_sat_1000", "sat", "10:00"),
        )
    ),
    Job(
        "odds_sun_close",
        "sun",
        "12:30",
        25,
        _ps("odds_capture.ps1"),
        False,
        "CLOSING line for the 13:00 slate. Short grace on purpose: a capture "
        "after 13:00 is not a close, it is a live line, and mislabelling that "
        "would corrupt every CLV number computed from it.",
        season_guarded=False,
        dedupe_dir="data/market/raw",
        dedupe_minutes=90,
    ),
    Job(
        "odds_sun_late",
        "sun",
        "16:15",
        60,
        _ps("odds_capture.ps1"),
        False,
        "Late-window close.",
        season_guarded=False,
        dedupe_dir="data/market/raw",
        dedupe_minutes=90,
    ),
    Job(
        "odds_mon_mnf",
        "mon",
        "19:00",
        90,
        _ps("odds_capture.ps1"),
        False,
        "Pre-MNF.",
        season_guarded=False,
        dedupe_dir="data/market/raw",
        dedupe_minutes=90,
    ),
    *(
        Job(
            f"odds_espn_{name}",
            day,
            at,
            30,
            ESPN_ODDS_CAPTURE,
            True,
            "Single-book DraftKings pregame spreads and totals from ESPN pickcenter. "
            "A 403, 429 or 5xx stops that run only and records the refusal; one 403 on "
            "2026-09-20 had become a permanent block until 2026-11-08, when a retry "
            "captured all 14 Week 9 games.",
            season_guarded=False,
            dedupe_dir="data/market/raw",
            dedupe_minutes=15,
            added_on="2026-09-20",
        )
        for name, day, at in (
            ("tue_open", "tue", "12:05"),
            ("wed", "wed", "18:00"),
            ("thu", "thu", "18:00"),
            ("fri_midday", "fri", "12:30"),
            ("fri_evening", "fri", "18:00"),
            ("sat_morning", "sat", "10:00"),
            ("sat_midday", "sat", "12:00"),
            ("sun_morning", "sun", "11:00"),
            ("sun_close", "sun", "12:20"),
            ("sun_late", "sun", "16:15"),
            ("mon", "mon", "19:00"),
        )
    ),
    Job(
        "odds_tue_open_halves",
        "tue",
        "12:05",
        180,
        _cli("odds-ingest-halves"),
        False,
        "LEAD-61 per-event half/quarter-game market capture riding the "
        "Tuesday opener window; requires=('odds_tue_open',) for its event "
        "ids and quota reading.",
        season_guarded=False,
        added_on="2026-09-05",
        requires=("odds_tue_open",),
    ),
    Job(
        "odds_sat_halves",
        "sat",
        "12:00",
        180,
        _cli("odds-ingest-halves"),
        False,
        "LEAD-61 per-event half/quarter-game market capture riding the "
        "Saturday board window; requires=('odds_sat',) for its event ids "
        "and quota reading.",
        season_guarded=False,
        added_on="2026-09-05",
        requires=("odds_sat",),
    ),
    Job(
        "odds_wed_opener_halves",
        "wed",
        "18:00",
        90,
        _cli("odds-ingest-halves"),
        False,
        "LEAD-61 per-event half/quarter-game market capture riding the "
        "Wednesday opener window; requires=('odds_wed_opener',) for its "
        "event ids and quota reading. Added 2026-09-11: the Tuesday/"
        "Saturday pair alone left every Wed/Thu game with only one "
        "half-line snapshot and no paired late read.",
        season_guarded=False,
        added_on="2026-09-11",
        requires=("odds_wed_opener",),
    ),
    Job(
        "odds_thu_tnf_halves",
        "thu",
        "18:00",
        90,
        _cli("odds-ingest-halves"),
        False,
        "LEAD-61 per-event half/quarter-game market capture riding the "
        "Thursday TNF window; requires=('odds_thu_tnf',) for its event "
        "ids and quota reading. Added 2026-09-11, same gap as "
        "odds_wed_opener_halves.",
        season_guarded=False,
        added_on="2026-09-11",
        requires=("odds_thu_tnf",),
    ),
    Job(
        "odds_sun_close_halves",
        "sun",
        "12:30",
        25,
        _cli("odds-ingest-halves"),
        False,
        "LEAD-61 per-event half/quarter-game market capture riding the "
        "Sunday closing-line window; requires=('odds_sun_close',) for its "
        "event ids and quota reading. Added 2026-09-11 to complete the "
        "paired-snapshot coverage LEAD-61's own bar (a season of paired "
        "weekly snapshots) needs.",
        season_guarded=False,
        added_on="2026-09-11",
        requires=("odds_sun_close",),
    ),
    Job(
        "odds_mon_mnf_halves",
        "mon",
        "19:00",
        90,
        _cli("odds-ingest-halves"),
        False,
        "LEAD-61 per-event half/quarter-game market capture riding the "
        "Monday MNF window; requires=('odds_mon_mnf',) for its event ids "
        "and quota reading. Added 2026-09-11, same gap as "
        "odds_sun_close_halves.",
        season_guarded=False,
        added_on="2026-09-11",
        requires=("odds_mon_mnf",),
    ),
    Job(
        "player_props_sat",
        "sat",
        "12:00",
        180,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "ingest_player_props.py"),
            "--seasons",
            "2026",
            "--markets",
            "player_pass_yds",
            "--earliest-kickoff-only",
            "--snapshot-weekday",
            "saturday",
            "--budget",
            "200",
            "--quota-floor",
            "600",
        ],
        False,
        "MKT-13 v2 archive contract: earliest-kickoff-only player_pass_yds "
        "tranche at Saturday noon ET, one immutable snapshot per run under "
        "data/raw/odds_api_props. Budget 200 covers a full 2026-season sweep "
        "(18 weeks x ~11 credits for an already-posted week, ~1 for an "
        "unposted one) well inside the 600-credit registry floor "
        "(config/source_policies.json, the_odds_api).",
        dedupe_dir="data/raw/odds_api_props",
        dedupe_minutes=180,
        added_on="2026-09-11",
    ),
    Job(
        "player_props_tue",
        "tue",
        "12:30",
        180,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "ingest_player_props.py"),
            "--seasons",
            "2026",
            "--markets",
            "player_pass_yds",
            "--earliest-kickoff-only",
            "--snapshot-weekday",
            "tuesday",
            "--budget",
            "200",
            "--quota-floor",
            "600",
        ],
        False,
        "MKT-13 v2 archive contract: earliest-kickoff-only player_pass_yds "
        "tranche at Tuesday 12:30 ET, 30m after the pool's own noon lock so "
        "the week's books have had a chance to post the early game's props. "
        "Same budget/floor reasoning as player_props_sat.",
        dedupe_dir="data/raw/odds_api_props",
        dedupe_minutes=180,
        added_on="2026-09-11",
    ),
    *(
        Job(
            f"public_betting_{day}",
            day,
            "12:00",
            180,
            _ps("public_betting_capture.ps1"),
            True,
            "Tuesday pre-publication and Thursday pre-kickoff public-split snapshots.",
            season_guarded=False,
            dedupe_dir="data/raw/public_betting_live",
            dedupe_minutes=90,
            added_on="2026-09-28",
        )
        for day in ("tue", "thu")
    ),
    Job(
        "public_betting_sat",
        "sat",
        "12:00",
        240,
        _ps("public_betting_capture.ps1"),
        True,
        "Saturday bet%/money% snapshot.",
        season_guarded=False,
        dedupe_dir="data/raw/public_betting_live",
        dedupe_minutes=90,
    ),
    Job(
        "public_betting_sun",
        "sun",
        "12:00",
        45,
        _ps("public_betting_capture.ps1"),
        True,
        "Sunday pre-kickoff bet%/money%; must precede the 13:00 slate.",
        season_guarded=False,
        dedupe_dir="data/raw/public_betting_live",
        dedupe_minutes=90,
    ),
    Job(
        "odds_private_sun",
        "sun",
        "12:10",
        35,
        PRIVATE_SUNDAY_ODDS_CAPTURE,
        True,
        "Private personal-research leader spread capture before Sunday pick refresh; "
        "source age guard skips redundant calls and HTTP blocks stop a source.",
        season_guarded=False,
        added_on="2026-09-20",
    ),
    Job(
        "odds_tape_sun",
        "sun",
        "12:12",
        35,
        [
            *ODDS_TAPE_CAPTURE,
            "--duration-minutes",
            "48",
            "--end-before-et",
            SUNDAY_TAPE_END_AT,
        ],
        True,
        "Sunday pre-kickoff Bovada spread tape sampled every 8.5 seconds with the "
        "provider's last-updated time, for the lead-lag latency estimate. Starts after "
        "odds_private_sun because both read the same Bovada endpoint; it stops before the "
        "12:30 batch so the jobs queued behind it in the single-threaded daemon clear "
        "before the 12:40 and 12:45 last-call jobs, and skips when started too late "
        "(on 2026-11-15 a late start ran it to 13:14 and the 12:45 last-call refresh was "
        "missed).",
        season_guarded=False,
        added_on="2026-11-03",
    ),
    Job(
        "odds_2h_probe_thu_20261105",
        "thu",
        "21:25",
        90,
        LEAD61_PROBE_ON_DATE,
        True,
        "One-off probe: does Bovada list a second-half line at halftime of Jacksonville at "
        "Baltimore on 2026-11-05 (kickoff 20:15 ET). Runs 70 minutes from 21:25; the argv "
        "exits at once on any other Thursday because the scheduler has no single-date job.",
        season_guarded=False,
        added_on="2026-11-03",
    ),
    *(
        Job(
            name,
            day,
            at,
            90,
            PRIVATE_SUNDAY_ODDS_CAPTURE,
            True,
            "Mid-week Bovada/Odds Gap spread capture so Books now and the market-move "
            "term read a current line between Tuesday and Sunday. Same script and "
            "per-source 30-minute age guard as odds_private_sun, at the line-moving "
            "windows the retired paid odds slots used.",
            season_guarded=False,
            added_on="2026-09-23",
        )
        for name, day, at in (
            ("odds_private_mon", "mon", "12:00"),
            ("odds_private_tue_1210", "tue", "12:10"),
            ("odds_private_tue", "tue", "14:25"),
            ("odds_private_wed", "wed", "18:00"),
            ("odds_private_fri", "fri", "12:30"),
            ("odds_private_sat", "sat", "10:00"),
        )
    ),
    *(
        Job(
            name,
            day,
            at,
            30,
            DEADLINE_ODDS_CAPTURE,
            True,
            "Leader spread capture just before a pick-deadline refresh, so the move term "
            "reads a quote from the hour before the deadline as its training feature does. "
            "Before 2026-11-11 the Thursday primetime pass read Wednesday 18:00 quotes and "
            "the Sunday 16:00 lock read the 12:10 capture. No age guard: each run fetches.",
            season_guarded=False,
            added_on="2026-11-11",
        )
        for name, day, at in (
            ("odds_private_wed_1900", "wed", "19:00"),
            ("odds_private_thu_1140", "thu", "11:40"),
            ("odds_private_thu_1450", "thu", "14:50"),
            ("odds_private_thu_1900", "thu", "19:00"),
            ("odds_private_fri_1315", "fri", "13:15"),
            ("odds_private_fri_1500", "fri", "15:00"),
            ("odds_private_fri_1845", "fri", "18:45"),
            ("odds_private_sat_1535", "sat", "15:35"),
            ("odds_private_sat_1900", "sat", "19:00"),
            ("odds_private_sun_0815", "sun", "08:15"),
            ("odds_private_sun_1445", "sun", "14:45"),
            ("odds_private_sun_1520", "sun", "15:20"),
        )
    ),
    Job(
        "injuries_wed",
        "wed",
        "17:30",
        240,
        INJURY_CAPTURE,
        False,
        "PAUSED by MKT-09 source policy: NFL.com terms require express consent "
        "before systematic retrieval.",
        dedupe_dir="data/raw/nflcom_injuries",
        dedupe_minutes=300,
    ),
    Job(
        "injuries_thu",
        "thu",
        "17:30",
        240,
        INJURY_CAPTURE,
        False,
        "PAUSED by MKT-09 source policy: NFL.com terms require express consent "
        "before systematic retrieval.",
        dedupe_dir="data/raw/nflcom_injuries",
        dedupe_minutes=300,
    ),
    Job(
        "injuries_fri",
        "fri",
        "17:30",
        240,
        INJURY_CAPTURE,
        False,
        "PAUSED by MKT-09 source policy: NFL.com terms require express consent "
        "before systematic retrieval.",
        dedupe_dir="data/raw/nflcom_injuries",
        dedupe_minutes=300,
    ),
    Job(
        "injuries_sat",
        "sat",
        "10:00",
        240,
        INJURY_CAPTURE,
        False,
        "PAUSED by MKT-09 source policy: NFL.com terms require express consent "
        "before systematic retrieval.",
        dedupe_dir="data/raw/nflcom_injuries",
        dedupe_minutes=300,
    ),
    *(
        _sportradar_injury_job(day, at, report)
        for day, at, report in (
            ("wed", "17:30", "weekly practice report"),
            ("thu", "17:30", "weekly practice report"),
            ("fri", "17:30", "final game-status report"),
            ("sat", "10:00", "post-Friday fallback"),
        )
    ),
    Job(
        "refresh_wed",
        "wed",
        "18:15",
        90,
        _cli("refresh-picks", "--record-decisions", "--note", "wednesday_opener"),
        True,
        "Pre-Wednesday-opener pass (2026 Week 1 opens Wednesday): runs on the "
        "odds_wed_opener capture and closes before an 8:20 kickoff; a no-op "
        "in weeks with no Wednesday game.",
        added_on="2026-09-07",
    ),
    Job(
        "refresh_thu",
        "thu",
        "15:00",
        240,
        _cli("refresh-picks", "--record-decisions", "--note", "thursday_afternoon"),
        True,
        "Pre-TNF pass: finalizes Thursday picks on Tue-to-Thu information.",
    ),
    Job(
        "refresh_sat",
        "sat",
        "10:30",
        300,
        _cli("refresh-picks", "--record-decisions", "--note", "saturday_pass"),
        True,
        "Everything not yet locked gets another look.",
    ),
    Job(
        "refresh_sun",
        "sun",
        "10:00",
        300,
        _cli(
            "refresh-picks",
            "--record-decisions",
            "--note",
            "sunday_morning_final",
            "--publish-card",
        ),
        True,
        "FINAL pass; the only one that touches the card, additively.",
    ),
    *(
        Job(
            f"refresh_last_call_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            _cli("refresh-picks", "--record-decisions", "--note", f"last_call_{day}_{at}"),
            True,
            "MKT-08 (2026-09-10, docs/refresh_timing_policy.md): a refresh at each "
            "game's own deadline beat the fixed passes by +0.20 accuracy points "
            "(probability_positive 0.976) at fewer runs per week, and the fixed "
            "schedule left four kinds of game with no look near kickoff: "
            "Wednesday-afternoon games (no refresh before 18:15), Friday games "
            "(20-25 h from the Thursday pass), Saturday 13:00 games (2.5 h from "
            "the 10:30 pass) and Sunday 09:30 ET London games (14 h from the "
            "Saturday evening pass). These four passes close those holes; on a "
            "week without such a game they are an extra ordinary pass.",
            season_guarded=True,
            added_on=added_on,
            catch_up=False,
        )
        for day, at, grace, added_on in (
            ("wed", "12:15", 60, "2026-09-10"),
            ("fri", "13:30", 60, "2026-09-10"),
            ("sat", "12:15", 40, "2026-09-10"),
            ("sun", "08:30", 45, "2026-09-10"),
            ("sun", "12:45", 10, "2026-09-13"),
            ("sun", "15:35", 20, "2026-11-11"),
            ("fri", "12:40", 15, "2026-11-11"),
            ("fri", "15:15", 60, "2026-11-11"),
            ("fri", "19:00", 60, "2026-11-11"),
        )
    ),
    Job(
        "refresh_trigger_log_sun",
        "sun",
        SUNDAY_EARLY_LAST_CALL_AT,
        10,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "refresh_trigger_log.py"),
            "--scan",
            "--current",
            "--dispatch",
            "--trigger-source",
            "refresh_trigger_log_sun",
        ],
        True,
        "MKT-08 prospective Sunday news-trigger scan and refresh dispatch for "
        "game-keyed, deadline-valid lineup, inactive, and line-move events.",
        added_on="2026-09-22",
        catch_up=False,
    ),
    Job(
        "backup_data",
        "sun",
        "22:00",
        300,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "backup_data.py"),
            "--include-artifacts",
        ],
        True,
        "Weekly off-device mirror to E:. Runs AFTER the week's last capture "
        "(refresh_sun 10:00, odds_sun_late 16:15) so a week's point-in-time "
        "data or artifact ledger is never left unmirrored over the following "
        "week. Needs no "
        "dedupe guard: backup_data.py is idempotent by construction -- a "
        "second run finds every file size- and mtime-identical and copies "
        "nothing (measured 2026-08-27: 14.6s for a no-op pass over 42,839 "
        "files), so double-scheduling costs seconds, not a re-copy. If the "
        "mirror drive is absent the run fails loudly and the next one resumes; "
        "a partial copy is not a corrupt state.",
        season_guarded=False,
        added_on="2026-08-27",
        catch_up=True,
    ),
    Job(
        "backup_offsite",
        "sun",
        "22:30",
        300,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "offsite_backup.py"),
        ],
        True,
        "Weekly encrypted off-site restic snapshot of data/, artifacts/ and "
        "registry/ to the friend's server over the WireGuard tunnel "
        "(sftp:backup-server:/data/restic). Runs 30 minutes after the E: "
        "mirror so both copies hold the same week. Incremental after the "
        "first seed, so a weekly run is minutes, not the hour the seed "
        "took; restic is resumable, so a run cut off by the 1800s job "
        "timeout leaves a repository the next run completes. The E: mirror "
        "is on the same house's power and network; this copy is not.",
        season_guarded=False,
        added_on="2026-09-10",
        catch_up=True,
    ),
    Job(
        "coordinators_tue",
        "tue",
        "07:30",
        120,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "ingest_coordinator_history.py"),
            "--league",
            "--inseason",
            "--max-requests",
            "100",
            "--delay",
            "1.0",
        ],
        True,
        "2026-09-10: the post-bye new-playcaller prospective challenger and "
        "the playcaller-change screens read OC/HC/DC tenure from the newest "
        "data/raw/coordinators snapshot. The ingest script had been deleted in "
        "the repository cut and the last snapshot had no 2026 row, so the "
        "challenger was inert; restored the same night with a 2026 season "
        "ceiling and run once (32 requests, 70 s). Weekly on Tuesday morning so "
        "a midseason coordinator change is on disk before the noon lock. "
        "Cache-backed and idempotent: an unchanged week costs a handful of "
        "requests.",
        season_guarded=False,
        dedupe_dir="data/raw/coordinators",
        dedupe_minutes=1440,
        added_on="2026-09-10",
        catch_up=True,
    ),
    Job(
        "tv_audiences_tue",
        "tue",
        "07:45",
        120,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "ingest_tv_audiences.py"),
            "--discover",
        ],
        True,
        "MKT-14 (2026-09-11): the tv_attention_fade_overlay prospective "
        "challenger needs each week's national-TV audiences; the Sports Media "
        "Watch season page it was built on stopped after 2022, so the weekly "
        "Awful Announcing ratings recap (policy row awful_announcing_tv_ratings, "
        "one dated post per week, publication time from the article meta) is "
        "the live source. --discover polls the tag page and no-ops when nothing "
        "new is posted; the snapshot lands under data/raw/tv_audiences/<stamp>.",
        season_guarded=True,
        dedupe_dir="data/raw/tv_audiences",
        dedupe_minutes=1440,
        added_on="2026-09-11",
        catch_up=True,
    ),
    Job(
        "player_arrests_tue",
        "tue",
        "07:00",
        90,
        _cli("ingest-player-arrests"),
        True,
        "Feeds the PROMOTED player-arrest policy component on the live card "
        "(HANDOFF.md). Runs at 07:00, closing by 08:30 -- a full two hours "
        "before odds_tue_open (09:00, the grade the pool settles on) so a "
        "fresh arrest snapshot is always on disk before the Tuesday publish "
        "reads it. Idempotent by construction: every run fetches the USA "
        "Today public arrests table (no auth, no paid API) into a fresh "
        "UTC-stamped snapshot dir and never mutates an old one, so running "
        "late or twice just adds a newer, equally valid snapshot -- catch_up "
        "is safe. Measured 2026-08-31: 56 pages, 1,116 rows, ~3-4 minutes "
        "including the 1.5s per-page delay, well inside the 90m grace and "
        "the 1800s subprocess timeout.",
        season_guarded=False,
        dedupe_dir="data/raw/player_arrests",
        dedupe_minutes=240,
        added_on="2026-09-01",
        catch_up=True,
        retry_backoff_minutes=15,
        max_retries=2,
    ),
    *(_nflverse_injuries_job(day) for day in ("wed", "thu", "fri", "sat", "sun")),
    *(_player_snapshot_job(day) for day in ("wed", "thu", "fri", "sat", "sun")),
    *(
        _nflverse_injuries_job(day, "09:00", suffix="_0900")
        for day in ("wed", "thu", "fri", "sat", "sun")
    ),
    *(
        _player_snapshot_job(day, "09:15", suffix="_0915")
        for day in ("tue", "wed", "thu", "fri", "sat", "sun")
    ),
    *(_nflverse_injuries_pm_job(day) for day in ("wed", "thu", "fri", "sat")),
    *(_player_snapshot_pm_job(day) for day in ("wed", "thu", "fri", "sat")),
    *(_injury_news_job(day) for day in ("wed", "thu", "fri", "sat", "sun", "mon")),
    *(
        _injury_news_job(day, at)
        for day in ("tue", "wed", "thu", "fri", "sat", "sun", "mon")
        for at in ("00:00", "04:00", "08:00", "12:00", "20:00")
        if not (day == "tue" and at in ("00:00", "04:00", "08:00", "12:00"))
    ),
    _injury_news_job("tue"),
    Job(
        "injury_news_sun_early",
        "sun",
        "11:30",
        20,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "ingest_injury_news.py"),
            "--fresh-snapshot",
        ],
        True,
        "2026-09-09: a second same-day PFT pull ahead of refresh_sun_inactives_early "
        "(11:55, closing 12:50 before the 13:00 ET slate) so Sunday-morning injury "
        "news filed since the 16:00 Saturday pull can still veto a Sunday follow "
        "before that refresh reads it. 20m grace closes at 11:50, five minutes clear "
        "of 11:55.",
        dedupe_dir="data/raw/injury_news",
        dedupe_minutes=120,
        added_on="2026-09-09",
        catch_up=False,
    ),
    *(
        Job(
            f"lineups_{day}_pm",
            day,
            at,
            120,
            LINEUP_CAPTURE,
            True,
            "2026-09-09: a capture nothing rebuilds the feature table from is not on the "
            "card. lineups_<day> refits at 12:00 ET off the 06:15 snapshot, so a report "
            "filed that afternoon cannot reach a pick until the next day's noon refit -- "
            "and for a Thursday game there is no next day. This runs the same "
            "refresh_lineup_forecast.py argv the noon job runs, so it inherits that "
            "job's fail-closed behaviour unchanged. The TIME is set by the week_proxy "
            "horizon, not by the filing time: canonicalize_injuries stamps an undated "
            "report at its own game's kickoff minus 24h, and lineage.py refuses a card "
            "whose effective_timestamp is still in the future, so a refit before that "
            "horizon aborts rather than prices the report. Measured 2026-09-09: the "
            "Thursday SF at LA rows captured at 16:10 ET carry effective_observed_at "
            "2026-09-10T00:35Z (kickoff 2026-09-11T00:35Z minus 24h), so a 17:05 ET "
            "refit would have failed exactly the way lineups_tue failed on 2026-09-08. "
            "wed 20:45 clears a Thursday-night kickoff's horizon; sat 13:30 clears the "
            "Sunday 13:00 ET horizon that carries most of the slate.",
            dedupe_dir="artifacts/margin_predictions",
            dedupe_minutes=120,
            added_on="2026-09-09",
        )
        for day, at in (("wed", "20:45"), ("thu", "17:00"), ("sat", "13:30"))
    ),
    Job(
        "lineups_sun_am",
        "sun",
        "09:30",
        120,
        LINEUP_CAPTURE,
        True,
        "2026-09-13: refresh_sun (10:00) and refresh_sun_inactives_early (11:55) refit "
        "the raw model on the feature table, and until this job the newest table on a "
        "Sunday morning was Saturday's 13:30 refit. The league feed regenerates about "
        "07:35-08:15 ET and nflverse_injuries_sun_0900 / player_snapshot_sun_0915 "
        "capture it, so a 09:30 refit puts Sunday's designations on the card before "
        "the first pick refresh instead of at lineups_sun's 12:00 refit, half an hour "
        "before the early kickoffs. The 60-minute dedupe is deliberate: a hand-run "
        "refit at breakfast must not cost the day this 09:30 pass.",
        dedupe_dir="artifacts/margin_predictions",
        dedupe_minutes=60,
        added_on="2026-09-13",
    ),
    Job(
        "inactives_sun_early",
        "sun",
        "11:35",
        15,
        _inactives_capture("sun_early"),
        True,
        "Covers the 147 Sun-13:00-ET 2026 kickoffs (docs/inactives_channel.md "
        "Section 2). True T-90 for a 13:00 kickoff is 11:30 ET; 11:35 gives the "
        "source a moment to publish before the first fetch, same idea as "
        "odds_sun_close's short grace. This slot's deadline equals kickoff "
        "itself (pick_refresh.sunday_pick_lock does not bind until 16:00 ET), "
        "so the doc's measured +90m slack at T-90 is real runway before lock.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-09-01",
        catch_up=False,
    ),
    Job(
        "inactives_sun_late",
        "sun",
        "14:40",
        15,
        _inactives_capture("sun_late"),
        True,
        "Covers the 58 Sun-16:05..17:00-ET 2026 kickoffs (docs/inactives_channel.md "
        "Section 2). True T-90 ranges 14:35-15:30 ET depending on the week's exact "
        "late slate, but the BINDING deadline for this slot is the week's fixed "
        "Sunday 16:00 ET pick lock, not each game's own kickoff -- 14:40 lands "
        "inside every week's T-90 window while leaving 65 minutes of grace-close "
        "margin (14:40 + 15m grace = 14:55) before that lock.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-09-01",
        catch_up=False,
    ),
    Job(
        "inactives_sun_intl",
        "sun",
        "08:35",
        15,
        _inactives_capture("sun_early"),
        True,
        "Sun 09:30 ET international kickoff (6 games in 2026, docs/inactives_channel.md "
        "Section 2) had no capture inside [T-90, kickoff) in Weeks 3-6; 08:35 is T-55 "
        "so the page is likely populated. Slot label sun_early because SLOTS is a "
        "fixed set and the label only tags the manifest.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-10-18",
        catch_up=False,
    ),
    Job(
        "inactives_sun_early_second",
        "sun",
        "12:20",
        40,
        _inactives_capture("sun_early"),
        True,
        "Second pass for the 13:00 ET slate (T-40): measured Weeks 3-6, the 11:35 pass "
        "saw only 7-9 of 24-28 pending teams listed by rotowire, which posts per game "
        "staggered. dedupe_minutes=30 because the 60-minute default would swallow "
        "this run (11:35 snapshot is 45 minutes older). Grace 40 (2026-11-24) closes the "
        "window at the 13:00 kickoff: in Week 10 this pass queued behind the noon batch "
        "and started at 13:14, losing 5 team-games, and the capture already drops rows "
        "taken after kickoff.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=30,
        added_on="2026-10-18",
        catch_up=False,
    ),
    Job(
        "inactives_sun_late_second",
        "sun",
        "15:20",
        15,
        _inactives_capture("sun_late"),
        True,
        "Second pass for the 16:05/16:25 ET slate (T-45/T-65): the 14:40 pass saw 0-2 "
        "of 10-12 pending teams listed. 15:20 is after the Sunday 16:00 ET lock only "
        "for the 16:25+ cluster; captures after the lock feed only the research ledger "
        "and freshness, not the served pick. dedupe_minutes=30 because the 14:40 "
        "snapshot is 40 minutes older and the 60-minute default would swallow this run.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=30,
        added_on="2026-10-18",
        catch_up=False,
    ),
    Job(
        "inactives_thu_afternoon_early",
        "thu",
        "11:35",
        15,
        _inactives_capture("thu_afternoon_early"),
        True,
        "Thu variant, Option A of docs/inactives_channel.md Section 6: measured "
        "2026 Thu kickoffs are 13:00/16:30/20:15/20:20/20:35 ET (Thanksgiving and "
        "the season-opener week kick earlier than the usual TNF slot), so one "
        "fixed time cannot cover them all -- three jobs approximate T-90 for each "
        "historically observed cluster. This one covers a 13:00 ET kickoff "
        "(T-90=11:30 ET). Named _early/_primetime rather than reusing the doc's "
        "literal 'inactives_thu_afternoon' name for two separate times: Job.name "
        "doubles as the run-state key (f'{name}@{date}'), so two same-named Jobs "
        "landing on the same Thursday would collide and the later one would "
        "silently no-op against the earlier one's already-written state entry.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-09-01",
        catch_up=False,
    ),
    Job(
        "inactives_thu_afternoon_late",
        "thu",
        "15:05",
        15,
        _inactives_capture("thu_afternoon_late"),
        True,
        "Second Thu cluster: covers a 16:30 ET kickoff (T-90=15:00 ET). See "
        "inactives_thu_afternoon_early's comment for why this needs its own "
        "job/name rather than sharing one.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-09-01",
        catch_up=False,
    ),
    Job(
        "inactives_thu_primetime_second",
        "thu",
        "19:35",
        15,
        _inactives_capture("thu_primetime"),
        True,
        "Second pass for the Thursday primetime slate (T-40 for 20:15): the single 18:50 "
        "pass caught 1 of 2 teams in Weeks 4, 6, 9 and 10 and 0 of 2 in Week 8. "
        "dedupe_minutes=30 because the 18:50 snapshot is 45 minutes older and the "
        "60-minute default would swallow this run.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=30,
        added_on="2026-11-24",
        catch_up=False,
    ),
    Job(
        "inactives_thu_primetime",
        "thu",
        "18:50",
        20,
        _inactives_capture("thu_primetime"),
        True,
        "Third Thu cluster: covers the regular TNF kickoff times, measured 2026 "
        "as 20:15/20:20/20:35 ET (T-90=18:45-19:05 ET). Wider 20m grace than the "
        "two afternoon jobs because this one window has to straddle three "
        "distinct historically observed kickoff times instead of one.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-09-01",
        catch_up=False,
    ),
    Job(
        "inactives_wed_primetime",
        "wed",
        "18:50",
        20,
        _inactives_capture("wed_primetime"),
        True,
        "Wednesday primetime opener (2026 Week 1: 20:20 ET, T-90=18:50 ET); "
        "the inactives_thu_primetime window, one day earlier.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-09-09",
        catch_up=False,
    ),
    Job(
        "inactives_sat_early",
        "sat",
        "15:30",
        15,
        _inactives_capture("sat_early"),
        True,
        "Sat variant, same Option-A gap as Thu (docs/inactives_channel.md "
        "Section 6): 2026 measured only 2 Sat games (17:00/20:20 ET), but a "
        "real December late-season Saturday slate can carry more games at more "
        "varied times. Covers a 17:00 ET kickoff (T-90=15:30 ET).",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-09-01",
        catch_up=False,
    ),
    Job(
        "inactives_sat_late",
        "sat",
        "18:50",
        20,
        _inactives_capture("sat_late"),
        True,
        "Covers a 20:20 ET Sat kickoff (T-90=18:50 ET). docs/inactives_channel.md "
        "Section 6 only formalized the 15:30 ET Sat job by name and noted in "
        "prose that a later kickoff would need a second job 'at sat 18:50 ET' "
        "without writing it up as its own proposal -- added here as its own row "
        "for the same reason the Thu cluster needs three, following the doc's "
        "own logic rather than leaving that second job unbuilt.",
        dedupe_dir="data/players/inactives",
        dedupe_minutes=60,
        added_on="2026-09-01",
        catch_up=False,
    ),
    Job(
        "refresh_thu_inactives_early",
        "thu",
        "11:55",
        55,
        _cli("refresh-picks", "--record-decisions", "--note", "thu_inactives_early"),
        True,
        "After inactives_thu_afternoon_early closes at 11:50; its 55m grace ends "
        "at 12:50, ten minutes before a 13:00 ET kickoff.",
        added_on="2026-09-02",
        catch_up=False,
    ),
    Job(
        "refresh_thu_inactives_late",
        "thu",
        "15:25",
        55,
        _cli("refresh-picks", "--record-decisions", "--note", "thu_inactives_late"),
        True,
        "After inactives_thu_afternoon_late closes at 15:20; its 55m grace ends "
        "at 16:20, ten minutes before a 16:30 ET kickoff.",
        added_on="2026-09-02",
        catch_up=False,
    ),
    Job(
        "refresh_thu_inactives_primetime",
        "thu",
        "19:15",
        50,
        _cli("refresh-picks", "--record-decisions", "--note", "thu_inactives_primetime"),
        True,
        "After inactives_thu_primetime closes at 19:10; its 50m grace ends at "
        "20:05, ten minutes before the earliest 20:15 ET primetime kickoff.",
        added_on="2026-09-02",
        catch_up=False,
    ),
    Job(
        "refresh_wed_inactives_primetime",
        "wed",
        "19:15",
        50,
        _cli("refresh-picks", "--record-decisions", "--note", "wed_inactives_primetime"),
        True,
        "After inactives_wed_primetime closes at 19:10; its 50m grace ends at "
        "20:05, fifteen minutes before the 20:20 ET Wednesday opener kickoff.",
        added_on="2026-09-09",
        catch_up=False,
    ),
    Job(
        "refresh_sat_inactives_early",
        "sat",
        "15:50",
        60,
        _cli("refresh-picks", "--record-decisions", "--note", "sat_inactives_early"),
        True,
        "After inactives_sat_early closes at 15:45; its 60m grace ends at 16:50, "
        "ten minutes before a 17:00 ET kickoff.",
        added_on="2026-09-02",
        catch_up=False,
    ),
    Job(
        "refresh_sat_inactives_late",
        "sat",
        "19:15",
        55,
        _cli("refresh-picks", "--record-decisions", "--note", "sat_inactives_late"),
        True,
        "After inactives_sat_late closes at 19:10; its 55m grace ends at 20:10, "
        "ten minutes before a 20:20 ET kickoff.",
        added_on="2026-09-02",
        catch_up=False,
    ),
    Job(
        "refresh_sun_inactives_early",
        "sun",
        "11:55",
        55,
        _cli("refresh-picks", "--record-decisions", "--note", "sun_inactives_early"),
        True,
        "After inactives_sun_early closes at 11:50; its 55m grace ends at 12:50, "
        "ten minutes before the 13:00 ET slate.",
        added_on="2026-09-02",
        catch_up=False,
    ),
    Job(
        "refresh_sun_inactives_late",
        "sun",
        "15:00",
        50,
        _cli("refresh-picks", "--record-decisions", "--note", "sun_inactives_late"),
        True,
        "After inactives_sun_late closes at 14:55; its 50m grace ends at 15:50, "
        "ten minutes before the fixed Sunday 16:00 ET lock.",
        added_on="2026-09-02",
        catch_up=False,
    ),
    *(
        Job(
            f"g55_forward_{sub}_{day}_{at.replace(':', '')}",
            day,
            at,
            grace,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "g55_s_all_v2_forward.py"),
                sub,
            ],
            True,
            "G55-U7 frozen forward log: the model-alone pick at the Tuesday opener with live "
            "actives from the latest inactives capture in the 90 minutes before each game's "
            "deadline, beside the frozen base and the served card. Each pregame slot follows "
            "an inactives capture and its refresh pass and sits after them in this schedule, "
            "and its grace closes before that slate's first kickoff or the Sunday 16:00 ET "
            "lock. Graded Tuesday; nothing is refit.",
            added_on="2026-11-24",
        )
        for sub, day, at, grace in (
            ("pregame", "wed", "19:20", 35),
            ("pregame", "thu", "12:00", 50),
            ("pregame", "thu", "15:30", 50),
            ("pregame", "thu", "19:20", 45),
            ("pregame", "thu", "19:40", 25),
            ("pregame", "sat", "15:55", 55),
            ("pregame", "sat", "19:20", 50),
            ("pregame", "sun", "08:40", 40),
            ("pregame", "sun", "12:00", 50),
            ("pregame", "sun", "12:50", 9),
            ("pregame", "sun", "15:05", 45),
            ("pregame", "sun", "15:40", 15),
            ("score", "tue", "09:25", 60),
        )
    ),
    Job(
        "referee_assignments_wed",
        "wed",
        "15:00",
        240,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "capture_referee_assignments.py"),
            "--current",
        ],
        True,
        "Weekly officiating-crew assignment capture (Football Zebras). Wed "
        "15:00 ET clears every 2025-measured publish timestamp (latest "
        "normal-week sample: Wed 12:42 ET) by 2+ hours. catch_up=True: a late "
        "run is still a valid snapshot, not a mislabelled one, matching "
        "player_arrests_tue/backup_data's reasoning rather than the odds "
        "captures' point-in-time-only one.",
        dedupe_dir="data/players/referee_assignments",
        dedupe_minutes=240,
        added_on="2026-09-01",
        catch_up=True,
    ),
    Job(
        "pfr_transactions_wed",
        "wed",
        "07:00",
        120,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "ingest_transaction_news.py"),
            "--fresh-snapshot",
        ],
        True,
        "Live PFR transaction-wire capture feeding late-week injury/roster "
        "awareness. Fresh dated snapshot per run (ENG-32); prior years "
        "copied forward with no re-fetch, bounded cost per run.",
        season_guarded=True,
        dedupe_dir="data/raw/pfr_transactions",
        dedupe_minutes=2000,
        added_on="2026-09-03",
        catch_up=True,
    ),
    Job(
        "pfr_transactions_sat",
        "sat",
        "07:00",
        120,
        [
            str(UV),
            "run",
            "--no-sync",
            "python",
            str(REPO / "scripts" / "ingest_transaction_news.py"),
            "--fresh-snapshot",
        ],
        True,
        "Live PFR transaction-wire capture feeding late-week injury/roster "
        "awareness. Fresh dated snapshot per run (ENG-32); prior years "
        "copied forward with no re-fetch, bounded cost per run.",
        season_guarded=True,
        dedupe_dir="data/raw/pfr_transactions",
        dedupe_minutes=2000,
        added_on="2026-09-03",
        catch_up=True,
    ),
    *(
        Job(
            f"settle_{day}",
            day,
            "23:59",
            120,
            _cli("settle", "--write-graded"),
            True,
            "2026-09-09: nothing turned a final score into a graded row until the NEXT "
            "Tuesday. weekly-run is the only thing that refreshes "
            "data/processed/game_features.parquet, and prospective-score reads results out "
            "of that table -- and it only ever covered two of the fifteen ledgers a lock "
            "and refresh week writes. This grades every ledger at its own frozen decision "
            "line against results fetched now, writes the graded rows BESIDE each ledger "
            "(the recorded picks are never touched) and refreshes "
            "artifacts/settlement/game_results.parquet, which the board's settled strip "
            "reads on top of the weekly feature table. 23:59 ET clears the last kickoff of "
            "each game day (TNF, SNF, MNF all end by ~23:30); catch_up=True because a late "
            "run is still a correct settlement, and the grace runs to 01:59 so a result "
            "that lands after midnight is still caught. --write-graded is stripped by "
            "--dry, so a manual rehearsal reports without writing.",
            season_guarded=True,
            added_on="2026-09-09",
            catch_up=True,
        )
        for day in ("wed", "thu", "sun", "mon")
    ),
    *(
        Job(
            f"publish_site_{day}_{at.replace(':', '')}",
            day,
            at,
            180,
            [str(UV), "run", "--no-sync", "python", str(REPO / "scripts" / "publish_site.py")],
            True,
            "2026-09-29: nothing republished or pushed the public site after settlement, so "
            "the board's results and tiebreaker record only moved when a session published "
            "by hand. This rebuilds the site from current artifacts and commits and pushes "
            "only the site files: after each night's settlement (Fri, Mon and Tue 00:30 ET) "
            "and after the Tuesday lock window closes (Tue 14:30 ET).",
            season_guarded=True,
            added_on="2026-09-29",
            catch_up=True,
            retry_backoff_minutes=15,
            max_retries=8,
        )
        for day, at in (("fri", "00:30"), ("mon", "00:30"), ("tue", "00:30"), ("tue", "14:30"))
    ),
    Job(
        "verify_full_weekly",
        "mon",
        "03:00",
        240,
        [str(UV), "run", "--no-sync", "python", str(REPO / "scripts" / "verify_full.py")],
        False,
        "Full verification tier (ENG-11): the AGENTS.md release gate "
        "(ruff format --check, ruff check, mypy src, full pytest), run "
        "on a schedule separate from the fast PR loop. Disabled by "
        "default -- enable deliberately, this is a multi-minute CPU-bound "
        "run, not something to fire unattended by default.",
        season_guarded=False,
        added_on="2026-09-04",
        catch_up=True,
    ),
    *(
        Job(
            f"sync_captures_{day}_{at.replace(':', '')}",
            day,
            at,
            150,
            [
                str(UV),
                "run",
                "--no-sync",
                "python",
                str(REPO / "scripts" / "sync_captures.py"),
            ],
            True,
            "OPS-06 (2026-09-10): the friend's server runs the same capture schedule "
            "under NFL_ATS_SCHEDULER_ROLE=capture so a window this machine sleeps "
            "through is still captured. Every three hours this job lists the server's "
            "snapshot directories over SSH, pulls the ones that fill a gap here "
            "(no local capture of that source within the job's dedupe window), marks "
            "each pulled directory with a capture_host file, logs a file-level diff "
            "for windows both hosts captured (this machine's copy is the one served), "
            "and removes accounted-for server copies; gap-filling pulls verify file "
            "names and sizes before deletion. Runs only "
            "on the primary role; catch_up so a machine waking from sleep reconciles "
            "before its next refresh.",
            season_guarded=False,
            added_on="2026-09-10",
            catch_up=True,
        )
        for day in DAYS
        for at in ("00:30", "03:30", "06:30", "09:30", "12:30", "15:30", "18:30", "21:30")
    ),
    *(
        Job(
            f"ats_consensus_{day}_{at.replace(':', '')}",
            day,
            at,
            60,
            _december_study("ats-consensus"),
            True,
            "Record the 2026 consensus comparison after private quotes, before the "
            "earlier of kickoff and Sunday 12:45 ET. Research only.",
            added_on="2026-12-12",
        )
        for day, at in (
            ("wed", "19:25"),
            ("thu", "19:52"),
            ("fri", "12:40"),
            ("sat", "10:40"),
            ("sun", "08:48"),
            ("sun", "12:27"),
        )
    ),
)


def _role_enabled(job: Job) -> bool:
    if SCHEDULER_ROLE != "capture":
        return job.enabled
    return job.enabled and job.name.startswith(CAPTURE_JOB_PREFIXES)


if SCHEDULER_ROLE == "capture":
    SCHEDULE = tuple(replace(job, enabled=_role_enabled(job)) for job in SCHEDULE)


SNAPSHOT_NAME = re.compile(r"^(\d{8}T\d{6}Z)$")


def newest_snapshot_age_minutes(relative_dir: str, now: datetime) -> float | None:

    root = REPO / relative_dir
    if not root.is_dir():
        return None
    newest: datetime | None = None
    for child in root.iterdir():
        if not child.is_dir():
            continue
        match = SNAPSHOT_NAME.match(child.name)
        if not match:
            continue
        try:
            stamp = datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except ValueError:
            continue
        if newest is None or stamp > newest:
            newest = stamp
    if newest is None:
        return None
    return (now - newest).total_seconds() / 60.0


def already_captured(job: Job, now: datetime) -> tuple[bool, float | None]:
    if not job.dedupe_dir or job.dedupe_minutes <= 0:
        return False, None
    age = newest_snapshot_age_minutes(job.dedupe_dir, now)
    if age is None:
        return False, None
    return age < job.dedupe_minutes, age


def predates_job(job: Job, start: datetime) -> bool:

    if not job.added_on:
        return False
    return start.date() < date.fromisoformat(job.added_on)


def snapshot_in_window(job: Job, start: datetime) -> bool:

    if not job.dedupe_dir:
        return False
    root = REPO / job.dedupe_dir
    if not root.is_dir():
        return False
    end = start + timedelta(minutes=job.grace_minutes)
    for child in root.iterdir():
        if not child.is_dir():
            continue
        match = SNAPSHOT_NAME.match(child.name)
        if not match:
            continue
        try:
            stamp = datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except ValueError:
            continue
        if start <= stamp <= end:
            return True
    return False


_SEASON_CACHE: list[Any] = []


def season_active(when: datetime) -> bool:

    if not _SEASON_CACHE:
        hits = sorted((REPO / "data" / "raw").glob("*/schedules.parquet"))
        if not hits:
            _SEASON_CACHE.append(None)
        else:
            import pandas as pd

            sched = pd.read_parquet(hits[-1], columns=["game_type", "gameday"])
            sched = sched.loc[
                sched["game_type"].astype(str).isin({"REG", "WC", "DIV", "CON", "SB"})
            ]
            days = pd.to_datetime(sched["gameday"], errors="coerce").dropna()
            _SEASON_CACHE.append(set(days.dt.date))
    known = _SEASON_CACHE[0]
    if known is None:
        return True
    day = when.date()
    return any((day + timedelta(days=offset)) in known for offset in range(-10, 4))


def load_state() -> dict[str, Any]:
    if not STATE_PATH.is_file():
        return {"runs": {}}
    try:
        return cast("dict[str, Any]", json.loads(STATE_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {"runs": {}}


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(STATE_PATH)


def write_heartbeat(
    *,
    started_at: datetime,
    now: datetime,
    code_sha256: str | None = None,
    schedule_digest: str | None = None,
) -> None:

    HEARTBEAT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": os.getpid(),
        "started_at": started_at.isoformat(timespec="seconds"),
        "last_poll_at": now.isoformat(timespec="seconds"),
        "poll_seconds": POLL_SECONDS,
        "enabled_job_count": sum(1 for job in SCHEDULE if job.enabled),
        "code_sha256": code_sha256 if code_sha256 is not None else compute_code_sha256(),
        "schedule_digest": (
            schedule_digest if schedule_digest is not None else compute_schedule_digest()
        ),
    }
    tmp = HEARTBEAT_PATH.with_suffix(".tmp")
    with _HEARTBEAT_WRITE_LOCK:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(HEARTBEAT_PATH)


_HEARTBEAT_WRITE_LOCK = threading.Lock()


def start_heartbeat_keepalive(
    *,
    started_at: datetime,
    code_sha256: str,
    schedule_digest: str,
    stop: threading.Event,
) -> threading.Thread:

    def _beat() -> None:
        while not stop.wait(POLL_SECONDS):
            try:
                write_heartbeat(
                    started_at=started_at,
                    now=datetime.now(tz=ET),
                    code_sha256=code_sha256,
                    schedule_digest=schedule_digest,
                )
            except Exception as exc:  # pragma: no cover - the beat must never kill the loop
                log(f"HEARTBEAT-ERROR {type(exc).__name__}: {exc}")

    thread = threading.Thread(target=_beat, name="heartbeat-keepalive", daemon=True)
    thread.start()
    return thread


def read_heartbeat() -> dict[str, Any] | None:
    if not HEARTBEAT_PATH.is_file():
        return None
    try:
        payload = json.loads(HEARTBEAT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def compute_code_sha256() -> str:

    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def compute_schedule_digest() -> str:

    canonical = [
        {
            "name": job.name,
            "weekday": job.day,
            "time": job.at,
            "grace": job.grace_minutes,
            "enabled": job.enabled,
            "command": job.command,
            "added_on": job.added_on,
        }
        for job in SCHEDULE
    ]
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _short_hash(value: str | None) -> str:

    return value[:12] if value else "unknown"


_DEFAULT_JOB_HEALTH: dict[str, Any] = {
    "last_success_at": None,
    "last_failure_at": None,
    "last_error": "",
    "consecutive_failures": 0,
    "missed_window_count": 0,
}

_COMPLETED_RUN_STATUSES = frozenset({"OK", "ALREADY-CAPTURED", "OK-MANUAL", "CAUGHT_UP"})
_PREREQUISITE_RUN_STATUSES = frozenset({"OK", "ALREADY-CAPTURED", "OK-MANUAL"})


def _job_health_entry(state: dict[str, Any], job_name: str) -> dict[str, Any]:
    job_health: dict[str, Any] = state.setdefault("job_health", {})
    entry: dict[str, Any] = job_health.setdefault(job_name, dict(_DEFAULT_JOB_HEALTH))
    return entry


def log(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=ET).isoformat(timespec="seconds")
    line = f"{stamp} {message}"
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def occurrence(job: Job, now: datetime) -> datetime:

    target_h, target_m = (int(part) for part in job.at.split(":"))
    days_back = (now.weekday() - DAYS[job.day]) % 7
    day = (now - timedelta(days=days_back)).date()
    stamp = datetime.combine(day, datetime.min.time(), tzinfo=ET).replace(
        hour=target_h, minute=target_m
    )
    if stamp > now:
        stamp -= timedelta(days=7)
    return stamp


def retry_eligible(job: Job, record: dict[str, Any], now: datetime) -> bool:

    if job.retry_backoff_minutes <= 0 or job.max_retries <= 0:
        return False
    if not str(record.get("status", "")).startswith("FAIL"):
        return False
    if int(record.get("retries", 0)) >= job.max_retries:
        return False
    ran_at_raw = record.get("ran_at")
    if not ran_at_raw:
        return False
    try:
        ran_at = datetime.fromisoformat(str(ran_at_raw))
    except ValueError:
        return False
    return now >= ran_at + timedelta(minutes=job.retry_backoff_minutes)


def due_jobs(now: datetime, state: dict[str, Any]) -> list[tuple[Job, datetime]]:
    due: list[tuple[Job, datetime]] = []
    for job in SCHEDULE:
        if not job.enabled:
            continue
        start = occurrence(job, now)
        key = f"{job.name}@{start.date().isoformat()}"
        record = state["runs"].get(key)
        if record is not None:
            if not retry_eligible(job, record, now):
                continue
        elif job.season_guarded and not season_active(start):
            continue
        if predates_job(job, start):
            continue
        if not start <= now <= start + timedelta(minutes=job.grace_minutes):
            continue
        blocked = unsatisfied_prerequisites(job, start, state)
        if blocked:
            note_blocked(job, start, blocked, state)
            continue
        due.append((job, start))
    return due


def unsatisfied_prerequisites(job: Job, start: datetime, state: dict[str, Any]) -> list[str]:

    blocked = []
    for required_name in job.requires:
        record = state["runs"].get(f"{required_name}@{start.date().isoformat()}", {})
        if record.get("status") in _PREREQUISITE_RUN_STATUSES:
            continue
        entry = state.get("job_health", {}).get(required_name) or {}
        manual_status = entry.get("last_manual_status")
        manual_at = _health_time(entry.get("last_manual_run_at"))
        if (
            manual_status == "OK"
            and manual_at is not None
            and manual_at.astimezone(ET).date() == start.date()
        ):
            continue
        status = record.get("status", "no record")
        if manual_status:
            status = f"{status}; last manual {manual_status}"
        blocked.append(f"{required_name}={status}")
    return blocked


def prerequisites_satisfied(job: Job, start: datetime, state: dict[str, Any]) -> bool:

    return not unsatisfied_prerequisites(job, start, state)


def note_blocked(job: Job, start: datetime, blocked: list[str], state: dict[str, Any]) -> None:

    entry = _job_health_entry(state, job.name)
    key = f"{job.name}@{start.date().isoformat()}"
    if entry.get("last_blocked_notice") == key:
        return
    entry["last_blocked_notice"] = key
    closes = (start + timedelta(minutes=job.grace_minutes)).strftime("%H:%M")
    log(
        f"BLOCKED {job.name} (window {start.isoformat()}, closes {closes}): "
        f"prerequisites not successful: {', '.join(blocked)}"
    )


def record_already_captured(job: Job, start: datetime, age: float, state: dict[str, Any]) -> None:

    state["runs"][f"{job.name}@{start.date().isoformat()}"] = {
        "status": "ALREADY-CAPTURED",
        "window_start": start.isoformat(),
        "newest_snapshot_age_minutes": round(age, 1),
    }
    entry = _job_health_entry(state, job.name)
    entry["last_success_at"] = datetime.now(tz=ET).isoformat(timespec="seconds")
    entry["consecutive_failures"] = 0
    log(f"ALREADY-CAPTURED {job.name}: a snapshot {age:.0f}m old already covers this window")


def sweep_missed(now: datetime, state: dict[str, Any]) -> None:

    for job in SCHEDULE:
        if not job.enabled:
            continue
        start = occurrence(job, now)
        key = f"{job.name}@{start.date().isoformat()}"
        if key in state["runs"] or (job.season_guarded and not season_active(start)):
            continue
        if predates_job(job, start):
            continue
        if now > start + timedelta(minutes=job.grace_minutes):
            if snapshot_in_window(job, start):
                state["runs"][key] = {
                    "status": "ALREADY-CAPTURED",
                    "window_start": start.isoformat(),
                    "note": "a snapshot exists inside this window (captured by another runner)",
                }
                entry = _job_health_entry(state, job.name)
                entry["last_success_at"] = datetime.now(tz=ET).isoformat(timespec="seconds")
                entry["consecutive_failures"] = 0
                continue
            if job.catch_up:
                run_job(job, start, state, catch_up=True)
                continue
            record: dict[str, Any] = {
                "status": "MISSED",
                "window_start": start.isoformat(),
            }
            if not prerequisites_satisfied(job, start, state):
                record["blocked_by"] = list(job.requires)
            state["runs"][key] = record
            entry = _job_health_entry(state, job.name)
            entry["missed_window_count"] = int(entry.get("missed_window_count", 0)) + 1
            blocked = (
                f"; prerequisites not successful: {', '.join(job.requires)}"
                if record.get("blocked_by")
                else ""
            )
            log(f"MISSED {job.name} (window {start.isoformat()} +{job.grace_minutes}m{blocked})")
            if job.name == LOCK_JOB_NAME:
                send_notification(
                    "NFL picks not locked",
                    "This week's picks were not locked, so the site still shows last week. "
                    "Read the pool board, save the lines, then run the lock by hand.",
                    priority="urgent",
                )


def failure_detail(stderr: str | None, stdout_tail: str, *, limit: int = 300) -> str:

    text = (stderr or "").strip() or stdout_tail
    return text[-limit:]


JOB_SUBPROCESS_TIMEOUT_SECONDS = 7200


def execute_job(command: list[str]) -> tuple[str, str]:
    status, detail, _ = execute_job_with_output(command)
    return status, detail


def execute_job_with_output(command: list[str]) -> tuple[str, str, str]:
    stdout = ""
    try:
        no_window = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        proc = subprocess.run(
            command,
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=JOB_SUBPROCESS_TIMEOUT_SECONDS,
            creationflags=no_window,
        )
        stdout = proc.stdout or ""
        out = stdout.strip().splitlines()
        tail = out[-1][:300] if out else ""
        status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
        detail = tail if proc.returncode == 0 else failure_detail(proc.stderr, tail)
    except subprocess.TimeoutExpired:
        status, detail = "FAIL(timeout)", f"exceeded {JOB_SUBPROCESS_TIMEOUT_SECONDS}s"
    except OSError as exc:
        status, detail = "FAIL(oserror)", str(exc)[:300]
    return status, detail, stdout


def _user_environment_value(name: str) -> str:
    value = os.environ.get(name, "")
    if value or sys.platform != "win32":
        return value
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            stored, _kind = winreg.QueryValueEx(key, name)
    except OSError:
        return ""
    return str(stored)


def ntfy_topic() -> str:
    return _user_environment_value("NFL_ATS_NTFY_TOPIC")


def ntfy_url() -> str:
    return _user_environment_value("NFL_ATS_NTFY_URL") or "https://ntfy.sh"


SMTP_HOST = "smtp.gmail.com"
SMTP_SSL_PORT = 465


def send_email_alert(title: str, message: str) -> bool:
    user = _user_environment_value("NFL_ATS_SMTP_USER")
    password = _user_environment_value("NFL_ATS_SMTP_PASSWORD")
    recipient = _user_environment_value("NFL_ATS_ALERT_EMAIL") or user
    if not user or not password:
        log(f"EMAIL-SKIP {title}: NFL_ATS_SMTP_USER or NFL_ATS_SMTP_PASSWORD not set")
        return False
    email = EmailMessage()
    email["Subject"] = title
    email["From"] = user
    email["To"] = recipient
    email.set_content(message)
    try:
        with smtplib.SMTP_SSL(
            SMTP_HOST, SMTP_SSL_PORT, context=ssl.create_default_context(), timeout=30
        ) as server:
            server.login(user, password)
            refused = server.send_message(email)
    except (smtplib.SMTPException, OSError) as exc:
        log(f"EMAIL-FAIL {title}: {str(exc)[:200]}")
        return False
    if refused:
        log(f"EMAIL-FAIL {title}: refused {sorted(refused)}")
        return False
    log(f"EMAIL-OK {title}")
    return True


def send_notification(title: str, message: str, *, priority: str = "high") -> bool:
    emailed = send_email_alert(title, message)
    return send_ntfy(title, message, priority=priority) or emailed


def send_ntfy(title: str, message: str, *, priority: str = "high") -> bool:
    topic = ntfy_topic()
    if not topic:
        log(f"NOTIFY-SKIP {title}: no NFL_ATS_NTFY_TOPIC in the environment or user registry")
        return False
    request = urllib.request.Request(
        f"{ntfy_url().rstrip('/')}/{topic}",
        data=message.encode("utf-8"),
        headers={"Title": title, "Priority": priority, "Tags": "football"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read().decode("utf-8", "replace")
            delivered = 200 <= response.status < 300
    except (urllib.error.URLError, OSError) as exc:
        log(f"NOTIFY-FAIL {title}: {str(exc)[:200]}")
        return False
    try:
        message_id = str(json.loads(body).get("id", ""))
    except (json.JSONDecodeError, AttributeError):
        message_id = ""
    status = "NOTIFY-OK" if delivered and message_id else "NOTIFY-FAIL"
    log(f"{status} {title}: http {response.status} id {message_id or 'none'}")
    return delivered and bool(message_id)


def parse_job_json(stdout: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    position = stdout.find("{")
    while position >= 0:
        try:
            payload, end = decoder.raw_decode(stdout, position)
        except json.JSONDecodeError:
            position = stdout.find("{", position + 1)
            continue
        if isinstance(payload, dict):
            found.append(payload)
        position = stdout.find("{", end)
    for payload in reversed(found):
        if "changed_picks" in payload:
            return payload
    return found[0] if found else None


def _side_label(game: dict[str, Any], side: str) -> str:
    spread = game.get("decision_home_spread")
    if spread is None:
        return str(game.get("home_team" if side == "HOME" else "away_team", side))
    home_line = -float(spread)
    if side == "HOME":
        return f"{game['home_team']} {home_line:+.1f}"
    return f"{game['away_team']} {-home_line:+.1f}"


def describe_pick_change(game: dict[str, Any]) -> str:
    was = _side_label(game, str(game.get("previous_pick_side", "")))
    now = _side_label(game, str(game.get("new_pick_side", "")))
    probability = float(game.get("new_home_cover_probability") or 0.5)
    if game.get("new_pick_side") == "AWAY":
        probability = 1.0 - probability
    reason = ""
    policy = str(game.get("movement_policy") or "")
    delta = game.get("movement_delta")
    followed = game.get("new_pick_side") != game.get("model_only_pick_side")
    if policy and delta is not None and followed:
        reason = (
            f"; line moved {float(delta):.1f} toward {now.split()[0]}, "
            "one fitted input to the probability"
        )
    matchup = f"{game['away_team']} at {game['home_team']}"
    return f"{matchup}: was {was}, now {now} ({probability:.0%}{reason})"


ALARM_JOB_PREFIXES: tuple[str, ...] = ("served_terms_check_", "pool_standing_check_")
ALARM_DETAIL_CHARS = 180
BOARD_JOB_NAME = "splash_board_tue"
LOCK_JOB_NAME = "weekly_lock"


def notify_after_job(job: Job, status: str, detail: str, stdout: str) -> None:
    if job.name in {BOARD_JOB_NAME, LOCK_JOB_NAME}:
        if status not in {"OK", "CAUGHT_UP"}:
            title = (
                "NFL pool lines needed" if job.name == BOARD_JOB_NAME else "NFL picks not locked"
            )
            send_notification(title, detail[:ALARM_DETAIL_CHARS], priority="urgent")
        return
    if job.name.startswith(ALARM_JOB_PREFIXES):
        if status not in {"OK", "CAUGHT_UP"}:
            send_notification("NFL card check failed", detail[:ALARM_DETAIL_CHARS])
        return
    if job.name.startswith("thanksgiving_total_"):
        result = parse_job_json(stdout) if status in {"OK", "CAUGHT_UP"} else None
        if result is not None and result.get("status") == "ok":
            send_notification("Thanksgiving score guess", str(result.get("message", "")))
        elif status not in {"OK", "CAUGHT_UP"}:
            send_notification("Thanksgiving score guess failed", detail[:ALARM_DETAIL_CHARS])
        return
    if not job.name.startswith(("refresh_", "lineups_")):
        return
    if status not in {"OK", "CAUGHT_UP"}:
        send_notification(
            f"Refresh failed: {job.name}",
            f"{status} {detail[:ALARM_DETAIL_CHARS]} -- the card was NOT refreshed.",
        )
        return
    payload = parse_job_json(stdout)
    if payload is None:
        return
    best_pick_ledger = payload.get("best_pick_refresh_ledger")
    if (
        isinstance(best_pick_ledger, dict)
        and job.name.startswith("refresh_sun")
        and not best_pick_ledger.get("recorded")
    ):
        log(f"BEST-PICK-LEDGER {job.name}: {json.dumps(best_pick_ledger, default=str)[:300]}")
    changes = [game for game in payload.get("changed_picks", []) if game.get("eligible", True)]
    lines = [describe_pick_change(g) for g in changes]
    nomination = payload.get("best_pick_renomination")
    if (
        isinstance(nomination, dict)
        and nomination.get("served") is True
        and nomination.get("moved") is True
        and nomination.get("previous_game_id")
        and nomination.get("game_id")
        and nomination["previous_game_id"] != nomination["game_id"]
    ):
        previous = nomination.get("previous_matchup", "the previous game")
        current = nomination.get("matchup", "the new game")
        lines.append(f"Best Pick moved from {previous} to {current}.")
    if not lines:
        return
    log(f"PICK-CHANGE {job.name}: " + "; ".join(lines))
    send_notification(
        "NFL pick update",
        "\n".join(lines),
        priority="urgent",
    )
    publish = [str(UV), "run", "--no-sync", "python", str(REPO / "scripts" / "publish_site.py")]
    site_status, site_detail, _ = execute_job_with_output(publish)
    log(f"PICK-CHANGE-PUBLISH {site_status} {job.name}: {site_detail}")
    if site_status != "OK":
        send_notification(
            "NFL site not updated",
            "A pick changed but the public site did not republish: "
            f"{site_status} {site_detail[:160]}",
            priority="urgent",
        )


RECORDING_FLAGS: frozenset[str] = frozenset(
    {"--record-decisions", "--publish-card", "--write-graded"}
)


def dry_command(command: list[str]) -> list[str]:
    stripped = [token for token in command if token not in RECORDING_FLAGS]
    if (
        (
            "independent-validation" in stripped
            or (
                len(stripped) >= 6
                and Path(stripped[4]).name in {"ats_consensus_forward.py", "run_dec12_study.py"}
            )
        )
        and "capture" in stripped
        and "--dry" not in stripped
    ):
        return [*stripped, "--dry"]
    if (
        len(stripped) >= 6
        and Path(stripped[4]).name == "g55_s_all_v2_forward.py"
        and stripped[5] == "pregame"
        and "--dry" not in stripped
    ):
        return [*stripped, "--dry"]
    if (
        len(stripped) >= 5
        and stripped[3] == "python"
        and Path(stripped[4]).name
        in {"refresh_lineup_forecast.py", "refresh_trigger_log.py", "scheduled_weekly_lock.py"}
        and "--dry-run" not in stripped
    ):
        return [*stripped, "--dry-run"]
    return stripped


def has_ever_executed(state: dict[str, Any], job_name: str) -> bool:

    entry = state.get("job_health", {}).get(job_name) or {}
    if any(
        entry.get(field) for field in ("last_success_at", "last_failure_at", "last_manual_run_at")
    ):
        return True
    prefix = f"{job_name}@"
    return any(
        key.startswith(prefix)
        and str(record.get("status", "")) not in {"MISSED", "ALREADY-CAPTURED"}
        for key, record in state.get("runs", {}).items()
    )


def _health_time(value: Any) -> datetime | None:

    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ET)
    return parsed.astimezone(UTC)


def run_job_manually(job: Job, state: dict[str, Any], *, dry: bool = False) -> int:

    command = dry_command(list(job.command)) if dry else list(job.command)
    label = "MANUAL-DRY-RUN" if dry else "MANUAL-RUN"
    log(f"{label} {job.name}: {' '.join(command)}")
    status, detail, stdout = execute_job_with_output(command)
    log(f"{label} {status} {job.name}: {detail}")
    if not dry:
        notify_after_job(job, status, detail, stdout)
    fresh = load_state()
    entry = _job_health_entry(fresh, job.name)
    ran_at = datetime.now(tz=ET).isoformat(timespec="seconds")
    if dry:
        entry["last_dry_run_at"] = ran_at
        entry["last_dry_status"] = status
        entry["last_dry_detail"] = detail[:300]
        if not entry.get("last_manual_run_at"):
            entry["last_manual_run_at"] = ran_at
            entry["last_manual_status"] = f"{status} (dry)"
            entry["last_manual_detail"] = detail[:300]
    else:
        entry["last_manual_run_at"] = ran_at
        entry["last_manual_status"] = status
        entry["last_manual_detail"] = detail[:300]
        if status == "OK":
            entry["last_success_at"] = ran_at
            entry["consecutive_failures"] = 0
        else:
            entry["last_failure_at"] = ran_at
            entry["consecutive_failures"] = int(entry.get("consecutive_failures", 0)) + 1
            if detail:
                entry["last_error"] = detail[:300]
    save_state(fresh)
    _job_health_entry(state, job.name).update(entry)
    print(f"{label} {job.name}: {status}")
    if detail:
        print(detail)
    return 0 if status == "OK" else 1


DEFAULT_REHEARSE_SKIP_PREFIX = "lineups_,backup_data,verify_full_weekly"

REHEARSE_EXPECTED_FAILURES: frozenset[str] = frozenset({"weekly_lock"})


def _last_nonempty_line(text: str, *, limit: int = 120) -> str:

    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped[:limit]
    return ""


def _rehearsal_jobs(*, skip_prefix: str, only_prefix: str) -> list[Job]:
    skip_prefixes = tuple(part for part in skip_prefix.split(",") if part)
    only_prefixes = tuple(part for part in only_prefix.split(",") if part)
    return [
        job
        for job in SCHEDULE
        if job.enabled
        and not job.name.startswith(skip_prefixes)
        and (not only_prefixes or job.name.startswith(only_prefixes))
    ]


def render_rehearsal_table(rows: list[dict[str, Any]]) -> str:
    header = f"{'job':<34} {'when':<11} {'seconds':>8}  {'verdict':<20} last line (<=120 chars)"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row['job']:<34} {row['when']:<11} {row['seconds']:>7.1f}s  "
            f"{row['verdict']:<20} {row['last_line']}"
        )
    return "\n".join(lines)


def render_rehearsal_summary(rows: list[dict[str, Any]]) -> str:
    non_ok = [row for row in rows if row["code"] != 0]
    expected = [row for row in non_ok if row["job"] in REHEARSE_EXPECTED_FAILURES]
    unexpected = [row for row in non_ok if row["job"] not in REHEARSE_EXPECTED_FAILURES]

    lines = ["SUMMARY"]
    if expected:
        lines.append(
            "  expected on a non-lock day (weekly_lock's by-design refusal without "
            "--season/--week; still counted below):"
        )
        for row in expected:
            lines.append(f"    {row['job']}: {row['verdict']} -- {row['last_line']}")
    if unexpected:
        lines.append("  failed:")
        for row in unexpected:
            lines.append(f"    {row['job']}: {row['verdict']} -- {row['last_line']}")
    if not non_ok:
        lines.append("  (no failures)")
    lines.append(f"total {len(rows)} ok {len(rows) - len(non_ok)} failed {len(non_ok)}")
    return "\n".join(lines)


def rehearse_all(
    state: dict[str, Any],
    *,
    skip_prefix: str = DEFAULT_REHEARSE_SKIP_PREFIX,
    only_prefix: str = "",
    stop_on_fail: bool = False,
) -> int:

    jobs = _rehearsal_jobs(skip_prefix=skip_prefix, only_prefix=only_prefix)
    log(
        f"REHEARSE-ALL start ({len(jobs)} jobs; skip_prefix={skip_prefix!r} "
        f"only_prefix={only_prefix!r} stop_on_fail={stop_on_fail})"
    )

    rows: list[dict[str, Any]] = []
    for job in jobs:
        started = time.monotonic()
        code = run_job_manually(job, state, dry=True)
        elapsed = time.monotonic() - started
        entry = state.get("job_health", {}).get(job.name, {})
        verdict = str(entry.get("last_manual_status", "FAIL" if code else "OK"))
        last_line = _last_nonempty_line(str(entry.get("last_manual_detail", "")))
        rows.append(
            {
                "job": job.name,
                "when": f"{job.day} {job.at}",
                "seconds": elapsed,
                "code": code,
                "verdict": verdict,
                "last_line": last_line,
            }
        )
        if code != 0 and stop_on_fail:
            break

    print(render_rehearsal_table(rows))
    print()
    print(render_rehearsal_summary(rows))

    failed = sum(1 for row in rows if row["code"] != 0)
    log(f"REHEARSE-ALL end (total {len(rows)} ok {len(rows) - failed} failed {failed})")
    return 1 if failed else 0


def job_lock_path(job: Job) -> Path:
    return STATE_PATH.parent / "scheduler_locks" / f"{job.name}.lock"


def job_lock_holder(job: Job) -> int | None:
    path = job_lock_path(job)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    pid = payload.get("pid")
    if not isinstance(pid, int):
        return None
    if pid_is_alive(pid):
        return pid
    try:
        path.unlink()
    except OSError:
        return None
    return None


def acquire_job_lock(job: Job) -> bool:
    job_lock_path(job).parent.mkdir(parents=True, exist_ok=True)
    if job_lock_holder(job) is not None:
        return False
    try:
        with job_lock_path(job).open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "job": job.name}))
    except OSError:
        return False
    return True


def release_job_lock(job: Job) -> None:
    path = job_lock_path(job)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(payload, dict) or payload.get("pid") != os.getpid():
        return
    with contextlib.suppress(OSError):
        path.unlink()


def run_job(job: Job, start: datetime, state: dict[str, Any], *, catch_up: bool = False) -> None:
    holder = job_lock_holder(job)
    if holder is None and not acquire_job_lock(job):
        holder = job_lock_holder(job)
    if holder is not None:
        log(f"SKIP {job.name} (window {start.isoformat()}): already running (pid {holder})")
        return
    try:
        run_job_locked(job, start, state, catch_up=catch_up)
    finally:
        release_job_lock(job)


def run_job_locked(
    job: Job, start: datetime, state: dict[str, Any], *, catch_up: bool = False
) -> None:
    key = f"{job.name}@{start.date().isoformat()}"
    previous = state["runs"].get(key)
    retries = int(previous.get("retries", 0)) + 1 if previous is not None else 0
    label = "RETRY" if previous is not None else ("CATCH-UP-RUN" if catch_up else "RUN")
    attempt_note = f", attempt {retries + 1}" if previous is not None else ""
    log(f"{label} {job.name} (window {start.isoformat()}{attempt_note})")
    status, detail, stdout = execute_job_with_output(list(job.command))
    if status == "OK" or not retries:
        notify_after_job(job, status, detail, stdout)
    if catch_up and status == "OK":
        status = "CAUGHT_UP"
    record: dict[str, Any] = {
        "status": status,
        "window_start": start.isoformat(),
        "ran_at": datetime.now(tz=ET).isoformat(timespec="seconds"),
    }
    if catch_up:
        record["caught_up"] = True
    if retries:
        record["retries"] = retries
    fresh = load_state()
    for target in (fresh, state):
        target.setdefault("runs", {})[key] = record
        entry = _job_health_entry(target, job.name)
        if status in {"OK", "CAUGHT_UP"}:
            entry["last_success_at"] = record["ran_at"]
            entry["consecutive_failures"] = 0
        else:
            entry["last_failure_at"] = record["ran_at"]
            entry["last_error"] = detail[:300]
            entry["consecutive_failures"] = int(entry.get("consecutive_failures", 0)) + 1
    save_state(fresh)
    _merge_health(state, fresh)
    log(f"{status} {job.name}: {detail}")


def _merge_health(state: dict[str, Any], fresh: dict[str, Any]) -> None:
    for name, entry in (fresh.get("job_health") or {}).items():
        _job_health_entry(state, name).update(entry)
    state.setdefault("runs", {}).update(fresh.get("runs") or {})


def prune(state: dict[str, Any], keep_days: int = 60) -> None:
    cutoff = (datetime.now(tz=ET) - timedelta(days=keep_days)).date().isoformat()
    state["runs"] = {
        key: value for key, value in state["runs"].items() if key.split("@")[-1] >= cutoff
    }


def build_health_report(now: datetime, state: dict[str, Any]) -> dict[str, Any]:

    heartbeat = read_heartbeat()
    heartbeat_age_seconds: float | None = None
    daemon_alive = False
    if heartbeat is not None:
        try:
            last_poll = datetime.fromisoformat(str(heartbeat.get("last_poll_at", "")))
        except ValueError:
            heartbeat = None
        else:
            heartbeat_age_seconds = (now - last_poll).total_seconds()
            daemon_alive = heartbeat_age_seconds <= HEARTBEAT_STALE_AFTER_SECONDS

    missed = [
        {"key": key, **record}
        for key, record in sorted(state.get("runs", {}).items())
        if record.get("status") == "MISSED"
    ]
    missed_unacknowledged = [row for row in missed if not row.get("acknowledged")]

    sources: list[SourceFreshness] = compute_freshness(
        SCHEDULE, repo_root=REPO, now=now, season_active=season_active
    )

    code_sha256_disk = compute_code_sha256()
    schedule_digest_disk = compute_schedule_digest()
    code_sha256_running = heartbeat.get("code_sha256") if heartbeat else None
    schedule_digest_running = heartbeat.get("schedule_digest") if heartbeat else None
    code_current = code_sha256_running is not None and code_sha256_running == code_sha256_disk
    schedule_current = (
        schedule_digest_running is not None and schedule_digest_running == schedule_digest_disk
    )

    ok = (
        daemon_alive
        and not missed_unacknowledged
        and not any_unexpected_missing(sources)
        and code_current
        and schedule_current
    )

    return {
        "checked_at": now.isoformat(timespec="seconds"),
        "heartbeat": {
            "path": str(HEARTBEAT_PATH),
            "exists": heartbeat is not None,
            "pid": heartbeat.get("pid") if heartbeat else None,
            "started_at": heartbeat.get("started_at") if heartbeat else None,
            "last_poll_at": heartbeat.get("last_poll_at") if heartbeat else None,
            "poll_seconds": heartbeat.get("poll_seconds") if heartbeat else None,
            "enabled_job_count": heartbeat.get("enabled_job_count") if heartbeat else None,
            "age_seconds": (
                round(heartbeat_age_seconds, 1) if heartbeat_age_seconds is not None else None
            ),
            "stale_after_seconds": HEARTBEAT_STALE_AFTER_SECONDS,
            "daemon_alive": daemon_alive,
        },
        "code_version": {
            "code_sha256_running": code_sha256_running,
            "code_sha256_disk": code_sha256_disk,
            "code_current": code_current,
            "schedule_digest_running": schedule_digest_running,
            "schedule_digest_disk": schedule_digest_disk,
            "schedule_current": schedule_current,
        },
        "missed": missed,
        "missed_unacknowledged": missed_unacknowledged,
        "job_health": state.get("job_health", {}),
        "sources": sources,
        "ok": ok,
    }


def _health_report_json(report: dict[str, Any]) -> dict[str, Any]:

    out = dict(report)
    out["sources"] = [source.as_dict() for source in report["sources"]]
    return out


def render_health(report: dict[str, Any]) -> str:
    hb = report["heartbeat"]
    lines = [
        f"capture scheduler health  ({report['checked_at']})",
        f"heartbeat: {hb['path']}",
    ]
    if hb["exists"]:
        lines.append(
            f"  pid {hb['pid']}  started {hb['started_at']}  last poll {hb['last_poll_at']} "
            f"({hb['age_seconds']}s ago)"
        )
        lines.append(
            f"  poll interval {hb['poll_seconds']}s  dead-after {hb['stale_after_seconds']}s  "
            f"verdict: {'ALIVE' if hb['daemon_alive'] else 'DEAD'}"
        )
        cv = report["code_version"]
        lines.append(
            "  code: "
            + (
                "current"
                if cv["code_current"]
                else (
                    f"STALE (daemon started with {_short_hash(cv['code_sha256_running'])}, "
                    f"disk is {_short_hash(cv['code_sha256_disk'])})"
                )
            )
        )
        lines.append(
            "  schedule: "
            + (
                "current"
                if cv["schedule_current"]
                else (
                    f"STALE (daemon started with {_short_hash(cv['schedule_digest_running'])}, "
                    f"disk is {_short_hash(cv['schedule_digest_disk'])})"
                )
            )
        )
        if not cv["code_current"] or not cv["schedule_current"]:
            lines.append(
                "  STALE -- restart to run the code/schedule on disk: "
                "scripts/stop_capture_scheduler.cmd then scripts/start_capture_scheduler.cmd"
            )
    else:
        lines.append(
            "  MISSING -- no heartbeat file. Either the daemon has never run under this "
            "code (restart it: scripts/stop_capture_scheduler.cmd then "
            "scripts/start_capture_scheduler.cmd), or it is dead."
        )
    lines.append("")
    lines.append(
        f"missed windows: {len(report['missed'])} "
        f"({len(report['missed_unacknowledged'])} unacknowledged)"
    )
    for row in report["missed"]:
        blocked = f"  blocked_by={row['blocked_by']}" if row.get("blocked_by") else ""
        acknowledged = row.get("acknowledged")
        if acknowledged:
            lines.append(
                f"     {row['key']}  window {row.get('window_start', '?')}  "
                f"MISSED (acknowledged: {acknowledged.get('reason', '')}){blocked}"
            )
        else:
            lines.append(f"  !! {row['key']}  window {row.get('window_start', '?')}{blocked}")
    lines.append("")
    lines.append("per-source freshness:")
    lines.append(render_table(report["sources"]))
    lines.append("")
    lines.append("OVERALL: " + ("OK" if report["ok"] else "FAIL"))
    return "\n".join(lines)


def describe_daemon(now: datetime) -> str:
    heartbeat = read_heartbeat()
    if heartbeat is None:
        return "NOT RUNNING (no heartbeat file) -- start scripts/start_capture_scheduler.cmd"
    try:
        last_poll = datetime.fromisoformat(str(heartbeat.get("last_poll_at", "")))
    except ValueError:
        return "NOT RUNNING (unreadable heartbeat) -- start scripts/start_capture_scheduler.cmd"
    age = int((now - last_poll).total_seconds())
    pid = heartbeat.get("pid")
    if age > HEARTBEAT_STALE_AFTER_SECONDS:
        return (
            f"NOT RUNNING (pid {pid}, last poll {age}s ago, stale after "
            f"{HEARTBEAT_STALE_AFTER_SECONDS}s) -- start scripts/start_capture_scheduler.cmd"
        )
    return f"RUNNING (pid {pid}, last poll {age}s ago, started {heartbeat.get('started_at')})"


def _active_manual_failure(state: dict[str, Any], job_name: str) -> tuple[str, str] | None:

    entry = state.get("job_health", {}).get(job_name) or {}
    status = str(entry.get("last_manual_status") or "")
    if not status.startswith("FAIL") or status.endswith(" (dry)"):
        return None
    failed_raw = str(entry.get("last_manual_run_at") or "")
    failed_at = _health_time(failed_raw)
    success_at = _health_time(entry.get("last_success_at"))
    if failed_at is not None and success_at is not None and success_at > failed_at:
        return None
    return status, failed_raw or "unknown time"


def _job_status(
    job: Job, start: datetime, now: datetime, state: dict[str, Any]
) -> tuple[str, str, bool, bool]:
    key = f"{job.name}@{start.date().isoformat()}"
    record = state.get("runs", {}).get(key)
    if record is not None:
        status = str(record.get("status") or "UNKNOWN")
        last = f"{status} ({start.date()})"
        if status == "MISSED" and record.get("acknowledged"):
            last = f"MISSED, acknowledged ({start.date()})"
        retries = record.get("retries")
        if retries:
            last += f" after {retries} {'retry' if retries == 1 else 'retries'}"
        if status in _COMPLETED_RUN_STATUSES:
            category = "ok"
        elif status == "MISSED":
            category = "missed"
        elif status.startswith("FAIL"):
            category = "failed"
        else:
            category = "unknown"
    elif not job.enabled:
        last = "disabled"
        category = "inactive"
    elif predates_job(job, start):
        last = f"added {job.added_on} (window predates job)"
        category = "inactive"
    elif job.season_guarded and not season_active(start):
        last = f"offseason ({start.date()})"
        category = "inactive"
    elif now <= start + timedelta(minutes=job.grace_minutes) and not prerequisites_satisfied(
        job, start, state
    ):
        last = f"waiting for {', '.join(job.requires)}"
        category = "waiting"
    elif now <= start + timedelta(minutes=job.grace_minutes):
        open_until = (start + timedelta(minutes=job.grace_minutes)).strftime("%H:%M")
        last = f"window OPEN until {open_until}"
        category = "open"
    else:
        last = f"not run ({start.date()})"
        category = "not_run"
    never = job.enabled and not has_ever_executed(state, job.name)
    if never:
        last += f" | NEVER RUN (exercise: --run-job {job.name})"
    manual_failure = _active_manual_failure(state, job.name)
    if manual_failure is not None:
        status, failed_at = manual_failure
        last += f" | last manual {status} at {failed_at}"
    return last, category, never, manual_failure is not None


def job_last(job: Job, start: datetime, now: datetime, state: dict[str, Any]) -> str:
    return _job_status(job, start, now, state)[0]


def show_status(now: datetime, state: dict[str, Any], brief: bool = False) -> None:
    print(f"capture scheduler status  ({now.isoformat(timespec='seconds')})")
    print(f"daemon: {describe_daemon(now)}")
    if not brief:
        print(f"state: {STATE_PATH}")
        print(f"log:   {LOG_PATH}")
        print()
        print(f"{'job':<22} {'when':<14} {'grace':>6}  {'enabled':<8} last occurrence")
    attention: list[str] = []
    counts = {
        "ok": 0,
        "failed": 0,
        "missed": 0,
        "unknown": 0,
        "not_run": 0,
        "open": 0,
        "waiting": 0,
        "inactive": 0,
    }
    never = manual_failures = 0
    for job in SCHEDULE:
        start = occurrence(job, now)
        last, category, is_never, manual_failure = _job_status(job, start, now, state)
        counts[category] += 1
        never += int(is_never)
        manual_failures += int(manual_failure)
        row = (
            f"{job.name:<22} {job.day} {job.at:<10} {job.grace_minutes:>5}m  "
            f"{'yes' if job.enabled else 'no':<8} {last}"
        )
        needs_attention = category not in {"ok", "inactive"} or is_never or manual_failure
        if brief and needs_attention:
            attention.append(row)
        elif not brief:
            print(row)
    if brief:
        if not attention:
            print("all clear")
        else:
            for row in attention:
                print(row)
        print(
            f"summary: {len(SCHEDULE)} jobs, {counts['ok']} completed dated runs, "
            f"{counts['failed']} failed dated runs, "
            f"{manual_failures} active manual failures, "
            f"{counts['missed']} missed, {never} never run, "
            f"{counts['not_run']} not run, {counts['unknown']} unknown, "
            f"{counts['open']} windows open, {counts['waiting']} waiting, "
            f"{counts['inactive']} inactive"
        )


def acknowledge_missed(key: str, reason: str, state: dict[str, Any]) -> int:

    record = state.get("runs", {}).get(key)
    if record is None:
        print(f"no state row for {key}; nothing to acknowledge", file=sys.stderr)
        return 1
    if record.get("status") != "MISSED":
        print(
            f"{key} is not MISSED (status={record.get('status')!r}); nothing to acknowledge",
            file=sys.stderr,
        )
        return 1
    record["acknowledged"] = {
        "reason": reason,
        "at": datetime.now(tz=ET).isoformat(timespec="seconds"),
    }
    save_state(state)
    print(f"acknowledged {key}: {reason}")
    return 0


def pid_is_alive(pid: int) -> bool:

    if sys.platform == "win32":
        import ctypes

        query_limited_information = 0x1000
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(query_limited_information, False, pid)
        if not handle:
            return False
        still_active = 259
        exit_code = ctypes.c_ulong()
        try:
            queried = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        finally:
            kernel32.CloseHandle(handle)
        return bool(queried) and exit_code.value == still_active
    try:  # type: ignore[unreachable]
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def daemon_is_running(now: datetime) -> tuple[bool, int | None]:

    heartbeat = read_heartbeat()
    if heartbeat is None:
        return False, None
    pid_raw = heartbeat.get("pid")
    pid = pid_raw if isinstance(pid_raw, int) else None
    try:
        last_poll = datetime.fromisoformat(str(heartbeat.get("last_poll_at", "")))
    except ValueError:
        return False, pid
    age = (now - last_poll).total_seconds()
    if age > HEARTBEAT_STALE_AFTER_SECONDS:
        return False, pid
    if pid is None:
        return False, pid
    return pid_is_alive(pid), pid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once",
        action="store_true",
        help="run what is due, then exit (defers to the live daemon when one is active)",
    )
    parser.add_argument("--status", action="store_true", help="print schedule and exit")
    parser.add_argument(
        "--brief",
        action="store_true",
        help="with --status: daemon line plus rows needing attention and a classified summary",
    )
    parser.add_argument(
        "--health",
        action="store_true",
        help=(
            "fail-visible summary (ENG-03): heartbeat age, daemon alive/dead, MISSED "
            "windows, per-source freshness. Exits non-zero on any failure; read-only."
        ),
    )
    parser.add_argument(
        "--json", action="store_true", help="with --health, emit JSON instead of a table"
    )
    parser.add_argument(
        "--is-running",
        action="store_true",
        help=(
            "ENG-26: exit 0 (and print the pid) if a fresh heartbeat names a still-alive "
            "pid, exit 1 otherwise. Used by start_capture_scheduler.cmd to refuse a second "
            "daemon; read-only."
        ),
    )
    parser.add_argument(
        "--acknowledge-missed",
        metavar="JOB@DATE",
        help=(
            "ENG-26: record an acknowledgement for an existing MISSED state row (never "
            "deletes it; requires --reason). --health then reports it as "
            "'MISSED (acknowledged: <reason>)' and stops counting it toward the non-zero "
            "exit."
        ),
    )
    parser.add_argument(
        "--reason",
        help="required with --acknowledge-missed: why the MISSED window is acknowledged",
    )
    parser.add_argument(
        "--run-job",
        metavar="NAME",
        help=(
            "execute one SCHEDULE job now, ignoring its window, with exactly the argv "
            "the daemon runs; exit 0 on OK. Required for every job added or edited in a "
            "session (AGENTS.md). Records last_manual_run_at, never a dated runs row."
        ),
    )
    parser.add_argument(
        "--dry",
        action="store_true",
        help=(
            "with --run-job: drop only --record-decisions/--publish-card from the argv so "
            "a refresh/publish job can be exercised before its real week without writing "
            "a ledger or the card"
        ),
    )
    parser.add_argument(
        "--rehearse-all",
        action="store_true",
        help=(
            "execute every ENABLED job's real argv once via run_job_manually(dry=True), "
            "in SCHEDULE order (the one-shot replacement for hand-running --run-job NAME "
            "--dry job by job). Prints a table + SUMMARY; exit 1 if any job failed."
        ),
    )
    parser.add_argument(
        "--skip-prefix",
        default=DEFAULT_REHEARSE_SKIP_PREFIX,
        help=(
            "with --rehearse-all: comma-separated job-name prefixes to skip (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--only-prefix",
        default="",
        help="with --rehearse-all: comma-separated job-name prefixes to include (default: all)",
    )
    parser.add_argument(
        "--stop-on-fail",
        action="store_true",
        help="with --rehearse-all: stop at the first non-OK job (default: keep going)",
    )
    args = parser.parse_args(argv)

    state = load_state()
    now = datetime.now(tz=ET)

    if args.is_running:
        alive, pid = daemon_is_running(now)
        if alive:
            print(f"running (pid {pid})")
            return 0
        print(f"not running (pid {pid})" if pid is not None else "not running (no heartbeat)")
        return 1

    if args.run_job:
        by_name = {job.name: job for job in SCHEDULE}
        if args.run_job not in by_name:
            print(f"unknown job {args.run_job!r}; see --status for names", file=sys.stderr)
            return 2
        return run_job_manually(by_name[args.run_job], state, dry=args.dry)
    if args.dry:
        print("--dry only applies with --run-job", file=sys.stderr)
        return 2

    if args.rehearse_all:
        return rehearse_all(
            state,
            skip_prefix=args.skip_prefix,
            only_prefix=args.only_prefix,
            stop_on_fail=args.stop_on_fail,
        )

    if args.acknowledge_missed:
        if not args.reason:
            print("--acknowledge-missed requires --reason", file=sys.stderr)
            return 2
        return acknowledge_missed(args.acknowledge_missed, args.reason, state)

    if args.health:
        report = build_health_report(now, state)
        if args.json:
            print(json.dumps(_health_report_json(report), indent=2, sort_keys=True))
        else:
            print(render_health(report))
        return 0 if report["ok"] else 1

    if args.status:
        show_status(now, state, brief=args.brief)
        return 0

    if args.once:
        daemon_alive, daemon_pid = daemon_is_running(now)
        for job, start in due_jobs(now, state):
            satisfied, age = already_captured(job, now)
            if satisfied and age is not None:
                record_already_captured(job, start, age, state)
                continue
            if daemon_alive:
                closes = (start + timedelta(minutes=job.grace_minutes)).strftime("%H:%M")
                log(
                    f"DEFER {job.name} (window {start.isoformat()}, closes {closes}): "
                    f"daemon active (pid {daemon_pid})"
                )
                continue
            run_job(job, start, state)
        sweep_missed(now, state)
        prune(state)
        save_state(state)
        return 0

    log(
        f"scheduler started (poll {POLL_SECONDS}s, {sum(j.enabled for j in SCHEDULE)} enabled jobs)"
    )
    started_at = datetime.now(tz=ET)
    code_sha256 = compute_code_sha256()
    schedule_digest = compute_schedule_digest()
    keepalive_stop = threading.Event()
    start_heartbeat_keepalive(
        started_at=started_at,
        code_sha256=code_sha256,
        schedule_digest=schedule_digest,
        stop=keepalive_stop,
    )
    try:
        while True:
            try:
                now = datetime.now(tz=ET)
                write_heartbeat(
                    started_at=started_at,
                    now=now,
                    code_sha256=code_sha256,
                    schedule_digest=schedule_digest,
                )
                state = load_state()
                for job, start in due_jobs(now, state):
                    run_job(job, start, state)
                _merge_health(state, load_state())
                sweep_missed(now, state)
                prune(state)
                save_state(state)
            except Exception as exc:
                log(f"TICK-ERROR {type(exc).__name__}: {exc}")
            time.sleep(POLL_SECONDS)
    finally:
        keepalive_stop.set()


if __name__ == "__main__":
    sys.exit(main())
