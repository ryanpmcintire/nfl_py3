from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from ats_consensus_forward import ENROLLMENT, NAMES, PIN, read
from ats_consensus_gap import SUNDAY_CUTOFF, build, evaluate

from nfl_ats.clv import current_played_card_view
from nfl_ats.consensus import POINTER, apply_consensus, consensus_window
from nfl_ats.independent_validation import _digest
from nfl_ats.io import atomic_json, atomic_parquet, run_id
from nfl_ats.pick_probability import (
    CONSENSUS_GAP_COLUMN,
    CONSENSUS_POLICY,
    FLAG_SUM_COLUMN,
    MODEL_HOME_PROBABILITY_COLUMN,
    MOVE_AVAILABLE_COLUMN,
    MOVE_COLUMN,
    load_pick_probability_model,
)
from nfl_ats.pick_probability_fit import _confidence_bands, _strength_bands
from nfl_ats.pool_hook import HOOK_COLUMN
from nfl_ats.provenance import sha256_file

ROOT = Path("artifacts")
DATA = Path("data")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    pointer = ROOT / POINTER
    if pointer.exists():
        raise ValueError("A consensus release is already active")
    enrollment = read(ENROLLMENT)
    commitment = read(PIN)
    if _digest(enrollment) != commitment["sha256"]:
        raise ValueError("Enrollment does not match the registered study")
    base = load_pick_probability_model(ROOT)
    if base.to_dict() != enrollment["reference"]:
        raise ValueError("Reference calibration has changed")
    historical, _ = build()
    forward, report = evaluate(historical, "forward", enrollment["bootstrap"])
    fit = enrollment["fits"]["challenger"]
    directory = Path("consensus_serving") / run_id()
    model = replace(
        base,
        **{NAMES.get(k, k): v for k, v in fit["coefficients"].items()},
        policy=CONSENSUS_POLICY,
        artifact=directory.as_posix(),
        strength_bands=tuple(_strength_bands(forward, "challenger")),
        confidence_bands=tuple(_confidence_bands(forward, "challenger")),
    )
    now = datetime.now(UTC)
    card = current_played_card_view(ROOT, data_root=DATA, now=now)
    if (
        card.view.pick_probability.to_dict() != base.to_dict()
        or card.forecast_artifact != Path(enrollment["forecast"]).relative_to(ROOT).as_posix()
    ):
        raise ValueError("The current card is no longer the enrolled forecast")
    artifact = ROOT / card.forecast_artifact
    if any(sha256_file(artifact / k) != v for k, v in enrollment["forecast_hashes"].items()):
        raise ValueError("The enrolled forecast changed")
    payload = {
        "study_sha256": commitment["sha256"],
        "activated_at": now.isoformat(),
        "model": model.to_dict(),
        "reference": base.to_dict(),
        "books": enrollment["books"],
        "sunday_cutoff": str(SUNDAY_CUTOFF),
        "model_id_at_activation": card.model_id,
        "artifact": directory.as_posix(),
        "forward": report,
        "seasons": sorted(forward.season.unique().tolist()),
    }
    window = consensus_window(card.card, payload, now)
    f = card.view.predictions
    candidate, moves = apply_consensus(
        card.card, DATA, base, f[["game_id", MOVE_COLUMN, MOVE_AVAILABLE_COLUMN]], payload, window
    )
    open_rows = pd.to_datetime(f.kickoff, utc=True).gt(now)
    if (
        candidate.policy != CONSENSUS_POLICY
        or not moves.loc[open_rows, CONSENSUS_GAP_COLUMN].notna().all()
    ):
        raise ValueError("Consensus coverage is incomplete")
    src = f.loc[open_rows].copy()
    gap = moves.loc[open_rows, CONSENSUS_GAP_COLUMN]
    predicted = candidate.home_probability(
        src[MODEL_HOME_PROBABILITY_COLUMN],
        src[FLAG_SUM_COLUMN],
        src[MOVE_COLUMN],
        src[MOVE_AVAILABLE_COLUMN],
        src[HOOK_COLUMN],
        gap,
    )
    capture = sorted((ENROLLMENT.parent / "captures").glob("*.json"))[-1]
    recorded = read(capture)
    if _digest(recorded) != capture.stem.split("_")[-1]:
        raise ValueError("Capture digest mismatch")
    expected = pd.DataFrame(recorded["predictions"]).set_index("game_id").loc[src.game_id]
    np.testing.assert_allclose(predicted, expected.challenger, atol=1e-12, rtol=0)
    if args.activate:
        output = ROOT / directory
        output.mkdir(parents=True, exist_ok=False)
        atomic_parquet(forward, output / "forward.parquet")
        payload["forward_sha256"] = sha256_file(output / "forward.parquet")
        atomic_json(payload, output / "release.json")
        atomic_json(
            {"artifact": directory.as_posix(), "sha256": sha256_file(output / "release.json")},
            pointer,
        )
    print(
        f"activated={args.activate} verified={len(src)} "
        f"historical={report['metrics']['challenger']}"
    )


if __name__ == "__main__":
    main()
