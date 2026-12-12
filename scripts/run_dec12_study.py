from __future__ import annotations

import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path

ROOT = Path("artifacts/prospective/source_8815bd4d")
PACKAGE = ROOT / "nfl_ats"
SOURCE_DIGEST = "0eea1cb946ba196abc202c95f837b6105d5c25984dcfc0a6efd13af87483e5ed"


def verify(directory: Path) -> None:
    files = {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*.py")
    }
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if digest != SOURCE_DIGEST:
        raise ValueError("The December 12 validation package differs from commit 8815bd4d")


def main() -> None:
    if sys.argv[1:] == ["freeze"]:
        source = Path("src/nfl_ats")
        verify(source)
        if PACKAGE.exists():
            verify(PACKAGE)
        PACKAGE.mkdir(parents=True, exist_ok=True)
        for path in source.rglob("*"):
            if path.suffix not in {".py", ".css", ".js"}:
                continue
            copy = PACKAGE / path.relative_to(source)
            copy.parent.mkdir(parents=True, exist_ok=True)
            if not copy.exists():
                shutil.copyfile(path, copy)
        verify(PACKAGE)
        print(SOURCE_DIGEST)
        return
    verify(PACKAGE)
    sys.path.insert(0, str(ROOT.resolve()))
    import nfl_ats

    if Path(nfl_ats.__file__).resolve().parent != PACKAGE.resolve():
        raise ValueError("Validation source was not isolated")
    study, action, *options = sys.argv[1:]
    if action not in {"capture", "status", "score"} or options not in ([], ["--dry"]):
        raise ValueError("Expected capture [--dry], status or score")
    if study == "independent-validation":
        from nfl_ats.cli import main as cli

        raise SystemExit(cli([study, action, *options]))
    if study != "ats-consensus":
        raise ValueError("Unknown December 12 study")
    sys.argv = ["ats_consensus_forward.py", action, *options]
    runpy.run_path("scripts/ats_consensus_forward.py", run_name="__main__")


if __name__ == "__main__":
    main()
