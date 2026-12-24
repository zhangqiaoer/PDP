"""Audit one or more exported rejection-state files.

Checks the correspondence between token ids, positions, accept/reject flags and
target hidden states, and prints a JSON report per file.  Exits with a non-zero
status if any file is malformed.

Usage:
    python scripts/check_rejection_state.py results/rejection_state/state_last.pt
    python scripts/check_rejection_state.py results/rejection_state/*.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from distill import load_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate exported rejection states.")
    parser.add_argument("paths", nargs="+", help="one or more .pt rejection-state files")
    args = parser.parse_args()

    failed = False
    for path in args.paths:
        try:
            state = load_state(path)
            report = state.validate()
            report["file"] = path
            print(json.dumps(report, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed = True
            print(json.dumps({"file": path, "valid": False, "error": str(exc)}, ensure_ascii=False))

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
