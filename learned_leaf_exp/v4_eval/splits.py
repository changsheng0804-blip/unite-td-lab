"""Official V4 evaluation seed splits and leakage guards.

Splits:
  - smoke         : 31001..31020 (20 games)  — fast sanity / smoke test (subset of tune)
  - tune          : 31001..31200 (200 games) — hyperparameter & config selection
  - val           : 31201..31400 (200 games) — holdout confirmation for V4 experiments
  - report_sealed : final-report set — the exact range is intentionally NOT published
                    here, so the holdout stays sealed until the final report uses it.
                    Locally, the range is kept in ``sealed_seeds.json`` next to this
                    file (gitignored, never committed). After the final report runs,
                    the range can be published in the report itself.
  - blind_legacy  : 1001..1100   (100 games) — V2/V3/V3.1 historical blind set (reference only)
  - grad_legacy   : 2001..2100   (100 games) — V2/V3/V3.1 historical grad set (reference only)
"""

from __future__ import annotations

import json
from pathlib import Path

SPLITS: dict[str, tuple[int, int]] = {
    "smoke": (31001, 31020),
    "tune": (31001, 31200),
    "val": (31201, 31400),
    "blind_legacy": (1001, 1100),
    "grad_legacy": (2001, 2100),
}

_SEALED_FILE = Path(__file__).resolve().parent / "sealed_seeds.json"


def _sealed_range() -> tuple[int, int] | None:
    try:
        data = json.loads(_SEALED_FILE.read_text(encoding="utf-8"))
        return int(data["lo"]), int(data["hi"])
    except Exception:
        return None


def get_seeds(split_name: str, allow_sealed: bool = False) -> list[int]:
    if split_name == "report_sealed":
        if not allow_sealed:
            raise PermissionError(
                "Refusing to run on the sealed final-report set. "
                "Pass --allow-sealed-report ONLY for the T5.1 final evaluation."
            )
        rng = _sealed_range()
        if rng is None:
            raise PermissionError(
                "Sealed final-report range is not published in this repository. "
                "Provide it locally via sealed_seeds.json (gitignored) for the final run."
            )
        lo, hi = rng
        return list(range(lo, hi + 1))
    if split_name not in SPLITS:
        raise ValueError(f"Unknown split '{split_name}'. Choose from: {', '.join(SPLITS)}, report_sealed")
    lo, hi = SPLITS[split_name]
    return list(range(lo, hi + 1))
