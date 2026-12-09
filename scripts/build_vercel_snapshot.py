"""Build the read-only Vercel dashboard payload from saved repository artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrace_mamr.eval.dashboard_snapshot import build_dashboard_snapshot

OUTPUT = ROOT / "vercel-site" / "results.json"


def main() -> None:
    payload = build_dashboard_snapshot(ROOT)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUTPUT.relative_to(ROOT)} with "
        f"{len(payload['baselines'])} baseline rows, "
        f"{len(payload['ablations'])} ablation rows, and "
        f"{len(payload['phase3_pilots'])} Phase 3 pilots"
    )


if __name__ == "__main__":
    main()
