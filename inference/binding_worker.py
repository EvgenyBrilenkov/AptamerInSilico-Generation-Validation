"""Score aptamer-protein pairs. Started by server.py when torch and sklearn are split.

The process reads one JSON object per line from stdin and writes one JSON line back.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from binding import BindingModel  # noqa: E402

WEIGHTS = Path(__file__).resolve().parent / "weights"


def main() -> None:
    models = {
        alphabet: BindingModel(WEIGHTS / f"binding_{alphabet}.joblib")
        for alphabet in ("dna", "rna")
    }
    sys.stdout.write(json.dumps({"ok": True, "ready": sorted(models)}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            alphabet = str(payload["alphabet"])
            model = models[alphabet]
            scores = model.probabilities(list(payload["aptamers"]), str(payload["protein"]))
            response = {"ok": True, "scores": scores, "threshold": model.threshold}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            response = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
