"""Draw the latency figure from docs/inference_load_test.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
report = json.loads((ROOT / "docs" / "inference_load_test.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(8, 4.2))
for series in report["series"]:
    ax.plot(
        series["latencies_ms"],
        label=f"{series['workers']} client, p50 {series['p50_ms']} ms",
    )
ax.set_xlabel("request")
ax.set_ylabel("latency, ms")
ax.set_title("POST /generate, DNA, n=8")
ax.legend()
fig.tight_layout()
out = ROOT / "docs" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "inference_latency.png", dpi=140)
print(out / "inference_latency.png")
