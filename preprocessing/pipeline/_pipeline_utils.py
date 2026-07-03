from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List


def du(path: Path) -> str:
    out = subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True)
    return out.stdout.split()[0] if out.returncode == 0 else "?"


def fmt_table(rows: list, headers: list) -> str:
    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    out = ["| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, widths)) + " |", sep]
    for r in rows:
        out.append("| " + " | ".join(str(c).ljust(w) for c, w in zip(r, widths)) + " |")
    return "\n".join(out)


def dataset_names(default: List[str]) -> List[str]:
    env = os.environ.get("ECG_DATASETS")
    if env:
        return [s.strip() for s in env.split(",") if s.strip()]
    return list(default)
