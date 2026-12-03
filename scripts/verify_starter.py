"""Verify every byte-identical classroom source file against its manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "starter" / "week12"
MANIFEST = ROOT / "starter" / "source_manifest.json"


def main() -> None:
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    for row in rows:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid manifest path: {relative}")
        path = STARTER / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        data = path.read_bytes()
        if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Classroom source differs: {relative}")
    print(f"Starter provenance passed: {len(rows)} original files")


if __name__ == "__main__":
    main()
