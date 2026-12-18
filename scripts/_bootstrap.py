"""Make local source checkouts importable without installing packages."""
from __future__ import annotations

from pathlib import Path
import sys


def setup() -> Path:
    root = Path(__file__).resolve().parents[1]
    for candidate in (root.parent / "heraldpica-charset" / "src", root / "src"):
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    return root
