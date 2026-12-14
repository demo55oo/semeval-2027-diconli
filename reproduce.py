"""Entry point that does not require an editable install."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from diconli.run import main

if __name__ == "__main__":
    raise SystemExit(main())
