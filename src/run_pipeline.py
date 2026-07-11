"""Single entry point: clean -> train -> evaluate."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import train  # noqa: E402
import evaluate  # noqa: E402

if __name__ == "__main__":
    train.main()
    evaluate.main()
