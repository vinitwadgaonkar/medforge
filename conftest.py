from __future__ import annotations

import sys
from pathlib import Path

# Ensure `import app...` works when running pytest from repo root.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

