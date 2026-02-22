from __future__ import annotations

"""
Docker entrypoint helper.

We keep this as a tiny module so the container can do:
  python -m app.db.migrations_bootstrap && alembic upgrade head
"""

import os


def main() -> None:
    if not os.getenv("DATABASE_URL"):
        raise RuntimeError("DATABASE_URL env var must be set")


if __name__ == "__main__":
    main()

