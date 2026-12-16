"""Built-in workflow definitions.

Seeded by ``app.db.seed.seed_workflows``. Populated together with the workflow
engine; empty until then so database initialisation works.
"""

from __future__ import annotations

from typing import Any

BUILTIN_WORKFLOWS: list[dict[str, Any]] = []
