"""HTTP API (07 §13) and the demo page of M6a (R9). No other package may import `api`."""

from learning_agent.kb.chunk import REPO_ROOT

# The React app (R9): `openapi.json` is committed here, `dist/` is the build served at /
FRONTEND_DIR = REPO_ROOT / "frontend"
