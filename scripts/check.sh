#!/usr/bin/env bash
# Every check of the repo, in one command; the pre-commit hook (scripts/hooks/pre-commit) runs it.
#
#   scripts/check.sh
#
# Needs the Docker Postgres with the KB ingested (`docker compose up -d`, then kb.ingest once),
# the raw sources (scripts/fetch_sources.sh) and the cached embedding model: REQUIRE_ALL_TESTS=1
# turns every skipped test into a failure, so a missing piece cannot pass as green.
# Calls no paid API (LLM tests replay recorded answers).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

step() { printf '\n== %s\n' "$*"; }

# The API server holds about 4 GB of RAM; pytest next to it runs the machine out of memory.
if pgrep -f 'learning_agent\.api' >/dev/null; then
  echo "check: stop the learning_agent.api server first (it and pytest together exhaust RAM)" >&2
  exit 1
fi

cd "$ROOT/backend"
step "backend: ruff check"
uv run ruff check
step "backend: ruff format --check"
uv run ruff format --check
step "backend: pyright"
uv run pyright
step "backend: pytest (no skips allowed)"
REQUIRE_ALL_TESTS=1 uv run pytest -q

cd "$ROOT/frontend"
# A Claude Code session exports NODE_ENV=production (npm then drops dev dependencies) and
# NODE_TLS_REJECT_UNAUTHORIZED=0; neither belongs in a check.
step "frontend: typecheck"
env -u NODE_ENV -u NODE_TLS_REJECT_UNAUTHORIZED npm run --silent typecheck
step "frontend: test"
env -u NODE_ENV -u NODE_TLS_REJECT_UNAUTHORIZED npm test --silent

step "all checks passed"
