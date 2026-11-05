"""Write the API schema to frontend/openapi.json, from which the TypeScript types are generated:

    uv run python -m learning_agent.api.openapi      # then, in frontend/: npm run gen:types

Needs neither the database nor the model. A test fails when the committed file is stale.
"""

import json

from learning_agent.chat.answer import Answer

from . import FRONTEND_DIR
from .app import create_app

OPENAPI_FILE = FRONTEND_DIR / "openapi.json"


def _unused(question: str) -> Answer:
    raise AssertionError("the schema is built without answering")


def openapi_json() -> str:
    schema = create_app(_unused, ping_db=lambda: False).openapi()
    return json.dumps(schema, ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    OPENAPI_FILE.parent.mkdir(exist_ok=True)
    OPENAPI_FILE.write_text(openapi_json(), encoding="utf-8")
    print(f"wrote {OPENAPI_FILE}")


if __name__ == "__main__":
    main()
