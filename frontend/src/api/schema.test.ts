// @vitest-environment node
// src/api/schema.ts must be what `npm run gen:types` makes of openapi.json (itself checked
// against the FastAPI app by backend/tests/unit/api/test_frontend.py).
import openapiTS, { astToString } from "openapi-typescript";
import type { OpenAPI3 } from "openapi-typescript";
import { expect, test } from "vitest";

import spec from "../../openapi.json?raw";
import generated from "./schema.ts?raw";

test("the generated types match openapi.json", async () => {
  const ast = await openapiTS(JSON.parse(spec) as OpenAPI3);
  expect(generated.endsWith(astToString(ast)), "run `npm run gen:types`").toBe(true);
});
