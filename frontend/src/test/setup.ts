// Unmount what each test rendered (Testing Library does this by itself only with test globals)
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

afterEach(cleanup);
