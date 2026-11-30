// Dev server on 5173 forwards /api to the FastAPI server (python -m learning_agent.api), so the
// page and the API share one origin and no CORS is needed. `npm run build` writes dist/, which
// FastAPI serves at / for the demo.
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  test: {
    // React's production build has no act(); vitest keeps an inherited NODE_ENV=production
    env: { NODE_ENV: "test" },
    environment: "jsdom",
    setupFiles: ["src/test/setup.ts"],
  },
});
