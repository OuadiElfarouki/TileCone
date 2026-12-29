import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    // The PyTorch exporter under python/ is not part of the app, and its uv
    // virtualenv holds tens of thousands of files that would exhaust the
    // system's file watch limit.
    watch: { ignored: ["**/python/**"] },
  },
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
    // The source editor's two layers have to agree on their geometry, and the
    // test that checks that reads styles.css as text (`?raw`), which vitest
    // stubs out unless it is processing CSS.
    css: true,
  },
});
