import reactHooks from "eslint-plugin-react-hooks";
import tseslint from "typescript-eslint";

/*
 * What the compiler does not check. TypeScript already reports unused names and
 * type errors (`npx tsc --noEmit`), so this adds the hook rules, where a missing
 * dependency is a stale closure no type can show, and a few correctness rules.
 */
export default tseslint.config(
  { ignores: ["dist", "scratchpad", "screenshots", "docs", ".claude", ".codex", ".agents"] },
  {
    files: ["src/**/*.{ts,tsx}", "tests/**/*.ts", "e2e/**/*.ts", "*.config.ts"],
    extends: [tseslint.configs.base],
    linterOptions: { reportUnusedDisableDirectives: "error" },
    rules: {
      "@typescript-eslint/no-explicit-any": "error",
      "no-dupe-else-if": "error",
      "no-duplicate-imports": "error",
      "no-self-compare": "error",
      "no-unsafe-finally": "error",
      "no-fallthrough": "error",
      "prefer-const": "error",
      eqeqeq: ["error", "always", { null: "ignore" }],
    },
  },
  {
    // Only here: a Playwright fixture's `use` callback reads as a hook, and the
    // unit tests call hooks through stand-ins for React.
    files: ["src/**/*.{ts,tsx}"],
    plugins: { "react-hooks": reactHooks },
    rules: {
      "react-hooks/rules-of-hooks": "error",
      "react-hooks/exhaustive-deps": "error",
    },
  },
);
