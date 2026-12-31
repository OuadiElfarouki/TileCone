import { gzipSync } from "node:zlib";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

/*
 * `npm run build:viewer`: the whole app as one HTML page with a place for a
 * program, for the Python package, which fills it in (`_show.py`). The page is
 * shown in notebooks, whose frames may load nothing: VS Code allows inline
 * scripts and `data:` URLs, and refuses `blob:` workers and other files.
 */

/** Start the Workers from the page itself. */
function workersInPage(): Plugin {
  const separate = /new Worker\(new URL\("(\.\.\/worker\/analysis\.worker\.ts)", import\.meta\.url\), \{\s*type: "module", name: ("[^"]+"),\s*\}\)/g;
  return {
    name: "tilecone:workers-in-page",
    enforce: "pre",
    transform(code, id) {
      if (!id.endsWith("/state/analysis-worker-client.ts")) return;
      const inline = code.replace(separate, "new AnalysisWorker({ name: $2 })");
      if (inline.includes("new Worker(")) this.error("a Worker is written in a form this build does not know");
      return `import AnalysisWorker from "../worker/analysis.worker.ts?worker&inline";\n${inline}`;
    },
  };
}

/** Vite's inline Worker starts from a `blob:` URL and falls back to `data:` only
 *  when that throws. A blocked `blob:` fails later, so leave it out. */
function workersFromData(): Plugin {
  return {
    name: "tilecone:workers-from-data",
    enforce: "post",
    transform(code, id) {
      if (!id.includes("?worker&inline")) return;
      const data = code.replace(/const blob = [^\n]*\n/, "const blob = null;\n");
      if (data === code || !data.includes("data:text/javascript")) this.error("Vite writes inline Workers in another form");
      return data;
    },
  };
}

const page = (packed: string) => `<!doctype html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TileCone</title>
<script type="application/json" id="tilecone-program">__TILECONE_PROGRAM__</script>
</head>
<body>
<div id="root"></div>
<script>
(async () => {
  const packed = new Blob([Uint8Array.from(atob("${packed}"), (c) => c.charCodeAt(0))]);
  const { css, js } = await new Response(packed.stream().pipeThrough(new DecompressionStream("gzip"))).json();
  document.head.append(Object.assign(document.createElement("style"), { textContent: css }));
  document.body.append(Object.assign(document.createElement("script"), { textContent: js }));
})().catch((error) => { document.body.textContent = "TileCone could not start: " + error.message; });
</script>
</body>
</html>
`;

/** One compressed page in place of the script and the stylesheet. */
function onePage(): Plugin {
  return {
    name: "tilecone:one-page",
    enforce: "post",
    generateBundle(_, bundle) {
      let css = "", js = "";
      for (const [name, file] of Object.entries(bundle)) {
        if (file.type === "chunk") js += file.code;
        else if (name.endsWith(".css")) css += file.source;
        else this.error(`${name} would be a separate file`);
        delete bundle[name];
      }
      if (!css || !js) this.error("the build has no script or no stylesheet");
      const packed = gzipSync(JSON.stringify({ css, js }), { level: 9 }).toString("base64");
      this.emitFile({ type: "asset", fileName: "viewer.html", source: page(packed) });
    },
  };
}

const oneFile = { inlineDynamicImports: true };

export default defineConfig({
  plugins: [workersInPage(), react(), workersFromData(), onePage()],
  worker: { format: "iife", rollupOptions: { output: oneFile } },
  build: {
    outDir: "python/src/tilecone/dist",
    cssCodeSplit: false,
    chunkSizeWarningLimit: 2000,
    rollupOptions: { input: "src/main.tsx", output: { ...oneFile, format: "iife" } },
  },
});
