// Pin the runtime so an upstream release cannot silently change the demo.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/";

async function bytes(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error("Download failed: " + name);
  return response.arrayBuffer();
}

async function run() {
  const [{ loadPyodide }, packed, checkpoint] = await Promise.all([
    import(PYODIDE + "pyodide.mjs"),
    bytes("./runtime.zip"),
    bytes("./checkpoint.pi07.gz")
  ]);
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "scipy"]);
  py.unpackArchive(packed, "zip", { extractDir: "/home/pyodide" });
  py.FS.writeFile("/home/pyodide/checkpoint.pi07.gz", new Uint8Array(checkpoint));
  self.postMessage({ type: "progress", message: "K.4 is running the three rooms on this device…" });
  const result = await py.runPythonAsync(`
import sys
sys.path.insert(0, "/home/pyodide")
from outreach.tools.k4_analogy_demo import run_json
run_json("/home/pyodide/checkpoint.pi07.gz")
`);
  self.postMessage({ type: "result", trace: JSON.parse(result) });
}

self.addEventListener("message", ({ data }) => {
  if (data.type === "run") run().catch((error) => self.postMessage({ type: "error", message: String(error) }));
});
