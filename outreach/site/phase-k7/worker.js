// Runs the unchanged K.7 Python code in Pyodide. Pin the runtime so an upstream release cannot change the demo.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/";
let py;

async function bytes(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error("Download failed: " + name);
  return response.arrayBuffer();
}

async function start() {
  const [{ loadPyodide }, packed, checkpoint] = await Promise.all([
    import(PYODIDE + "pyodide.mjs"), bytes("./runtime.zip"), bytes("./checkpoint-833.k701"),
  ]);
  self.postMessage({ type: "progress", message: "Loading NumPy and SciPy…" });
  py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "scipy"]);
  py.unpackArchive(packed, "zip", { extractDir: "/home/pyodide" });
  py.FS.writeFile("/home/pyodide/checkpoint-833.k701", new Uint8Array(checkpoint));
  // World L1 never calls K.Dyna's two-room builder. Its module pulls in desktop-only
  // packages, so a stub that raises stands in for it (see outreach/README.md).
  return py.runPythonAsync(`
import sys, types
sys.path.insert(0, "/home/pyodide")
stub = types.ModuleType("experiments.phase_kdyna_gates")
def _two_room_fast(*args, **kwargs):
    raise RuntimeError("not used by World L1")
stub._two_room_fast = _two_room_fast
sys.modules["experiments.phase_kdyna_gates"] = stub
from outreach.tools.k7_language_demo import call_json
call_json("load", "/home/pyodide/checkpoint-833.k701")
`);
}

function call(name, args) {
  py.globals.set("js_args", py.toPy(args));
  try {
    return py.runPython(`call_json(${JSON.stringify(name)}, *js_args)`);
  } finally {
    py.globals.delete("js_args");
  }
}

let ready;
self.addEventListener("message", async ({ data }) => {
  try {
    if (!ready) ready = start();
    const loaded = JSON.parse(await ready);
    if (data.type === "load") self.postMessage({ type: "loaded", id: data.id, result: loaded });
    else self.postMessage({ type: "result", id: data.id, result: JSON.parse(call(data.type, data.args)) });
  } catch (error) {
    self.postMessage({ type: "error", id: data.id, message: String(error) });
  }
});
