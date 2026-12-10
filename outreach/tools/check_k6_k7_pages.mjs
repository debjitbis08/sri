// Browser check for the K.6 recorded replays and the K.7 live Pyodide demo.
// Usage: node outreach/tools/check_k6_k7_pages.mjs /path/to/chromium [screenshot-prefix]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chromium, screenshot] = process.argv.slice(2);
if (!chromium) throw new Error("Pass a Chromium executable and, optionally, a screenshot path prefix.");
// Snap-packaged Chromium cannot use profiles under /tmp or in hidden folders, so the profile lives in a visible home folder.
const profile = await mkdtemp(join(homedir(), "k67-browser-"));
const port = 8767;
const server = spawn("python3", ["-m", "http.server", String(port), "--bind", "127.0.0.1",
  "--directory", "outreach/site"], { stdio: "ignore" });
const browser = spawn(chromium, ["--headless", "--no-sandbox", "--disable-dev-shm-usage",
  "--remote-debugging-port=0", "--user-data-dir=" + profile, "about:blank"], { stdio: "ignore" });
let socket;

async function until(read, timeout = 10_000) {
  const end = Date.now() + timeout;
  let result;
  while (Date.now() < end) {
    result = await read();
    if (result) return result;
    await delay(150);
  }
  throw new Error("Timed out waiting for browser state");
}

try {
  const endpoint = await until(async () => {
    if (browser.exitCode != null) throw new Error("Chromium exited with " + browser.exitCode);
    const file = await readFile(join(profile, "DevToolsActivePort"), "utf8").catch(() => "");
    return file.split("\n")[0];
  });
  const targets = await (await fetch("http://127.0.0.1:" + endpoint + "/json/list")).json();
  socket = new WebSocket(targets.find((target) => target.type === "page").webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  let id = 0;
  const waiting = new Map();
  const errors = [];
  socket.addEventListener("message", ({ data }) => {
    const response = JSON.parse(data);
    if (response.method === "Runtime.exceptionThrown") errors.push(response.params.exceptionDetails.text);
    if (response.id != null) {
      const { resolve, reject } = waiting.get(response.id);
      waiting.delete(response.id);
      if (response.error) reject(new Error(response.error.message));
      else resolve(response.result);
    }
  });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    waiting.set(++id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async (expression) => {
    const response = await call("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (response.exceptionDetails) throw new Error(response.exceptionDetails.exception?.description);
    return response.result.value;
  };
  const shoot = async (selector, suffix) => {
    if (!screenshot) return;
    await evaluate(`document.querySelector(${JSON.stringify(selector)}).scrollIntoView({ behavior: "instant" })`);
    await delay(300);
    const image = await call("Page.captureScreenshot", { format: "png" });
    await writeFile(screenshot + suffix + ".png", Buffer.from(image.data, "base64"));
  };
  const text = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).textContent`);
  const select = (label) => evaluate(`(() => {
    const s = document.querySelector("#k6-episode");
    s.value = [...s.options].find((o) => o.textContent.startsWith(${JSON.stringify(label)})).value;
    s.dispatchEvent(new Event("change"));
  })()`);
  const toEnd = () => evaluate(`(() => {
    const r = document.querySelector("#k6-slider");
    r.value = r.max;
    r.dispatchEvent(new Event("input"));
  })()`);

  await call("Runtime.enable");
  await call("Emulation.setDeviceMetricsOverride", { width: 1300, height: 1000, deviceScaleFactor: 1, mobile: false });
  await until(async () => await fetch("http://127.0.0.1:" + port + "/").then((r) => r.ok).catch(() => false));

  // K.6: recorded replays.
  await call("Page.navigate", { url: "http://127.0.0.1:" + port + "/phase-k6/" });
  await until(() => evaluate('document.querySelectorAll("#k6-episode option").length > 0'));
  assert.equal(await evaluate('document.querySelectorAll("#k6-episode option").length'), 13);
  assert.equal(await evaluate('document.querySelectorAll("#k6-board .cell").length'), 81);
  await select("Frozen counter · put 3");
  await toEnd();
  assert.match(await text("#k6-note"), /target 3\. Correct\./);
  assert.equal(await text("#k6-true"), "3");
  await shoot("#replay", "-k6");
  await select("Seed 825");
  await toEnd();
  assert.match(await text("#k6-note"), /Step budget exhausted/);
  assert.match(await text("#k6-summary"), /counting event: unbound/);
  await select("Same room, different past · A");
  assert.match(await text("#k6-step"), /hand-over/);
  await select("Frozen counter · walk");
  assert.equal(await evaluate('document.querySelectorAll("#k6-corridor .c-cell").length'), 15);
  await toEnd();
  assert.match(await text("#k6-note"), /Correct\./);
  await select("Tally · count to 5");
  await toEnd();
  assert.match(await text("#k6-note"), /Correct\./);

  // K.7: recorded example first, then the live model in Pyodide.
  await call("Page.navigate", { url: "http://127.0.0.1:" + port + "/phase-k7/" });
  await until(() => evaluate('document.querySelector("#live-read").textContent.length > 0'));
  assert.equal(await text("#live-read"), "back 3");
  assert.equal(await evaluate('document.querySelectorAll("#live-board .cell").length'), 121);
  await evaluate('document.querySelector(\'[data-live-preset="swap"]\').click()');
  await until(() => evaluate('document.querySelector("#live-source").textContent.startsWith("Live")'), 240_000);
  assert.equal(await text("#live-read"), "forward 2, then turn left 1");
  assert.equal(await text("#live-outcome"), "Solved");
  const expected = JSON.parse(await readFile("outreach/site/phase-k7/expected.json", "utf8"));
  const live = await evaluate(`(async () => {
    const expected = ${JSON.stringify(expected)};
    const worker = new Worker("worker.js", { type: "module" });
    let n = 0;
    const ask = (type, args = []) => new Promise((resolve, reject) => {
      const id = n++;
      const listen = ({ data }) => {
        if (data.id !== id) return;
        worker.removeEventListener("message", listen);
        data.type === "error" ? reject(new Error(data.message)) : resolve(data.result);
      };
      worker.addEventListener("message", listen);
      worker.postMessage({ type, args, id });
    });
    const loaded = await ask("load");
    const out = { vocabulary: JSON.stringify(loaded.vocabulary) === JSON.stringify(expected.vocabulary), sentences: [], teach: [] };
    for (const [i, s] of expected.sentences.entries()) out.sentences.push(JSON.stringify(await ask("run", [s.tokens, i])) === JSON.stringify(s));
    for (const t of expected.teach) out.teach.push(JSON.stringify(await ask("teach", [t.fold])) === JSON.stringify(t));
    worker.terminate();
    return out;
  })()`);
  assert.deepEqual(live, { vocabulary: true, sentences: [true, true, true, true, true], teach: [true, true, true, true] });
  await shoot("#live", "-k7-live");
  await evaluate('[...document.querySelectorAll("#teach-choice button")][2].click(); document.querySelector("#teach-run").click()');
  await until(() => evaluate('document.querySelector("#teach-status").textContent.startsWith("Learned")'), 60_000);
  assert.equal(await evaluate('document.querySelectorAll("#teach-out td[data-result=\\"pass\\"]").length'), 4);
  assert.equal(await evaluate('document.querySelectorAll("#teach-out td[data-result=\\"fail\\"]").length'), 4);
  await shoot(".teach-demo", "-k7-teach");
  assert.deepEqual(errors, []);
  console.log("K.6 replays and K.7 live demo (vocabulary, 5 sentences, 4 fast-mapping folds) match the exported results");
} finally {
  socket?.close();
  browser.kill();
  server.kill();
  await delay(350);
  await rm(profile, { recursive: true, force: true });
}
