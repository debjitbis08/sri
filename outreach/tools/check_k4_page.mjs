import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chromium, screenshot] = process.argv.slice(2);
if (!chromium) throw new Error("Pass a Chromium executable and, optionally, a screenshot path.");
const profile = await mkdtemp(join(tmpdir(), "k4-browser-"));
const port = 8765;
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
    await delay(125);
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
  const warnings = [];
  socket.addEventListener("message", ({ data }) => {
    const response = JSON.parse(data);
    if (response.method === "Runtime.consoleAPICalled") {
      warnings.push(response.params.args.map((arg) => arg.value).join(" "));
    }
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
    const response = await call("Runtime.evaluate", { expression, returnByValue: true });
    if (response.exceptionDetails) throw new Error(response.exceptionDetails.exception?.description);
    return response.result.value;
  };

  await call("Runtime.enable");
  const page = "http://127.0.0.1:" + port + "/phase-k4/";
  await until(async () => await fetch(page).then((r) => r.ok).catch(() => false));
  await call("Emulation.setDeviceMetricsOverride", { width: 1350, height: 920, deviceScaleFactor: 1, mobile: false });
  await call("Page.navigate", { url: page });
  await until(() => evaluate('document.querySelector("#status")?.textContent.includes("Ready to replay")'));
  assert.equal(await evaluate('document.querySelectorAll(".board .cell").length'), 81);
  if (screenshot) {
    const image = await call("Page.captureScreenshot", { format: "png" });
    await writeFile(screenshot, Buffer.from(image.data, "base64"));
  }
  await evaluate('document.querySelector("[data-scene=\\\"1\\\"]").click(); document.querySelector("#pick-decoy").click()');
  await evaluate('[...document.querySelectorAll("#moments button")].find(b => b.textContent === "Lookalike probe").click()');
  assert.match(await evaluate('document.querySelector("#consequence").textContent'), /lookalike stayed put/i);
  assert.notEqual(await evaluate('document.querySelector("#scores output").textContent'), "—");
  await evaluate('[...document.querySelectorAll("#moments button")].find(b => b.textContent === "Match weakens").click()');
  assert.equal(await evaluate('document.querySelector("#scores .score-row:last-child meter").value < 0.05'), true);
  await evaluate('[...document.querySelectorAll("#moments button")].find(b => b.textContent === "Door opens").click()');
  assert.match(await evaluate('document.querySelector("#consequence").textContent'), /door opened/i);
  if (screenshot) {
    await evaluate('document.querySelector(".demo-panel").scrollIntoView({ behavior: "instant" })');
    const image = await call("Page.captureScreenshot", { format: "png" });
    await writeFile(screenshot.replace(/\.png$/, "-demo.png"), Buffer.from(image.data, "base64"));
    const clip = await evaluate(`(() => {
      const { x, y, width, height } = document.querySelector("#architecture").getBoundingClientRect();
      return { x: x + scrollX, y: y + scrollY, width, height, scale: 1 };
    })()`);
    const diagram = await call("Page.captureScreenshot", { format: "png", clip, captureBeyondViewport: true });
    await writeFile(screenshot.replace(/\.png$/, "-architecture.png"), Buffer.from(diagram.data, "base64"));
  }
  assert.equal(await evaluate('document.querySelectorAll("#architecture .arch-path li").length'), 4);
  assert.equal(await evaluate('document.querySelector("#architecture .arch-memory a").hash'), "#state");
  assert.equal(await evaluate('document.querySelector("#architecture .arch-neural a").hash'), "#neural-weights");
  assert.match(await evaluate('document.querySelector("#architecture .arch-neural").textContent'), /predict interaction effects/);
  assert.equal(await evaluate('document.querySelector("#architecture .arch-mlp a").hash'), "#mlp-swap");
  assert.match(await evaluate('document.querySelector("#mlp-swap .mlp-changed").textContent'), /shared-basis matrix scores/i);
  assert.equal(await evaluate('document.querySelectorAll("#comparison tbody tr").length'), 4);
  assert.match(await evaluate('document.querySelector("#pair-sigmoid").textContent'), /88%/);
  await evaluate('document.querySelector(\'[data-relation-pair="ball"]\').click()');
  assert.match(await evaluate('document.querySelector("#pair-sigmoid").textContent'), /12%/);
  await evaluate('document.querySelector(\'[data-relation-pair="reversed"]\').click()');
  assert.match(await evaluate('document.querySelector("#pair-sigmoid").textContent'), /27%/);
  await evaluate('document.querySelector(\'[data-relation-pair="key"]\').click()');
  if (screenshot) {
    const clip = await evaluate(`(() => {
      const { x, y, width, height } = document.querySelector("#relation-example").getBoundingClientRect();
      return { x: x + scrollX, y: y + scrollY, width, height, scale: 1 };
    })()`);
    const example = await call("Page.captureScreenshot", { format: "png", clip, captureBeyondViewport: true });
    await writeFile(screenshot.replace(/\.png$/, "-core.png"), Buffer.from(example.data, "base64"));
  }
  await call("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  assert.equal(await evaluate("document.documentElement.scrollWidth === window.innerWidth"), true);
  assert.equal(await evaluate(`(() => {
    const cards = document.querySelectorAll("#architecture .arch-path li");
    return cards[0].getBoundingClientRect().bottom < cards[1].getBoundingClientRect().top;
  })()`), true);
  assert.equal(await evaluate('document.querySelector("#numeric-edges").textContent'), "[]");
  await evaluate('document.querySelector(\'[data-percept="after"]\').click()');
  assert.match(await evaluate('document.querySelector("#numeric-edges").textContent'), /\[\d+, \d+, \d+\]/);
  assert.match(await evaluate('document.querySelector("#numeric-note").textContent'), /can be carried.*78% to 87%/);
  await evaluate('document.querySelector(\'[data-inspect="move"]\').click()');
  assert.match(await evaluate('document.querySelector("#numeric-note").textContent'), /displacement.*\[1, 0\]/);
  await evaluate('document.querySelector(\'[data-inspect="unlock"]\').click()');
  assert.match(await evaluate('document.querySelector("#numeric-note").textContent'), /attribute 964702 changes/i);
  await evaluate('document.querySelector("#numeric-jump").click()');
  assert.equal(await evaluate('document.querySelector("#step-label").textContent'), "Step 93 of 98");
  assert.match(await evaluate('document.querySelector("#training-observed").textContent'), /2 new carry-guard examples/);
  assert.equal(await evaluate('document.querySelector("#door-bounds").textContent'), "[−9.2, −6.4]");
  await evaluate('document.querySelector(\'[data-plan-search="expanded"]\').click()');
  assert.equal(await evaluate('document.querySelector("#door-bounds").textContent'), "[−9.2, −9.2]");
  assert.match(await evaluate('document.querySelector("#plan-verdict").textContent'), /bypass is a certified choice/);
  await evaluate('const slider = document.querySelector("#door-probability"); slider.value = 75; slider.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#plan-verdict").textContent'), /two options tie/);
  await evaluate('slider.value = 90; slider.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#plan-verdict").textContent'), /Trying the door is a certified choice/);
  console.log("Replay, numeric observations, relational math, planning example, and mobile layout passed");

  if (process.env.K4_BROWSER_REPLAY_ONLY !== "1") {
    const start = performance.now();
    await evaluate('document.querySelector("#live").click()');
    const status = await until(async () => {
      const text = await evaluate('document.querySelector("#status").textContent');
      return /Computed on this device|could not start/.test(text) ? text : "";
    }, 120_000);
    assert.match(status, /matched the recorded run/, warnings.join("\n"));
    console.log("Live browser run matched all three native action sequences and outcomes in",
      ((performance.now() - start) / 1000).toFixed(2), "s including downloads");
  }
} finally {
  socket?.close();
  browser.kill();
  server.kill();
  await delay(350);
  await rm(profile, { recursive: true, force: true });
}
