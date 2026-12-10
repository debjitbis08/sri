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
  }
  assert.match(await evaluate('document.querySelector("#mlp-swap .mlp-changed").textContent'), /shared-basis matrix scores/i);
  assert.equal(await evaluate('document.querySelectorAll("#comparison tbody tr").length'), 4);
  await until(() => evaluate('document.querySelector("#hash-note").textContent.includes("Shared buckets: 53")'));
  await evaluate('document.querySelector(\'[data-hash="Key lookalike"]\').click()');
  assert.match(await evaluate('document.querySelector("#hash-note").textContent'), /37, 46, 53/);
  await evaluate('document.querySelector(\'[data-hash="Teal diamond"]\').click()');
  await until(() => evaluate('!document.querySelector("#wave-step").disabled'));
  await evaluate('for (let i = 0; i < 30; i++) document.querySelector("#wave-step").click()');
  assert.match(await evaluate('document.querySelector("#wave-note").textContent'), /never reach the goal/);
  assert.equal(await evaluate('document.querySelectorAll("#timeline .tl-line").length'), 3);
  assert.equal(await evaluate('document.querySelectorAll("#stage-chart .dot-row:not(.axis-row)").length'), 12);
  assert.equal(await evaluate('document.querySelectorAll("#arm-chart .bar-row:not(.axis-row)").length'), 10);
  await until(() => evaluate('document.querySelector("#coupled-replay").dataset.episode === "coupledFirst"'));
  await evaluate('const r = document.querySelector("#coupled-replay .replay-range"); r.value = 23; r.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#coupled-replay .replay-doors").textContent'), /Door 2: sealed/);
  await evaluate('[...document.querySelectorAll("#coupled-replay .replay-tabs button")][1].click()');
  await evaluate('const r2 = document.querySelector("#coupled-replay .replay-range"); r2.value = r2.max; r2.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#coupled-replay .replay-caption").textContent'), /zero wrong-key pickups/);
  await evaluate('[...document.querySelectorAll("#bypass-replay .replay-tabs button")][0].click()');
  assert.equal(await evaluate('document.querySelector("#bypass-replay .replay-range").max'), "8");
  await evaluate('document.querySelector(\'[data-regime="true-setter"]\').click()');
  assert.equal(await evaluate('document.querySelector("#regime-verdict").textContent'), "Identified");
  await evaluate('document.querySelector(\'[data-prompt="reversed"]\').click()');
  assert.match(await evaluate('document.querySelector("#prompt-note").textContent'), /picks the red box/);
  await evaluate('document.querySelector(\'[data-prompt="forward"]\').click(); document.querySelector(\'[data-regime="timed-decoy"]\').click()');
  await evaluate('[...document.querySelectorAll("#coupled-replay .replay-tabs button")][0].click(); const r3 = document.querySelector("#coupled-replay .replay-range"); r3.value = 23; r3.dispatchEvent(new Event("input"))');
  // No-grid R2a replay on seed 803: visits 1-2 fail at the budget, visit 3 solves in the 3-step minimum
  await until(() => evaluate('document.querySelectorAll("#rel-replay .replay-tabs button").length === 3'));
  assert.equal(await evaluate('document.querySelectorAll("#rel-objects .rel-card").length'), 7);
  await evaluate('document.querySelectorAll("#rel-replay .replay-tabs button")[2].click(); const rr = document.querySelector("#rel-range"); rr.value = 3; rr.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#rel-caption").textContent'), /processed\. Goal reached in 3 steps/);
  await evaluate('document.querySelectorAll("#rel-replay .replay-tabs button")[0].click(); rr.value = 5; rr.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#rel-caption").textContent'), /hands already hold the decoy a/);
  await evaluate('rr.value = 20; rr.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#rel-caption").textContent'), /Out of steps/);
  await evaluate('document.querySelectorAll("#rel-replay .replay-tabs button")[2].click(); rr.value = 2; rr.dispatchEvent(new Event("input"))');
  // Seed 801 recorded run of the first demo, then back to 791
  await evaluate('document.querySelector(\'[data-seed="801"]\').click()');
  await until(() => evaluate('document.querySelector("#status").textContent.includes("seed 801")'));
  assert.equal(await evaluate('document.querySelector("#live").disabled'), true);
  await evaluate('document.querySelector("[data-scene=\\"1\\"]").click()');
  assert.equal(await evaluate('document.querySelector("#step-label").textContent'), "Step 0 of 80");
  // Seed 802: lookalike room runs out of steps, then the end-of-episode update crashes, so there is no return visit
  await evaluate('document.querySelector(\'[data-seed="802"]\').click()');
  await until(() => evaluate('document.querySelector("#status").textContent.includes("seed 802")'));
  assert.equal(await evaluate('document.querySelector("[data-scene=\\"2\\"]").disabled'), true);
  await evaluate('const p2 = document.querySelector("#position"); p2.value = p2.max; p2.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#consequence").textContent'), /return visit was not run/);
  await evaluate('document.querySelector(\'[data-seed="791"]\').click()');
  await until(() => evaluate('document.querySelector("#status").textContent.includes("seed 791")'));
  assert.equal(await evaluate('document.querySelector("#live").disabled'), false);
  assert.equal(await evaluate('document.querySelector("#step-label").textContent'), "Step 0 of 98");
  if (screenshot) {
    for (const id of ["belief", "hash-figure", "wave-figure", "stage-chart", "arm-chart",
      "bypass-replay", "coupled-replay", "confound-figure", "prompt-figure", "relational-figure"]) {
      const clip = await evaluate(`(() => {
        const { x, y, width, height } = document.querySelector("#${id}").getBoundingClientRect();
        return { x: x + scrollX, y: y + scrollY, width, height, scale: 1 };
      })()`);
      const image = await call("Page.captureScreenshot", { format: "png", clip, captureBeyondViewport: true });
      await writeFile(screenshot.replace(/\.png$/, "-" + id + ".png"), Buffer.from(image.data, "base64"));
    }
  }
  console.log("Hash buckets, search wave, score timeline, result charts, gate replays, confounding, role reversal, no-grid replay and seeds 801-802 passed");
  await call("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  assert.equal(await evaluate("document.documentElement.scrollWidth === window.innerWidth"), true);
  assert.deepEqual(await evaluate(`[...document.querySelectorAll(".board, .wave-board, .board-small, .prompt-scene")]
    .filter((b) => b.getBoundingClientRect().width < 250).map((b) => b.id || b.className)`), []);
  await evaluate('document.querySelector(\'[data-inspect="pickup"]\').click()');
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
  console.log("Replay, numeric observations, and mobile layout passed");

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

  const press = (selector) => evaluate('document.querySelector(' + JSON.stringify(selector) + ').click()');
  await press('nav a[href="../phase-k/"]');
  await until(() => evaluate('location.pathname === "/phase-k/" && document.querySelector("#architecture") !== null'));
  assert.equal(await evaluate('document.querySelectorAll("#architecture .arch-path li").length'), 4);
  assert.equal(await evaluate('document.querySelector("#architecture .arch-memory a").hash'), "#state");
  assert.equal(await evaluate('document.querySelector("#architecture .arch-neural a").hash'), "#neural-weights");
  assert.match(await evaluate('document.querySelector("#architecture .arch-neural").textContent'), /predict interaction effects/);
  assert.equal(await evaluate('document.querySelector("#architecture .arch-memory a").pathname'), "/phase-k4/");
  // General maths moved from the K.4 page to the Phase K page.
  await until(() => evaluate('document.querySelector("#bayes-bars meter") !== null && !document.querySelector("#door-probability").disabled'));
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
  await evaluate('document.querySelector(\'[data-evidence="pick-fail"]\').click(); document.querySelector(\'[data-evidence="pick-fail"]\').click()');
  assert.equal(await evaluate('document.querySelectorAll("#bayes-bars meter")[2].value > 0.9'), true);
  await evaluate('document.querySelector(\'[data-evidence="reset"]\').click(); document.querySelector(\'[data-evidence="pick-ok"]\').click(); document.querySelector(\'[data-evidence="door-ok"]\').click()');
  assert.equal(await evaluate('document.querySelectorAll("#bayes-bars meter")[0].value > 0.85'), true);
  assert.equal(await evaluate('document.querySelector("#door-bounds").textContent'), "[−9.2, −6.4]");
  await evaluate('document.querySelector(\'[data-plan-search="expanded"]\').click()');
  assert.equal(await evaluate('document.querySelector("#door-bounds").textContent'), "[−9.2, −9.2]");
  assert.match(await evaluate('document.querySelector("#plan-verdict").textContent'), /bypass is a certified choice/);
  await evaluate('const slider = document.querySelector("#door-probability"); slider.value = 75; slider.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#plan-verdict").textContent'), /two options tie/);
  await evaluate('const s2 = document.querySelector("#door-probability"); s2.value = 90; s2.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#plan-verdict").textContent'), /Trying the door is a certified choice/);
  console.log("Phase K maths: relation pair scores, Bayes example and planning bounds passed");
  assert.equal(await evaluate(`(() => {
    const cards = document.querySelectorAll("#architecture .arch-path li");
    return cards[0].getBoundingClientRect().bottom < cards[1].getBoundingClientRect().top;
  })()`), true);

  assert.equal(await evaluate("document.documentElement.scrollWidth === window.innerWidth"), true);
  if (screenshot) {
    await call("Emulation.setDeviceMetricsOverride", { width: 1350, height: 920, deviceScaleFactor: 1, mobile: false });
    const clip = await evaluate(`(() => {
      const { x, y, width, height } = document.querySelector("#architecture").getBoundingClientRect();
      return { x: x + scrollX, y: y + scrollY, width, height, scale: 1 };
    })()`);
    const diagram = await call("Page.captureScreenshot", { format: "png", clip, captureBeyondViewport: true });
    await writeFile(screenshot.replace(/\.png$/, "-architecture.png"), Buffer.from(diagram.data, "base64"));
    await call("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  }

  await press('#experiments a[href="../phase-k5/"]');
  await until(() => evaluate('location.pathname === "/phase-k5/" && document.querySelector("#replay-episode")?.disabled === false'));
  assert.equal(await evaluate("document.documentElement.scrollWidth === window.innerWidth"), true);
  assert.equal(await evaluate('document.querySelector("nav a").pathname'), "/phase-k/");
  const replayNote = () => evaluate('document.querySelector("#replay-note").textContent');
  assert.match(await evaluate('document.querySelector("#replay-episode").selectedOptions[0].textContent'), /791.*Solved/);
  assert.equal(await evaluate('document.querySelector("#replay-episode").options.length'), 20);
  assert.deepEqual(await evaluate('[...document.querySelectorAll("#replay-episode optgroup")].map(group => group.label)'), [
    "Seed 791 · 4/4 solved", "Seed 801 · 4/4 solved", "Seed 802 · 3/4 solved",
    "Seed 803 · 3/4 solved", "Seed 804 · 4/4 solved",
  ]);
  assert.equal(await evaluate('document.querySelectorAll("#replay-grid .cell").length'), 81);
  assert.equal(await evaluate('document.querySelector("#replay-grid").getBoundingClientRect().width > 250'), true);
  assert.match(await evaluate('document.querySelector("#replay-position-note").textContent'), /\(2, 4\), facing east/);
  assert.equal(await evaluate('document.querySelectorAll("#replay-scene .object-shape").length'), 4);
  assert.equal(await evaluate('document.querySelector("#replay-scene").getBoundingClientRect().width > 250'), true);
  assert.equal(await evaluate('document.querySelector(".replay-score").hidden'), true);
  await press('#replay-next');
  assert.match(await replayNote(), /Recorded key-fit scores/);
  assert.equal(await evaluate('document.querySelector(".replay-candidates [data-active]").dataset.replayRole'), "heavy");
  assert.equal(await evaluate('document.querySelector("[data-replay-role=heavy] .score-value").textContent'), "0.765");
  await press('#replay-back');
  await press('#replay-play');
  await until(async () => /Recorded key-fit scores/.test(await replayNote()));
  await press('#replay-play');
  await evaluate('const replaySlider = document.querySelector("#replay-position"); replaySlider.value = replaySlider.max; replaySlider.dispatchEvent(new Event("input"))');
  assert.match(await evaluate('document.querySelector("#replay-action").textContent'), /Goal reached/);
  assert.equal(await evaluate('document.querySelector("#replay-door").dataset.state'), "open");
  assert.equal(await evaluate('document.querySelectorAll("#replay-grid .door.open").length'), 1);
  assert.match(await evaluate('document.querySelector("#replay-position-note").textContent'), /\(6, 4\).*Carrying true key/);
  assert.equal(await evaluate('document.querySelector("#replay-next").disabled'), true);
  const showEpisodeEnd = (episode) => evaluate(`(() => {
    const select = document.querySelector("#replay-episode");
    select.value = [...select.options].find(option => option.dataset.episode === ${JSON.stringify(episode)}).value;
    select.dispatchEvent(new Event("change"));
    replaySlider.value = replaySlider.max;
    replaySlider.dispatchEvent(new Event("input"));
    return document.querySelector("#replay-action").textContent;
  })()`);
  assert.equal(await showEpisodeEnd("802:2"), "Step budget exhausted");
  assert.match(await evaluate('document.querySelector("#replay-action").textContent'), /Step budget exhausted/);
  assert.match(await replayNote(), /45 wrong tries, including 44 expensive errors/);
  await press('#replay-back');
  assert.equal(await evaluate('document.querySelector("#replay-door").dataset.state'), "tried");
  assert.equal(await evaluate('document.querySelector(".replay-candidates [data-active]").dataset.replayRole'), "ball");
  for (const [seed, solved] of [[791, 4], [801, 4], [802, 3], [803, 3], [804, 4]]) {
    let replaysSolved = 0;
    for (let layout = 0; layout < 4; layout++) {
      if (await showEpisodeEnd(seed + ":" + layout) === "Goal reached") replaysSolved++;
    }
    assert.equal(replaysSolved, solved, "Replay solve count for seed " + seed);
  }
  assert.match(await evaluate('document.querySelector("#results tbody tr").textContent'), /Outcome-ranked\s*14 \/ 16\s*2 \/ 4/);
  assert.match(await evaluate('document.querySelector("#results a").pathname'), /phase-k5-closure\.md$/);
  assert.equal(await evaluate('document.querySelector("#room")'), null);
  assert.equal(await evaluate('document.querySelectorAll("#how-it-works .chapter").length'), 4);
  assert.equal(await evaluate('document.querySelectorAll("#results .kpi-card").length'), 4);
  assert.equal(await evaluate('document.querySelectorAll("#layout-matrix tbody tr").length'), 16);
  assert.equal(await evaluate('document.querySelectorAll("#probe-results tbody tr").length'), 4);
  await press('#failures [data-jump-episode="803:3"]');
  assert.equal(await evaluate('document.querySelector("#replay-episode").selectedOptions[0].dataset.episode'), "803:3");
  console.log("Phase K overview links, architecture layout, and K.5 recorded replay, mechanisms, and results section passed");
} finally {
  socket?.close();
  browser.kill();
  server.kill();
  await delay(350);
  await rm(profile, { recursive: true, force: true });
}
