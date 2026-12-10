// Explanatory figures: real hash buckets, a Bayes toy, a breadth-first wave on the real room, and result charts.
const $ = (id) => document.getElementById(id);
const pct = (x, digits = 1) => (100 * x).toFixed(digits) + "%";
const SVG = "http://www.w3.org/2000/svg";

/* ---------- Feature hashing: real buckets exported by outreach/tools/k4_hash_buckets.py ---------- */
const hashRemarks = {
  "Teal diamond": "One shared bucket, 53, with the same sign. That is the diamond’s color code colliding with the old key’s color code. Pure coincidence, but it gives the diamond a head start.",
  "Key lookalike": "Buckets 37 and 46 match exactly because the lookalike carries the old key’s actual kind code. It also hits bucket 53, because it has the same color code as the diamond.",
  "Purple ball": "No shared buckets at all. Nothing about the ball looks like the old key.",
  "Familiar ball": "A collision can also push objects apart. The ball’s color lands in bucket 37 with the opposite sign to the key’s kind code."
};

function features(object, size) {
  const phi = new Float64Array(size);
  for (const attr of object.attrs) for (const [bucket, sign] of attr.buckets) phi[bucket] += sign * Math.SQRT1_2;
  return phi;
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

function strip(label, phi, other) {
  const row = document.createElement("div");
  row.className = "hash-row";
  const name = document.createElement("span");
  name.className = "hash-name";
  name.textContent = label;
  const cells = document.createElement("div");
  cells.className = "hash-cells";
  phi.forEach((value, i) => {
    const cell = document.createElement("i");
    if (value > 0) cell.className = "pos";
    if (value < 0) cell.className = "neg";
    if (value && other[i]) cell.classList.add(Math.sign(value) === Math.sign(other[i]) ? "agree" : "clash");
    cell.title = "Bucket " + i + (value ? (value > 0 ? ": +0.71" : ": −0.71") : ": empty");
    cells.append(cell);
  });
  row.append(name, cells);
  return row;
}

async function hashFigure() {
  const buttons = [...document.querySelectorAll("[data-hash]")];
  let data;
  try {
    const response = await fetch(new URL("./hash-buckets.json", import.meta.url));
    if (!response.ok) throw new Error("download failed");
    data = await response.json();
  } catch (error) {
    $("hash-note").textContent = "The bucket data could not load.";
    return;
  }
  const byLabel = new Map(data.objects.map((object) => [object.label, features(object, data.buckets)]));
  const key = byLabel.get("Familiar key");
  function show(label) {
    const phi = byLabel.get(label);
    $("hash-strips").replaceChildren(strip("Familiar key", key, phi), strip(label, phi, key));
    const shared = [...phi.keys()].filter((i) => phi[i] && key[i]);
    $("hash-note").textContent = "Shared buckets: " + (shared.length ? shared.join(", ") : "none") +
      ". Raw similarity before learning (cosine): " + cosine(key, phi).toFixed(2) + ". " + hashRemarks[label];
    buttons.forEach((button) => button.setAttribute("aria-pressed", button.dataset.hash === label));
  }
  buttons.forEach((button) => {
    button.disabled = false;
    button.addEventListener("click", () => show(button.dataset.hash));
  });
  show("Teal diamond");
}

/* ---------- Bayes toy: illustrative numbers, the same update form as K.4's role score ---------- */
const roles = [
  { name: "Key role", prior: 2.0, pick: 0.95, door: 0.90 },
  { name: "Ball role", prior: 0.5, pick: 0.95, door: 0.05 },
  { name: "None of these", prior: 1.0, pick: 0.5, door: 0.5 }
];
const evidence = {
  "pick-ok": ["pickup worked", (r) => r.pick],
  "pick-fail": ["pickup failed", (r) => 1 - r.pick],
  "door-ok": ["door opened", (r) => r.door],
  "door-fail": ["door stayed shut", (r) => 1 - r.door]
};
let scores, history;

function renderBayes() {
  const weights = scores.map(Math.exp);
  const total = weights.reduce((a, b) => a + b, 0);
  $("bayes-bars").replaceChildren(...roles.map((role, i) => {
    const row = document.createElement("div");
    row.className = "score-row";
    const label = document.createElement("span");
    label.textContent = role.name;
    const meter = document.createElement("meter");
    meter.min = 0; meter.max = 1; meter.value = weights[i] / total;
    meter.setAttribute("aria-label", role.name + " share");
    const value = document.createElement("output");
    value.textContent = pct(weights[i] / total, 0);
    row.append(label, meter, value);
    return row;
  }));
  $("bayes-log").textContent = history.length
    ? "Seen: " + history.join(", ") + ". Scores: " + scores.map((s) => s.toFixed(2)).join(" · ")
    : "Starting scores come from looks: " + scores.map((s) => s.toFixed(1)).join(" · ");
}

function bayesFigure() {
  const reset = () => { scores = roles.map((r) => r.prior); history = []; renderBayes(); };
  for (const button of document.querySelectorAll("[data-evidence]")) {
    button.disabled = false;
    button.addEventListener("click", () => {
      const kind = button.dataset.evidence;
      if (kind === "reset") return reset();
      const [label, likelihood] = evidence[kind];
      scores = scores.map((s, i) => s + Math.log(likelihood(roles[i])));
      history.push(label);
      renderBayes();
    });
  }
  reset();
}

/* ---------- Breadth-first wave on the familiar room's real layout (positions only) ---------- */
async function waveFigure() {
  let room;
  try {
    const response = await fetch(new URL("./replay.json", import.meta.url));
    room = (await response.json()).episodes[0];
  } catch (error) {
    $("wave-note").textContent = "The room layout could not load.";
    return;
  }
  const rows = room.walls.length, cols = room.walls[0].length;
  const start = room.frames[0].pos;
  const [keyCell, ballCell] = room.frames[0].items;
  const same = (a, b) => a && b && a[0] === b[0] && a[1] === b[1];
  const blocked = (x, y) => room.walls[y][x] || same([x, y], room.door) || same([x, y], keyCell) || same([x, y], ballCell);
  const dist = Array.from({ length: rows }, () => Array(cols).fill(-1));
  dist[start[1]][start[0]] = 0;
  const rings = [[start]];
  while (true) {
    const next = [];
    for (const [x, y] of rings.at(-1)) {
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= cols || ny >= rows || blocked(nx, ny) || dist[ny][nx] >= 0) continue;
        dist[ny][nx] = rings.length;
        next.push([nx, ny]);
      }
    }
    if (!next.length) break;
    rings.push(next);
  }
  const besideKey = Math.min(...[[1, 0], [-1, 0], [0, 1], [0, -1]].map(([dx, dy]) => {
    const d = dist[keyCell[1] + dy]?.[keyCell[0] + dx];
    return d >= 0 ? d : Infinity;
  }));
  const besideDoor = dist[room.door[1]][room.door[0] - 1];
  let shown = 0, timer;
  const board = $("wave-board");
  board.style.setProperty("--cols", cols);
  function render() {
    const cells = document.createDocumentFragment();
    room.walls.forEach((row, y) => row.forEach((wall, x) => {
      const cell = document.createElement("div");
      cell.className = wall ? "cell wall" : "cell";
      const d = dist[y][x];
      if (d >= 0 && d <= shown) {
        cell.classList.add("reached");
        cell.style.setProperty("--fade", String(1 - d / (rings.length + 2)));
        const n = document.createElement("b");
        n.textContent = d;
        cell.append(n);
      }
      const mark = same([x, y], room.goal) ? "goal" : same([x, y], room.door) ? "door" :
        same([x, y], keyCell) ? "key" : same([x, y], ballCell) ? "ball" : same([x, y], start) ? "agent" : "";
      if (mark) {
        const icon = document.createElement("i");
        icon.className = mark;
        if (mark === "agent") icon.style.setProperty("--angle", (room.frames[0].heading * 90) + "deg");
        cell.append(icon);
      }
      cells.append(cell);
    }));
    board.replaceChildren(cells);
    const done = shown >= rings.length - 1;
    $("wave-note").textContent = done
      ? "The wave stops after " + (rings.length - 1) + " rings. It reaches the key’s side in " + besideKey +
        " moves and the locked door in " + besideDoor + ", but it can never reach the goal: walking alone isn’t enough. " +
        "The useful outputs are options that change the world: go to the key and pick it up, then go to the door and open it."
      : "Ring " + shown + ": " + rings[shown].length + " new cell" + (rings[shown].length === 1 ? "" : "s") + " reached in " + shown + " move" + (shown === 1 ? "" : "s") + ".";
  }
  const stop = () => { clearInterval(timer); timer = undefined; $("wave-play").textContent = "Play the wave"; };
  $("wave-play").addEventListener("click", () => {
    if (timer) return stop();
    if (shown >= rings.length - 1) shown = 0;
    $("wave-play").textContent = "Pause";
    timer = setInterval(() => { shown++; render(); if (shown >= rings.length - 1) stop(); }, 450);
    render();
  });
  $("wave-step").addEventListener("click", () => { stop(); shown = Math.min(shown + 1, rings.length - 1); render(); });
  $("wave-reset").addEventListener("click", () => { stop(); shown = 0; render(); });
  for (const id of ["wave-play", "wave-step", "wave-reset"]) $(id).disabled = false;
  render();
}

/* ---------- Results charts: seeds 802–804 at e18e6df (experiments/k4_outreach_numbers.py onecell-e18e6df) ---------- */
const stages = [
  ["S1", "Movement and crates", [23, 30], [23, 30]],
  ["N1a", "Value ladder", [22, 30], [22, 30]],
  ["N2", "New ladder lengths", [24, 24], [24, 24]],
  ["R1a", "Key and door", [30, 36], [27, 36]],
  ["R1b", "Learn to follow instructions", [38, 54], [27, 54]],
  ["R1c", "Hidden switch", [25, 30], [25, 30]],
  ["R2a", "Transfer to new codes", [13, 36], [22, 36]],
  ["R2b", "New instruction combinations", [35, 36], [13, 36]],
  ["R3a", "Coupled door", [18, 36], [19, 36]],
  ["R3b", "Spoiling switch", [29, 36], [29, 36]],
  ["R3c", "Misleading lever", [46, 48], [48, 48]],
  ["R4", "Retention, weights frozen", [122, 132], [117, 132]]
];
const arms = [
  ["K.4", 303, "k4"], ["Physical-only planner", 298], ["Without confirming causes by experiment", 282],
  ["Adapted MLP", 279, "mlp"], ["Without control alignment", 273], ["Lookup tables, no neural weights", 273],
  ["Without override after surprises", 269], ["Primitive actions, no options", 268], ["Without entity analogy", 267],
  ["Destructive update", 212]
];

function axisRow(className, note) {
  const row = document.createElement("div");
  row.className = className + " axis-row";
  row.setAttribute("aria-hidden", "true");
  const label = document.createElement("span");
  label.textContent = note;
  const track = document.createElement("span");
  track.className = "axis-ticks";
  for (const [at, text] of [[0, "0%"], [50, "50%"], [100, "100%"]]) {
    const tick = document.createElement("b");
    tick.style.left = at + "%";
    tick.textContent = text;
    track.append(tick);
  }
  row.append(label, track, document.createElement("span"));
  return row;
}

function stageChart() {
  const host = $("stage-chart");
  host.replaceChildren(axisRow("dot-row", "Episodes solved"), ...stages.map(([code, name, k4, mlp]) => {
    const a = k4[0] / k4[1], b = mlp[0] / mlp[1];
    const row = document.createElement("div");
    row.className = "dot-row" + (a - b >= 0.15 ? " gap" : "");
    row.title = code + " " + name + ": K.4 " + k4.join("/") + ", MLP " + mlp.join("/");
    row.tabIndex = 0;
    const label = document.createElement("span");
    label.className = "dot-label";
    label.innerHTML = "<b>" + code + "</b> " + name;
    const track = document.createElement("span");
    track.className = "dot-track";
    const link = document.createElement("i");
    link.className = "dot-link";
    link.style.left = (100 * Math.min(a, b)) + "%";
    link.style.width = (100 * Math.abs(a - b)) + "%";
    const p = document.createElement("i");
    p.className = "dot k4";
    p.style.left = (100 * a) + "%";
    const q = document.createElement("i");
    q.className = "dot mlp";
    q.style.left = (100 * b) + "%";
    track.append(link, q, p);
    const value = document.createElement("span");
    value.className = "dot-value";
    value.textContent = k4.join("/") + " vs " + mlp.join("/");
    row.append(label, track, value);
    return row;
  }));
}

function armChart() {
  const host = $("arm-chart");
  host.replaceChildren(axisRow("bar-row", "Main stream, 396 episodes"), ...arms.map(([name, solved, kind]) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.title = name + ": " + solved + " of 396 episodes";
    row.tabIndex = 0;
    const label = document.createElement("span");
    label.textContent = name;
    const track = document.createElement("span");
    track.className = "bar-track";
    const bar = document.createElement("i");
    bar.className = "bar" + (kind ? " " + kind : "");
    bar.style.width = (100 * solved / 396) + "%";
    track.append(bar);
    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = pct(solved / 396);
    row.append(label, track, value);
    return row;
  }));
}

/* ---------- Confounding: the three trial regimes checked by startup gate G-K4-3 ---------- */
const regimes = {
  "true-setter": ["A real cause", [1, 1, 1, 1], [0, 0, 0, 0], "Identified",
    "With the lever pulled, the gate opened every time. Waiting the same time without pulling, it never opened. The lever is a cause."],
  "timed-decoy": ["A timing coincidence", [1, 1, 1, 1], [1, 1, 1, 1], "Confounded",
    "The gate opened whether or not the lever was pulled. Something else, here the clock, opens it. The lever only looked causal because it always came first."],
  "under-budget": ["Too few tries", [1, 1], [0, 0], "Unresolved",
    "The pattern points one way, but two tries each is not enough evidence. K.4 keeps the question open instead of guessing."]
};

function confoundFigure() {
  const buttons = [...document.querySelectorAll("[data-regime]")];
  const mark = (y) => (y ? "✓" : "✗");
  function show(name) {
    const [, active, control, verdict, note] = regimes[name];
    $("regime-active").textContent = active.map(mark).join(" ");
    $("regime-control").textContent = control.map(mark).join(" ");
    $("regime-watcher").textContent = "Causes it (it came first every time)";
    $("regime-verdict").textContent = verdict;
    $("regime-note").textContent = note;
    buttons.forEach((b) => b.setAttribute("aria-pressed", b.dataset.regime === name));
  }
  buttons.forEach((b) => { b.disabled = false; b.addEventListener("click", () => show(b.dataset.regime)); });
  show("timed-decoy");
}

stageChart();
confoundFigure();
armChart();
bayesFigure();
hashFigure();
waveFigure();
