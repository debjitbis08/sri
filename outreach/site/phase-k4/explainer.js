const $ = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll("[data-scene]")];
const seedButtons = [...document.querySelectorAll("[data-seed]")];
const recordings = {};
const LIVE_SEED = 791;
const scenes = [
  ["Familiar room", "A job for a key", "Watch the agent carry an object to a locked door and use it to reach the goal."],
  ["Lookalike room", "Which object plays the key’s role?", "Two objects have different clues in their favor. Watch how a failed pickup and a successful unlock change the evidence."],
  ["Return visit", "Does the old skill still work?", "The agent returns to the original world’s rules in a different layout. It reaches the goal here too."]
];
const candidateLabels = ["Teal diamond", "Purple ball", "Key lookalike"];
// What happens in the lookalike room on each recorded seed other than the live one (outreach/tools/build_k4_analogy_page.py).
const seedNotes = {
  801: "On this seed the diamond’s key-role score stays near zero: the agent finds it by trying objects, not by analogy.",
  802: "On this seed the agent picks up the purple ball once and never the diamond. It runs out of steps with the door locked. Its learning update at the end of that episode then crashes, so there is no return visit.",
  803: "On this seed the agent picks up the ball and later the diamond, but never opens the door. Near the end it keeps picking the ball up and putting it down until it runs out of steps. The return visit is solved.",
  804: "On this seed the agent never picks anything up and runs out of steps with the door locked, although the diamond’s key-role score rises to about 20%. The return visit is solved."
};
const controls = ["back", "play", "next", "position", "recorded", "live"];
let replay, trace, worker, timer;
let scene = 0;
let position = 0;
let inspectedEvent = "pickup";
let inspectedSide = "before";
const inspectButtons = [...document.querySelectorAll("[data-inspect]")];
const perceptButtons = [...document.querySelectorAll("[data-percept]")];

function sameCell(a, b) {
  return a && b && a[0] === b[0] && a[1] === b[1];
}

function selectFrame(step) {
  position = Math.max(0, Math.min(step, trace.episodes[scene].frames.length - 1));
  render();
}

function renderBoard(episode, frame) {
  const map = $("board");
  map.style.setProperty("--cols", episode.walls[0].length);
  const cells = document.createDocumentFragment();
  const key = scene === 1 ? "diamond" : "key";
  episode.walls.forEach((row, y) => row.forEach((wall, x) => {
    const cell = document.createElement("div");
    const point = [x, y];
    cell.className = wall ? "cell wall" : "cell";
    const markers = [];
    if (sameCell(episode.goal, point)) markers.push("goal");
    if (sameCell(episode.door, point)) markers.push(frame.doorOpen ? "door open" : "door");
    if (sameCell(frame.items[0], point)) markers.push(key);
    if (sameCell(frame.items[1], point)) markers.push("ball");
    if (sameCell(episode.decoy, point)) markers.push("lookalike");
    if (sameCell(frame.pos, point)) markers.push("agent");
    if (sameCell(frame.target, point) && ["Try a pickup", "Try the door", "Put down"].includes(frame.action)) {
      cell.classList.add("targeted");
    }
    for (const marker of markers) {
      const icon = document.createElement("i");
      icon.className = marker;
      if (marker === "agent") icon.style.setProperty("--angle", (frame.heading * 90) + "deg");
      cell.append(icon);
    }
    cells.append(cell);
  }));
  map.replaceChildren(cells);
  map.setAttribute("aria-label", scenes[scene][0] + ", step " + position + ". Agent at column " +
    (frame.pos[0] + 1) + ", row " + (frame.pos[1] + 1) + ". Door " +
    (frame.doorOpen ? "open." : "locked."));
}

function outcome(episode, frame, last) {
  if (position === last && episode.solved) return "Goal reached.";
  if (position === last && trace.crash?.episode === scene) {
    return "Out of steps. The agent’s learning update after this episode crashed, so the return visit was not run.";
  }
  if (position === last) return "Out of steps.";
  const prev = episode.frames[position - 1];
  if (frame.action === "Try a pickup") {
    if (frame.changed) {
      const object = scene === 1 ? candidateLabels[frame.carry] : ["key", "ball"][frame.carry];
      return "Picked up the " + object.toLowerCase() + ".";
    }
    if (sameCell(frame.target, episode.decoy)) return "The lookalike stayed put.";
    return "Nothing was picked up.";
  }
  if (frame.action === "Try the door" && sameCell(frame.target, episode.door)) {
    if (!frame.changed) return "The door stayed " + (frame.doorOpen ? "open." : "locked.");
    const object = scene === 1 ? candidateLabels[frame.carry].toLowerCase() : "key";
    return "The door opened while the agent carried the " + object + ".";
  }
  if (frame.action === "Put down" && prev?.carry >= 0 && frame.carry === -1) return "Object set down.";
  if (frame.carry >= 0) {
    const item = scene === 1 ? candidateLabels[frame.carry] : ["Key", "Ball"][frame.carry];
    return "Carrying " + item.toLowerCase() + ".";
  }
  return scene === 1 && frame.raw !== null ? "The agent sees this action as the code " + frame.raw + "." : "";
}

function renderScores(scores) {
  const rows = candidateLabels.map((name, i) => {
    const score = scores?.[i];
    const row = document.createElement("div");
    row.className = "score-row";
    const label = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.className = "swatch" + (i === 2 ? " dashed" : "");
    swatch.style.setProperty("--swatch", seriesColors[i]);
    label.append(swatch, name);
    const meter = document.createElement("meter");
    meter.min = 0;
    meter.max = 1;
    meter.value = score ?? 0;
    meter.setAttribute("aria-label", name + " role support");
    meter.toggleAttribute("hidden", score == null);
    const value = document.createElement("output");
    value.textContent = score == null ? "—" : score > 0 && score < .001 ? "<0.1%" :
      new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 }).format(score);
    value.style.gridColumn = "3";
    row.append(label, meter, value);
    return row;
  });
  $("scores").replaceChildren(...rows);
}

const seriesColors = ["#16856c", "#7c5fb0", "#c0652b"];
const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(name, attrs) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

function renderTimeline() {
  const frames = trace.episodes[1].frames;
  const W = 320, H = 120, L = 30, R = 8, T = 8, B = 18;
  const x = (i) => L + (W - L - R) * i / (frames.length - 1);
  const y = (v) => T + (H - T - B) * (1 - v);
  const svg = $("timeline");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  const nodes = [];
  for (const v of [0, 0.5, 1]) {
    nodes.push(svgEl("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "tl-grid" }));
    const label = svgEl("text", { x: L - 4, y: y(v) + 3, class: "tl-axis", "text-anchor": "end" });
    label.textContent = Math.round(v * 100) + "%";
    nodes.push(label);
  }
  const stepLabel = svgEl("text", { x: W - R, y: H - 4, class: "tl-axis", "text-anchor": "end" });
  stepLabel.textContent = "step " + (frames.length - 1);
  nodes.push(stepLabel);
  candidateLabels.forEach((name, c) => {
    let d = "";
    let open = false;
    frames.forEach((frame, i) => {
      const v = frame.scores?.[c];
      if (v == null) { open = false; return; }
      d += (open ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1);
      open = true;
    });
    nodes.push(svgEl("path", { d, class: "tl-line" + (c === 2 ? " dashed" : ""), stroke: seriesColors[c] }));
  });
  nodes.push(svgEl("line", { x1: x(position), x2: x(position), y1: T, y2: H - B, class: "tl-cursor" }));
  svg.replaceChildren(...nodes);
}

function timelineStep(event) {
  const svg = $("timeline");
  const box = svg.getBoundingClientRect();
  const frames = trace.episodes[1].frames;
  const W = 320, L = 30, R = 8;
  const px = (event.clientX - box.left) * W / box.width;
  return Math.max(0, Math.min(frames.length - 1, Math.round((px - L) / (W - L - R) * (frames.length - 1))));
}

function timelineTip(event) {
  const step = timelineStep(event);
  const scores = trace.episodes[1].frames[step].scores;
  const tip = $("timeline-tip");
  tip.hidden = false;
  tip.textContent = "Step " + step + " · " + candidateLabels.map((name, i) =>
    name + " " + (scores?.[i] == null ? "—" : (100 * scores[i]).toFixed(scores[i] < 0.01 ? 2 : 0) + "%")).join(" · ");
}

function renderMoments() {
  const episode = trace.episodes[scene];
  const moments = [
    ["First match", (frame) => frame.scores?.[2] > 0.5],
    ["Lookalike probe", (frame) => frame.action === "Try a pickup" && sameCell(frame.target, episode.decoy)],
    ["Match weakens", (frame) => frame.scores?.[2] != null && frame.scores[2] < 0.05],
    ["Ball at the door", (frame) => frame.action === "Try the door" && frame.carry === 1],
    ["Key pickup", (frame) => frame.action === "Try a pickup" && frame.changed && frame.carry === 0],
    ["Door opens", (frame) => frame.action === "Try the door" && frame.changed && frame.doorOpen]
  ];
  $("moments").replaceChildren();
  for (const [label, matches] of moments) {
    const step = episode.frames.findIndex(matches);
    if (step === -1) continue;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => { pause(); selectFrame(step); });
    $("moments").append(button);
  }
}

function formatPairs(pairs) {
  return pairs.length ? pairs.map((pair) => "[" + pair.join(", ") + "]").join("  ") : "[]";
}

function renderInspection() {
  const { examples, training } = trace.episodes[1];
  if (!examples?.[inspectedEvent]) {
    const available = ["pickup", "move", "unlock"].find((name) => examples?.[name]);
    if (!available) return;
    inspectedEvent = available;
    inspectedSide = "before";
  }
  const event = examples[inspectedEvent];
  const observed = event[inspectedSide];
  const [agent, candidate, door] = observed.entities;
  const notes = {
    move: () => {
      const start = event.before.entities[0].pos;
      const end = event.after.entities[0].pos;
      const delta = end.map((coordinate, i) => coordinate - start[i]);
      return "The agent’s position goes from [" + start.join(", ") + "] to [" + end.join(", ") +
        "]. Its heading attribute stays the same, so the displacement for this observed move is [" + delta.join(", ") + "].";
    },
    pickup: () => {
      const frames = trace.episodes[1].frames;
      const before = frames[event.step - 1].scores?.[0];
      const after = frames[event.step].scores?.[0];
      const update = before == null || after == null ? "" :
        " The key-role score goes from " + Math.round(100 * before) + "% to " + Math.round(100 * after) + "%.";
      return "The successful pickup removes the candidate’s map position and adds a carrying edge from row " +
        agent.row + " to row " + candidate.row + ". That edge supplies evidence that the object can be carried." + update;
    },
    unlock: () => {
      const oldDoor = event.before.entities[2];
      const newDoor = event.after.entities[2];
      const latest = new Map(newDoor.attrs);
      const changes = oldDoor.attrs.filter(([attribute, value]) => latest.has(attribute) && latest.get(attribute) !== value);
      const detail = changes.map(([attribute, oldValue]) =>
        "Attribute " + attribute + " changes from " + oldValue + " to " + latest.get(attribute) + ".").join(" ");
      return "Door ID " + door.id + " stays in place. " + detail + " The carrying edge stays present.";
    }
  };
  $("numeric-action").textContent = "Step " + event.step + " · action code " + event.raw + " · " + inspectedSide;
  const rows = observed.entities.map((entity) => {
    const row = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = entity.label;
    row.append(name);
    const cells = [entity.row, entity.id, entity.pos ? "[" + entity.pos.join(", ") + "]" : "—", formatPairs(entity.attrs)];
    for (const value of cells) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  $("numeric-entities").replaceChildren(...rows);
  $("numeric-edges").textContent = formatPairs(observed.edges);
  $("numeric-note").textContent = notes[inspectedEvent]();
  $("numeric-jump").hidden = false;
  $("training-observed").textContent = "Lookalike-room totals from this run · " +
    training.contactRows + " contact training rows · " + training.guardRows + " new carry-guard examples · " +
    training.optimizerSteps + " optimizer steps counted by the agent";
  inspectButtons.forEach((button) => {
    button.disabled = !examples[button.dataset.inspect];
    button.setAttribute("aria-pressed", button.dataset.inspect === inspectedEvent);
  });
  perceptButtons.forEach((button) => {
    button.disabled = false;
    button.setAttribute("aria-pressed", button.dataset.percept === inspectedSide);
  });
}

function render() {
  const episode = trace.episodes[scene];
  const last = episode.frames.length - 1;
  const frame = episode.frames[position];
  const [label, title, note] = scenes[scene];
  $("scene-label").textContent = label;
  $("scene-title").textContent = title;
  $("scene-note").textContent = scene === 1 && trace.seed !== LIVE_SEED && seedNotes[trace.seed]
    ? seedNotes[trace.seed] : note;
  $("prediction").hidden = scene !== 1;
  $("belief").hidden = scene !== 1;
  $("step-label").textContent = "Step " + position + " of " + last;
  $("action").textContent = frame.action ?? "At the starting position";
  $("consequence").textContent = outcome(episode, frame, last);
  $("position").max = last;
  $("position").value = position;
  $("back").disabled = position === 0;
  $("next").disabled = position === last;
  $("play").textContent = timer ? "Pause" : "Play";
  tabs.forEach((tab, i) => tab.setAttribute("aria-pressed", i === scene));
  renderBoard(episode, frame);
  if (scene === 1) {
    renderScores(frame.scores);
    renderTimeline();
  }
}

function pause() {
  clearInterval(timer);
  timer = undefined;
}

function setMode(next) {
  pause();
  trace = next;
  position = 0;
  scene = Math.min(scene, trace.episodes.length - 1);
  tabs.forEach((tab, i) => { tab.disabled = i >= trace.episodes.length; });
  $("recorded").setAttribute("aria-pressed", next === replay);
  renderMoments();
  renderInspection();
  render();
}

function agreesWithRecorded(live) {
  return live.seed === recordings[LIVE_SEED].seed && live.episodes.length === replay.episodes.length &&
    live.episodes.every((episode, i) => {
      const recorded = recordings[LIVE_SEED].episodes[i];
      return episode.solved === recorded.solved && episode.frames.length === recorded.frames.length &&
        episode.frames.every((frame, j) => frame.raw === recorded.frames[j].raw);
    });
}

function stopWorker() {
  worker?.terminate();
  worker = undefined;
  $("live").textContent = "Run K.4 live";
}

function runLive() {
  if (worker) {
    stopWorker();
    $("status").textContent = "Live run canceled. The replay is ready.";
    return;
  }
  try {
    worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    $("live").textContent = "Cancel live run";
    $("status").textContent = "Loading the browser’s Python runtime and K.4 model…";
    worker.addEventListener("message", ({ data }) => {
      if (data.type === "progress") {
        $("status").textContent = data.message;
      } else if (data.type === "result") {
        stopWorker();
        const agrees = agreesWithRecorded(data.trace);
        setMode(data.trace);
        $("status").textContent = agrees
          ? "Computed on this device. Actions and outcomes matched the recorded run."
          : "Computed on this device. The actions or outcomes differed from the recorded run.";
      } else {
        liveFailure(data.message);
      }
    });
    worker.addEventListener("error", ({ message }) => liveFailure(message));
    worker.postMessage({ type: "run" });
  } catch (error) {
    liveFailure(error.message);
  }
}

function liveFailure(message) {
  stopWorker();
  $("status").textContent = "Live K.4 could not start. You can still use the recorded run.";
  console.warn("K.4 browser run:", message);
}

tabs.forEach((button) => button.addEventListener("click", () => {
  pause();
  scene = Number(button.dataset.scene);
  renderMoments();
  selectFrame(0);
}));
$("play").addEventListener("click", () => {
  if (timer) {
    pause();
    render();
    return;
  }
  const last = trace.episodes[scene].frames.length - 1;
  if (position === last) selectFrame(0);
  timer = setInterval(() => {
    if (position + 1 >= last) pause();
    selectFrame(position + 1);
  }, 220);
  render();
});
for (const [id, delta] of [["back", -1], ["next", 1]]) {
  $(id).addEventListener("click", () => { pause(); selectFrame(position + delta); });
}
$("position").addEventListener("input", ({ target }) => { pause(); selectFrame(Number(target.value)); });
for (const id of ["pick-unknown", "pick-decoy"]) {
  $(id).addEventListener("click", () => {
    $("pick-unknown").setAttribute("aria-pressed", id === "pick-unknown");
    $("pick-decoy").setAttribute("aria-pressed", id === "pick-decoy");
    $("prediction-note").textContent = "Prediction saved. Check which object can be picked up and which one unlocks the door.";
  });
}
$("timeline").addEventListener("pointermove", timelineTip);
$("timeline").addEventListener("pointerleave", () => { $("timeline-tip").hidden = true; });
$("timeline").addEventListener("click", (event) => { pause(); selectFrame(timelineStep(event)); });
$("recorded").addEventListener("click", () => {
  stopWorker();
  setMode(replay);
  $("status").textContent = "Replaying the recorded startup fixture on seed " + replay.seed + ".";
});

async function chooseSeed(seed) {
  stopWorker();
  seedButtons.forEach((b) => { b.disabled = true; });
  try {
    if (!recordings[seed]) {
      const response = await fetch(new URL(seed === LIVE_SEED ? "./replay.json" : "./replay-" + seed + ".json", import.meta.url));
      if (!response.ok) throw new Error("Replay download failed");
      recordings[seed] = await response.json();
    }
    replay = recordings[seed];
    setMode(replay);
    $("live").disabled = seed !== LIVE_SEED;
    $("status").textContent = "Replaying the recorded startup fixture on seed " + seed + "." +
      (seed === LIVE_SEED ? "" : " Live mode covers seed " + LIVE_SEED + " only. " + (seedNotes[seed] ?? ""));
  } catch (error) {
    $("status").textContent = "The seed-" + seed + " replay could not load.";
    console.warn("K.4 replay:", error);
  }
  seedButtons.forEach((b) => { b.disabled = false; b.setAttribute("aria-pressed", Number(b.dataset.seed) === replay.seed); });
}
seedButtons.forEach((b) => b.addEventListener("click", () => chooseSeed(Number(b.dataset.seed))));
$("live").addEventListener("click", runLive);
for (const button of inspectButtons) button.addEventListener("click", () => {
  inspectedEvent = button.dataset.inspect;
  inspectedSide = "before";
  renderInspection();
});
for (const button of perceptButtons) button.addEventListener("click", () => {
  inspectedSide = button.dataset.percept;
  renderInspection();
});
$("numeric-jump").addEventListener("click", () => {
  pause();
  scene = 1;
  renderMoments();
  const event = trace.episodes[1].examples[inspectedEvent];
  selectFrame(event.step - Number(inspectedSide === "before"));
});

try {
  const response = await fetch(new URL("./replay.json", import.meta.url));
  if (!response.ok) throw new Error("Replay download failed");
  replay = recordings[LIVE_SEED] = await response.json();
  for (const control of [...seedButtons, ...controls.map($)]) control.disabled = false;
  setMode(replay);
  $("status").textContent = "Ready to replay the seed-791 startup fixture.";
} catch (error) {
  $("status").textContent = "The replay could not load. Refresh this page to try again.";
  console.warn("K.4 replay:", error);
}
