// Live K.7 demo: build a sentence from seed 833's opaque tokens; the real model reads it in a browser worker.
const ROOM = 11;
const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];
const NEW_MEANINGS = ["forward", "back", "turn left", "turn right"];
const $ = (id) => document.getElementById(id);
const els = {
  palette: $("live-palette"), sentence: $("live-sentence"), clear: $("live-clear"), run: $("live-run"),
  gloss: $("live-gloss"), start: $("live-start"), startLabel: $("live-start-label"), status: $("live-status"),
  board: $("live-board"), log: $("live-log"), read: $("live-read"), meant: $("live-meant"), outcome: $("live-outcome"),
  words: $("live-words"), source: $("live-source"), replay: $("live-replay"), count: $("live-count"),
  teachChoice: $("teach-choice"), teach: $("teach-run"), forget: $("teach-forget"), teachOut: $("teach-out"),
  teachStatus: $("teach-status"), presets: document.querySelectorAll("[data-live-preset]"),
};
let expected;
let vocab = [];
let sentence = [];
let startKey = 1;
let worker;
let pending = new Map();
let nextId = 0;
let loading;
let animation;
let lastResult;
let taught = null;
let newFold = 0;
let busy = false;

const gloss = (tok) => vocab.find((v) => v.token === tok)?.gloss ?? (tok >= 200 ? `new word` : "?");
const newToken = () => 200 + newFold;
const readClauses = (clauses) => clauses.map(([a, n]) => `${a} ${n}`).join(", then ");

function ask(type, args = []) {
  if (!worker) {
    worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    worker.addEventListener("message", ({ data }) => {
      if (data.type === "progress") return setStatus(data.message);
      const job = pending.get(data.id);
      if (!job) return;
      pending.delete(data.id);
      if (data.type === "error") job.reject(new Error(data.message));
      else job.resolve(data.result);
    });
    worker.addEventListener("error", (event) => {
      for (const job of pending.values()) job.reject(new Error(event.message || "Worker failed"));
      pending.clear();
    });
  }
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ type, args, id });
  });
}

function setStatus(text) {
  els.status.textContent = text;
}

async function ensureLoaded() {
  if (!loading) {
    setStatus("Downloading Python (Pyodide), NumPy and the K.7 code. This takes a few seconds the first time…");
    loading = ask("load").then((result) => {
      vocab = result.vocabulary;
      setStatus("The trained model is running in your browser.");
      return result;
    });
    loading.catch(() => { loading = undefined; });
  }
  return loading;
}

function chip(tok, { removable = false, index } = {}) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "token-chip live-chip";
  if (tok >= 200) button.classList.add("new-word");
  const num = document.createElement("span");
  num.textContent = tok;
  const g = document.createElement("small");
  g.className = "chip-gloss";
  g.textContent = tok >= 200 ? (taught ? taught.meaning : "unknown") : gloss(tok);
  button.append(num, g);
  if (removable) {
    button.setAttribute("aria-label", `Remove token ${tok} from the sentence`);
    button.addEventListener("click", () => { sentence.splice(index, 1); drawSentence(); });
  } else {
    button.setAttribute("aria-label", `Add token ${tok}`);
    button.addEventListener("click", () => { if (sentence.length < 5) { sentence.push(tok); drawSentence(); } });
  }
  return button;
}

function drawPalette() {
  const tokens = vocab.map((v) => v.token);
  tokens.push(newToken());
  els.palette.replaceChildren(...tokens.map((t) => chip(t)));
}

function drawSentence() {
  const slots = sentence.map((t, i) => chip(t, { removable: true, index: i }));
  for (let i = sentence.length; i < 5; i += 1) {
    const empty = document.createElement("span");
    empty.className = "token-slot";
    slots.push(empty);
  }
  els.sentence.replaceChildren(...slots);
  els.run.disabled = busy || sentence.length === 0;
  els.clear.disabled = sentence.length === 0;
}

function drawRoom(frames, upto) {
  const f = frames[upto];
  const visited = new Set(frames.slice(0, upto + 1).map((p) => `${p.x},${p.y}`));
  const start = frames[0];
  const cells = document.createDocumentFragment();
  for (let y = 0; y < ROOM; y += 1) {
    for (let x = 0; x < ROOM; x += 1) {
      const cell = document.createElement("div");
      const wall = x === 0 || y === 0 || x === ROOM - 1 || y === ROOM - 1;
      cell.className = wall ? "cell wall" : "cell";
      if (!wall && visited.has(`${x},${y}`)) cell.classList.add("trail");
      if (x === start.x && y === start.y) cell.classList.add("start");
      if (x === f.x && y === f.y) {
        const agent = document.createElement("i");
        const [dx, dy] = DIRS[f.ori];
        agent.className = "agent";
        agent.style.setProperty("--angle", `${Math.atan2(dx, -dy)}rad`);
        cell.append(agent);
      }
      cells.append(cell);
    }
  }
  els.board.replaceChildren(cells);
  const items = frames.slice(1, upto + 1).map((p, i) => {
    const li = document.createElement("li");
    li.textContent = p.action === "done" ? "done" : `${p.action}${p.moved ? "" : " (blocked)"}`;
    if (!p.moved && p.action !== "done") li.className = "blocked";
    if (i === upto - 1) li.setAttribute("aria-current", "step");
    return li;
  });
  els.log.replaceChildren(...items);
  els.count.textContent = upto === 0 ? "0" : f.action === "done" ? "—" : f.count.toFixed(2);
}

function animate(frames) {
  clearInterval(animation);
  let i = 0;
  drawRoom(frames, 0);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return drawRoom(frames, frames.length - 1);
  animation = setInterval(() => {
    i += 1;
    drawRoom(frames, i);
    if (i >= frames.length - 1) clearInterval(animation);
  }, 380);
}

function showResult(result, source) {
  lastResult = result;
  els.source.textContent = source;
  els.read.textContent = result.decoded.length ? readClauses(result.decoded) : "nothing it can act on";
  els.meant.textContent = result.intended ? readClauses(result.intended) : "not a sentence of this language";
  const status = result.intended === null ? ["neutral", "No correct answer"]
    : result.solved ? ["pass", "Solved"] : ["fail", result.decoded.length ? "Wrong" : "Did nothing"];
  els.outcome.textContent = status[1];
  els.outcome.dataset.result = status[0];
  const rows = result.tokens.map((tok, i) => {
    const tr = document.createElement("tr");
    const m = result.meanings[i];
    const cells = [String(tok), m ? `${m[0][0]} (${(m[0][1] * 100).toFixed(0)}%)` : "never heard",
      m ? `${m[1][0]} (${(m[1][1] * 100).toFixed(1)}%)` : "—"];
    for (const text of cells) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
    }
    return tr;
  });
  els.words.replaceChildren(...rows);
  els.replay.disabled = false;
  animate(result.frames);
}

async function runSentence() {
  if (busy || !sentence.length) return;
  busy = true;
  els.run.disabled = true;
  try {
    await ensureLoaded();
    drawPalette();
    const result = await ask("run", [sentence, startKey]);
    showResult(result, `Live: decoded by the trained model in your browser, from start position ${startKey}.`);
  } catch (error) {
    setStatus(`The live model could not run (${error.message}). The recorded example above still works.`);
  } finally {
    busy = false;
    drawSentence();
  }
}

function drawTeachTable(result) {
  const table = document.createElement("table");
  table.className = "data-table";
  table.innerHTML = "<caption>Four test sentences the new word was never taught in</caption><thead><tr><th scope=\"col\">Sentence</th><th scope=\"col\">Means</th><th scope=\"col\">Before teaching</th><th scope=\"col\">After teaching</th></tr></thead>";
  const body = document.createElement("tbody");
  result.before.forEach((b, i) => {
    const a = result.after[i];
    const tr = document.createElement("tr");
    const cells = [b.tokens.join(" "), readClauses(b.intended),
      b.decoded.length ? `${readClauses(b.decoded)} · ${b.solved ? "solved" : "wrong"}` : "no reading · failed",
      `${a.decoded.length ? readClauses(a.decoded) : "no reading"} · ${a.solved ? "solved" : "wrong"}`];
    cells.forEach((text, j) => {
      const td = document.createElement("td");
      td.textContent = text;
      if (j >= 2) td.dataset.result = (j === 2 ? b.solved : a.solved) ? "pass" : "fail";
      tr.append(td);
    });
    body.append(tr);
  });
  table.append(body);
  return table;
}

async function teach() {
  if (busy) return;
  busy = true;
  els.teach.disabled = true;
  els.teachStatus.textContent = "Teaching…";
  try {
    await ensureLoaded();
    const result = await ask("teach", [newFold]);
    taught = result;
    const shown = document.createElement("p");
    shown.innerHTML = `<strong>Shown two episodes:</strong> ${result.shown.map((s) => `<span class="mono">${s.tokens.join(" ")}</span> while the agent did ${readClauses(s.intended)}`).join("; ")}.`;
    const facts = document.createElement("ul");
    facts.className = "teach-facts";
    const [solved, total] = result.familiar_solved;
    for (const text of [
      `Token ${result.tok_new} now reads as ${result.new_word_meanings[0][0]} with probability ${result.new_word_meanings[0][1].toFixed(2)}.`,
      `Largest change to any old word's meanings: ${result.max_change_old_words}. To the grammar: ${result.max_change_structure}.`,
      `Familiar commands still solved: ${solved} of ${total}.`,
    ]) {
      const li = document.createElement("li");
      li.textContent = text;
      facts.append(li);
    }
    els.teachOut.replaceChildren(shown, drawTeachTable(result), facts);
    els.teachStatus.textContent = `Learned in your browser. Token ${result.tok_new} is now in the word list above: try it in your own sentence.`;
    els.forget.disabled = false;
    drawPalette();
  } catch (error) {
    els.teachStatus.textContent = `Teaching failed (${error.message}).`;
  } finally {
    busy = false;
    els.teach.disabled = false;
    drawSentence();
  }
}

async function forget() {
  await ask("reset");
  taught = null;
  els.forget.disabled = true;
  els.teachOut.replaceChildren();
  els.teachStatus.textContent = "The model is back to its saved checkpoint.";
  drawPalette();
}

function setPreset(name) {
  const tok = Object.fromEntries(vocab.map((v) => [v.gloss, v.token]));
  const presets = {
    heldout: [tok.back, tok["3"]],
    pair: [tok["turn left"], tok["1"], tok.then, tok.forward, tok["2"]],
    swap: [tok.forward, tok["2"], tok.then, tok["turn left"], tok["1"]],
    flipped: [tok["2"], tok.forward],
  };
  sentence = presets[name];
  drawSentence();
  runSentence();
}

async function init() {
  expected = await (await fetch("expected.json")).json();
  vocab = expected.vocabulary;
  drawPalette();
  drawSentence();
  const sample = expected.sentences[1];
  sentence = [...sample.tokens];
  drawSentence();
  showResult(sample, "Recorded with the same code on start position 1. Press Read and act to run the model live.");
  for (const button of [els.run, els.clear, els.start, els.teach, ...els.presets]) button.disabled = false;
  drawSentence();
  els.run.addEventListener("click", runSentence);
  els.clear.addEventListener("click", () => { sentence = []; drawSentence(); });
  els.replay.addEventListener("click", () => lastResult && animate(lastResult.frames));
  els.start.addEventListener("click", () => {
    startKey = (startKey % 20) + 1;
    els.startLabel.textContent = `Start position ${startKey}`;
    if (sentence.length) runSentence();
  });
  els.gloss.addEventListener("change", () => document.body.classList.toggle("show-gloss", els.gloss.checked));
  els.presets.forEach((b) => b.addEventListener("click", () => setPreset(b.dataset.livePreset)));
  NEW_MEANINGS.forEach((meaning, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = meaning;
    b.setAttribute("aria-pressed", String(i === 0));
    b.addEventListener("click", () => {
      newFold = i;
      els.teachChoice.querySelectorAll("button").forEach((x, j) => x.setAttribute("aria-pressed", String(j === i)));
      if (taught && taught.fold !== i) {
        sentence = sentence.filter((t) => t < 200);
        forget();
      }
      drawPalette();
      drawSentence();
    });
    els.teachChoice.append(b);
  });
  els.teach.addEventListener("click", teach);
  els.forget.addEventListener("click", forget);
}

init().catch((error) => setStatus(`Could not load the demo (${error.message}).`));
