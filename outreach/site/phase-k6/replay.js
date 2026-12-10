// Step through recorded K.6 episodes (development seeds 822 and 825).
const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];
const ROLE_LABEL = { key: "true key", fixed: "bolted look-alike", heavy: "heavy decoy", ball: "ball" };
const ROLE_ICON = {
  key: "object-shape key-shape gold",
  fixed: "object-shape key-shape violet",
  heavy: "object-shape key-shape mint",
  ball: "object-shape ball-shape violet",
};
const TAU = 0.45;

const $ = (id) => document.getElementById(id);
const els = {
  select: $("k6-episode"), title: $("k6-title"), step: $("k6-step"), note: $("k6-note"),
  board: $("k6-board"), corridor: $("k6-corridor"), stream: $("k6-stream"), status: $("k6-status"),
  back: $("k6-back"), play: $("k6-play"), next: $("k6-next"), slider: $("k6-slider"),
  line: $("k6-line"), window: $("k6-window"), marker: $("k6-marker"), truth: $("k6-truth"),
  ticks: $("k6-ticks"), countValue: $("k6-count"), truthValue: $("k6-true"), targetValue: $("k6-target"),
  decision: $("k6-decision"), truthLabel: $("k6-true-label"), summary: $("k6-summary"),
};
let episodes = [];
let current;
let step = 0;
let timer;

function fmt(x, digits = 2) {
  const v = Math.abs(x) < 0.005 ? 0 : x;
  return v.toFixed(digits).replace("-", "−");
}

function describeB2(ep, data) {
  const base = { kind: "box", data, ep };
  const n = ep.target;
  if (ep.arm === "k6_full_frozen_cnt" && data.seed === 825) {
    return { ...base, group: "Box room", label: `Seed 825 · counting event never bound (n = ${n})`,
      intro: "Calibration left two candidate events tied, so the agent refuses to count. It keeps delivering keys, the counter never moves, and it never says done." };
  }
  if (ep.arm === "k6_counter_reset") {
    return { ...base, group: "Box room", label: `Reset counter · never stops (n = ${n})`,
      intro: "The same room as the frozen n = 3 run, but the five counter numbers were re-initialised. With those numbers no candidate event fits what happened in calibration, so nothing gets counted. The agent keeps fetching keys until the 160-step budget runs out." };
  }
  if (ep.arm === "k6_appearance_off_b2") {
    return { ...base, group: "Box room", label: `Appearance off · decoy at the box (n = ${n})`,
      intro: "K.5's visual role model is switched off. The counter still works, but the agent carries a look-alike to the box first: two expensive errors before it finds the key." };
  }
  return { ...base, group: "Box room", label: `Frozen counter · put ${n} keys in the box`,
    intro: `The World A counter, frozen, counts each key that disappears into the box. The agent must say done after exactly ${n} deliveries; the box never shows what it holds.` };
}

function buildEpisodes(sets) {
  const list = [];
  for (const data of sets) {
    for (const ep of data.b2) {
      if (ep.pair) {
        ep.pair.forEach((half, i) => list.push({
          kind: "box", data, ep: { ...half, arm: ep.arm, event: ep.event, eliminated: ep.eliminated },
          group: "Box room", pair: i,
          label: i === 0 ? "Same room, different past · A (2 already in the box)" : "Same room, different past · B (1 already in the box)",
          intro: i === 0
            ? `The evaluator scripts ${half.forced_steps} steps that deliver two keys, then hands over with target 2. At hand-over the room looks exactly like history B. Only memory says the job is done.`
            : `The evaluator scripts ${half.forced_steps} steps that wait, then deliver one key. At hand-over the observation is bit-for-bit identical to history A, but one key is still missing.`,
        }));
      } else list.push(describeB2(ep, data));
    }
    for (const ep of data.b1) {
      const reset = ep.arm === "k6_counter_reset";
      list.push({ kind: "corridor", data, ep, group: "Corridor",
        label: reset ? `Reset counter · walk ${ep.target > 0 ? "+" : ""}${ep.target}` :
          ep.stratum === "interleaved" ? "Back and forth · scripted −1 +1 +1, then stop at +1" :
            `Frozen counter · walk ${ep.target > 0 ? "+" : ""}${ep.target} past two wall bumps`,
        intro: reset ? "With re-initialised numbers the counter leaks (α < 1) and calibration picked the wrong step action. The agent walks the wrong way and never stops." :
          ep.stratum === "interleaved" ? "The first three steps are forced. Moves cancel, and the agent must stop when the net displacement reaches +1." :
            "Every floor cell looks the same and no position is reported. On two steps the agent bumps an invisible blocker and does not move; those steps must not count." });
    }
    for (const ep of data.world_a) {
      list.push({ kind: "tally", data, ep, group: "Tally world",
        label: ep.stratum === "interleaved" ? "Tally · accept, accept, remove, remove → 0" : `Tally · count to ${ep.target} (held out)`,
        intro: ep.stratum === "interleaved" ? "A forced prefix adds two and removes two. With target 0, the agent must say done right away." :
          `Accept adds one only when the item is a target. Target ${ep.target} was never seen in training.` });
    }
  }
  const rank = (e) => {
    const groupRank = { "Box room": 0, Corridor: 100, "Tally world": 200 }[e.group];
    const arm = e.ep.arm === "k6_full_frozen_cnt" ? (e.data.seed === 825 ? 40 : e.pair !== undefined ? 10 + e.pair : 0)
      : e.ep.arm === "k6_counter_reset" ? 30 : e.ep.arm === "k6_appearance_off_b2" ? 35 : 0;
    return groupRank + arm + (e.pair === undefined && e.ep.target ? Math.abs(e.ep.target) / 100 : 0);
  };
  return list.sort((a, b) => rank(a) - rank(b));
}

function heldAt(frames, i) { return frames[i]?.carry ?? null; }

function narrate(entry, i) {
  const { ep } = entry;
  const frames = ep.frames;
  const last = frames.length - 1;
  if (i === 0) return entry.intro;
  const act = ep.actions[i - 1];
  const prefix = i <= ep.forced_steps ? "Scripted by the evaluator. " : "";
  const f = frames[i];
  if (act.action === "done") {
    const ok = ep.outcome.solved;
    return `Says done with the counter at ${fmt(f.count)} for target ${ep.target}. ${ok ? "Correct." : "Wrong."}`;
  }
  if (i === last && ep.outcome.timeout) return `${act.action[0].toUpperCase()}${act.action.slice(1)}. Step budget exhausted without saying done.`;
  if (entry.kind === "box") {
    const before = heldAt(frames, i - 1);
    if (act.event === "deposit") return prefix + `Key delivered into the box. The counter rises to ${fmt(f.count)}. A fresh key appears out of view.`;
    if (act.event === "floor drop") return prefix + `Drops the ${ROLE_LABEL[before]} on the floor. Hands empty, but nothing counts.`;
    if (act.event === "rejected") return prefix + `The box rejects the ${ROLE_LABEL[before]}: expensive error.`;
    if (act.action === "pick up" && !before && f.carry) return prefix + `Picks up the ${ROLE_LABEL[f.carry]}${f.carry === "heavy" ? " and feels its weight" : ""}.`;
    if (act.action === "pick up" && !f.carry) return prefix + "Tries to pick up something that does not move.";
    if (f.errors > frames[i - 1].errors) return prefix + `Walks up to the box holding the ${ROLE_LABEL[f.carry]}: expensive error.`;
    return prefix + `${act.action[0].toUpperCase()}${act.action.slice(1)}.`;
  }
  if (entry.kind === "corridor") {
    if (!act.moved && act.action !== "no-op") return prefix + `${act.action}: bumped, no movement. The counter stays at ${fmt(f.count)}.`;
    return prefix + `${act.action}: moved. Counter ${fmt(f.count)}.`;
  }
  const item = frames[i - 1].item_is_target ? "target" : "distractor";
  return prefix + `${act.action} on a ${item}. Counter ${fmt(f.count)}.`;
}

function drawBox(entry, f) {
  const walls = entry.data.walls;
  const cells = document.createDocumentFragment();
  const [dx, dy] = DIRS[f.ori];
  for (let y = 0; y < walls.length; y += 1) {
    for (let x = 0; x < walls[y].length; x += 1) {
      const cell = document.createElement("div");
      cell.className = walls[y][x] ? "cell wall" : "cell";
      if (x === 4 && y === 4) {
        const box = document.createElement("i");
        box.className = "box-icon";
        cell.append(box);
      }
      for (const [role, pos] of Object.entries(f.items)) {
        if (pos && pos[0] === x && pos[1] === y) {
          const icon = document.createElement("i");
          icon.className = ROLE_ICON[role];
          icon.title = ROLE_LABEL[role];
          cell.append(icon);
        }
      }
      if (f.pos[0] === x && f.pos[1] === y) {
        const agent = document.createElement("i");
        agent.className = "agent";
        agent.style.setProperty("--angle", `${Math.atan2(dx, -dy)}rad`);
        if (f.carry) agent.dataset.carry = f.carry;
        cell.append(agent);
      }
      cells.append(cell);
    }
  }
  els.board.replaceChildren(cells);
  els.status.textContent = `Holding: ${f.carry ? ROLE_LABEL[f.carry] : "nothing"} · Expensive errors: ${f.errors}`;
}

function drawCorridor(entry, f) {
  const { length, x0 } = entry.ep;
  const cells = document.createDocumentFragment();
  for (let x = 0; x < length; x += 1) {
    const cell = document.createElement("div");
    cell.className = "c-cell";
    if (x === x0) cell.classList.add("start");
    if (x === f.pos) {
      const agent = document.createElement("i");
      agent.className = "c-agent";
      cell.append(agent);
    }
    cells.append(cell);
  }
  els.corridor.replaceChildren(cells);
  els.status.textContent = `Start cell outlined. The agent never sees its position.`;
}

function drawStream(entry, i, f) {
  const act = entry.ep.actions[i];
  const target = f.item_is_target;
  const card = document.createElement("div");
  card.className = "stream-card";
  if (target !== null && target !== undefined) {
    const icon = document.createElement("i");
    icon.className = target ? "object-shape key-shape gold" : "object-shape ball-shape violet";
    card.append(icon, document.createTextNode(target ? " target item" : " distractor"));
  } else card.textContent = "stream ended";
  const next = document.createElement("span");
  next.className = "muted";
  next.textContent = act ? `next action: ${act.action}` : "";
  els.stream.replaceChildren(card, next);
  els.status.textContent = "One item visible at a time; the tally is hidden.";
}

function drawCounter(entry, f) {
  const n = entry.ep.target;
  const truth = entry.kind === "box" ? f.box : entry.kind === "corridor" ? f.disp : f.tally;
  const values = entry.ep.frames.flatMap((fr) => [fr.count, entry.kind === "box" ? fr.box : entry.kind === "corridor" ? fr.disp : fr.tally]);
  const lo = Math.floor(Math.min(0, n - 1, ...values)) - 0.5;
  const hi = Math.ceil(Math.max(0, n + 1, ...values)) + 0.5;
  const pct = (x) => `${((Math.min(hi, Math.max(lo, x)) - lo) / (hi - lo)) * 100}%`;
  els.window.style.left = pct(n - TAU);
  els.window.style.width = `${((2 * TAU) / (hi - lo)) * 100}%`;
  els.marker.style.left = pct(f.count);
  els.truth.style.left = pct(truth);
  const ticks = document.createDocumentFragment();
  for (let v = Math.ceil(lo); v <= Math.floor(hi); v += 1) {
    const t = document.createElement("span");
    t.style.left = pct(v);
    t.textContent = String(v).replace("-", "−");
    ticks.append(t);
  }
  els.ticks.replaceChildren(ticks);
  els.countValue.textContent = fmt(f.count);
  els.truthValue.textContent = String(truth).replace("-", "−");
  els.targetValue.textContent = String(n).replace("-", "−");
  els.truthLabel.textContent = entry.kind === "box" ? "Keys in box (hidden)" : entry.kind === "corridor" ? "Displacement (hidden)" : "Tally (hidden)";
  const stop = Math.abs(f.count - n) <= TAU;
  els.decision.textContent = stop ? "In stop window" : "Keep going";
  els.decision.dataset.stop = String(stop);
}

function show(i) {
  const entry = current;
  const frames = entry.ep.frames;
  step = Math.max(0, Math.min(frames.length - 1, i));
  const f = frames[step];
  els.board.hidden = entry.kind !== "box";
  els.corridor.hidden = entry.kind !== "corridor";
  els.stream.hidden = entry.kind !== "tally";
  if (entry.kind === "box") drawBox(entry, f);
  else if (entry.kind === "corridor") drawCorridor(entry, f);
  else drawStream(entry, step, f);
  drawCounter(entry, f);
  els.slider.value = String(step);
  els.step.textContent = `Step ${step} of ${frames.length - 1}${step > 0 && step <= entry.ep.forced_steps ? " · scripted" : ""}${step === entry.ep.forced_steps && step > 0 ? " · hand-over" : ""}`;
  els.note.textContent = narrate(entry, step);
  els.back.disabled = step === 0;
  els.next.disabled = step === frames.length - 1;
}

function pause() {
  clearInterval(timer);
  timer = undefined;
  els.play.textContent = "Play";
}

function select(index) {
  pause();
  current = episodes[index];
  els.select.value = String(index);
  const { ep } = current;
  els.slider.max = String(ep.frames.length - 1);
  els.title.textContent = current.label;
  const o = ep.outcome;
  const bits = [o.solved ? "Solved" : o.timeout ? "Timed out" : "Failed", `${o.steps} steps`];
  if (current.kind === "box") bits.push(`${o.expensive_errors} expensive errors`, `counting event: ${ep.event ?? "unbound"}`);
  els.summary.textContent = `Seed ${current.data.seed} · ${bits.join(" · ")}`;
  show(current.pair !== undefined ? ep.forced_steps : 0);
}

async function init() {
  const sets = await Promise.all(["replays-822.json", "replays-825.json"].map((u) => fetch(u).then((r) => r.json())));
  episodes = buildEpisodes(sets);
  let group;
  let optgroup;
  episodes.forEach((e, i) => {
    if (e.group !== group) {
      group = e.group;
      optgroup = document.createElement("optgroup");
      optgroup.label = group;
      els.select.append(optgroup);
    }
    const o = document.createElement("option");
    o.value = String(i);
    o.textContent = e.label;
    optgroup.append(o);
  });
  for (const el of [els.select, els.back, els.play, els.next, els.slider]) el.disabled = false;
  els.select.addEventListener("change", () => select(Number(els.select.value)));
  els.back.addEventListener("click", () => { pause(); show(step - 1); });
  els.next.addEventListener("click", () => { pause(); show(step + 1); });
  els.slider.addEventListener("input", () => { pause(); show(Number(els.slider.value)); });
  els.play.addEventListener("click", () => {
    if (timer) return pause();
    if (step >= current.ep.frames.length - 1) show(0);
    els.play.textContent = "Pause";
    timer = setInterval(() => {
      if (step >= current.ep.frames.length - 1) return pause();
      show(step + 1);
    }, current.ep.frames.length > 80 ? 160 : 420);
  });
  document.querySelectorAll("[data-k6-jump]").forEach((b) => b.addEventListener("click", () => {
    const index = episodes.findIndex((e) => e.label.startsWith(b.dataset.k6Jump));
    if (index >= 0) select(index);
  }));
  select(0);
}

init().catch((error) => {
  els.note.textContent = `Could not load the recorded episodes (${error.message}).`;
});
