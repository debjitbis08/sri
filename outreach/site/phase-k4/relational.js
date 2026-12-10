// Replay of one no-grid R2a world on development seed 803 (outreach/tools/build_k4_relational_replay.py).
const $ = (id) => document.getElementById(id);
const NAMES = { reagent: "Reagent", decoy: "Decoy A", decoy2: "Decoy B", sw_true: "True switch",
  sw_inert: "Inert switch A", sw_inert2: "Inert switch B", vessel: "Vessel" };
const VISIT_NOTES = [
  "First visit. ",
  "Second visit, same world. ",
  "Third visit. "
];
let data, visit = 0, position = 0, timer;

function consequence(ep, i) {
  const f = ep.frames[i], prev = ep.frames[i - 1];
  if (!prev) return VISIT_NOTES[visit] + "Nothing has happened yet. The minimum is " + ep.optimal + " steps: take the reagent, flip the true switch, process.";
  const name = NAMES[f.target];
  if (f.action === "Take") {
    if (prev.carry) return "Its hands already hold the " + NAMES[prev.carry].toLowerCase() + ", so nothing happens.";
    return "It takes the " + name.toLowerCase() + ".";
  }
  if (f.action === "Activate") {
    if (f.target === "sw_true") return "The true switch is on. The agent cannot see this.";
    return "Nothing happens. This switch is inert.";
  }
  if (f.action === "Process the vessel") {
    if (f.vessel === "processed") return "The vessel is processed. Goal reached in " + i + " steps.";
    if (f.carry !== "reagent") return "The vessel stays closed: the agent is not carrying the reagent.";
    return "The vessel stays closed: the true switch has not been flipped yet.";
  }
  if (f.action === "Put down") return prev.carry ? "It puts the " + NAMES[prev.carry].toLowerCase() + " down." : "Its hands were empty.";
  if (f.action.startsWith("Step")) return "It moves to another position on the ring. Position does not matter here.";
  return "Nothing changes.";
}

function render() {
  const ep = data.episodes[visit];
  const f = ep.frames[position];
  const last = ep.frames.length - 1;
  const roles = [...ep.items, ...ep.switches, "vessel"];
  $("rel-objects").replaceChildren(...roles.map((role) => {
    const card = document.createElement("div");
    card.className = "rel-card" + (f.target === role ? " targeted" : "") + (f.carry === role ? " carried" : "") +
      (role.startsWith("sw") ? " switch" : role === "vessel" ? " vessel" : " item");
    const title = document.createElement("strong");
    title.textContent = NAMES[role];
    const tag = document.createElement("span");
    tag.className = "muted";
    const bits = [];
    if (ep.familiar.includes(role)) bits.push("familiar kind code");
    if (f.carry === role) bits.push("carried");
    if (role === "vessel") bits.push(f.vessel);
    if (role === "sw_true") bits.push(f.flag ? "flipped (hidden)" : "not flipped (hidden)");
    tag.textContent = bits.join(" · ");
    card.append(title, tag);
    return card;
  }));
  $("rel-objects").setAttribute("aria-label", "Visit " + (visit + 1) + ", step " + position + ". Carrying " +
    (f.carry ? NAMES[f.carry].toLowerCase() : "nothing") + ". Vessel " + f.vessel + ".");
  $("rel-state").textContent = "Step " + position + " of " + last + " · budget " + ep.budget + " · " +
    (f.action ? f.action + (f.target ? " " + NAMES[f.target].toLowerCase() : "") : "Start");
  $("rel-caption").textContent = consequence(ep, position) +
    (position === last && !ep.solved ? " Out of steps: this visit failed." : "");
  const range = $("rel-range");
  range.max = last;
  range.value = position;
  $("rel-back").disabled = position === 0;
  $("rel-next").disabled = position === last;
  $("rel-play").textContent = timer ? "Pause" : "Play";
  for (const b of document.querySelectorAll("#rel-replay .replay-tabs button")) {
    b.setAttribute("aria-pressed", Number(b.dataset.visit) === visit);
  }
  $("rel-replay").dataset.visit = visit;
  $("rel-replay").dataset.position = position;
}

function stop() { clearInterval(timer); timer = undefined; }

try {
  const response = await fetch(new URL("./relational-replay.json", import.meta.url));
  if (!response.ok) throw new Error("download failed");
  data = await response.json();
  const tabs = document.querySelector("#rel-replay .replay-tabs");
  tabs.replaceChildren(...data.episodes.map((ep, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.visit = i;
    b.textContent = "Visit " + (i + 1) + (ep.solved ? " · solved in " + ep.steps : " · failed");
    b.addEventListener("click", () => { stop(); visit = i; position = 0; render(); });
    return b;
  }));
  $("rel-play").addEventListener("click", () => {
    if (timer) { stop(); render(); return; }
    if (position >= data.episodes[visit].frames.length - 1) position = 0;
    timer = setInterval(() => {
      position++;
      if (position >= data.episodes[visit].frames.length - 1) stop();
      render();
    }, 700);
    render();
  });
  $("rel-back").addEventListener("click", () => { stop(); position = Math.max(0, position - 1); render(); });
  $("rel-next").addEventListener("click", () => { stop(); position = Math.min(data.episodes[visit].frames.length - 1, position + 1); render(); });
  $("rel-range").addEventListener("input", (e) => { stop(); position = Number(e.target.value); render(); });
  for (const id of ["rel-play", "rel-range"]) $(id).disabled = false;
  render();
} catch (error) {
  $("rel-caption").textContent = "The replay could not load.";
  console.warn("Relational replay:", error);
}
