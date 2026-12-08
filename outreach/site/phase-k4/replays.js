// Replays of startup-gate fixtures recorded on gate seed 791 (outreach/tools/build_k4_gate_replays.py).
const captions = {
  bypassOpen: [[0, "The wall has a gap at the top. The goal is 8 steps away through the gap, or 12 via the key and the locked door."],
    [1, "The planner certifies the bypass: its guaranteed value is at least as good as the best the key route could possibly do."],
    [8, "Goal in 8 steps, no pickups. That is the optimum."]],
  bypassLocked: [[0, "Same room, gap walled up. The only route is key, door, goal: 12 steps."],
    [1, "Now the key route is the best certified plan. The agent heads for the key."],
    [12, "Goal in 12 steps with one pickup, again the optimum. On a repeat run the gate also checks that it never tries the door empty-handed."]],
  bypassShort: [[0, "The same locked room, but the budget is cut to 9 steps. The key route needs 12."],
    [1, "Even the planner’s optimistic bound for reaching the goal is the failure value: no plan fits in 9 steps. The agent spends the steps on probes and the key."],
    [9, "Out of steps. This is the right answer: the test checks that the planner recognizes an impossible route instead of pretending."]],
  coupledFirst: [[0, "Two keys. Key A is right next to the agent. Key B is far away in the corner. Door 1 is locked, door 2 is closed, and the goal is past both."],
    [14, "The agent picks up key A, the obvious choice."],
    [23, "Key A opens door 1, and at the same moment door 2 becomes sealed. A side effect the agent has never seen."],
    [33, "Door 2 won’t open. The agent’s plan was built on a rule that just failed: a surprise."],
    [36, "It puts key A down and goes looking for another way."],
    [51, "It picks up key B, but there are not enough steps left. Door 2 is sealed for this episode anyway."],
    [68, "The episode is lost, but the side effect is now in the agent’s records: key A at door 1 → door 2 sealed."]],
  coupledSecond: [[0, "Same layout, fresh episode. The doors are reset."],
    [6, "One surprise was enough. The agent walks past key A and picks up key B."],
    [10, "Key B opens door 1 cleanly. Door 2 stays closed, not sealed."],
    [20, "Door 2 opens."],
    [28, "Goal in 28 steps, the optimum, with zero wrong-key pickups."]]
};
const DOOR_LABEL = { locked: "locked", closed: "closed", open: "open", sealed: "sealed" };
let data;

function same(a, b) {
  return a && b && a[0] === b[0] && a[1] === b[1];
}

function player(root) {
  const names = root.dataset.episodes.split(",");
  const labels = root.dataset.labels.split("|");
  const keyNames = root.dataset.keys ? root.dataset.keys.split(",") : [];
  let episode = names[0], position = 0, timer;
  const q = (cls) => root.querySelector("." + cls);
  const tabs = q("replay-tabs");
  tabs.replaceChildren(...names.map((name, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = labels[i];
    b.dataset.episode = name;
    b.addEventListener("click", () => { stop(); episode = name; position = 0; render(); });
    return b;
  }));
  function render() {
    const ep = data[episode];
    const last = ep.frames.length - 1;
    const f = ep.frames[position];
    const board = q("replay-board");
    board.style.setProperty("--cols", ep.walls[0].length);
    const cells = document.createDocumentFragment();
    ep.walls.forEach((row, y) => row.forEach((wall, x) => {
      const cell = document.createElement("div");
      cell.className = wall ? "cell wall" : "cell";
      const add = (cls, text) => {
        const i = document.createElement("i");
        i.className = cls;
        if (text) i.dataset.tag = text;
        cell.append(i);
        return i;
      };
      if (same(ep.goal, [x, y])) add("goal");
      ep.doorCells.forEach((d, k) => { if (same(d, [x, y])) add("door " + f.doors[k], ep.doorCells.length > 1 ? String(k + 1) : ""); });
      f.items.forEach((p, k) => { if (same(p, [x, y])) add("key key-" + k, keyNames[k] || ""); });
      if (same(f.pos, [x, y])) add("agent").style.setProperty("--angle", (f.heading * 90) + "deg");
      cells.append(cell);
    }));
    board.replaceChildren(cells);
    board.setAttribute("aria-label", labels[names.indexOf(episode)] + ", step " + position + ". Doors: " +
      f.doors.map((d, k) => (ep.doorCells.length > 1 ? "door " + (k + 1) + " " : "") + DOOR_LABEL[d]).join(", ") + ".");
    q("replay-step").textContent = "Step " + position + " of " + last + " · budget " + ep.budget;
    const carry = f.carry >= 0 ? " · carrying " + (keyNames[f.carry] ? "key " + keyNames[f.carry] : "the key") : "";
    q("replay-action").textContent = (f.action ?? "Start") + carry;
    const caption = captions[episode].filter(([s]) => s <= position).at(-1);
    q("replay-caption").textContent = caption ? caption[1] : "";
    q("replay-doors").textContent = f.doors.length > 1
      ? f.doors.map((d, k) => "Door " + (k + 1) + ": " + DOOR_LABEL[d]).join(" · ") : "Door: " + DOOR_LABEL[f.doors[0]];
    const range = q("replay-range");
    range.max = last;
    range.value = position;
    q("replay-play").textContent = timer ? "Pause" : "Play";
    for (const b of tabs.children) b.setAttribute("aria-pressed", b.dataset.episode === episode);
    root.dataset.position = position;
    root.dataset.episode = episode;
  }
  function stop() { clearInterval(timer); timer = undefined; }
  q("replay-play").addEventListener("click", () => {
    if (timer) { stop(); render(); return; }
    if (position >= data[episode].frames.length - 1) position = 0;
    timer = setInterval(() => {
      position++;
      if (position >= data[episode].frames.length - 1) stop();
      render();
    }, 260);
    render();
  });
  q("replay-back").addEventListener("click", () => { stop(); position = Math.max(0, position - 1); render(); });
  q("replay-next").addEventListener("click", () => { stop(); position = Math.min(data[episode].frames.length - 1, position + 1); render(); });
  q("replay-range").addEventListener("input", (e) => { stop(); position = Number(e.target.value); render(); });
  root.querySelectorAll("button, input").forEach((el) => { el.disabled = false; });
  render();
}

function roleReversal() {
  const r = data.roleReversal;
  // Scene from the gate: objects 0..3 = gem, box, gem, box at cells (2,2), (3,2), (5,5), (1,5); 0 and 1 are adjacent.
  const objects = [["gem", [2, 2]], ["box", [3, 2]], ["gem", [5, 5]], ["box", [1, 5]]];
  const prompts = {
    forward: ["“blue gem next to red box”", r.forward_choice, r.forward_strict],
    reversed: ["“red box next to blue gem”", r.reversed_choice, r.reversed_strict]
  };
  const buttons = [...document.querySelectorAll("[data-prompt]")];
  function show(name) {
    const [text, choice, strict] = prompts[name];
    const grid = document.getElementById("prompt-scene");
    grid.replaceChildren();
    for (let y = 1; y <= 6; y++) for (let x = 1; x <= 6; x++) {
      const cell = document.createElement("div");
      cell.className = "cell";
      const i = objects.findIndex(([, p]) => same(p, [x, y]));
      if (i >= 0) {
        const icon = document.createElement("i");
        icon.className = objects[i][0];
        cell.append(icon);
        if (i === choice) cell.classList.add("chosen");
      }
      grid.append(cell);
    }
    const [kind] = objects[choice];
    document.getElementById("prompt-note").textContent = "Instruction " + text + ": the frozen agent picks the " +
      (kind === "gem" ? "blue gem" : "red box") + " that has the other object as its neighbor (outlined)" +
      (strict ? ", strictly preferred over every other object." : ".") +
      " Same scene, same words, different order, different answer.";
    buttons.forEach((b) => b.setAttribute("aria-pressed", b.dataset.prompt === name));
  }
  buttons.forEach((b) => { b.disabled = false; b.addEventListener("click", () => show(b.dataset.prompt)); });
  show("forward");
}

try {
  const response = await fetch(new URL("./gate-replays.json", import.meta.url));
  if (!response.ok) throw new Error("download failed");
  data = await response.json();
  document.querySelectorAll(".replay").forEach(player);
  roleReversal();
} catch (error) {
  document.querySelectorAll(".replay-caption").forEach((el) => { el.textContent = "The replay could not load."; });
  console.warn("Gate replays:", error);
}
