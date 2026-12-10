const roles = { key: "true key", fixed: "fixed lookalike", heavy: "heavy decoy", ball: "ball" };

function recordedMoments(episode) {
  const { interaction, attempts, expenses, grid } = episode;
  const scores = interaction.scores.map((score, index) =>
    Object.values(roles)[index] + " " + score.toFixed(3));
  const moments = [
    [0, "Start of the run", "The agent enters an unfamiliar room with a locked door and four candidate objects."],
    [interaction.step - 1, "Before the first interaction", "Recorded key-fit scores: " + scores.join(", ") + ".",
      interaction.target, "locked", "first target"],
  ];
  for (const attempt of attempts) {
    moments.push([attempt.step, "Try to pick up the " + roles[attempt.target],
      attempt.success ? "The pickup succeeds." : "The object stays put.",
      attempt.target, "locked", attempt.success ? "picked up" : "stayed put"]);
  }
  for (let step = 1; step < grid.frames.length; step += 1) {
    const heldBefore = grid.frames[step - 1].carried;
    const frame = grid.frames[step];
    if (heldBefore && frame.carried === null) {
      moments.push([step, "Put the " + roles[heldBefore] + " down",
        "The agent is empty-handed.", heldBefore, frame.door_open ? "open" : "locked", "put down"]);
    }
  }
  const transport = expenses.find(({ event }) => event === "transport");
  const toggle = expenses.find(({ event }) => event === "toggle");
  if (transport) moments.push([transport.step, "Bring the " + roles[transport.target] + " to the door",
    "The scorer counts bringing the wrong object to the door as an expensive error.",
    transport.target, "tried", "at the door"]);
  if (toggle) moments.push([toggle.step, "Try the door with the " + roles[toggle.target],
    "The wrong object fails to open the door. This also counts as an expensive error.",
    toggle.target, "tried", "tried at the door"]);
  moments.push([episode.steps, episode.solved ? "Goal reached" : "Step budget exhausted",
    episode.wrong_tries + " wrong tries, including " + expenses.length + " expensive errors.",
    episode.solved ? "key" : null, episode.solved ? "open" : "locked", "opened the door"]);
  return moments.sort(([a], [b]) => a - b);
}

const replayBack = document.querySelector("#replay-back");
const replayPlay = document.querySelector("#replay-play");
const replayNext = document.querySelector("#replay-next");
const replayPosition = document.querySelector("#replay-position");
const replayStep = document.querySelector("#replay-step");
const replayAction = document.querySelector("#replay-action");
const replayNote = document.querySelector("#replay-note");
const replayEpisode = document.querySelector("#replay-episode");
const replayLayout = document.querySelector("#replay-layout");
const replayGrid = document.querySelector("#replay-grid");
const positionNote = document.querySelector("#replay-position-note");
const replayScene = document.querySelector("#replay-scene");
const replayCandidates = [...replayScene.querySelectorAll("[data-replay-role]")];
const scoreCaption = document.querySelector("#replay-score-caption");
const replayDoor = document.querySelector("#replay-door");
const replayDoorLabel = document.querySelector("#replay-door-label");
const jumpButtons = [...document.querySelectorAll("[data-jump-episode]")];
const doorLabels = { locked: "Door locked", tried: "Door stays locked", open: "Door open" };
let moments = [];
let firstInteraction;
let grid;
let step = 0;
let playback;

function pauseWalkthrough() {
  clearInterval(playback);
  playback = undefined;
  replayPlay.textContent = "Play";
}

const itemIcons = {
  key: "object-shape key-shape gold",
  fixed: "object-shape key-shape violet",
  heavy: "object-shape key-shape mint",
  ball: "object-shape ball-shape violet",
};

function sameCell(position, x, y) {
  return position?.[0] === x && position?.[1] === y;
}

function drawGrid(frame, target) {
  const cells = document.createDocumentFragment();
  const itemEntries = Object.entries(frame.items);
  const [dx, dy] = frame.heading;
  grid.walls.forEach((row, y) => row.forEach((wall, x) => {
    const cell = document.createElement("div");
    cell.className = wall ? "cell wall" : "cell";
    const markers = [];
    if (sameCell(grid.goal, x, y)) markers.push("goal");
    if (sameCell(grid.door, x, y)) markers.push(frame.door_open ? "door open" : "door");
    const item = itemEntries.find(([, position]) => sameCell(position, x, y));
    if (item) {
      markers.push(itemIcons[item[0]]);
      if (item[0] === target) cell.classList.add("targeted");
    }
    if (sameCell(frame.position, x, y)) markers.push("agent");
    for (const marker of markers) {
      const icon = document.createElement("i");
      icon.className = marker;
      if (marker === "agent") icon.style.setProperty("--angle", Math.atan2(dx, -dy) + "rad");
      cell.append(icon);
    }
    cells.append(cell);
  }));
  replayGrid.replaceChildren(cells);
  const heading = dx > 0 ? "east" : dx < 0 ? "west" : dy > 0 ? "south" : "north";
  const held = frame.carried ? roles[frame.carried] : "nothing";
  positionNote.textContent = "Agent (" + frame.position.join(", ") + "), facing " + heading + " · Carrying " + held;
  replayGrid.setAttribute("aria-label", "Transfer grid. " + positionNote.textContent +
    (frame.door_open ? ". Door open." : ". Door locked."));
}

function showStep(nextStep) {
  step = nextStep;
  const frame = grid.frames[step];
  const moment = moments.find(([episodeStep]) => episodeStep === step);
  const [, action, note, target, doorState = frame.door_open ? "open" : "locked", event] =
    moment ?? [step, "Recorded action", ""];
  drawGrid(frame, target);
  replayStep.textContent = "Recorded step " + step + " of " + (grid.frames.length - 1);
  replayAction.textContent = action;
  replayNote.textContent = note;
  const scoresVisible = step >= firstInteraction.step - 1;
  scoreCaption.textContent = scoresVisible ? "Key-fit scores at first interaction" : "Candidate objects";
  for (const candidate of replayCandidates) {
    const active = candidate.dataset.replayRole === target;
    candidate.toggleAttribute("data-active", active);
    if (active) candidate.dataset.event = event;
    else delete candidate.dataset.event;
    candidate.querySelector(".replay-score").hidden = !scoresVisible;
  }
  replayDoor.dataset.state = doorState;
  replayDoorLabel.textContent = doorLabels[doorState];
  replayPosition.value = step;
  replayBack.disabled = step === 0;
  replayNext.disabled = step === grid.frames.length - 1;
  if (replayNext.disabled) pauseWalkthrough();
}

replayPlay.addEventListener("click", () => {
  if (playback) {
    pauseWalkthrough();
    return;
  }
  if (step === grid.frames.length - 1) showStep(0);
  replayPlay.textContent = "Pause";
  playback = setInterval(() => showStep(step + 1), 170);
});

replayBack.addEventListener("click", () => {
  pauseWalkthrough();
  showStep(moments.findLast(([episodeStep]) => episodeStep < step)[0]);
});

replayNext.addEventListener("click", () => {
  pauseWalkthrough();
  showStep(moments.find(([episodeStep]) => episodeStep > step)[0]);
});

replayPosition.addEventListener("input", () => {
  pauseWalkthrough();
  showStep(Number(replayPosition.value));
});

function selectEpisode(episode) {
  pauseWalkthrough();
  grid = episode.grid;
  replayGrid.style.setProperty("--cols", grid.walls[0].length);
  firstInteraction = episode.interaction;
  replayCandidates.forEach((candidate, index) => {
    const score = firstInteraction.scores[index];
    candidate.querySelector(".score-value").textContent = score.toFixed(3);
    const bar = candidate.querySelector(".score-track i");
    bar.style.left = Math.min(50, 50 + score * 50) + "%";
    bar.style.width = Math.abs(score) * 50 + "%";
    bar.classList.toggle("negative", score < 0);
  });
  moments = recordedMoments(episode);
  replayPosition.max = grid.frames.length - 1;
  showStep(0);
}

try {
  const response = await fetch(new URL("./replays.json", import.meta.url));
  if (!response.ok) throw new Error("Unable to load replay data");
  const { episodes } = await response.json();
  const groups = new Map();
  for (const [index, episode] of episodes.entries()) {
    if (!groups.has(episode.seed)) {
      const group = document.createElement("optgroup");
      const layouts = episodes.filter(({ seed }) => seed === episode.seed);
      const solves = layouts.filter(({ solved }) => solved).length;
      group.label = "Seed " + episode.seed + " · " + solves + "/" + layouts.length + " solved";
      groups.set(episode.seed, group);
      replayEpisode.append(group);
    }
    const label = "Seed " + episode.seed + " · Layout " + episode.layout +
      (episode.solved ? " · Solved" : " · Timeout");
    const option = new Option(label, String(index));
    option.dataset.episode = episode.seed + ":" + episode.layout;
    groups.get(episode.seed).append(option);
  }
  replayEpisode.addEventListener("change", () => selectEpisode(episodes[Number(replayEpisode.value)]));
  for (const button of jumpButtons) {
    button.addEventListener("click", () => {
      const option = replayEpisode.querySelector('[data-episode="' + button.dataset.jumpEpisode + '"]');
      if (!option) return;
      replayEpisode.value = option.value;
      selectEpisode(episodes[Number(option.value)]);
      document.querySelector("#replay").scrollIntoView({ behavior: "smooth" });
    });
  }
  replayEpisode.value = replayEpisode.querySelector('[data-episode="791:3"]').value;
  selectEpisode(episodes[Number(replayEpisode.value)]);
  replayLayout.hidden = false;
  replayScene.hidden = false;
  replayEpisode.disabled = false;
  replayPosition.disabled = false;
  replayPlay.disabled = false;
} catch (error) {
  replayStep.textContent = "Replay unavailable";
  replayNote.textContent = "The recorded events could not load. The results are available below.";
  for (const button of jumpButtons) button.disabled = true;
  console.warn(error);
}
