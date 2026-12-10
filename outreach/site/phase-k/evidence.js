// Bayes toy for the Phase K page: illustrative numbers, the same update form as K.4's role score.
const $ = (id) => document.getElementById(id);
const pct = (x, digits = 1) => (100 * x).toFixed(digits) + "%";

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

bayesFigure();
