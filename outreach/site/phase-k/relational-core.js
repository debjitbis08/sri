const matrix = [[0, 2], [-1, 0]];
const key = { label: "Carried key", vector: [1, 0] };
const ball = { label: "Carried ball", vector: [-1, 0] };
const door = { label: "Target door", vector: [0, 1] };
const pairs = {
  key: [key, door, "The key and door get a high compatibility score in this example."],
  ball: [ball, door, "The matrix and door stay the same. Changing the carried object changes the score."],
  reversed: [{ ...door, label: "Door first" }, { ...key, label: "Key second" },
    "Swapping the order gives a different score. The left and right inputs play different roles in the calculation."]
};

const buttons = [...document.querySelectorAll("[data-relation-pair]")];
const number = (value) => String(value).replace("-", "−");
const vectorText = (values) => "[" + values.map(number).join(", ") + "]";
const show = (id, text) => { document.getElementById(id).textContent = text; };

function dot(left, right) {
  return left.reduce((sum, value, i) => sum + value * right[i], 0);
}

const NS = "http://www.w3.org/2000/svg";
const node = (tag, attrs, text) => {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text) el.textContent = text;
  return el;
};
const sx = (v) => 120 + 48 * v;
const sy = (v) => 120 - 48 * v;

function arrow(vector, cls, label, dx = 6, dy = -6, anchor) {
  const [x, y] = [sx(vector[0]), sy(vector[1])];
  const angle = Math.atan2(y - 120, x - 120);
  const head = [[x, y], [x - 9 * Math.cos(angle - .4), y - 9 * Math.sin(angle - .4)],
    [x - 9 * Math.cos(angle + .4), y - 9 * Math.sin(angle + .4)]];
  return [node("line", { x1: 120, y1: 120, x2: x, y2: y, class: "pv " + cls }),
    node("polygon", { points: head.map((p) => p.join(",")).join(" "), class: "ph " + cls }),
    node("text", { x: x + dx, y: y + dy, class: "pl " + cls, "text-anchor": anchor ?? (x < 120 || x > 170 ? "end" : "start") }, label)];
}

function plot(left, right, transformed) {
  const parts = [];
  for (let v = -2; v <= 2; v++) {
    parts.push(node("line", { x1: sx(v), x2: sx(v), y1: 12, y2: 228, class: v ? "pg" : "pa" }));
    parts.push(node("line", { y1: sy(v), y2: sy(v), x1: 12, x2: 228, class: v ? "pg" : "pa" }));
  }
  parts.push(...arrow(right.vector, "right", right.label, 6, 14));
  parts.push(...arrow(transformed, "moved", "M × right", 0, 18));
  parts.push(...arrow(left.vector, "left", left.label, 0, left.vector[1] < 0 ? 18 : -10, "middle"));
  document.getElementById("pair-plot").replaceChildren(...parts);
}

function render(name) {
  const [left, right, explanation] = pairs[name];
  const transformed = matrix.map((row) => dot(row, right.vector));
  const score = dot(left.vector, transformed);
  const chance = Math.round(100 / (1 + Math.exp(-score)));
  const terms = left.vector.map((value, i) => number(value) + " × " + number(transformed[i]));
  show("pair-left-label", left.label);
  show("pair-left-vector", vectorText(left.vector));
  show("pair-right-label", right.label);
  show("pair-right-vector", vectorText(right.vector));
  show("pair-transform", "M × " + vectorText(right.vector) + " = " + vectorText(transformed));
  show("pair-dot", terms.join(" + ") + " = " + number(score));
  const exponent = score < 0 ? number(-score) : "−" + number(score);
  show("pair-sigmoid", "1 / (1 + exp(" + exponent + ")) ≈ " + chance + "%");
  show("pair-explanation", explanation);
  plot(left, right, transformed);
  for (const button of buttons) button.setAttribute("aria-pressed", button.dataset.relationPair === name);
}

for (const button of buttons) {
  button.disabled = false;
  button.addEventListener("click", () => render(button.dataset.relationPair));
}
render("key");
