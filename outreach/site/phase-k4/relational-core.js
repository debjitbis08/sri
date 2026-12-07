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
  for (const button of buttons) button.setAttribute("aria-pressed", button.dataset.relationPair === name);
}

for (const button of buttons) {
  button.disabled = false;
  button.addEventListener("click", () => render(button.dataset.relationPair));
}
