const probability = document.getElementById("door-probability");
const label = document.getElementById("door-probability-value");
const bounds = document.getElementById("door-bounds");
const calculation = document.getElementById("plan-calculation");
const verdict = document.getElementById("plan-verdict");
const searchButtons = [...document.querySelectorAll("[data-plan-search]")];
const bypass = -8;
let expanded = false;

function valueText(value, digits = 1) {
  return value.toFixed(digits).replace("-", "−");
}

function updateExample() {
  const opens = Number(probability.value) / 100;
  const staysShut = 1 - opens;
  const lower = -4 - 2 * opens - 10 * staysShut;
  const optimisticFailureSteps = expanded ? 10 : 3;
  const upper = -4 - 2 * opens - optimisticFailureSteps * staysShut;

  label.textContent = probability.value + "%";
  bounds.textContent = "[" + valueText(lower) + ", " + valueText(upper) + "]";
  const terms = " = −4 + " + opens.toFixed(2) + " × (−2) + " + staysShut.toFixed(2) + " × ";
  calculation.textContent = "Lower" + terms + "(−10) = " + valueText(lower) +
    "\nUpper" + terms + "(−" + optimisticFailureSteps + ") = " + valueText(upper);
  searchButtons.forEach((button) => button.setAttribute("aria-pressed",
    (button.dataset.planSearch === "expanded") === expanded));

  const tolerance = 1e-9;
  if (Math.abs(lower - bypass) < tolerance && Math.abs(upper - bypass) < tolerance) {
    verdict.textContent = "The two options tie at −8.0.";
  } else if (lower >= bypass - tolerance) {
    verdict.textContent = "Trying the door is a certified choice. Its lower bound meets or beats the bypass’s value.";
  } else if (upper <= bypass + tolerance) {
    verdict.textContent = "The bypass is a certified choice. The door’s upper bound can no longer beat it.";
  } else {
    verdict.textContent = "The bypass leads on its lower bound, but the door route could still beat it. Check the failure route to narrow the bounds.";
  }
}

probability.disabled = false;
probability.addEventListener("input", updateExample);
for (const button of searchButtons) {
  button.disabled = false;
  button.addEventListener("click", () => {
    expanded = button.dataset.planSearch === "expanded";
    updateExample();
  });
}
updateExample();
