// Interactive illustration of the K.6 counter recurrence and stop rule:
//   c_{t+1} = alpha * c_t + u[event],  stop iff |beta * c_t - n| <= TAU.
const TAU = 0.45;
const PARAMS = {
  // World A result recorded in runs/phase_k6/smoke-826.json (training.counter_params).
  learned: { alpha: 1.0000921877545308, u: [0.9068882889970993, -0.9069717990585806, 7.459960938462592e-19], beta: 1.1025666712584419 },
  // Illustrative values inside the agent design's initialisation ranges; not a recorded run.
  untrained: { alpha: 0.6, u: [0.5, -0.4, 0.05], beta: 0.65 },
};
const SYMBOL = ['+1', '−1', '0'];
const STEP = [1, -1, 0];

const $ = (id) => document.getElementById(id);
const state = { key: 'learned', events: [], target: 3 };

function run() {
  const p = PARAMS[state.key];
  let c = 0;
  for (const e of state.events) c = p.alpha * c + p.u[e];
  return { c, decoded: p.beta * c, truth: state.events.reduce((s, e) => s + STEP[e], 0) };
}

function fmt(x, d = 3) {
  if (Math.abs(x) < 1e-12) return '0';
  return x.toFixed(d).replace('-', '−');
}

function render() {
  const p = PARAMS[state.key];
  const cells = $('param-row').children;
  [p.alpha, ...p.u, p.beta].forEach((v, i) => { cells[i].textContent = fmt(v, 4); });
  document.querySelectorAll('[data-params]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.params === state.key)));

  const { decoded, truth } = run();
  const n = state.target;
  const stop = Math.abs(decoded - n) <= TAU;
  const events = state.events;
  let trace = 'none';
  if (events.length) {
    const shown = events.length > 24 ? ['…', ...events.slice(-24).map((e) => SYMBOL[e])] : events.map((e) => SYMBOL[e]);
    trace = `${shown.join(' ')}  (${events.length} steps)`;
  }
  $('counter-trace').textContent = trace;
  $('counter-true').textContent = fmt(truth, 0);
  $('counter-decoded').textContent = fmt(decoded);
  const decision = $('counter-decision');
  decision.textContent = stop ? 'Say done' : 'Keep going';
  decision.dataset.stop = String(stop);

  // Number line from n-4 to n+4; the stop window is n ± TAU.
  const lo = n - 4, span = 8;
  const pct = (x) => Math.max(0, Math.min(100, ((x - lo) / span) * 100));
  const win = $('stop-window');
  win.style.left = `${pct(n - TAU)}%`;
  win.style.width = `${pct(n + TAU) - pct(n - TAU)}%`;
  $('stop-marker').style.left = `${pct(decoded)}%`;

  const correct = stop === (truth === n);
  let note;
  if (!events.length) note = `The counter starts at zero. Feed events and watch whether it says done exactly when the true count reaches ${fmt(n, 0)}.`;
  else if (correct) note = stop ? 'Correct: the true count equals the target.' : `Correct: the true count is ${fmt(truth, 0)}, not ${fmt(n, 0)}.`;
  else note = stop
    ? `Wrong: the counter would stop at a true count of ${fmt(truth, 0)}.`
    : `Wrong: the true count has reached ${fmt(n, 0)} but the decoded value is outside the stop window.`;
  if (state.key === 'untrained' && events.length) note += ' With α below 1 the count leaks away over time, and β·u₊ is far from 1.';
  $('counter-note').textContent = note;
}

function init() {
  const select = $('counter-target');
  for (let n = -8; n <= 8; n += 1) {
    const o = document.createElement('option');
    o.value = String(n);
    o.textContent = fmt(n, 0);
    if (n === state.target) o.selected = true;
    select.append(o);
  }
  select.addEventListener('change', () => { state.target = Number(select.value); render(); });
  document.querySelectorAll('[data-params]').forEach((b) => b.addEventListener('click', () => { state.key = b.dataset.params; render(); }));
  document.querySelectorAll('[data-event]').forEach((b) => b.addEventListener('click', () => { state.events.push(Number(b.dataset.event)); render(); }));
  $('counter-delay').addEventListener('click', () => { for (let i = 0; i < 20; i += 1) state.events.push(2); render(); });
  $('counter-reset').addEventListener('click', () => { state.events = []; render(); });
  render();
}

init();
