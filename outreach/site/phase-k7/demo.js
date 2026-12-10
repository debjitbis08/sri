// Illustration of the World L1 and L3a grammars for two-clause instructions.
// L1:  [V1, N1, then, V2, N2]  executes clause 1, then clause 2.
// L3a: [N2, V2, after, N1, V1] executes clause 1, then clause 2 (surface order reversed, count before verb).
// Token numbers are an illustrative assignment; each seed draws its own permutation of 101..116.
const VERBS = [
  { name: 'move forward', short: 'FWD', tok: 101 },
  { name: 'move back', short: 'BWD', tok: 109 },
  { name: 'turn left', short: 'TL', tok: 107 },
  { name: 'turn right', short: 'TR', tok: 105 },
];
const COUNTS = [
  { n: 1, tok: 112 },
  { n: 2, tok: 114 },
  { n: 3, tok: 110 },
];
const THEN = { name: 'then', tok: 103 };
const AFTER = { name: 'after', tok: 116 };

const $ = (id) => document.getElementById(id);
const state = { grammar: 'l1' };

function fillSelect(sel, items, label, initial) {
  items.forEach((item, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = label(item);
    if (i === initial) o.selected = true;
    sel.append(o);
  });
  sel.addEventListener('change', render);
}

function chip(text, gloss) {
  const span = document.createElement('span');
  span.textContent = text;
  if (gloss) span.title = gloss;
  return span;
}

function render() {
  const v1 = VERBS[Number($('c1-verb').value)], n1 = COUNTS[Number($('c1-count').value)];
  const v2 = VERBS[Number($('c2-verb').value)], n2 = COUNTS[Number($('c2-count').value)];
  const l1 = state.grammar === 'l1';
  const words = l1
    ? [[v1.tok, v1.name], [n1.tok, String(n1.n)], [THEN.tok, THEN.name], [v2.tok, v2.name], [n2.tok, String(n2.n)]]
    : [[n2.tok, String(n2.n)], [v2.tok, v2.name], [AFTER.tok, AFTER.name], [n1.tok, String(n1.n)], [v1.tok, v1.name]];

  $('sentence-tokens').replaceChildren(...words.map(([t, g]) => chip(String(t), g)));
  $('sentence-gloss').textContent = words.map(([, g]) => g).join(' · ');

  const events = [];
  for (let i = 0; i < n1.n; i += 1) events.push(v1.short);
  for (let i = 0; i < n2.n; i += 1) events.push(v2.short);
  $('sentence-events').replaceChildren(...events.map((e, i) => {
    const li = document.createElement('li');
    li.textContent = e;
    li.dataset.clause = i < n1.n ? '1' : '2';
    return li;
  }));

  const bag = words.map(([t]) => t).sort((a, b) => a - b);
  $('sentence-bag').replaceChildren(...bag.map((t) => chip(String(t))));

  document.querySelectorAll('[data-grammar]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.grammar === state.grammar)));

  let note;
  if (v1 === v2 && n1 === n2) note = 'Both clauses are identical, so order cannot matter here. Pick two different clauses.';
  else if (v1 === v2) note = `Both clauses use ${v1.name}, so the actions merge into one run of ${n1.n + n2.n}. In teaching, the learner has to consider every way to split such a run between the clauses.`;
  else note = `Swap the two clauses and the bag of tokens stays the same, but the required actions change. ${l1 ? 'In L1 the verb comes first and then keeps surface order.' : 'In L3a the count comes first, and after means the clause written second runs first.'}`;
  $('order-note').textContent = note;
}

function init() {
  fillSelect($('c1-verb'), VERBS, (v) => v.name, 2);
  fillSelect($('c1-count'), COUNTS, (c) => String(c.n), 0);
  fillSelect($('c2-verb'), VERBS, (v) => v.name, 0);
  fillSelect($('c2-count'), COUNTS, (c) => String(c.n), 1);
  document.querySelectorAll('[data-grammar]').forEach((b) => b.addEventListener('click', () => { state.grammar = b.dataset.grammar; render(); }));
  render();
}

init();
