# Research explainers

`site/` is the static GitHub Pages root. Put each phase in its own directory there and link it from `site/index.html`. Keep export and verification tools in `tools/`. Scientific contracts, results, and diagnoses live in the repository's `docs/`.

Preview the site from the repository root with `python3 -m http.server 8765 --directory outreach/site`. Open `http://127.0.0.1:8765/`, or navigate directly to `/phase-k/`, `/phase-k4/`, `/phase-k5/`, `/phase-k6/`, or `/phase-k7/`.

The Phase K overview describes the shared worlds, architecture, and research program. K.4 documents its development results. K.5 explains the visual prototype, load/fixation evidence, and curiosity mechanisms, replays all 20 recorded closure runs, and presents the [closure results](../docs/phase-k5-closure.md). K.6 explains the transferable counter and event grounding and summarises the [closure results](../docs/phase-k6-closure.md). Its interactive counter runs in the page on the World A parameters recorded in `runs/phase_k6/smoke-826.json`, and it replays recorded episodes from development seeds 822 and 825 (see below). K.7 explains the language worlds, teaching channel and controls and summarises the [closure results](../docs/phase-k7-closure.md). Its live demo runs the trained seed 833 model in the browser (see below); its sentence builder illustrates the L1 and L3a word orders with an illustrative token assignment.

The K.5 replay export uses the saved `closure_v2` receipts in the K.5 experiment checkout. It covers all four active outcome-ranked layouts on each of the five seeds. It applies the recorded actions to the original simulator, verifies pickup events, expensive errors, episode length, and solve status against the receipts, and exports the world positions at every step. The exporter never calls the agent. Time grows linearly with the number of recorded actions for these fixed worlds, and storage grows linearly with the frame count.

```sh
python3 runs/k5-perception/experiments/k5_cost_ledger.py --label outreach-replay-export -- \
    env -C "$PWD" .venv/bin/python -m outreach.tools.build_k5_replays \
    runs/k5-perception/runs/phase_k5/closure_v2 outreach/site/phase-k5/replays.json
```

## Phase K.6

`replays-822.json` and `replays-825.json` hold recorded episodes from development seeds 822 and 825, which are never smoke or confirmation seeds. The exporter repeats the evaluator's preparation for one seed: World A training, the shared checkpoint, and per-arm B1/B2 calibration. It then runs the chosen episodes through the evaluator's own episode functions. A wrapper around the evaluator's `execute` records the simulator state and the agent's counter value β·c before every step. Core and evaluator code are unchanged. The exporter stops if the World A counter, the calibrated event, or any episode's outcome (solved, steps, done, expensive errors, wrong tries, decoy deliveries) differs from `runs/phase_k6/dev-<seed>.json`. Wall time is about 93 s for 822 and 31 s for 825, recorded in the K.6 ledger.

```bash
python3 -m experiments.k6_cost_ledger --label outreach-k6-replays-822 --seed 822 -- \
    .venv/bin/python -m outreach.tools.build_k6_replays 822 outreach/site/phase-k6/replays-822.json
python3 -m experiments.k6_cost_ledger --label outreach-k6-replays-825 --seed 825 -- \
    .venv/bin/python -m outreach.tools.build_k6_replays 825 outreach/site/phase-k6/replays-825.json
```

## Phase K.7

The live demo runs the unchanged K.7 core, the K.6 counter it imports, and World L1 in a Pyodide worker, through `outreach/tools/k7_language_demo.py`. `build_k7_demo.py` writes three files:

- `checkpoint-833.k701`: the seed 833 T1-trajectory checkpoint. Its SHA-256 must equal the one in `runs/phase_k7/dev-833.json`.
- `runtime.zip`: the source files the worker imports.
- `expected.json`: driver outputs for the vocabulary, five sentences and the four fast-mapping folds.

Before writing them, it checks the driver against the receipt: the L1 evaluation, the L3b fold construction, and each fold's before/after counts, drift and retention. Wall time is about 3 s, recorded in the K.7 ledger.

The import chain from `experiments/phase_k5_worlds.py` reaches `experiments/phase_kdyna_gates.py`, which needs desktop-only packages. World L1 never calls the one function it takes from there, so the worker registers a stub module that raises if that function is called. Teaching a new word repeats the gate's L3b update (two scaffolded episodes, structure and old words frozen, five EM iterations) inside the driver, because the evaluator module cannot load in the browser.

```bash
python3 -m experiments.k7_cost_ledger --label outreach-k7-demo --seed 833 -- \
    .venv/bin/python -m outreach.tools.build_k7_demo
```

The browser check loads both pages, steps through the K.6 replays, and runs the K.7 live worker. It requires the worker's results for every entry in `expected.json` to match exactly. It downloads Pyodide from jsDelivr. Snap-packaged Chromium needs the check's profile in a visible home folder, which the script uses.

```bash
python3 -m experiments.k7_cost_ledger --label outreach-k6-k7-browser --seed 833 -- \
    node outreach/tools/check_k6_k7_pages.mjs /path/to/chromium
```

## Phase K.4

The page ships a recorded trace, a gzip-compressed PI07 checkpoint, and a ZIP of the existing K.4 Python source, world modules, and presentation adapter. The checkpoint starts before the familiar-room, lookalike-room, and return-visit sequence. The adapter runs these three episodes and reads display data from the agent and world, including the actual observation rows before and after movement, pickup, and unlocking. It leaves the benchmark and model source intact.

Regenerate these presentation assets with the project environment and existing K.4 ledger.

```sh
python3 -m experiments.k4_cost_ledger --label analogy-page-build --seeds 791,801 -- \
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m outreach.tools.build_k4_analogy_page
```

The exporter checks the solve outcomes and familiar-room step counts against the original gate. It also writes `replay-801.json`, the same three rooms prepared from development seed 801, the seed used while tuning. The page shows it as a recorded run only. On development seeds 802–804 the G-K4-1 fixture does not pass, also on the later code 0cfe94c: the lookalike room runs out of steps on 803 and 804, and the core raises an `IndexError` in `softmax_ce` on 802. `experiments/k4_g1_seed_probe.py` and `experiments/k4_g1_seed_outcomes.py` reproduce this. The page also offers `replay-802.json`, `replay-803.json` and `replay-804.json`, recorded runs of the same three rooms on those seeds, written by the `--dev-seeds` mode below. In that mode an exception in an episode's end-of-episode update is recorded in the trace (`crash`) instead of raised, and the later episodes are not run; on 802 this happens after the lookalike room. Without an exception the recording equals the normal exporter's. These files were made with the page's original Step (a) code (`9bbc6a1`, run from a checkout of `58cb675`), like the 791 and 801 recordings.

```sh
python3 -m experiments.k4_cost_ledger --label outreach-dev-seed-replays --seeds 802,803,804 -- \
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m outreach.tools.build_k4_analogy_page --dev-seeds
```

Export work is linear in the recorded episode length plus the underlying agent computation. Trace size grows with the step count and the map size. Generation time is recorded in the K.4 ledger, separately from the deterministic trace. The scientific report remains the source for the development-stream results and compute measurements.

`hash-buckets.json` feeds the page's feature-hashing figure. It holds the attribute codes of the familiar key and ball and of the three lookalike-room candidates, with the two signed buckets K.4's own hash assigns to each. The script builds the rooms as the adapter does, without creating an agent or reading model state. Its work is linear in the number of attribute pairs.

```sh
python3 -m experiments.k4_cost_ledger --label outreach-hash-buckets --seeds 791 -- \
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m outreach.tools.k4_hash_buckets
```

`gate-replays.json` holds recorded runs of the G-K4-2 bypass fixtures and the G-K4-3 coupled door, plus the G-K4-3 role-reversal choices. The script rebuilds the gate fixtures on seed 791 in the gate's own order, records world-side frames, and asserts the gate's pass conditions on the recorded runs. A wall time of about 27 s is recorded in the K.4 ledger.

```sh
python3 -m experiments.k4_cost_ledger --label outreach-gate-replays --seeds 791 -- \
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m outreach.tools.build_k4_gate_replays
```

`relational-replay.json` holds the three episodes of one no-grid R2a world from the full arm on development seed 803. The script reruns that arm's main stream through R1c and the earlier R2a episodes, records the three episodes with world-side telemetry, and asserts their outcomes and step counts against `runs/phase_k4_dev/step-a-803.json.gz`. A wall time of about 93 s is recorded in the K.4 ledger.

```sh
python3 -m experiments.k4_cost_ledger --label outreach-relational-replay --seeds 803 -- \
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m outreach.tools.build_k4_relational_replay
```

Result counts on the page are for seeds 802–804 rerun at commit `e18e6df` (`docs/phase-k4-onecell-dev-comparison.md`; receipts in `runs/phase_k4_dev/onecell-e18e6df/`). Every count is printed by:

```sh
python3 -m experiments.k4_cost_ledger --label outreach-numbers -- \
    .venv/bin/python -m experiments.k4_outreach_numbers onecell-e18e6df
```

With no argument the script reads the original Step (a) receipts (`9bbc6a1`) and reproduces the counts the page carried before. The replays and live mode still use the original Step (a) code.

Live mode downloads the pinned Pyodide runtime and its NumPy and SciPy packages from jsDelivr, then runs the same adapter in a browser worker. It compares the raw action sequence, episode length, and outcome against the recorded run and reports differences. Replay works without downloading Pyodide.

Run the browser check with Node.js 22 or newer and a local Chromium executable. It checks the K.4 replays, the Phase K page (architecture and the shared-core maths figures), and the K.5 illustration. Set `K4_BROWSER_REPLAY_ONLY=1` to skip the Pyodide live run.

```sh
python3 -m experiments.k4_cost_ledger --label analogy-page-browser-live --seeds 791 -- \
    node outreach/tools/check_k4_page.mjs /path/to/chromium
```

## Publish

Set **Settings → Pages → Source** to **GitHub Actions** and run **Publish research explainers** when the public content is ready. The workflow uploads only `outreach/site/`. The Phase K pages use `/sri/phase-k/`, `/sri/phase-k4/`, `/sri/phase-k5/`, `/sri/phase-k6/`, and `/sri/phase-k7/` on the project's GitHub Pages domain.
