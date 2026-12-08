# Research explainers

`site/` is the static GitHub Pages root. Put each phase in its own directory there and link it from `site/index.html`. Keep export and verification tools in `tools/`. Scientific contracts, results, and diagnoses live in the repository's `docs/`.

Preview the site from the repository root with `python3 -m http.server 8765 --directory outreach/site`. Open `http://127.0.0.1:8765/phase-k4/`.

## Phase K.4

The page ships a recorded trace, a gzip-compressed PI07 checkpoint, and a ZIP of the existing K.4 Python source, world modules, and presentation adapter. The checkpoint starts before the familiar-room, lookalike-room, and return-visit sequence. The adapter runs these three episodes and reads display data from the agent and world, including the actual observation rows before and after movement, pickup, and unlocking. It leaves the benchmark and model source intact.

Regenerate these presentation assets with the project environment and existing K.4 ledger.

```sh
python3 -m experiments.k4_cost_ledger --label analogy-page-build --seeds 791 -- \
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m outreach.tools.build_k4_analogy_page
```

The exporter uses only startup seed 791 and checks the solve outcomes and familiar-room step counts against the original gate. Export work is linear in the recorded episode length plus the underlying agent computation. Trace size grows with the step count and the map size. Generation time is recorded in the K.4 ledger, separately from the deterministic trace. The scientific report remains the source for the development-stream results and compute measurements.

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

Result counts in the page's charts are copied from `docs/phase-k4-step-a-results.md`, seeds 802–804.

Live mode downloads the pinned Pyodide runtime and its NumPy and SciPy packages from jsDelivr, then runs the same adapter in a browser worker. It compares the raw action sequence, episode length, and outcome against the recorded run and reports differences. Replay works without downloading Pyodide.

Run the browser check with Node.js 22 or newer and a local Chromium executable.

```sh
python3 -m experiments.k4_cost_ledger --label analogy-page-browser-live --seeds 791 -- \
    node outreach/tools/check_k4_page.mjs /path/to/chromium
```

## Publish

Set **Settings → Pages → Source** to **GitHub Actions** and run **Publish research explainers** when the public content is ready. The workflow uploads only `outreach/site/`. The proposed K.4 path is `/sri/phase-k4/` on the project's GitHub Pages domain.
