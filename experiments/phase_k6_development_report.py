"""Summarize the four one-shot Phase K.6 development receipts."""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/phase_k6"
SEEDS = (822, 823, 824, 825)
ARMS = {
    "Frozen": "k6_full_frozen_cnt",
    "Plastic": "k6_full_plastic_cnt",
    "Reset": "k6_counter_reset",
    "Appearance off": "k6_appearance_off_b2",
}
STRATA = ("grounding", "transfer", "extrapolation", "interleaved", "paired_probes")
COUNTS = ("solved", "timeout", "under", "over")


def read(path):
    return json.loads(path.read_text())


def table(lines, headers, rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def outcomes(episodes):
    if not episodes:
        return "—"
    counts = [sum(r[k] for r in episodes) for k in COUNTS]
    return f"{counts[0]}/{len(episodes)} · " + "/".join(map(str, counts[1:]))


def records(blocks):
    return [row for block in blocks for row in block.get("episodes", [])]


def pair_counts(blocks):
    total = good = 0
    for block in blocks:
        if "paired_probe_accuracy" in block:
            n = len(block["episodes"]) // 2
            total += n
            good += round(n * block["paired_probe_accuracy"])
    return f"{good}/{total}" if total else "—"


def strata(blocks, keys):
    return [outcomes(records([b.get(k, {}) for b in blocks])) for k in keys]


def per_seed_groups(data):
    yield from ((str(seed), [item]) for seed, item in data.items())
    yield "Pooled", list(data.values())


def world_rows(data, world):
    keys = STRATA if world == "b1" else tuple(k for k in STRATA if k != "interleaved")
    for name, arm in ARMS.items():
        if world == "b1" and name == "Appearance off":
            continue
        for label, group in per_seed_groups(data):
            blocks = [item.get("arms", {}).get(arm, {}).get(world, {}) for item in group]
            post = [b.get("strata", {}) for b in blocks]
            pairs = pair_counts([b.get("paired_probes", {}) for b in post])
            row = [label, name, outcomes(records([b.get("calibration", {}) for b in blocks])),
                   *strata(post, keys), pairs]
            if world == "b2":
                matched = [b["matched"] for b in blocks if "matched" in b]
                row.append(f'{sum(m["passed"] for m in matched)}/{sum(len(m["episodes"]) for m in matched)}'
                           if matched else "—")
            yield row


def errors(rows):
    if not rows:
        return "—"
    return "/".join(str(sum(r.get(k, 0) for r in rows))
                    for k in ("expensive_errors", "decoy_deliveries", "wrong_tries"))


def b2_extras(data):
    for name, arm in ARMS.items():
        for label, group in per_seed_groups(data):
            blocks = [item.get("arms", {}).get(arm, {}).get("b2", {}) for item in group]
            cal = [b["calibration"] for b in blocks if "calibration" in b]
            post = [v for b in blocks for v in b.get("strata", {}).values()]
            retained = Counter(c["event"] or "unbound" for c in cal)
            eliminated = Counter(h for c in cal for h in c["eliminated"])
            bound = ", ".join(f"{k} × {v}" for k, v in sorted(retained.items())) or "—"
            removed = ", ".join(f"{k} × {v}" for k, v in sorted(eliminated.items())) or "—"
            yield label, name, errors(records(cal)), errors(records(post)), bound, removed


def curiosity_rows(data):
    for name, arm in ARMS.items():
        for label, group in per_seed_groups(data):
            blocks = [item.get("arms", {}).get(arm, {}).get("b2", {}) for item in group]
            online = records([block.get("calibration", {}) for block in blocks])
            post = records([stratum for block in blocks for stratum in block.get("strata", {}).values()])
            counts = []
            for rows in (online, post):
                grants = [r["curiosity_extensions"] for r in rows if "curiosity_extensions" in r]
                counts.append("/".join(str(sum(column)) for column in zip(*grants, strict=True)) if grants else "—")
            yield label, name, *counts


def same_rows(data):
    for world in ("b1", "b2"):
        for arm in ("Frozen", "Reset"):
            key = ARMS[arm]
            for label, group in per_seed_groups(data):
                blocks = [item.get("arms", {}).get("k6_same_history_diag", {}).get(world, {}).get(key, {})
                          for item in group]
                present = [block for block in blocks if block]
                trials = sum(b["coordinate_candidates"] for b in present) if present else "—"
                row = [label, world.upper(), arm, *strata(blocks, ("transfer", "extrapolation", "paired_probes")),
                       pair_counts([b.get("paired_probes", {}) for b in blocks]), trials]
                if world == "b2":
                    row.append(errors([r for b in blocks for k in ("transfer", "extrapolation", "paired_probes")
                                       for r in b.get(k, {}).get("episodes", [])]))
                else:
                    row.append("—")
                yield row


def gate_state(item, key):
    state = item.get("gates", {}).get(key)
    return {True: "Pass", False: "Fail", None: "—"}[state]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-prefix", default="k6-dev")
    args = parser.parse_args()
    prefix = args.label_prefix
    data = {seed: read(RUNS / f"dev-{seed}.json") for seed in SEEDS}
    process = {seed: read(RUNS / f"dev-{seed}-process.json") for seed in SEEDS}
    runtime = {seed: read(RUNS / f"dev-{seed}-runtime.json") for seed in SEEDS}
    ledger = [json.loads(row) for row in (RUNS / "cost-ledger.jsonl").read_text().splitlines()]
    revision = process[822]["revision"]
    for seed, item in process.items():
        entries = [entry for entry in ledger if entry["label"] == f"{prefix}-{seed}"]
        assert len(entries) == 1 and entries[0] == item
        assert item["revision"] == data[seed]["revision"] == revision and item["dirty"] is False
    labels = ("startup-units", "startup-static", "policy-freeze-audit")
    if prefix == "k6-starvation":
        labels += ("gate-821",)
        gate = read(RUNS / "gate-821.json")
        assert gate["passed"] and gate["static_audit"]["n_violations"] == 0
        startup_message = "All 21 unit tests, the zero-violation static audit, and the full 821 gate passed."
    else:
        startup_message = ("All 20 unit tests passed, the static audit found zero violations, "
                           "and 37 frozen source and contract hashes matched the passing 821 gate.")
    startup = [r for r in ledger if r["label"] in tuple(f"{prefix}-{label}" for label in labels)]
    assert len(startup) == len(labels) and all(r["revision"] == revision and not r["dirty"] and r["status"] == 0
                                               for r in startup)
    lines = [
        "# Phase K.6 development validation results",
        "",
        f"Each seed 822–825 ran once on clean commit `{revision}` "
        "in the isolated checkout on branch `phase-k6-development-validation`. "
        f"The 821 startup checks ran on the same commit. {startup_message}",
        "",
        "The development runner used the 821 scoring criteria. A seed that misses the direct "
        "A-to-B pre-transfer requirement still reports World A evaluation. Its World B arms are "
        "blocked by the frozen contract. Pooled rows include only executed episodes, and a dash "
        "denotes a stage that did not execute. No policy tuning, smoke seeds, or confirmation seeds ran.",
        "",
        "## Gate outcomes",
        "",
    ]
    table(lines, ("Seed", "Direct", "G-K6-1", "G-K6-2", "G-K6-3", "Run status"), (
        (seed, f'{sum(row["passed"] for row in item["direct_interface"])}/{len(item["direct_interface"])}'
         if "direct_interface" in item else "—",
         *(gate_state(item, f"G-K6-{i}") for i in (1, 2, 3)),
         "Passed" if item.get("passed") else item.get("blocked_stage", item.get("error", {}).get("stage") or "Gate miss"))
        for seed, item in data.items()
    ))
    lines += [
        "Episode cells show **solved/total · timeout/under/over counts**. Divide each count by "
        "the cell's total for its rate. Pair scores require both paired histories and their first "
        "stop decisions to be correct.",
        "",
        "## World A",
        "",
    ]
    keys = ("grounding", "extrapolation", "interleaved", "paired_probes")
    rows = []
    for label, group in per_seed_groups(data):
        blocks = [r.get("world_a", {}) for r in group]
        direct = [p for item in group for p in item.get("direct_interface", [])]
        rows.append([label, *strata(blocks, keys),
                     pair_counts([b.get("paired_probes", {}) for b in blocks]),
                     f'{sum(p["passed"] for p in direct)}/{len(direct)}' if direct else "—"])
    table(lines, ("Seed", "Grounding", "Extrapolation", "Interleaved", "Paired episodes", "Pairs", "Direct"), rows)
    lines += ["## World B1", ""]
    table(lines, ("Seed", "Arm", "Online", "Grounding", "Transfer ±3", "Extrapolation ±4, ±5",
                  "Interleaved", "Paired episodes", "Pairs"), world_rows(data, "b1"))
    lines += ["## World B2", ""]
    table(lines, ("Seed", "Arm", "Online", "Grounding", "Transfer 3", "Extrapolation 4, 5",
                  "Paired episodes", "Pairs", "Matched"), world_rows(data, "b2"))
    lines += ["Error tuples give **expensive errors/decoy deliveries/wrong tries**. The selection and "
              "elimination counts in pooled rows give the number of seeds for that result.", ""]
    table(lines, ("Seed", "Arm", "Online errors", "Post-calibration errors", "Selected event", "Eliminated"),
          b2_extras(data))
    if prefix == "k6-starvation":
        lines += ["The extra-budget tuples give **curiosity retries / steps granted**. A grant "
                  "extends the current search allowance and does not measure how many of those steps were spent.", ""]
        table(lines, ("Seed", "Arm", "Online extra-budget work", "Post-calibration extra-budget work"),
              curiosity_rows(data))
    lines += ["## Same-history diagnostic", "",
              "Each reset counter and its frozen comparator received the same recorded calibration histories "
              "with the reference event mapping. The B2 error tuple uses the same order as above.", ""]
    table(lines, ("Seed", "World", "Counter", "Transfer", "Extrapolation", "Paired episodes",
                  "Pairs", "Coordinate candidates", "B2 errors"), same_rows(data))
    lines += ["## Checkpoints", "",
              "A recorded checkpoint has passed an exact SHA-256 export/import/export round trip. "
              "The last two columns report the maximum absolute frozen-counter parameter drift.", ""]
    table(lines, ("Seed", "Bytes", "SHA-256", "Round-trip max Δθ", "Frozen B1 max Δθ",
                  "Frozen B2 max Δθ"), (
        (seed, cp.get("bytes", "—"), f'`{cp["sha256"]}`' if cp else "—", cp.get("max_delta_theta", "—"),
         frozen.get("b1", {}).get("max_delta_theta", "—"), frozen.get("b2", {}).get("max_delta_theta", "—"))
        for seed, item in data.items() for cp in [item.get("checkpoint", {})]
        for frozen in [item.get("arms", {}).get(ARMS["Frozen"], {})]
    ))
    checkpoints = [item["checkpoint"] for item in data.values() if "checkpoint" in item]
    if checkpoints:
        sizes = [cp["bytes"] for cp in checkpoints]
        lines += [f'{len(checkpoints)}/{len(data)} seeds produced exact SHA-256 round trips. '
                  f'Checkpoint sizes ranged from {min(sizes):,} to {max(sizes):,} bytes. '
                  f'Maximum round-trip parameter drift across seeds was '
                  f'{max(cp["max_delta_theta"] for cp in checkpoints)}.', ""]
    lines += ["## Computation", "",
              "Each run used one CPU worker and one BLAS thread. The following wall and CPU totals "
              "include setup, calibration, selection, and evaluation in the child process. Peak RSS "
              "uses Linux child `ru_maxrss` in KiB.", ""]
    rows = [(r["label"], f'{r["wall_s"]:.3f}', f'{r["cpu_s"]:.3f}', f'{r["peak_child_rss_kib"]:,}', r["status"])
            for r in [*startup, *process.values()]]
    span = max(r["timestamp"] + r["wall_s"] for r in process.values()) - min(r["timestamp"] for r in process.values())
    rows.append(("Pooled development", f"{span:.3f} span",
                 f'{sum(r["cpu_s"] for r in process.values()):.3f}',
                 f'{max(r["peak_child_rss_kib"] for r in process.values()):,} max child', "—"))
    table(lines, ("Scope", "Wall s", "CPU s", "Peak child RSS KiB", "Exit status"), rows)
    lines += [f'Summed development wall time is {sum(r["wall_s"] for r in process.values()):.3f} s. '
              'Pooled wall span covers overlapping runs. Concurrent aggregate RSS was unavailable because '
              'the wrapper records individual child peaks. Accelerator memory is inapplicable. '
              'Per-phase times and NumPy and BLAS configuration are in the runtime files. '
              'The process receipts and ledger contain revision, source hashes, CPU, package versions, '
              'command, and thread configuration.', ""]
    lines += ["Phase cells give **wall seconds / CPU seconds**. The shared checkpoint phase "
              "includes familiar-room preparation, so the nested preparation entry is omitted.", ""]
    rows = []
    for label, group in per_seed_groups(runtime):
        phases = [list(item["phases"].items()) for item in group]
        fields = []
        for selector in ("world_a_training", "shared_checkpoint", "_calibration", "_evaluation", "same_history"):
            timings = [value for phase in phases for name, value in phase if name == selector or
                       (name.startswith("k6_") and name.endswith(selector))]
            fields.append(" / ".join(f'{sum(t[k] for t in timings):.3f}' for k in ("wall_s", "cpu_s"))
                          if timings else "—")
        rows.append([label, *fields])
    table(lines, ("Seed", "A training", "Shared checkpoint", "B online calibration",
                  "B post-calibration evaluation", "Same history"), rows)
    rows = []
    for seed, item in data.items():
        t = item.get("training", {})
        blocks = [block for arm in ARMS.values() for block in item.get("arms", {}).get(arm, {}).values()]
        cal = [b["calibration"] for b in blocks if "calibration" in b]
        post = [v for b in blocks for v in b.get("strata", {}).values()]
        episodes = records(cal + post)
        rows.append((seed, len(t.get("action_probes", [])), len(t["visual_labels"]) if "visual_labels" in t else "—",
                     len(t["counter_lengths"]) if "counter_lengths" in t else "—",
                     t.get("optimizer_iterations", "—"), t.get("objective_evaluations", "—"),
                     t.get("nonconverged_fits", "—"),
                     sum(c["coordinate_candidates"] for c in cal) if cal else "—",
                     sum(r["steps"] for r in episodes) if episodes else "—",
                     sum(r["edge_checks"] for r in episodes if "edge_checks" in r)
                     if any("edge_checks" in r for r in episodes) else "—"))
    rows.append(("Pooled", *(sum(v for v in column if isinstance(v, int)) if
                            any(isinstance(v, int) for v in column) else "—"
                            for column in zip(*(row[1:] for row in rows), strict=True))))
    table(lines, ("Seed", "A action probes", "A visual labels", "A counter examples", "A solver iterations",
                  "A objective calls", "A non-success fits", "B online coordinate candidates",
                  "B online + post-cal steps", "B2 measured curiosity edges"), rows)
    lines += ["B steps count recorded transitions, including algorithm-selected, forced-prefix, and terminal "
              "steps. Separate neural inference call totals were unavailable from the evaluator. Same-history "
              "coordinate candidates are reported in their own table. There was no cross-seed selection or tuning. "
              "The frozen algorithm's dimensions and complexity are documented in the agent design and gate report. "
              "[Agent design](phase-k6-agent-design.md) · [Gate computation](phase-k6-gate-results.md)", "",
              "## Receipts", ""]
    for seed in SEEDS:
        lines.append(f"- {seed} [scientific](../runs/phase_k6/dev-{seed}.json) · "
                     f"[runtime](../runs/phase_k6/dev-{seed}-runtime.json) · "
                     f"[process](../runs/phase_k6/dev-{seed}-process.json)")
    if prefix == "k6-starvation":
        lines += ["- 821 [scientific](../runs/phase_k6/gate-821.json) · [runtime](../runs/phase_k6/gate-821-runtime.json)",
                  "- [Pre-fix validation receipts](../runs/phase_k6/validation-9e0b727/)"]
    lines += ["- [Execution ledger](../runs/phase_k6/cost-ledger.jsonl)", ""]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
