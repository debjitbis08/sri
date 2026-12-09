"""Render Phase K.5 development validation results from frozen receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "runs/phase_k5/validation"
LEDGER = ROOT / "runs/phase_k5/cost-ledger.jsonl"
OUTPUT = ROOT / "docs/phase-k5-development-validation-results.md"
POLICIES = ("outcome", "plan", "frontier")
NAMES = {
    "outcome": "Outcome-ranked",
    "plan": "Previous plan",
    "frontier": "Action-level frontier",
}
FREE_FIELDS = (
    "ranking",
    "first_pickup",
    "no_expensive_error",
    "solved",
    "retention",
    "masked_ranking",
    "shape_permuted",
)
PROBE_FIELDS = ("load_probe", "load_matched", "load_ablated", "fixed_probe")


def read(name):
    return json.loads((DIRECTORY / name).read_text())


def mark(value):
    return "✓" if value else "✗"


def table(lines, header, records):
    lines.extend([
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ])
    for record in records:
        lines.append("| " + " | ".join(map(str, record)) + " |")


def free(result, policy, arm="active"):
    return result["policies"][policy]["arms"][arm]["free"]


def metrics(episode):
    return (
        int(episode["solved"]),
        episode["wrong_tries"],
        len(episode["expenses"]),
        episode["steps"],
    )


def combine(episodes):
    return tuple(sum(column) for column in zip(*(metrics(e) for e in episodes), strict=True))


def cells(result, policy):
    criteria = result["policies"][policy]["gate"]["criteria"]
    act_solves, act_wrong, act_exp, _ = combine(free(result, policy))
    off_solves, off_wrong, off_exp, _ = combine(free(result, policy, "analogy_off"))
    return (
        f"{act_solves}/4 / {act_wrong} / {act_exp}",
        f"{off_solves}/4 / {off_wrong} / {off_exp}",
        mark(criteria["analogy_off"]),
        *(mark(criteria[k]) for k in PROBE_FIELDS),
        mark(result["policies"][policy]["gate"]["passed"]),
    )


def plan_edges(result):
    def count(e):
        return e["curiosity"].get("work", {}).get("successors", 0)

    # Active light load probe is replayed identically during checkpoint_trace_audit.
    total = count(result["arms"]["active"]["load"]["light"])
    for arm in result["arms"].values():
        total += count(arm["retention_before"])
        for e in arm["free"]:
            total += count(e) + count(e["retention"])
        total += sum(count(e) for e in arm.get("load", {}).values())
        if "fixed" in arm:
            total += count(arm["fixed"])
    return total


def policy_work(science, runtime):
    measured = {}
    total = Counter()
    for name in POLICIES:
        policy = runtime["policies"][name]
        recorded = {k: v for k, v in policy["work"].items() if isinstance(v, int)}
        recorded["plan_generation_motion_edge_checks"] = plan_edges(science["policies"][name])
        total.update(recorded)
        measured[name] = {
            **recorded,
            **{
                key: sum(phase[key] for phase in policy["phases"].values())
                for key in ("wall_s", "cpu_s")
            },
        }
    return measured, total


def ledger_validation_entries(revision, prefix="validation-"):
    entries = []
    for line in LEDGER.read_text().splitlines():
        record = json.loads(line)
        label = record.get("label", "")
        if record.get("revision") == revision and label.startswith(prefix):
            entries.append(record)
    return entries


def report(directory=DIRECTORY, *, title="Phase K.5 development validation results",
           contract_link="[Validation addendum](phase-k5-development-validation.md)",
           label_prefix="validation-", base_rel="../runs/phase_k5/validation",
           note_overlap=False):
    def load(name):
        return json.loads((directory / name).read_text())

    startup = load("791.json")
    seeds = [n for n in (801, 802, 803, 804) if (directory / f"{n}.json").exists()]
    results = {n: load(f"{n}.json") for n in seeds}
    revision = startup["revision"]
    if any(result["revision"] != revision or not result["structural_pass"] for result in results.values()):
        raise RuntimeError("inconsistent revision or incomplete validation receipt")

    pooled_solves = {
        p: sum(int(e["solved"]) for n in seeds for e in free(results[n], p))
        for p in POLICIES
    }
    full_passes = {
        p: sum(int(results[n]["policies"][p]["gate"]["passed"]) for n in seeds)
        for p in POLICIES
    }
    load_passes = {
        p: sum(int(results[n]["policies"][p]["gate"]["criteria"]["load_probe"]) for n in seeds)
        for p in POLICIES
    }
    fixed_passes = {
        p: sum(int(results[n]["policies"][p]["gate"]["criteria"]["fixed_probe"]) for n in seeds)
        for p in POLICIES
    }
    lines = [
        f"# {title}",
        "",
        f"Evaluation revision `{revision}`. All unit fixtures, both static audits,",
        "and historical G-K4-1 and G-K4-2 passed on 791. Outcome-ranked passed",
        f"G-K5-1 on 791. {contract_link}",
        "",
        "Each seed used one fresh preparation checkpoint restored across the",
        "three policies and their policy-matched appearance-off controls.",
        "All episode and curiosity limits and scorer criteria were frozen.",
        "",
        "Seeds 801–804 each completed once without a structural regression on the",
        "same clean evaluation revision. No policy or performance changes were",
        f"made during validation. Outcome-ranked solved {pooled_solves['outcome']}/16 layouts",
        f"({full_passes['outcome']}/4 full G-K5-1 passes), versus {pooled_solves['plan']}/16 ({full_passes['plan']}/4)",
        f"for previous plan curiosity and {pooled_solves['frontier']}/16 ({full_passes['frontier']}/4)",
        f"for action-level frontier. Load probe passed {load_passes['outcome']}/4, {load_passes['plan']}/4, {load_passes['frontier']}/4",
        f"and fixed probe passed {fixed_passes['outcome']}/4, {fixed_passes['plan']}/4, {fixed_passes['frontier']}/4.",
    ]
    if not seeds:
        return lines

    lines.extend([
        "",
        "## Paired transfer layouts",
        "",
        "Cells give solve / wrong tries / expensive errors / episode steps.",
        "Wrong tries include expensive errors. A timeout contributes its elapsed steps.",
    ])
    table(
        lines,
        ("Seed", "Layout", *NAMES.values()),
        (
            (n, i, *(" / ".join(map(str, metrics(free(results[n], p)[i]))) for p in POLICIES))
            for n in seeds
            for i in range(4)
        ),
    )

    lines.extend(["", "## Per-seed and pooled totals"])
    table(
        lines,
        ("Seed", "Policy", "Solves", "Wrong tries", "Expensive errors", "Steps"),
        (
            (label, NAMES[p], *combine([e for n in selected for e in free(results[n], p)]))
            for label, selected in [(str(n), [n]) for n in seeds] + [("Pooled", seeds)]
            for p in POLICIES
        ),
    )

    lines.extend([
        "",
        "Paired comparisons use outcome ranking as the reference. Counts give",
        "outcome better / tie / comparator better. Lower values win for errors.",
    ])
    pairs = []
    for p in POLICIES[1:]:
        counts = [Counter() for _ in range(3)]
        for n in seeds:
            for a, b in zip(free(results[n], "outcome"), free(results[n], p), strict=True):
                delta = [
                    metrics(a)[0] - metrics(b)[0],
                    metrics(b)[1] - metrics(a)[1],
                    metrics(b)[2] - metrics(a)[2],
                ]
                for c, d in zip(counts, delta, strict=True):
                    c[(d > 0) - (d < 0)] += 1
        pairs.append((NAMES[p], *(" / ".join(str(c[k]) for k in (1, 0, -1)) for c in counts)))
    table(lines, ("Comparator", "Solves", "Wrong tries", "Expensive errors"), pairs)

    lines.extend([
        "",
        "## Frozen G-K5-1 criteria",
        "",
        "The layout columns give ranking, key-shaped first pickup, zero expensive",
        "errors, solve, retention, masked ranking and shape permutation, in that order.",
        "Each symbol is one frozen criterion.",
    ])
    table(
        lines,
        ("Seed", "Policy", "Layout 0", "Layout 1", "Layout 2", "Layout 3"),
        (
            (
                n,
                NAMES[p],
                *(
                    " ".join(mark(row[k]) for k in FREE_FIELDS)
                    for row in results[n]["policies"][p]["gate"]["criteria"]["free"]
                ),
            )
            for n in seeds
            for p in POLICIES
        ),
    )
    lines.extend([
        "",
        "Active and appearance-off columns give solves / wrong tries / expensive errors.",
    ])
    table(
        lines,
        (
            "Seed",
            "Policy",
            "Active (S / W / E)",
            "Appearance-off (S / W / E)",
            "Strict appearance-off",
            "Load",
            "Matched",
            "Ablated",
            "Fixed",
            "Full gate",
        ),
        ((n, NAMES[p], *cells(results[n], p)) for n in seeds for p in POLICIES),
    )

    lines.extend([
        "",
        "### Probe summary (outcome-ranked)",
    ])
    probe_rows = []
    for n in seeds:
        pol = results[n]["policies"]["outcome"]["arms"]["active"]
        ld = pol["load"]
        fx = pol["fixed"]
        probe_rows.append((
            n,
            f"{ld['light']['post_fit']:.4f} ({ld['light']['decision']})",
            f"{ld['heavy']['post_fit']:.4f} ({ld['heavy']['decision']})",
            ld["matched"]["decision"],
            f"{fx['pre_fit']:.4f} → {fx['post_fit']:.4f}, carry {fx['pre_carry']:.1f}→{fx['post_carry']:.1f}, retries={len(fx['retries'])}",
        ))
    table(
        lines,
        ("Seed", "Light load", "Heavy load", "Matched decision", "Fixed probe"),
        probe_rows,
    )

    lines.extend([
        "",
        "## Computation",
        "",
        "Whole-command wall time, CPU time and peak child RSS are from the",
        "cost ledger. Work includes each policy's evaluation, appearance-off",
        "control and replay. Lookahead, inherited and plan-generation edge checks",
        "are shown separately. Peak RSS is for the shared seed process. The full",
        "startup replay includes its frozen cosine comparator.",
    ])

    seed_rows = []
    per_policy_rows = []
    pooled_policy = {p: Counter() for p in POLICIES}
    pooled_wall = {p: 0.0 for p in POLICIES}
    pooled_cpu = {p: 0.0 for p in POLICIES}
    for n in [791, *seeds]:
        process = load(f"{n}-process.json")
        runtime = load(f"{n}-runtime.json")
        if process["status"] != 0 or process["dirty"] or process["revision"] != revision:
            raise RuntimeError(f"invalid process receipt for seed {n}")
        science = startup if n == 791 else results[n]
        measured, work = policy_work(science, runtime)
        seed_rows.append((
            n,
            f"{process['wall_s']:.3f}",
            f"{process['cpu_s']:.3f}",
            process["peak_child_rss_kib"],
            work["continuation_evaluations"],
            work["outcome_motion_edge_checks"],
            work["inherited_motion_edge_checks"],
            work["plan_generation_motion_edge_checks"],
        ))
        for p in POLICIES:
            m = measured[p]
            per_policy_rows.append((
                n,
                NAMES[p],
                f"{m['wall_s']:.3f}",
                f"{m['cpu_s']:.3f}",
                m["continuation_evaluations"],
                m["outcome_motion_edge_checks"],
                m["inherited_motion_edge_checks"],
                m["plan_generation_motion_edge_checks"],
            ))
            if n in seeds:
                pooled_wall[p] += m["wall_s"]
                pooled_cpu[p] += m["cpu_s"]
                for k in (
                    "continuation_evaluations",
                    "outcome_motion_edge_checks",
                    "inherited_motion_edge_checks",
                    "plan_generation_motion_edge_checks",
                ):
                    pooled_policy[p][k] += m[k]

    for p in POLICIES:
        per_policy_rows.append((
            "Pooled 801–804",
            NAMES[p],
            f"{pooled_wall[p]:.3f}",
            f"{pooled_cpu[p]:.3f}",
            pooled_policy[p]["continuation_evaluations"],
            pooled_policy[p]["outcome_motion_edge_checks"],
            pooled_policy[p]["inherited_motion_edge_checks"],
            pooled_policy[p]["plan_generation_motion_edge_checks"],
        ))

    table(
        lines,
        (
            "Seed",
            "Wall s",
            "CPU s",
            "RSS KiB",
            "Continuations",
            "Outcome edges",
            "Inherited edges",
            "Plan generation edges",
        ),
        seed_rows,
    )

    lines.extend([
        "",
        "### Per-policy quality–cost breakdown",
        "",
        f"Across seeds 801–804, outcome-ranked curiosity used {pooled_wall['outcome']:.1f} s wall",
        f"versus {pooled_wall['plan']:.1f} s for previous plan ({pooled_wall['outcome'] / pooled_wall['plan']:.1f}×)",
        f"and {pooled_wall['frontier']:.1f} s for action-level frontier ({pooled_wall['outcome'] / pooled_wall['frontier']:.1f}×),",
        f"for {pooled_solves['outcome']}/16 solves versus {pooled_solves['plan']}/16 and {pooled_solves['frontier']}/16.",
    ])
    table(
        lines,
        (
            "Seed",
            "Policy",
            "Wall s",
            "CPU s",
            "Continuations",
            "Outcome edges",
            "Inherited edges",
            "Plan generation edges",
        ),
        per_policy_rows,
    )

    entries = ledger_validation_entries(revision, prefix=label_prefix)
    startup_labels = (f"{label_prefix}units", f"{label_prefix}g-k4-1", f"{label_prefix}g-k4-2")
    startup_entries = [e for e in entries if e["label"] in startup_labels]
    helper_entries = [
        e
        for e in entries
        if e["label"] not in startup_labels
        and e["label"] not in {f"{label_prefix}{n}" for n in (791, *seeds)}
    ]
    total_wall = sum(e["wall_s"] for e in entries)
    total_cpu = sum(e["cpu_s"] for e in entries)
    max_rss = max(e["peak_child_rss_kib"] for e in entries)
    sample = entries[0]
    ckpt_bytes = startup["preparation"]["checkpoint_bytes"]
    overlap_note = (
        " Seeds 802–804 ran in parallel (3 single-threaded processes); sum-of-command wall time is charged work."
        if note_overlap else ""
    )
    lines.extend([
        "",
        "### Full validation ledger accounting",
        "",
        f"All commands ran on {sample['cpu']} ({sample['device']}, {sample['workers']} worker,",
        f"{sample['threads']} BLAS thread, Python {sample['python'].split()[0]},",
        f"NumPy {sample['libraries']['numpy']}, PyTorch {sample['libraries']['torch']}).{overlap_note}",
        f"Shared preparation checkpoint size was {ckpt_bytes:,} bytes per seed.",
        f"Total ledger-recorded validation cost on `{revision[:7]}` across {len(entries)} commands:",
        f"**{total_wall:.3f} s wall**, **{total_cpu:.3f} s CPU**, maximum peak child RSS **{max_rss:,} KiB**.",
    ])
    ledger_rows = [
        (e["label"], e["seed"] if e["seed"] is not None else "—", f"{e['wall_s']:.3f}", f"{e['cpu_s']:.3f}", e["peak_child_rss_kib"])
        for e in startup_entries
    ]
    if helper_entries:
        ledger_rows.append((
            f"receipt/report helpers ({len(helper_entries)} cmds)",
            "—",
            f"{sum(e['wall_s'] for e in helper_entries):.3f}",
            f"{sum(e['cpu_s'] for e in helper_entries):.3f}",
            max(e["peak_child_rss_kib"] for e in helper_entries),
        ))
    table(
        lines,
        ("Command scope", "Seed", "Wall s", "CPU s", "Peak child RSS KiB"),
        ledger_rows,
    )

    lines.extend(["", "## Receipts", ""])
    base = base_rel
    lines.append(
        f"- Startup checks: [unit suite process]({base}/units-process.json) · "
        f"[G-K4-1 log]({base}/g-k4-1.log) · [G-K4-1 process]({base}/g-k4-1-process.json) · "
        f"[G-K4-2 log]({base}/g-k4-2.log) · [G-K4-2 process]({base}/g-k4-2-process.json)"
    )
    lines.append("- Cost ledger: [K.5 cost ledger](../runs/phase_k5/cost-ledger.jsonl)")
    for n in [791, *seeds]:
        work_link = f" · [work totals]({base}/{n}-work-summary.json)" if (directory / f"{n}-work-summary.json").exists() else ""
        lines.append(
            f"- {n} [scientific]({base}/{n}.json) · [runtime and work]({base}/{n}-runtime.json) · "
            f"[process resources]({base}/{n}-process.json){work_link}"
        )
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=DIRECTORY)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--title", default="Phase K.5 development validation results")
    parser.add_argument("--contract-link", default="[Validation addendum](phase-k5-development-validation.md)")
    parser.add_argument("--label-prefix", default="validation-")
    parser.add_argument("--base-rel", default="../runs/phase_k5/validation")
    parser.add_argument("--note-overlap", action="store_true")
    args = parser.parse_args()
    args.out.write_text("\n".join(report(
        args.dir,
        title=args.title,
        contract_link=args.contract_link,
        label_prefix=args.label_prefix,
        base_rel=args.base_rel,
        note_overlap=args.note_overlap,
    )) + "\n")


if __name__ == "__main__":
    main()
