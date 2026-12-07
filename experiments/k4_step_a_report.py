"""Render the Phase K.4 Step (a) scientific and compute receipts as Markdown."""
from collections import Counter
from pathlib import Path
from statistics import mean
import gzip
import json
import subprocess

from experiments.phase_k4_step_a import ARMS, MAIN, OUT_DIR, R4
from src.general_core import compute_core_sha256
from src.phase_k4_core import analogy, planner_brtdp as pb, relcore

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (801, 802, 803, 804)
ROLLUPS = (("801–804", SEEDS), ("802–804", SEEDS[1:]))
FRONTIER = ARMS[:4]
FULL, MLP, TABULAR, PRIMITIVE = FRONTIER
OBS = "observational_no_confirm_ablation"
ARM_NAMES = dict(zip(ARMS, ("K.4 full", "Adapted MLP", "Symbolic tabular", "Primitive BRTDP",
                           "Physical only", "No entity analogy", "No operator alignment", "Zero-train transfer",
                           "No HER slice", "No override", "Observational", "LRTA*", "Destructive update",
                           "Untrained random weights"), strict=True))


def load_receipts():
    science, runtime = {}, {}
    for seed in SEEDS:
        with gzip.open(OUT_DIR / f"step-a-{seed}.json.gz", "rt", encoding="utf-8") as stream:
            science[seed] = json.load(stream)
        runtime[seed] = json.loads((OUT_DIR / f"step-a-{seed}-runtime.json").read_text(encoding="utf-8"))
    return science, runtime


def table(columns, rows):
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ])


def stage_records(science, seeds, arm, stages):
    return [science[seed]["arms"][arm]["stages"][stage] for seed in seeds for stage in stages
            if stage in science[seed]["arms"][arm]["stages"]]


def episode_totals(records):
    episodes = [item for record in records for item in record["ep_solved"]]
    par2 = [item for record in records for item in record["ep_par2"]]
    return sum(episodes), len(episodes), sum(record["late_solved"] for record in records), sum(
        record["late_n"] for record in records), par2


def score(records):
    solved, count, late, late_count, par2 = episode_totals(records)
    if not count:
        return "—"
    late_rate = f"{late}/{late_count} ({late / late_count:.1%})" if late_count else "—"
    late_par2 = (sum(record["late_mean_par2"] * record["late_n"] for record in records if record["late_n"])
                 / late_count if late_count else None)
    par2_score = f"{mean(par2):.2f} / {late_par2:.2f}" if late_par2 is not None else f"{mean(par2):.2f} / —"
    return f"{solved}/{count} ({solved / count:.1%}) · {late_rate} · {par2_score}"


def split(science, seeds, arm, stage, field, start, stop):
    records = stage_records(science, seeds, arm, (stage,))
    values = [value for record in records for value in record[field][start:stop]]
    return f"{sum(values)}/{len(values)}" if values else "—"


def frontier_values(science, seeds, arm):
    return [score(stage_records(science, seeds, arm, stages)) for stages in (MAIN, R4)]


def audit_row(science, seed):
    data = science[seed]
    isolation = [check for arm in data["arms"].values() for check in arm["isolation"].values()]
    audits = [audit for arm in data["arms"].values() for audit in arm["audits"].values()]
    sizes = [audit["persistent_bytes"] for audit in audits]
    passed = sum(a["within_budget"] and a["roundtrip_sha_exact"] for a in audits)
    resume = data["resume"][FULL]
    return (seed, f"{sum(all(c.values()) for c in isolation)}/{len(isolation)}", f"{passed}/{len(audits)}",
            f"{min(sizes):,}–{max(sizes):,}", resume["episodes_equal"], resume["pi07_bytes_equal"],
            f'{resume["checkpoint_bytes"]:,}')


def frozen_r2b(science, seeds, arm):
    values = [science[seed]["arms"][arm]["r2b_frozen_zero_shot"] for seed in seeds]
    solved = sum(sum(value["ep_solved"]) for value in values)
    n = sum(len(value["ep_solved"]) for value in values)
    reversed_solved = sum(value["role_reversed_solved"] for value in values)
    stable = sum(value["source_unchanged"] for value in values)
    return f"{solved}/{n} · {reversed_solved}/{6 * len(values)} reversed · {stable}/{len(values)} source states preserved"


def r3c_row(science, seeds, arm):
    records = stage_records(science, seeds, arm, ("R3c",))
    source_states = Counter()
    for record in records:
        source_states.update({key: record["source_setters"][key] for key in ("n_confounded", "n_identified")})
    source = [extra for record in records for extra in record["ep_extra"][:8]]
    transfer = [extra for record in records for extra in record["ep_extra"][8:]]
    return (source_states["n_confounded"], source_states["n_identified"],
            sum(item["lever_pulls"] for item in source), sum(item["lever_pulls"] for item in transfer),
            sum(item["lever_failed"] for item in transfer), split(science, seeds, arm, "R3c", "ep_solved", 8, 16))


def scientific_sections(science):
    parts = []
    groups = [(str(seed), (seed,)) for seed in SEEDS] + list(ROLLUPS)
    parts.append(("## Scientific results", """Each score gives overall solves, late solves, and overall / late mean PAR-2 in steps. PAR-2 charges twice the episode budget for a failure. Stage scores pool episodes within the indicated seed set. Arm-level stream scores pool only stages scheduled for that arm. Group totals are therefore weighted by episode count. A dash marks an unscheduled stage. Across seeds, an arm's stage schedule and each stage's late denominator are fixed, so stage pooled rates equal the mean seed rates."""))
    parts.append(("### Stream and retention aggregates", table(
        ("Arm", "801–804 stream", "801–804 R4", "802–804 stream", "802–804 R4"),
        ((ARM_NAMES[arm], *frontier_values(science, SEEDS, arm), *frontier_values(science, SEEDS[1:], arm))
         for arm in ARMS))))
    parts.append(("### Findings on clean development seeds",
        "The full arm solved 300/396 main-stream episodes and 122/132 retention episodes. "
        "R2a remained uneven at 8/18 spatial and 10/18 relational solves. For R3a the full arm "
        "solved 10/12 on 802, 0/12 on 803, and 1/12 on 804. The single gate success therefore "
        "coexists with strong seed dependence in the continual stream. Frozen R2b retained all 18 "
        "role reversals. The interventional full arm solved all 24 timed-lever transfer episodes "
        "without a trap, while the observational arm solved 8/24 and triggered 16 traps."))
    for label, stages in (("Stream", MAIN), ("Retention", R4)):
        parts.append((f"### {label} rollup by seed", table(
            ("Arm", *(str(seed) for seed in SEEDS)),
            ((ARM_NAMES[arm], *(score(stage_records(science, (seed,), arm, stages)) for seed in SEEDS))
             for arm in ARMS if stage_records(science, SEEDS, arm, stages)))))
    parts.append(("### Stage scores for every arm", "\n\n".join(
        f"#### {ARM_NAMES[arm]}\n\n" + table(("Stage", *(name for name, _ in groups)),
            ((stage, *(score(stage_records(science, seeds, arm, (stage,))) for _, seeds in groups))
             for stage in (*MAIN, *R4) if stage_records(science, SEEDS, arm, (stage,))))
        for arm in ARMS)))
    parts.append(("### R2a spatial and relational split", table(
        ("Arm", *(name for name, _ in groups)),
        ((ARM_NAMES[arm], *(split(science, seeds, arm, "R2a", "ep_solved", 0, 6) + " · "
                             + split(science, seeds, arm, "R2a", "ep_solved", 6, 12) for _, seeds in groups))
         for arm in ARMS if stage_records(science, SEEDS, arm, ("R2a",))))
        + "\n\nCells give D0/D1 spatial solves followed by D2/D3 relational solves."))
    parts.append(("### R2b first exposure and frozen zero-shot", table(
        ("Arm", *(name for name, _ in groups)),
        ((ARM_NAMES[arm], *(r2b_first(science, seeds, arm) for _, seeds in groups))
         for arm in ARMS if stage_records(science, SEEDS, arm, ("R2b",))))
        + "\n\nFirst exposure uses R2b episodes 0, 1, 6, and 7.\n\n" + table(
            ("Frozen arm", *(name for name, _ in groups)),
            ((ARM_NAMES[arm], *(frozen_r2b(science, seeds, arm) for _, seeds in groups))
             for arm in (FULL, MLP, TABULAR)))))
    parts.append(("### R3c timed lever", table(
        ("Seed group", "Arm", "Confounded", "Identified", "Source pulls", "Transfer pulls", "Transfer traps", "Transfer solves"),
        ((name, ARM_NAMES[arm], *r3c_row(science, seeds, arm))
         for name, seeds in groups for arm in (FULL, OBS)))))
    parts.append(("### Isolation, PI07, and resume", table(
        ("Seed", "Isolation", "PI07 audits", "Checkpoint range (bytes)", "Resume episodes equal",
         "Resume bytes equal", "Resume checkpoint (bytes)"), (audit_row(science, seed) for seed in SEEDS))))
    return parts


def r2b_first(science, seeds, arm):
    records = stage_records(science, seeds, arm, ("R2b",))
    values = [record["ep_solved"][ep] for record in records for ep in (0, 1, 6, 7)]
    return f"{sum(values)}/{len(values)}" if values else "—"


def historical_comparison(science):
    full = lambda seeds, stage: score(stage_records(science, seeds, FULL, (stage,)))
    return ("K.3 and K-Dyna are historical references. The K.3 development rows are the archived pre-measurement-repair runs and the smoke column uses its final frozen core. The stages use different seeds and K-Dyna's gates "
            "exercise different planner mechanisms. Differences are descriptive across receipts.\n\n" + table(
        ("Evidence", "Archived K.3 development 791–794", "Frozen K.3 smoke 795",
         "K.4 full 801–804", "K.4 full clean 802–804"), [
            ("R2a", "9/48 overall", "6/12 overall", full(SEEDS, "R2a"), full(SEEDS[1:], "R2a")),
            ("R3a", "9/48 overall", "83% late", full(SEEDS, "R3a"), full(SEEDS[1:], "R3a")),
            ("R3b", "21/48 overall", "100% late", full(SEEDS, "R3b"), full(SEEDS[1:], "R3b")),
            ("R2b frozen zero-shot", "33/48 overall; 20/24 reversed", "12/12 overall; 6/6 reversed",
             frozen_r2b(science, SEEDS, FULL), frozen_r2b(science, SEEDS[1:], FULL)),
        ]) + "\n\nK.3 smoke exposed both the spatial R2a transfer gap (0/6 spatial versus 6/6 relational) and "
        "the narrow R3a override margin. Its observational R3c arm triggered all eight traps. The R3c table above "
        "separates setter classifications and executed trap outcomes in K.4. K.3 development has recorded worker "
        "CPU, RSS, latency, and an earlier selection subtotal of 49 commands. The frozen write-up does not include "
        "a cumulative total covering its later diagnostics. K.2 does not provide costs on the new K.3 tasks.\n\n"
        "Closed K-Dyna's strict final G-D2 needed 10 and 32 steps for the 8- and 12-step routes. K.4's G-K4-2 "
        "reached both optima and pruned the locked route with nine steps left. K-Dyna's G-D3 replay made one wrong-key "
        "pickup and timed out. K.4 G-K4-3 solved with zero wrong-key pickups. K-Dyna G-D6 and K.4 G-K4-6 each passed "
        "their checkpoint and resume checks. K-Dyna recorded 579 commands, 17,744.6 wall seconds, and 46,915.3 CPU "
        "seconds for its ledgered selection. Its initial v2 work predates the ledger. Its fix27 tree has no development "
        "runtime receipt or per-step latency distribution. Cost comparisons cannot fill those gaps.\n\n"
        "[K.3 development](phase-k3-dev-results.md) · [K.3 smoke](phase-k3-smoke-results.md) · "
        "[K-Dyna closure](phase-kdyna-closure.md)")


def theoretical():
    return f"""The executed tree declares `KW_CAP={pb.KW_CAP}`, `HT_KW={pb.HT_KW}`, `BG_CAP={pb.BG_CAP}`, `HT_BG={pb.HT_BG}`, `N_BRTDP={pb.N_BRTDP}`, `DROP_LOC_CAP={pb.DROP_LOC_CAP}`, `K_OPT_MAX={pb.K_OPT_MAX}`, `Q_CAP={pb.Q_CAP}`, `EDG_CAP={pb.EDG_CAP}`, and `R_CAP={analogy.R_CAP}`. The PI07 limit is 5 MiB. The supplied planning figures of 48 trials and 24 concepts differ from the checked-in runner configuration. It uses the actual core defaults of {pb.N_BRTDP} trials and {analogy.R_CAP} concept slots, with {pb.K_OPT_MAX} option rows per wave.

- Wave construction visits up to `min(KW_CAP, reachable poses)` pose rows, each scanning up to `A` raw actions. With bounded linear successor state width, its expected time is `O(KW_CAP × A)` plus option sorting `O(W log W)` for `W` collected rows, and pose scratch is `O(KW_CAP + HT_KW)` plus successor and option buffers.
- Belief-DAG inference backs up at most 24 options with two outcomes each per expansion or visited node. With horizon `H` and `T` trials, trial path scans are `O(T × H × K_OPT_MAX)`. Wave enumeration is cached by physical state. The planner stores `O(BG_CAP + EDG_CAP + Q_CAP)` rows, plus must-ancestor arrays `O(BG_CAP × MA_CAP)` and bounded retained waves. Branch attribution scans at most `Q_CAP` hypotheses and uses a factored concept posterior. Complete discrete wave certification applies under the learned model. Continuous pose merging is approximate.
- Entity-analogy scoring across `P` active prototypes, `R` concepts, and width `D` uses `O(P × R × D)` work for code comparisons and `O(P × R + R²)` posterior and coupling buffers. Training uses bounded replay and optimizer work, recorded by optimizer step count and worker CPU. Parameter scalars, optimizer/anchor state, replay, persistent statistics, and scratch are separately measured above.
- Pre-freeze selection includes diagnostics, gate checks, and superseded seed invocations. Reported worker CPU measures executed work independently of sample counts. These fixed-seed quality and cost observations do not establish equal-compute superiority.

[Computation reporting](computation-reporting.md) · [Phase K.4 design](phase-k4-design.md)"""


def memory_section(science):
    arms = (FULL, MLP, TABULAR)
    rows = {arm: science[801]["arms"][arm]["persistent_bytes_breakdown"] for arm in arms}
    for seed in SEEDS:
        for arm in arms:
            if science[seed]["arms"][arm]["persistent_bytes_breakdown"] != rows[arm]:
                raise ValueError(f"persistent byte breakdown varies for {arm} on {seed}")
            if science[seed]["arms"][arm]["scratch_bytes"] != science[801]["arms"][arm]["scratch_bytes"]:
                raise ValueError(f"scratch byte accounting varies for {arm} on {seed}")
    keys = [key for key in rows[FULL] if key != "total_pi06"]
    formatted = [(key, *(f"{rows[arm][key]:,}" for arm in arms)) for key in keys]
    formatted.append(("Configuration, packing, and remaining buffers",
                      *(f'{rows[arm]["total_pi06"] - sum(rows[arm][k] for k in keys):,}' for arm in arms)))
    formatted.append(("Total PI07", *(f'{rows[arm]["total_pi06"]:,}' for arm in arms)))
    return ("Every development seed returned the same byte breakdown per backend. "
            "The inherited receipt key `total_pi06` is the K.4 runner's serialized PI07 length. "
            "Parameter counts below include trainable neural scalars. Tabular buffers are reported separately.\n\n" +
            table(("Persistent component (bytes)", "Backend 0", "Backend 1", "Backend 2"), formatted)
            + "\n\n" + table(("Backend", "Parameters", "Option-BRTDP scratch (B)", "Temporary analogy scratch (B)"),
                ((backend, f"{relcore.param_count(backend, 1):,}", f'{science[801]["arms"][arm]["scratch_bytes"]["option_brtdp"]:,}',
                  f'{science[801]["arms"][arm]["scratch_bytes"]["temp_analogy"]:,}')
                 for backend, arm in enumerate(arms)))
            + "\n\nThe scratch figures are the runner's array-accounting totals. They exclude process memory and "
              "dynamically retained wave arrays. Measured worker RSS below includes the process allocation.")


def latency_cell(record):
    if not record or not record["count"]:
        return "—"
    return " / ".join(f"{record[key]:.3f}" for key in ("p50_ms", "p95_ms", "p99_ms", "max_ms"))


def stage_work(record):
    planner = record["planner_counters"]
    counters = record["counters"]
    keys = ("goal_replans", "brtdp_trials", "kinwave_waves")
    return " / ".join(f"{n:,}" for n in [*(planner[k] for k in keys),
                                         *(counters[k] for k in ("inference_calls", "optimizer_steps"))])


def compute_sections(science, runtime):
    first = runtime[801]
    env = (f'The runtime receipts record {first["cpu_count"]} logical CPUs, {first["workers"]} workers, '
           f'a BLAS thread count of {first["threads_per_worker"]} per worker, and {first["mp_start_method"]} multiprocessing. '
           f'Python is `{first["python"]}`, NumPy is `{first["numpy"]}`, and BLAS is `{first["blas_backend"]}`. '
           f'The platform is `{first["platform"]}`. The host inspection reports AMD Ryzen 5 3600 6-Core Processor.')
    yield "## Measured computation", env
    yield "### Runner totals", table(
        ("Seed", "Runner wall (s)", "Aggregate worker CPU (s)", "Peak single worker RSS (KiB)"),
        ((seed, f'{runtime[seed]["total_wall_seconds"]:.3f}', f'{runtime[seed]["aggregate_worker_cpu_seconds"]:.3f}',
          f'{max(runtime[seed]["job_peak_rss_kib"].values()):,}') for seed in SEEDS))
    yield "### CPU by arm", table(("Job", *(str(seed) for seed in SEEDS)),
        ((ARM_NAMES[arm], *(f'{runtime[s]["job_cpu_s"]["arm/" + arm]:.3f}' for s in SEEDS)) for arm in ARMS)
    ) + "\n\n" + table(("Job", *(str(seed) for seed in SEEDS)), [
        ("Resume", *(f'{runtime[s]["job_cpu_s"]["resume/" + FULL]:.3f}' for s in SEEDS)),
    ])
    yield "### Frontier stage latency", ("Each cell gives P50 / P95 / P99 / maximum in milliseconds. "
        "The runner excludes the first ten latency samples per arm and stage. It times `select()`, "
        "including perception and decision work. These are within-stage percentiles, and the table does not "
        "pool percentiles across runs.\n\n" + "\n\n".join(
        f"#### {ARM_NAMES[arm]}\n\n" + table(
            ("Stage", *(str(seed) for seed in SEEDS)),
            ((stage, *(latency_cell(runtime[s]["latencies_ms"].get(f"{arm}/{stage}")) for s in SEEDS))
             for stage in (*MAIN, *R4))) for arm in FRONTIER))
    yield "### Frontier stage operation counts", ("Each cell gives goal replans / BRTDP trials / KinWave waves / "
        "inference calls / optimizer steps. These counts are deterministic and are reported apart from latency. "
        "Frozen clone and resume work are included in worker CPU totals. The stage operation counts are for the "
        "scheduled stage itself.\n\n" + "\n\n".join(
        f"#### {ARM_NAMES[arm]}\n\n" + table(
            ("Stage", *(str(seed) for seed in SEEDS)),
            ((stage, *(stage_work(science[s]["arms"][arm]["stages"][stage]) for s in SEEDS))
             for stage in (*MAIN, *R4))) for arm in FRONTIER))


def ledger_section(ledger):
    return (f'The ledger snapshot has **{ledger["runs"]} commands**, including **{ledger["failed_runs"]} nonzero '
            f'exits**, **{ledger["total_wall_s"]:,.3f} summed wall seconds**, **'
            f'{ledger["total_user_sys_cpu_s"]:,.3f} summed child CPU seconds**, and **'
            f'{ledger["max_rss_kib"]:,} KiB** maximum single-process RSS. The snapshot runs from '
            f'`{ledger["first"]}` to `{ledger["last"]}`. It includes the failed and superseded 801 runs. '
            "Overlapping command wall times are summed. Nonzero exits include diagnostic and Git checks. "
            "The snapshot ends before this report is rendered and committed. "
            "[Ledger summary JSON](../runs/phase_k4_dev/step-a-ledger-summary.json)\n\n"
            "<details>\n<summary>Ledger breakdown by label</summary>\n\n" +
            table(("Label", "Commands", "Nonzero exits", "Wall (s)", "Child CPU (s)"),
                  ((label, row["runs"], row["failed"], f'{row["wall_s"]:.3f}', f'{row["cpu_s"]:.3f}')
                   for label, row in sorted(ledger["by_label"].items()))) + "\n\n</details>")


def provenance(runtime):
    rev = runtime[802]["git_at_start"]["revision"]
    core = compute_core_sha256(ROOT / "src/phase_k4_core")["core_sha256"]
    sources = table(("File", "SHA-256"), ((f"`{path}`", f"`{digest}`")
                   for path, digest in sorted(runtime[802]["source_hashes"].items())))
    return f"""Step (a) evaluates the new core and its 14 scheduled development arms. This report records selection evidence for review before Step (b) or contract freeze.

The execution commit was `{rev}`. The package SHA-256 from `src.general_core.compute_core_sha256` was `{core}`. The ledgered test receipt records 73/73 passing with zero skipped, the static audit reported zero violations, and G-K4-1 through G-K4-6 all passed on seed 791.

The gate and final 801 receipts were produced on the uncommitted Step-(a) tree immediately preceding this commit. The commit preserved the existing core files. The three source hashes recorded by 801 match the committed bytes. The older receipts did not embed a K.4 package hash, so historical core continuity is supported by the recorded edit history and file metadata. The package hash above is the first independently recorded package digest in this continuation. The package digest was checked before the commit, after the commit, and after each of seeds 802, 803, and 804.

The ledger contains three invocations of 801. The first hit a `TabCore.train_align_we` signature error. The second completed after signature parity and exposed ephemeral-scope isolation and silent-setter/relational behavior that informed the next mechanical pass. The third produced the 801 receipt used here. Seeds 802 through 804 each ran once on the same clean commit with zero intervening code edits. Seed 805 and confirmations 806 through 810 remain unburned. The 801–804 aggregate includes the development seed used for selection. The 802–804 aggregate shows the untouched development seeds separately.

{sources}

[Unit-test receipt](../runs/phase_k4_dev/unit-tests.json) · [Gate receipt](../runs/phase_k4_dev/gates-791.json) · [Ledger](../runs/phase_k4_dev/dev_ledger.jsonl)
"""


def main():
    science, runtime = load_receipts()
    ledger = json.loads((OUT_DIR / "step-a-ledger-summary.json").read_text(encoding="utf-8"))
    computation = list(compute_sections(science, runtime))
    operation_counts = computation.pop()
    sections = [
        ("# Phase K.4 Step (a) development results", provenance(runtime)),
        *scientific_sections(science),
        ("### Persistent and transient memory", memory_section(science)),
        operation_counts,
        ("## Historical comparisons", historical_comparison(science)),
        ("## Theoretical computation", theoretical()),
        *computation,
        ("### Cumulative development and selection ledger", ledger_section(ledger)),
        ("## Receipts", " · ".join(f"[{seed} science](../runs/phase_k4_dev/step-a-{seed}.json.gz) · "
                                   f"[{seed} runtime](../runs/phase_k4_dev/step-a-{seed}-runtime.json)"
                                   for seed in SEEDS)),
    ]
    output = ROOT / "docs/phase-k4-step-a-results.md"
    output.write_text("\n\n".join(f"{heading}\n\n{body.strip()}" for heading, body in sections) + "\n",
                      encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
