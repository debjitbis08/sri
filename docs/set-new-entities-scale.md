# Fold-in: holding scale, norm decoder, weak mapping (follow-up)

2026-11-10. A follow-up to the [undetached fold-in](set-new-entities-undetached.md). It checks that doc's three
options; the user asked me to decide and check them. This is descriptive, not a frozen contract. Outcome labels use
new entities v1's criteria and precedence, as descriptive labels. The plan below was fixed before the run, and
results are added after it.

## Arms

All arms use v1's optimizer, batch, 1/9 replay, sizes 0–8 and query distribution. The setting is the `detached` world
with every fact told and seeds 450–453, unless stated otherwise.

| Arm | Option | Base | Loss | Scale | Start | Updates |
|---|---|---|---|---|---|---|
| `full-normfix` | 1 | d384 std | BCE + undetached mapping | held | random | 9,000 (2,250, 9,000) |
| `full-normfix` attached | 1 | d384 std | same, `outgoing-attached` world | held | random | 9,000 |
| `full-normfix-warm` | 1 | d384 std | same | held | v1 bce codes | 2,250 |
| `detached-normfix` | 1, control | d384 std | base loss (detached mapping) | held | random | 9,000 |
| `count-full` | 2 | d256 count, norm decoder | BCE + undetached count mapping | free | random | 9,000 |
| `bce-then-map-0.1` | 3 | d384 std | BCE + 0.1 × detached mapping | free | v1 bce codes | 2,250 |
| `bce-then-map-0.01` | 3 | d384 std | BCE + 0.01 × detached mapping | free | v1 bce codes | 2,250 |

- **Scale held:** after initialization and after every Adam step, each new code is rescaled to the median norm of
  its class's trained codes. Only base statistics are used, and there is no weight to choose.
- **`count-full`:** the target is Yc·E (count targets), as in that base's training, but not detached.
- **Option 3's two weights** are both reported. Neither is selected, so this is a two-point sweep, not a tuned arm.
- **Streams:** init and query streams use arm indices 5–11, new for this follow-up.
- **Option-1 control:** the control separates "hold scale" from "undetach". If `detached-normfix` places as well as
  `full-normfix`, scale alone was the obstacle.

## Reads

- v1's `evaluate` at every snapshot: P1, P2, T, C′, R and J (attached only), and the descriptive outcome over ≥ 3 of 4
  seeds.
- The post hoc's margins: true-pair fraction above τ, projection gain and class norms.
- The base-loss value under that base's mapping form, split into BCE and mapping.

## Expectations

- **Option 1:** with the undetached mapping already at gain 0.8–0.9, holding scale should lift true scores above τ.
  If T also stays low (0.00–0.29 in the undetached run), this is the best candidate. Risk: held norms can raise false
  scores, which would hurt R.
- **Option 2:** the norm decoder's score v·e/‖e‖² does not change when every code is scaled together, so collapse
  should matter less. v1's d256 fold-in did not place under either loss (best 0.66–0.78), so capacity at d = 256 may
  still limit it.
- **Option 3:** the post hoc showed a full-weight mapping pulls bce codes to fold-in's point within 2,250 updates. A
  weak term may keep placement; what it adds to T is open.

## Computation

- Per seed: 4 fits of 9,000 updates and 3 of 2,250, so 28 fits over 4 seeds.
- At 15–20 ms per update, that is about 16 × 160 s + 12 × 40 s ≈ 51 CPU minutes, on 5 workers.
- Rescaling costs O(n_new · d) per step, which is negligible.
- Codes go in `runs/` (ignored by git), with hashes in the report. Costs go in
  `reports/set-new-entities-scale-runtime.json`.

## Results

Run 2026-11-10: 28 fits, 768 s wall on 5 workers. Report `reports/set-new-entities-scale.json.gz`. Ranges are over
seeds; "above τ" is the single-start true-pair fraction over structural relations. The runtime file's
`doc_sha256_at_run` is this doc before this section was added.

### Headline

- **Option 1 works partly, and needs both of its parts.** An undetached mapping with code norms held at their class
  median places most of the copy, and the learned gates type it, for the first time in one arm. The norm hold is
  given each new entity's class: this is class-identity assistance, so its T result is not unassisted type transfer
  (see finding 3).
  - With the same norm hold, the detached mapping stays at fold-in's half-gain failure.
  - None of the three options gives "placed" in ≥ 3 of 4 seeds.
- **Option 2 types new codes at d = 256 but costs retention.**
- **Option 3 adds nothing:** at a weight that keeps placement, the mapping term barely moves the codes.

| Arm (updates) | P1 | P2 | above τ | `child` above τ | T false meaningless | T pass | R changed (oracle) | Outcome |
|---|---|---|---|---|---|---|---|---|
| v1 `fold-in` (2,250) | 0.69–0.72 | 0.59–0.65 | 0.65–0.70 | 0 | 0.47–0.61 | 0/4 | 0.016–0.019 | not placed |
| v1 `fold-in-bce` (2,250) | 0.98–0.99 | 0.98–0.995 | 1.00 | 1.00 | 0.32–0.57 | 0/4 | 0.015–0.022 | placed, with interference |
| `full-normfix` (2,250) | 0.78–0.92 | 0.77–0.85 | 0.69–0.89 | 0.00–0.29 | 0.01–0.12 | 1/4 | 0.012–0.031 | not placed |
| `full-normfix` (9,000) | 0.86–0.99 | 0.89–0.98 | 0.80–1.00 | 0.71–1.00 | 0.00–0.11 | 2/4 | 0.012–0.034 | not placed (P1, P2, T in 2/4) |
| `full-normfix` attached (9,000) | 0.89–0.92 | 0.84–0.89 | 0.88–0.92 | 0.32–0.61 | 0.00–0.06 | 2/4 | 0.025–0.032 | not placed |
| `full-normfix-warm` (2,250) | 0.92–0.98 | 0.87–0.94 | 0.92–0.97 | 0.50–0.82 | 0.00–0.02 | **3/4** | 0.011–0.025 | not placed (P1 2/4) |
| `detached-normfix` (9,000) | 0.82–0.83 | 0.69–0.75 | 0.78–0.82 | 0 | 0.15–0.47 | 0/4 | 0.010–0.014 | not placed |
| `count-full`, d256 (9,000) | 0.85–0.92 | 0.74–0.89 | 0.83–0.90 | 0.93–1.00 | **0.00** | **4/4** | 0.025–0.063 | not placed |
| `bce-then-map-0.1` | 0.89–0.91 | 0.81–0.84 | 0.85–0.87 | 0.00–0.14 | 0.36–0.56 | 0/4 | 0.016–0.021 | not placed |
| `bce-then-map-0.01` | 0.99 | 0.99 | 1.00 | 1.00 | 0.14–0.42 | 0/4 | 0.014–0.019 | placed, with interference |

C′ passes nowhere. J (attached, `full-normfix`, 9,000) gives hop 0.94–0.97 and chain 0.94–0.99.

### Findings

1. **Gain needs the undetached mapping, and scale needs the norm hold.**
   - `parent` projection gain:
     - 0.52–0.60 with the detached mapping, held or not;
     - 0.83–0.90 undetached and free, where the codes collapse;
     - 0.85–0.95 undetached and held.
   - `parent` is above τ in every `full-normfix` seed (1.00), against 0.14–0.89 for `detached-normfix`.
   - Each change alone fails; together they reach P1 0.86–0.99 by 9,000 updates and are still rising (0.78–0.92 at
     2,250).
2. **The remaining shortfall is `child`, plus `made-in` in some seeds.**
   - `child` gain is 0.66–0.83, against 0.84–0.87 for trained copy 7, and its trained margin is the smallest
     (+1.6–2.0).
   - `made-in` falls below τ in 1–2 seeds (0.06–1.00); the class median makes objects 0.94 of the trained median,
     smaller than v1's placed bce codes (1.2–1.4).
   - Started from bce codes, the same loss keeps P1 at 0.92–0.98, with `child` at 0.50–0.82.
3. **Type transfer comes with satisfying the mapping, with class assistance in the norm-held arms.**
   - **Assistance:** `full-normfix` rescales each new code to its own class's median trained norm. So fitting is
     given each new entity's class. The gates read a scale-free profile (‖M_r x‖ / ‖x‖), so the norm itself does not
     enter their input, but the class-dependent norm shapes where the codes settle. Its T results are therefore
     *class-assisted*.
   - **Without class assistance:** the undetached run without a norm hold (false meaningless 0.00–0.29) and
     `count-full` (T 4/4) were given no class information beyond v1's.
   - False meaningless is 0.00–0.12 in every `full-normfix` arm, against 0.30–0.61 for v1's arms.
   - T passes in 3 of 4 seeds for `full-normfix-warm`, and in all 4 for `count-full`.
   - Arms that leave the mapping violated (detached, or weight ≤ 0.1) keep false meaningless at 0.14–0.56.
   - This confirms the undetached run's side read: the profile mismatch comes from violating the mapping.
   - The class-mean z difference for people stays at 1.0–1.5 SD under `full-normfix`, so the gates' decisions
     transfer even though the mean profile is not matched.
4. **The norm decoder (option 2) types every seed and places better than any d = 256 arm before.**
   - P1 is 0.85–0.92 at 9,000 updates (v1 d256 best 0.66–0.78), with `child` at 0.93–1.00.
   - But false scores reach τ: the highest false `parent` score is −0.15 to +0.75 relative to τ.
   - 2.5–12% of unaffected old queries change, and `owns` is below τ for 38–75% of true pairs.
   - Codes shrink first (0.5 of trained at 2,250) and grow back (0.73–0.98 at 9,000).
5. **A weak mapping (option 3) is BCE with a small change.**
   - At weight 0.01 the mapping loss stays at 0.14–0.19 (bce codes: 0.19–0.25), and placement holds (0.99).
   - T and R are as for `fold-in-bce`.
   - At 0.1 it already drops `child` (0.00–0.14).
6. **Retention fails in every arm.** 1.0–3.4% of unaffected old queries change at d = 384, and up to 12% at d = 256.
   It is unaffected by which option is used.

### Decision

**Option 1 is the direction**: an undetached mapping with the norm held at the class median. It is the only arm that
gets placement and (class-assisted) type transfer together at d = 384, and both of its parts are needed. It is not
yet a pass:
- P1 passes in 2 of 4 seeds at 9,000 updates, and `child` is the weak relation;
- R fails, as in every arm.

Option 2 is a secondary line: d = 256 typing works, but retention is poor. Option 3 is dropped.

### Open (the user's choice)

1. **`full-normfix` longer, or from bce codes:** the 2,250 → 9,000 trend and the warm start both point up. A longer
   read (e.g. 20,000 updates) would show whether `child` gets there.
2. **Per-entity norm targets** instead of class medians: for example, the norm of the analogous position in trained
   copies. This may close the `child` and `made-in` gaps. It uses analog information, so it would be a reference arm.
3. **Retention**, which fails across every option: targeted old-answer negatives or more replay.

### Computation

- 768 s wall on 5 workers; 3,730 worker CPU seconds; peak RSS 0.77 GB per worker.
- 15–21 ms per update.
- No selection: option 3's two weights are both reported, and norm targets are base statistics.
