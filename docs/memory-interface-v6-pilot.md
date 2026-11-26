# Memory interface v6 pilot: escalation on the probe seed (plan)

2026-11-26. The user asked for a smaller run than [v6](memory-interface-v6.md)'s 45 fits ("Can't we do any smaller
run???"). This pilot runs the frozen `escalate` heads unchanged (`experiments/memory_interface_v6.py`) on probe seed
520 only, heads only (no predictor, no chains), at f = 0.05 (51 told rows) and 0.8 (819), with one control:

- **`fixed`**: the same residual sense, 80/20 fit/check split and store; λ held at λ₀ = 0.64, no trials. It separates
  the escalation rule from the sense, which v6 cannot.

4 fits, `experiments/memory_interface_v6_pilot.py`, about 40 minutes wall on one GPU. Seed 520 is the selection seed
(general probe, diagnostic, the adaptive rule's check), so this is a pilot, not confirmation; v6's fresh seeds stay
unread. If the pilot leads to changing `escalate`, that is a v6 amendment before its main run.

## Readings (fixed before the run)

Heads at threshold 0, per family (perm, parity, cond) and kind (map, set), on untold rows unless stated.

- **Mechanics**: λ at the end, trials started and kept, with the families of their relations; store rows; combined
  told exact.
- **`holds at 51`**: at f = 0.05 no perm relation kept a trial.
- **`relaxes for parity at 819`**: at f = 0.8 some parity relation kept a trial.
- **`escalation helps parity`**: `escalate` parity map exact at 0.8 ≥ `fixed`'s + 0.10.
- **`escalation costs nothing at 51`**: `escalate` perm map exact at 0.05 ≥ `fixed`'s − 0.02.
- Context, not a mark: the adaptive rule on the same seed and world (reports `memory-interface-v6-lambda-check-f*`;
  heads told map exact 0.55 at 51 rows, 0.70 at 819, all relations together).

**Expected [hypothesis]**: `holds at 51` and `escalation costs nothing at 51` pass; at 819 the outcome is open. The
likeliest failure is that halving from 0.64 moves parity's check rows too little within two checks, so trials are
reverted and `escalate` equals `fixed`.

## Computation

Runtime in `reports/memory-interface-v6-pilot-runtime.json` (heads wall and check wall per fit).
