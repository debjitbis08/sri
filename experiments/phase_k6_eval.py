"""Stage 2 startup regressions and deterministic gate receipts."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from experiments import phase_k3_contract as K3, phase_k4_gates as K4
from experiments import phase_k5_agent as K5, phase_k5_curiosity as K5C
from experiments import phase_k5_outcome_curiosity as K5O
from experiments import phase_k6_worlds as W
from experiments.phase_k5_validation import workload, write
from experiments.phase_k6_baseline import _aggregate, _classify_outcome
from experiments.k6_cost_ledger import DEVELOPMENT_SEEDS, GATE_SEED, REGRESSION_SEED, SMOKE_SEED
from src.phase_k4_core import persist
from src.phase_k5_core import curiosity as C
from src.phase_k6_core.agent import ACTIVE, OFF, Agent
from src.phase_k6_core.counter import EVENTS, EVT_INC, EVT_DEC, EVT_NULL, rollout, stop
from src.phase_k6_core.grounding import (
    A_TARGETS, B1_TARGETS, B2_TARGETS, K_B1, K_B2, MotionGrounder, TallyGrounder, commands, mapped_events,
)
from src.phase_k6_core.interface import EventClient

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/phase_k6"
CORE = ROOT / "src/phase_k6_core"
HYPOTHESES = ("valid_pickup", "any_hand_empty", "consumed_deposit", "any_toggle_at_box")
ARMS = ("k6_full_frozen_cnt", "k6_full_plastic_cnt", "k6_counter_reset")
STRATA = ("grounding", "transfer", "extrapolation", "interleaved", "paired_probes")
HOLDOUT_SEEDS = (*DEVELOPMENT_SEEDS, SMOKE_SEED)


def make_agent(seed, mode=ACTIVE, **kwargs):
    return Agent(K4._agent(seed, use_entity_analogy=0), W.D, mode, seed=seed, **kwargs)


def shared_checkpoint(run, counter, runtime):
    familiar = K5.PerceptionRun(run.seed)
    familiar.basis, familiar.palette = run.basis, run.palette
    # K.6 assigns the familiar room its own schema substream.
    familiar.familiar_schema = W.G.make_gschema(W.rng(run.seed, 2, 0), n_dist=0, opaque_frame=False)
    historical, prep = K5.prepare(familiar, runtime)
    agent = make_agent(run.seed)
    agent.restore(historical, ACTIVE)
    agent.counter.restore(counter.export())
    blob = agent.export_k6()
    clone = make_agent(run.seed)
    clone.restore_k6(blob, ACTIVE)
    copy = clone.export_k6()
    delta = float(np.max(np.abs(clone.counter.counter_params - counter.counter_params)))
    assert persist.sha256(copy) == persist.sha256(blob) and delta == 0 and len(blob) < 5 * 1024 ** 2
    return blob, {"sha256": persist.sha256(blob), "bytes": len(blob), "max_delta_theta": delta,
                  "preparation": prep}


def clone_agent(seed, blob, arm):
    agent = make_agent(seed)
    agent.restore_k6(blob, OFF if arm == "k6_appearance_off_b2" else ACTIVE)
    agent.counter.freeze_counter = int(arm in ("k6_full_frozen_cnt", "k6_appearance_off_b2"))
    if arm == "k6_counter_reset":
        agent.counter.reset_counter_params(seed)
    return agent


def execute(world, action):
    obs, _, _ = world.step(int(action))
    return obs


def train_tally(make_world, grounder, counter, seed, observed=None):
    trials = np.zeros((10, 3), dtype=np.int64)
    for key in range(10):
        target = -1 if key < 3 else 1
        world = make_world(target, key, train_mode=True)
        available, done = commands(world.observe().acts)
        action = available[(key if key < 3 else key - 3) % available.size]
        execute(world, action)
        trials[key] = action, target, execute(world, done).flags[2]
    if observed is not None:
        observed["action_probes"] = trials.tolist()
    grounder.bind_roles(available, trials)

    examples = np.ones((30, grounder.vis_model_a.size))
    labels = np.empty(30)
    for i in range(30):
        world = make_world(1, 10 + i, train_mode=True)
        obs = world.observe()
        examples[i, :-1] = obs.feat[1]
        execute(world, grounder.roles[EVT_INC])
        result = execute(world, commands(obs.acts)[1])
        labels[i] = 1 if result.flags[1] else -1
    grounder.fit_visual(examples, labels)

    gen = np.random.default_rng(seed)
    histories = np.zeros((80, 32, 3))
    lengths = np.zeros(80, dtype=np.int64)
    targets = np.empty(80, dtype=np.int64)
    signs = np.empty(80, dtype=np.int64)
    work = np.zeros(3, dtype=np.int64)
    for i in range(80):
        target = A_TARGETS[i % len(A_TARGETS)]
        world = make_world(target, 40 + i, train_mode=True)
        obs = world.observe()
        done = commands(obs.acts)[1]
        force = int(gen.integers(1, obs.flags[-1]))
        prefix = int(gen.integers(1, min(force, 8) + 1))
        counter.begin_episode()
        for step in range(force):
            if step >= prefix and counter.should_stop(target):
                break
            if gen.random() < 0.2:
                action = grounder.roles[gen.integers(EVT_DEC, EVT_NULL + 1)]
            elif step < prefix:
                action = grounder.roles[gen.integers(3)]
            else:
                action = grounder.choose(counter, target)
            event = grounder.event(obs.feat[1], action)
            histories[i, step] = event
            counter.step(event)
            obs = execute(world, action)
            lengths[i] += 1
        result = execute(world, done)
        targets[i], signs[i] = target, result.flags[2]
        work += counter.fit_signed(histories[:i + 1], lengths[:i + 1], targets[:i + 1], signs[:i + 1])
    return trials, labels, lengths, targets, signs, work


def train_motion(make_world, grounder, counter):
    raw = np.zeros((K_B1, 32, 2), dtype=np.int64)
    histories = np.zeros((K_B1, 32, 3))
    lengths = np.zeros(K_B1, dtype=np.int64)
    solved = np.zeros(K_B1, dtype=bool)
    scores = np.zeros((K_B1, 6), dtype=np.int64)
    scored = 0
    targets = np.asarray(B1_TARGETS)
    for i, target in enumerate(targets):
        world = make_world(target, 200 + i)
        obs = world.observe()
        grounder.begin_episode(obs.acts, obs.disc, obs.focal[0], target)
        counter.begin_episode()
        while True:
            action = grounder.select(counter, target, obs.flags[-1])
            obs = execute(world, action)
            if action == grounder.done:
                break
            moved = grounder.observe(action, obs.disc, obs.focal[0])
            raw[i, lengths[i]] = action, moved
            counter.step(grounder.event(action, obs.disc))
            lengths[i] += 1
        solved[i] = obs.flags[1]
        grounder.end_episode(counter.counter_params, raw[i, :lengths[i]], target, solved[i])
        scores[i] = grounder.scores
        for j in range(i + 1):
            histories[j, :lengths[j]] = mapped_events(raw[j, :lengths[j]], grounder.hypotheses[grounder.selected])
        scored += counter.fit_binary(histories[:i + 1], lengths[:i + 1], targets[:i + 1], solved[:i + 1])
    return raw, lengths, solved, scores, scored


def truth_event(world_id, world, action):
    if world_id == 1 and world.last_moved:
        return EVT_INC if action == world.action_id(W.B1_POS) else EVT_DEC
    if world_id == 2 and world.last_event == W.EVENT_VALID_DEPOSIT:
        return EVT_INC
    return EVT_NULL


def outcome(world, **extra):
    return dict(_classify_outcome(world), target=world.target_n, episode_key=world.episode_key,
                steps=world.steps, emitted_done=bool(world.emitted_done), **extra)


def a_episode(world, counter, grounder, prefix=()):
    obs = world.observe()
    done = commands(obs.acts)[1]
    counter.begin_episode()
    actions = iter(prefix)
    while not world.done:
        action = next(actions, None)
        if action is None:
            action = done if counter.should_stop(obs.prompt[0]) else grounder.choose(counter, obs.prompt[0])
        if action != done:
            counter.step(grounder.event(obs.feat[1], action))
        obs = execute(world, action)
    return outcome(world)


def b1_episode(world, counter, grounder, prefix=(), oracle=False):
    obs = world.observe()
    done = commands(obs.acts)[1]
    pair = (grounder.hypotheses[grounder.selected] if not oracle else
            np.array([world.action_id(W.B1_POS), world.action_id(W.B1_NEG)]))
    counter.begin_episode()
    actions = iter(prefix)
    while not world.done:
        action = next(actions, None)
        if action is None:
            action = done if counter.should_stop(obs.prompt[0]) else pair[int(counter.residual(obs.prompt[0]) > 0)]
        obs = execute(world, action)
        if action != done:
            counter.step(EVENTS[truth_event(1, world, action)] if oracle else grounder.event(action, obs.disc))
    return outcome(world)


def b2_episode(world, agent, prefix=(), oracle=False, calibration=False):
    obs = world.observe()
    client = EventClient(agent)
    client.begin()
    done = commands(obs.acts)[1]
    signatures, truth = [], []
    wrong_tries = 0
    decoy_deliveries = 0
    actions = iter(prefix)
    while not world.done:
        forced = next(actions, None)
        if forced is None:
            action = done if calibration and obs.flags[-1] == 1 else client.select(obs, query=calibration, reference=oracle)
        else:
            client.prepare(obs)
            client.force(forced)
            action = forced
        count_before = agent.counter.state.copy()
        carried = world.carry
        obs = execute(world, action)
        if action == done:
            break
        client.observe(obs)
        signatures.append(agent.signature.copy())
        event = truth_event(2, world, action)
        truth.append(event)
        if event == EVT_INC and carried >= 0 and world.roles[carried] != W.KEY:
            decoy_deliveries += 1
        if oracle:
            agent.counter.state[:] = count_before
            agent.counter.step(EVENTS[event])
        if agent.ep.outcome in (2, 3) or world.last_event == W.EVENT_REJECTED_DELIVERY:
            wrong_tries += 1
    client.end()
    edges = int(agent.plan_curiosity.outcome_work[4]) if agent.plan_curiosity is not None else 0
    return outcome(world, expensive_errors=world.expensive_errors, wrong_tries=wrong_tries,
                   decoy_deliveries=decoy_deliveries,
                   curiosity_extensions=agent.curiosity_extensions.tolist(),
                   edge_checks=edges, signatures=np.asarray(signatures).reshape(-1, 4).tolist(),
                   oracle_events=truth)


def calibrate_b2(run, agent):
    signatures = np.zeros((K_B2, 160, 4), dtype=bool)
    lengths = np.zeros(K_B2, dtype=np.int64)
    solved = np.zeros(K_B2, dtype=bool)
    records = []
    scored = 0
    targets = np.asarray(B2_TARGETS)
    for i, target in enumerate(targets):
        record = b2_episode(run.world_b2(i, target, 300 + i), agent, calibration=True)
        records.append(record)
        lengths[i] = len(record["signatures"])
        solved[i] = record["solved"]
        signatures[i, :lengths[i]] = np.asarray(record["signatures"]).reshape(-1, 4)
        scored += agent.end_calibration(signatures[:i + 1], lengths[:i + 1], targets[:i + 1], solved[:i + 1])
        record["surviving_hypotheses"] = [name for name, keep in zip(HYPOTHESES, agent.consistent) if keep]
    return {"episodes": records, "rates": _aggregate(records), "delivery": agent.delivery.tolist(),
            "eliminated": [name for name, keep in zip(HYPOTHESES, agent.consistent) if not keep],
            "event": HYPOTHESES[agent.event_index] if agent.event_index >= 0 else None,
            "coordinate_candidates": scored}


def group(records, paired=False):
    result = _aggregate(records)
    result["episodes"] = records
    if paired:
        result["paired_probe_accuracy"] = sum(
            a["solved"] and b["solved"] and a["first_decision_done"] and not b["first_decision_done"]
            for a, b in zip(records[::2], records[1::2], strict=True)) / 4
    return result


def paired(run, world_id, evaluate):
    make_pair = (run.paired_probe_a, run.paired_probe_b1, run.paired_probe_b2)[world_id]
    records = []
    for i in range(4):
        for world, prefix in make_pair(i):
            record = evaluate(world, prefix)
            record["first_decision_done"] = bool(record["emitted_done"] and record["steps"] == len(prefix) + 1)
            records.append(record)
    return group(records, paired=True)


def evaluate_a(run, counter, grounder):
    result = {}
    for label, targets, start in (("grounding", (-2, -1, 0, 1, 2, 3), 700),
                                  ("extrapolation", (-5, -4, 4, 5), 750)):
        result[label] = group([a_episode(run.world_a(n, start + i), counter, grounder)
                               for i, n in enumerate(targets)])
    prefixes = ((1, 1, -1, -1), (1, 1, 1, -1), (-1, 1, 0), (1, -1, 1, 1, -1),
                (-1, -1, 1), (0, 1, 0, -1), (-1, 0, -1, 1), (1, -1, 0, 1))
    records = []
    ordered = (W.A_REMOVE, W.A_SKIP, W.A_ACCEPT)
    for i, prefix in enumerate(prefixes):
        world = run.world_a(sum(prefix), 770 + i, forced_stream=[1] * len(prefix))
        records.append(a_episode(world, counter, grounder, [world.action_id(ordered[x + 1]) for x in prefix]))
    result["interleaved"] = group(records)
    result["paired_probes"] = paired(run, 0, lambda world, prefix: a_episode(world, counter, grounder, prefix))
    return result


def evaluate_b1(run, counter, grounder, oracle=False):
    result = {}
    for label, targets, start, bumps in (("grounding", (-2, -1, 1, 2), 800, (0,)),
                                         ("transfer", (-3, 3), 820, (1,)),
                                         ("extrapolation", (-5, -4, 4, 5), 840, (1, 2))):
        result[label] = group([b1_episode(run.world_b1(n, start + i, bump_steps=set(bumps)),
                                          counter, grounder, oracle=oracle) for i, n in enumerate(targets)])
    records = []
    for i, (target, prefix) in enumerate(((0, (1, 1, -1)), (1, (-1, 1, 1)), (-1, (1, -1, -1)),
                                          (0, (-1, -1, 1)))):
        world = run.world_b1(target, 860 + i, bump_steps={1})
        ids = [world.action_id(W.B1_POS if step > 0 else W.B1_NEG) for step in prefix]
        records.append(b1_episode(world, counter, grounder, ids, oracle))
    result["interleaved"] = group(records)
    result["paired_probes"] = paired(run, 1, lambda w, p: b1_episode(w, counter, grounder, p, oracle))
    return result


def evaluate_b2(run, agent, oracle=False):
    blob = agent.export_k6()
    result = {}
    for label, targets, start in (("grounding", (1, 2), 900), ("transfer", (3,), 940),
                                  ("extrapolation", (4, 5), 960)):
        records = []
        for i, target in enumerate(targets):
            for layout in range(4):
                agent.restore_k6(blob, agent.mode)
                records.append(b2_episode(run.world_b2(layout, target, start + 4 * i + layout), agent, oracle=oracle))
        result[label] = group(records)

    def run_pair(world, prefix):
        agent.restore_k6(blob, agent.mode)
        return b2_episode(world, agent, prefix, oracle=oracle)

    result["paired_probes"] = paired(run, 2, run_pair)
    return result


def matched_b2(run, agent):
    """Evaluator-controlled matched transitions, with normal agent observation."""
    blob = agent.export_k6()
    records = []
    for i, (role, primitive, event) in enumerate(((W.KEY, W.B2_TOG, W.EVENT_VALID_DEPOSIT),
                                                   (W.KEY, W.B2_DROP, W.EVENT_FLOOR_DROP),
                                                   (W.HEAVY, W.B2_TOG, W.EVENT_REJECTED_DELIVERY))):
        agent.restore_k6(blob, agent.mode)
        world = run.world_b2(0, 1, 9300 + i)
        item = int(np.flatnonzero(world.roles == role)[0])
        world.pos = world.item_pos[item] - W.G.DIRS[1]
        world.ori = 1
        client = EventClient(agent)
        client.begin()
        client.prepare(world.observe())
        client.force(world.action_id(W.B2_PICK))
        client.observe(execute(world, world.action_id(W.B2_PICK)))
        if primitive == W.B2_TOG:
            world.pos = world.box_pos - W.G.DIRS[1]
        client.prepare(world.observe())
        client.force(world.action_id(primitive))
        client.observe(execute(world, world.action_id(primitive)))
        client.end()
        predicted = bool(agent.signature[agent.event_index]) if agent.event_index >= 0 else None
        records.append({"expected_event": event, "observed_event": world.last_event,
                        "predicted_increment": predicted, "signature": agent.signature.tolist(),
                        "passed": world.last_event == event and predicted == (event == W.EVENT_VALID_DEPOSIT)})
    return {"episodes": records, "passed": sum(row["passed"] for row in records)}


def direct_interface(counter):
    probes = [([channel] * n, sign * n)
              for channel, sign in ((EVT_INC, 1), (EVT_DEC, -1)) for n in range(1, 9)]
    probes += [([0, 0, 1, 1], 0), ([0, 1, 0, 0, 1], 1), ([1, 1, 0], -1),
               ([0] + [2] * 20 + [0], 2), ([1] + [2] * 20 + [0], 0)]
    params = counter.counter_params
    return [{"symbols": seq, "target": target, "decoded": float(params[4] * rollout(params, EVENTS[seq])),
             "passed": bool(stop(params, rollout(params, EVENTS[seq]), target))} for seq, target in probes]


def train_world_a(run, observed=None):
    agent = make_agent(run.seed)
    grounder = TallyGrounder()
    trials, labels, lengths, targets, signs, work = train_tally(
        run.world_a, grounder, agent.counter, run.seed, observed)
    return agent.counter, grounder, {
        "action_probes": trials.tolist(), "visual_labels": labels.tolist(), "counter_lengths": lengths.tolist(),
        "targets": targets.tolist(), "terminal_signs": signs.tolist(), "optimizer_iterations": int(work[0]),
        "objective_evaluations": int(work[1]), "nonconverged_fits": int(work[2]),
        "counter_params": agent.counter.counter_params.tolist(),
    }


def motion_calibration(run, counter):
    grounder = MotionGrounder()
    raw, lengths, solved, scores, scored = train_motion(run.world_b1, grounder, counter)
    records = []
    for i, target in enumerate(B1_TARGETS):
        # Hidden displacement is derived here only for reporting, using the
        # frozen simulator action roles on the recorded trajectory.
        pos = int(run.world_b1(target, 200 + i).action_id(W.B1_POS))
        neg = int(run.world_b1(target, 200 + i).action_id(W.B1_NEG))
        rows = raw[i, :lengths[i]]
        disp = int(np.sum(rows[:, 1] * ((rows[:, 0] == pos).astype(int) - (rows[:, 0] == neg))))
        records.append({"target": target, "steps": int(lengths[i]) + 1, "solved": int(solved[i]),
                        "timeout": 0, "under": int(not solved[i] and disp < target),
                        "over": int(not solved[i] and disp > target), "trajectory": rows.tolist(),
                        "scores": scores[i].tolist()})
    return grounder, {"episodes": records, "rates": _aggregate(records), "motion": grounder.motion.tolist(),
                      "selected": grounder.hypotheses[grounder.selected].tolist(),
                      "moved_seen": grounder.moved_seen.tolist(), "tested_count": grounder.tested_count.tolist(),
                      "fallback": bool(grounder.contradicted.all()), "coordinate_candidates": scored}


def same_history(run, blob, frozen, grounder, box):
    diagnostic = {}
    for name, world_id, targets, width in (("b1", 1, B1_TARGETS, 32), ("b2", 2, B2_TARGETS, 160)):
        calibration = frozen[name]["calibration"]["episodes"]
        histories = np.zeros((4, width, 3))
        lengths = np.zeros(4, dtype=np.int64)
        solved = np.array([row["solved"] for row in calibration], dtype=bool)
        for i, row in enumerate(calibration):
            if world_id == 1:
                world = run.world_b1(row["target"], 200 + i)
                seq = []
                for action, _ in row["trajectory"]:
                    execute(world, action)
                    seq.append(truth_event(1, world, action))
            else:
                seq = row["oracle_events"]
            lengths[i] = len(seq)
            histories[i, :lengths[i]] = EVENTS[seq]
        record = {}
        for arm in ("k6_full_frozen_cnt", "k6_counter_reset"):
            agent = clone_agent(run.seed, blob, arm)
            if world_id == 2:
                agent.restore_k6(box, ACTIVE)
                agent.counter.freeze_counter = int(arm == "k6_full_frozen_cnt")
                if not agent.counter.freeze_counter:
                    agent.counter.reset_counter_params(run.seed)
            scored = 0
            for i in range(1, 5):
                scored += agent.counter.fit_binary(histories[:i], lengths[:i], np.asarray(targets[:i]), solved[:i])
            evaluate = (evaluate_b1(run, agent.counter, grounder, oracle=True) if world_id == 1 else
                        evaluate_b2(run, agent, oracle=True))
            record[arm] = {key: evaluate[key] for key in ("transfer", "extrapolation", "paired_probes")}
            record[arm]["coordinate_candidates"] = scored
        diagnostic[name] = record
    return diagnostic


def perfect(block, labels):
    return all(block[label]["solve_rate"] == 1. for label in labels)


def beats(active, control):
    return all(active[key]["solve_rate"] > control[key]["solve_rate"] for key in ("transfer", "extrapolation")) and (
        active["paired_probes"]["paired_probe_accuracy"] > control["paired_probes"]["paired_probe_accuracy"])


def gate(seed, runtime, receipt, receipt_path=None):
    run = W.K6Run(seed)
    audit = K4.PJR.verify_language_independence(CORE)
    receipt["static_audit"] = audit
    if not audit["passed"]:
        return False
    observed = receipt.setdefault("training", {})
    with K5.phase(runtime, "world_a_training"):
        counter, grounder, training = train_world_a(run, observed)
    receipt["training"] = training
    direct = direct_interface(counter)
    receipt["direct_interface"] = direct
    direct_passed = all(row["passed"] for row in direct)
    if not direct_passed and seed not in HOLDOUT_SEEDS:
        return False
    with K5.phase(runtime, "world_a_evaluation"):
        a = evaluate_a(run, counter, grounder)
    receipt["world_a"] = a
    if not direct_passed:
        receipt["blocked_stage"] = "direct_a_to_b_interface"
        receipt["gates"] = {
            "G-K6-1": perfect(a, ("grounding", "extrapolation", "interleaved"))
            and a["paired_probes"]["paired_probe_accuracy"] == 1.,
            "G-K6-2": None,
            "G-K6-3": None,
        }
        return False
    with K5.phase(runtime, "shared_checkpoint"):
        blob, artifact = shared_checkpoint(run, counter, runtime)
    receipt["checkpoint"] = artifact
    arms = receipt["arms"] = {}
    for arm in (*ARMS, "k6_appearance_off_b2"):
        arms[arm] = record = {}
        print(arm, flush=True)
        if arm in ARMS:
            with K5.phase(runtime, arm + "_b1_calibration"):
                agent = clone_agent(seed, blob, arm)
                before = agent.counter.counter_params.copy()
                motion, calibration = motion_calibration(run, agent.counter)
            with K5.phase(runtime, arm + "_b1_evaluation"):
                post = evaluate_b1(run, agent.counter, motion)
                record["b1"] = dict(calibration=calibration, strata=post,
                                    max_delta_theta=float(np.max(abs(before - agent.counter.counter_params))))
                if arm == ARMS[0]:
                    frozen_grounder = motion
        with K5.phase(runtime, arm + "_b2_calibration"):
            agent = clone_agent(seed, blob, arm)
            before = agent.counter.counter_params.copy()
            calibration = calibrate_b2(run, agent)
        with K5.phase(runtime, arm + "_b2_evaluation"):
            if arm == ARMS[0]:
                frozen_box = agent.export_k6()
            post = evaluate_b2(run, agent)
            record["b2"] = dict(calibration=calibration, strata=post, matched=matched_b2(run, agent),
                                max_delta_theta=float(np.max(abs(before - agent.counter.counter_params))))
        write(receipt_path or OUTPUT / "gate-821.json", receipt)
    frozen, reset = arms[ARMS[0]], arms[ARMS[2]]
    with K5.phase(runtime, "same_history"):
        same = same_history(run, blob, frozen, frozen_grounder, frozen_box)
    arms["k6_same_history_diag"] = same
    b1, b2 = frozen["b1"]["strata"], frozen["b2"]["strata"]
    wrong = [sum(r["wrong_tries"] for block in arms[arm]["b2"]["strata"].values() for r in block["episodes"])
             for arm in (ARMS[0], "k6_appearance_off_b2")]
    clean = all(r["expensive_errors"] == r["decoy_deliveries"] == 0
                for block in b2.values() for r in block["episodes"])
    receipt["gates"] = {
        "G-K6-1": perfect(a, ("grounding", "extrapolation", "interleaved"))
        and a["paired_probes"]["paired_probe_accuracy"] == 1.,
        "G-K6-2": perfect(b1, STRATA[:-1]) and b1["paired_probes"]["paired_probe_accuracy"] == 1.
        and beats(b1, reset["b1"]["strata"]) and beats(same["b1"][ARMS[0]], same["b1"][ARMS[2]])
        and frozen["b1"]["max_delta_theta"] == 0.,
        "G-K6-3": perfect(b2, STRATA[:3]) and b2["paired_probes"]["paired_probe_accuracy"] == 1.
        and frozen["b2"]["matched"]["passed"] == 3 and clean and beats(b2, reset["b2"]["strata"])
        and wrong[0] < wrong[1] and frozen["b2"]["max_delta_theta"] == 0.
        and frozen["b2"]["calibration"]["eliminated"] == [HYPOTHESES[i] for i in (0, 1, 3)],
    }
    receipt["appearance_wrong_tries"] = wrong
    return all(receipt["gates"].values())


def regressions(seed, runtime, receipt):
    from experiments import phase_k3_worlds as WD

    with K5.phase(runtime, "k4_historical"):
        agent = K4._agent(seed)
        K4._teach_s1(agent, seed)
        schema = WD.make_gschema(np.random.default_rng([seed, 101]), n_dist=0, opaque_frame=False)
        for i in range(3):
            world = K4._two_room_fast(schema, np.random.default_rng([seed, 102, i]), max_steps=64)
            K3._her_trajectory(agent, world, np.random.default_rng([seed, 103, i]), True, 64)
        blob = agent.export_persistent_state()
        receipt["G-K4-1"] = K4.gate_k4_1(seed, blob, schema)
        receipt["G-K4-2"] = K4.gate_k4_2(seed, blob, schema)
    print("K.4 regressions complete", flush=True)
    prepared = K5.prepare_evaluation(runtime, seed=seed)
    config = {"curiosity_steps": K5C.BUDGET, "curiosity_policy": C.OUTCOME}
    historical = K5.execute(runtime, prepared=prepared, config=config, inspect_episode=K5O.describe)
    receipt["G-K5-1"] = historical["gate"]
    receipt["historical_work"] = workload(historical, runtime)
    # Run the same scorer, probes and workloads using the remediated controller
    # and the exact same prepared checkpoint.
    original_core = K5.core

    def remediated(seed=seed, **kwargs):
        return make_agent(seed, curiosity_steps=kwargs.get("curiosity_steps", 0))

    bounded_runtime = dict(phases={})
    try:
        K5.core = remediated
        revised = K5.execute(bounded_runtime, prepared=prepared, config=config, inspect_episode=K5O.describe)
    finally:
        K5.core = original_core
        runtime["bounded"] = bounded_runtime
    receipt["bounded_G-K5-1"] = revised["gate"]
    receipt["bounded_work"] = workload(revised, bounded_runtime)
    receipt["per_arm_solves"] = {
        name: {arm: [row["solved"] for row in data["free"]] for arm, data in result["arms"].items()}
        for name, result in (("historical", historical), ("bounded", revised))}
    return all(receipt[name]["passed"] for name in ("G-K4-1", "G-K4-2", "G-K5-1", "bounded_G-K5-1"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int,
                        choices=(REGRESSION_SEED, GATE_SEED, *HOLDOUT_SEEDS))
    parser.add_argument("--authorize-smoke", action="store_true",
                        help="authorize a single smoke evaluation on seed 826")
    args = parser.parse_args()
    if args.seed == SMOKE_SEED and not args.authorize_smoke:
        parser.error("seed 826 requires --authorize-smoke")
    runtime = {"phases": {}, "numpy_configuration": np.show_config(mode="dicts")}
    receipt = {"seed": args.seed}
    if args.seed in HOLDOUT_SEEDS:
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
            parser.error("development and smoke evaluation require a clean checkout")
        receipt["revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        stem = f"smoke-{args.seed}" if args.seed == SMOKE_SEED else f"dev-{args.seed}"
    else:
        stem = "gate-821" if args.seed == GATE_SEED else "regressions-791"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    receipt_path = OUTPUT / (stem + ".json")
    if args.seed in HOLDOUT_SEEDS and receipt_path.exists():
        parser.error(f"evaluation receipt already exists for seed {args.seed}")
    try:
        if args.seed == REGRESSION_SEED:
            receipt["passed"] = regressions(args.seed, runtime, receipt)
        else:
            receipt["passed"] = gate(args.seed, runtime, receipt, receipt_path)
    except Exception as exc:
        receipt["passed"] = False
        receipt["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "stage": next(reversed(runtime["phases"]), None),
        }
        raise
    finally:
        write(receipt_path, receipt)
        write(OUTPUT / (stem + "-runtime.json"), runtime)
    raise SystemExit(0 if receipt["passed"] else 1)


if __name__ == "__main__":
    main()
