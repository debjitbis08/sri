"""Browser-side driver for the Phase K.7 language demo.

Runs unchanged K.7 core code (model, clause executor, World L1) on the seed 833
T1-trajectory checkpoint. The page sends opaque token lists. This module decodes
them with the real model, runs the real executor and frozen K.6 counter in a real
World L1 room, and returns every pose so the page can animate it. ``teach``
repeats the evaluator's L3b two-example update (``_eval_l3b_fold``) for one
fold. The evaluator module itself is not imported, because it pulls in
packages that are not available in the browser.

Gloss names below are evaluator knowledge, shown to readers only. The model sees
only token numbers, opaque action IDs and success flags.
"""

import json

import numpy as np

from experiments import phase_k7_l1_worlds as W
from src.phase_k7_core.interface import pack_feedback_batch, run_executor_on_world
from src.phase_k7_core.executor import K7ClauseExecutor
from src.phase_k7_core.model import A_MAX, C_MAX, CONN_COL, K7LanguageModel

SEED = 833
ACTION_NAMES = {W.L1_FWD: "forward", W.L1_BWD: "back", W.L1_TL: "turn left", W.L1_TR: "turn right",
                W.L1_NOOP: "wait", W.L1_DONE: "done"}
LEX_GLOSS = {W.LEX_FWD: "forward", W.LEX_BWD: "back", W.LEX_TL: "turn left", W.LEX_TR: "turn right",
             W.LEX_1: "1", W.LEX_2: "2", W.LEX_3: "3", W.LEX_THEN: "then"}
FAMILIAR = (W.L1_FWD, W.L1_BWD, W.L1_TL, W.L1_TR)
STATE = {}


def load(blob_path, seed=SEED):
    run = W.K7Run(seed)
    blob = open(blob_path, "rb").read()
    STATE.update(run=run, blob=blob, fold=None)
    reset()
    return run


def reset():
    model = K7LanguageModel()
    model.restore_k7(STATE["blob"])
    STATE.update(model=model, fold=None)


def token_meanings(model, tok):
    run = STATE["run"]
    idx = model.lookup_token(tok)
    if idx < 0:
        return None
    row = np.exp(model.lex_logp[idx])
    n_acts = int(model.flags[4])
    rows = [(ACTION_NAMES[run.l1_schema.id_to_canon[int(model.action_ids[a])]], float(row[a])) for a in range(n_acts)]
    rows += [(str(c), float(row[A_MAX + c - 1])) for c in range(1, C_MAX + 1)]
    rows.append(("connective", float(row[CONN_COL])))
    rows.sort(key=lambda r: -r[1])
    return [[name, round(p, 4)] for name, p in rows[:3]]


def intended_clauses(tokens):
    """The sentence's meaning under the world's grammar, or None if it does not follow it."""
    run = STATE["run"]
    meaning = dict(run.tok_to_lex)
    fold = STATE["fold"]
    if fold is not None:
        meaning[fold["tok_new"]] = W.ACTION_TO_LEX[fold["target_canon_action"]]
    lex = [meaning.get(int(t)) for t in tokens]
    verbs = {v: k for k, v in W.ACTION_TO_LEX.items()}
    counts = {v: k for k, v in W.COUNT_TO_LEX.items()}

    def clause(v, c):
        return (verbs[v], counts[c]) if v in verbs and c in counts else None

    if len(lex) == 2:
        c = clause(*lex)
        return (c,) if c else None
    if len(lex) == 5 and lex[2] == W.LEX_THEN:
        a, b = clause(lex[0], lex[1]), clause(lex[3], lex[4])
        return (a, b) if a and b else None
    return None


def goal_to_clauses(goal):
    run = STATE["run"]
    return [[ACTION_NAMES[run.l1_schema.id_to_canon[int(a)]], int(n)] for a, n in goal if a >= 0 and n > 0]


def execute(tokens, goal, start_key, clauses):
    """Run the real executor in a real room, recording every pose."""
    run = STATE["run"]
    world = W.WorldL1(run, clauses or ((W.L1_FWD, 1),), episode_key=start_key, goal_visible=0)
    world.tokens = np.array(list(tokens) + [0] * (W.L_MAX - len(tokens)), dtype=np.int64)
    ex = K7ClauseExecutor(STATE["model"].k6_counter_params)
    obs = world.obs()
    ex.begin(obs.acts, obs.disc, goal)
    frames = [{"x": world.x, "y": world.y, "ori": world.ori, "count": 0.0, "clause": 0}]
    while not world.done:
        act = ex.next_action()
        canon = run.l1_schema.id_to_canon[int(act)]
        obs = world.step(act)
        if not world.done:
            ex.observe(obs.disc)
        params = ex.counter_params
        frames.append({"x": world.x, "y": world.y, "ori": world.ori, "action": ACTION_NAMES[canon],
                       "moved": bool(world.last_succeeded), "count": round(float(params[4] * ex.value), 4),
                       "clause": int(ex.clause_idx)})
    return world, frames


def run_sentence(tokens, start_key=0):
    tokens = [int(t) for t in tokens if int(t) != 0]
    model = STATE["model"]
    padded = np.array(tokens + [0] * (W.L_MAX - len(tokens)), dtype=np.int64)
    goal = model.decode(padded)
    clauses = intended_clauses(tokens)
    world, frames = execute(tokens, goal, start_key, clauses)
    return {
        "tokens": tokens,
        "decoded": goal_to_clauses(goal),
        "intended": None if clauses is None else [[ACTION_NAMES[a], n] for a, n in clauses],
        "known": [model.lookup_token(t) >= 0 for t in tokens],
        "meanings": [token_meanings(model, t) for t in tokens],
        "frames": frames,
        "solved": bool(world.solved) if clauses is not None else None,
        "timed_out": bool(world.timed_out),
    }


def fold_spec(fold_idx):
    """Same construction as experiments.phase_k7_m2_worlds.build_l3b_folds (checked by the exporter)."""
    run = STATE["run"]
    target_act = FAMILIAR[fold_idx]
    other_act = FAMILIAR[(fold_idx + 1) % 4]
    tok_new = 200 + fold_idx
    old_tok = int(run.lexicon[W.ACTION_TO_LEX[target_act]])

    def enc(clauses):
        toks = run.encode_clauses_to_tokens(clauses)
        toks[toks == old_tok] = tok_new
        return toks

    train = [((target_act, 1),), ((target_act, 2),)]
    evals = [((target_act, 3),), ((target_act, 2), (other_act, 1)),
             ((other_act, 2), (target_act, 1)), ((target_act, 1), (other_act, 2))]
    return {"fold": fold_idx, "target_canon_action": target_act, "tok_new": tok_new,
            "train_clauses": train, "train_tokens": [enc(c) for c in train],
            "eval_clauses": evals, "eval_tokens": [enc(c) for c in evals]}


def fold_eval(model, fold):
    out = []
    for idx, (cl, toks) in enumerate(zip(fold["eval_clauses"], fold["eval_tokens"])):
        world = W.WorldL1(STATE["run"], cl, episode_key=8500 + fold["fold"] * 10 + idx, goal_visible=0)
        world.tokens = toks.copy()
        goal = model.decode(toks)
        run_executor_on_world(world, model.k6_counter_params, goal)
        out.append({"tokens": [int(t) for t in toks if t], "decoded": goal_to_clauses(goal),
                    "intended": [[ACTION_NAMES[a], n] for a, n in cl], "solved": bool(world.solved)})
    return out


def familiar_check(model):
    solved = 0
    for idx, clauses in enumerate(W.EVAL_GROUNDING):
        world = W.WorldL1(STATE["run"], clauses, episode_key=1000 + idx, goal_visible=0)
        run_executor_on_world(world, model.k6_counter_params, model.decode(world.obs().tokens))
        solved += int(world.solved)
    return solved, len(W.EVAL_GROUNDING)


def teach(fold_idx):
    """The L3b update: two shown examples, structure and old words frozen, five EM iterations."""
    reset()
    model = STATE["model"]
    fold = fold_spec(int(fold_idx))
    before = fold_eval(model, fold)
    n_prev = int(model.flags[3])
    lex_before = model.lex_logp[:n_prev].copy()
    struct_before = np.concatenate([model.struct_vc_dir, model.struct_seq_dir])
    model.flags[0] = 1
    model.flags[2] = 1
    feedbacks, shown = [], []
    for idx, (cl, toks) in enumerate(zip(fold["train_clauses"], fold["train_tokens"])):
        world = W.WorldL1(STATE["run"], cl, episode_key=8400 + fold["fold"] * 10 + idx, goal_visible=1)
        world.tokens = toks.copy()
        feedbacks.append(run_executor_on_world(world, model.k6_counter_params, world.controller_goal()))
        shown.append({"tokens": [int(t) for t in toks if t], "intended": [[ACTION_NAMES[a], n] for a, n in cl],
                      "events": int(len(feedbacks[-1].realized_event_trace))})
    ll = model.fit_em(*pack_feedback_batch(feedbacks), n_iters=5, skip_init=True)
    STATE["fold"] = fold
    after = fold_eval(model, fold)
    familiar = familiar_check(model)
    return {
        "fold": fold["fold"], "tok_new": fold["tok_new"], "meaning": ACTION_NAMES[fold["target_canon_action"]],
        "shown": shown, "before": before, "after": after, "em_log_likelihood": [float(ll[0]), float(ll[1])],
        "new_word_meanings": token_meanings(model, fold["tok_new"]),
        "max_change_old_words": float(np.max(np.abs(model.lex_logp[:n_prev] - lex_before))),
        "max_change_structure": float(np.max(np.abs(np.concatenate([model.struct_vc_dir, model.struct_seq_dir]) - struct_before))),
        "familiar_solved": list(familiar),
    }


def vocabulary():
    run = STATE["run"]
    model = STATE["model"]
    return [{"token": int(run.lexicon[lex]), "gloss": gloss, "meanings": token_meanings(model, int(run.lexicon[lex]))}
            for lex, gloss in sorted(LEX_GLOSS.items())]


def call_json(name, *args):
    """Entry point for the page worker."""
    if name == "load":
        load(*args)
        return json.dumps({"vocabulary": vocabulary(), "seed": STATE["run"].seed})
    if name == "reset":
        reset()
        return json.dumps({"vocabulary": vocabulary()})
    return json.dumps({"run": run_sentence, "teach": teach}[name](*args))
