"""Build the Phase K.7 live-demo assets from development seed 833.

Rebuilds the T1-trajectory checkpoint exactly as ``run_k7_l1_gate`` does. The
script requires the checkpoint's SHA-256 and the frozen K.6 counter's SHA-256 to
match ``runs/phase_k7/dev-833.json``. It then checks the browser driver
``outreach/tools/k7_language_demo.py`` against the receipt:

- L1 evaluation counts;
- the four L3b fast-mapping folds, before and after the update;
- old-word drift and structure drift.

Writes the checkpoint, ``expected.json`` (driver outputs used by the browser
check), and ``runtime.zip``, the unchanged source files the worker imports.

    python3 -m experiments.k7_cost_ledger --label outreach-k7-demo --seed 833 -- \
        .venv/bin/python -m outreach.tools.build_k7_demo
"""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from experiments import phase_k7_l1_eval as L1E
from experiments import phase_k7_l1_worlds as W
from experiments import phase_k7_m2_worlds as M2W
from outreach.tools import k7_language_demo as demo
from src.phase_k7_core.interface import make_model, pack_feedback_batch, run_executor_on_world
from src.phase_k7_core.model import K7LanguageModel

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "outreach/site/phase-k7"
SEED = demo.SEED
RUNTIME = (
    "experiments/phase_k2_worlds.py", "experiments/phase_k3_worlds.py", "experiments/phase_k5_worlds.py",
    "experiments/phase_k7_l1_worlds.py", "src/k6_numeric_runtime.py", "outreach/tools/k7_language_demo.py",
)
RUNTIME_DIRS = ("src/phase_k4_core", "src/phase_k5_core", "src/phase_k6_core", "src/phase_k7_core")
SAMPLE_SENTENCES = (
    ((W.L1_FWD, 2),), ((W.L1_BWD, 3),), ((W.L1_TL, 1), (W.L1_FWD, 2)), ((W.L1_FWD, 1), (W.L1_TL, 2)),
    ((W.L1_TR, 2), (W.L1_BWD, 1)),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    receipt = json.loads((ROOT / f"runs/phase_k7/dev-{SEED}.json").read_text())
    k6_params, k6_meta = L1E.prepare_frozen_k6_counter(L1E.K6_PREP_SEED)
    require(k6_meta["params_sha256"] == receipt["l1"]["k6_counter_artifact"]["params_sha256"], "K.6 counter differs")

    run = W.K7Run(SEED)
    feedbacks = [run_executor_on_world(w, k6_params, w.controller_goal()) for w in W.build_t1_episodes(run)]
    batch = pack_feedback_batch(feedbacks)
    model = make_model(k6_params)
    tok_list, blk_list = model._prepare_dataset(*batch)
    model._init_cooccurrence(tok_list, blk_list, 0.1, int(model.flags[3]))
    model.fit_em(*batch, n_iters=15, skip_init=True)
    blob = model.export_k7()
    require(hashlib.sha256(blob).hexdigest() == receipt["l1"]["checkpoint"]["sha256"], "checkpoint differs")
    foundation = make_model(k6_params)
    foundation.fit_em(*batch, n_iters=15)
    require(foundation.export_k7() == blob, "L3b foundation checkpoint differs from T1-trajectory checkpoint")

    path = PAGE / f"checkpoint-{SEED}.k701"
    path.write_bytes(blob)
    demo.load(str(path), SEED)
    l1 = L1E.eval_model_on_l1(run, demo.STATE["model"], k6_params)
    require(l1 == receipt["l1"]["arms"]["T1_trajectory"]["eval"], "L1 evaluation differs")

    for spec, mine in zip(M2W.build_l3b_folds(M2W.K7M2Run(SEED)), map(demo.fold_spec, range(4))):
        require(spec["tok_new"] == mine["tok_new"] and spec["eval_clauses"] == mine["eval_clauses"]
                and all(np.array_equal(a, b) for a, b in zip(spec["train_tokens"] + spec["eval_tokens"],
                                                             mine["train_tokens"] + mine["eval_tokens"])),
                f"fold {mine['fold']} construction differs")
    taught = []
    for expected in receipt["m2"]["l3b"]["primary_folds"]:
        result = demo.teach(expected["fold"])
        got = {
            "zero_shot_solved": sum(r["solved"] for r in result["before"]),
            "post_update_solved": sum(r["solved"] for r in result["after"]),
            "max_delta_existing_lex": result["max_change_old_words"],
            "max_delta_struct": result["max_change_structure"],
            "familiar_grounding_rate": result["familiar_solved"][0] / result["familiar_solved"][1],
        }
        require(all(got[k] == expected[k] for k in got), f"fold {expected['fold']} differs: {got}")
        taught.append(result)

    demo.reset()
    sentences = []
    for i, clauses in enumerate(SAMPLE_SENTENCES):
        tokens = [int(t) for t in run.encode_clauses_to_tokens(clauses) if t]
        result = demo.run_sentence(tokens, i)
        world = W.WorldL1(run, clauses, episode_key=i, goal_visible=0)
        run_executor_on_world(world, k6_params, demo.STATE["model"].decode(world.obs().tokens))
        require(result["solved"] == bool(world.solved) and len(result["frames"]) - 1 == world.steps,
                f"recorded run of {clauses} differs from run_executor_on_world")
        sentences.append(result)

    expected = {"seed": SEED, "checkpoint_sha256": hashlib.sha256(blob).hexdigest(),
                "vocabulary": demo.vocabulary(), "sentences": sentences, "teach": taught}
    (PAGE / "expected.json").write_text(json.dumps(expected, separators=(",", ":")) + "\n")

    files = list(RUNTIME) + sorted(str(p.relative_to(ROOT)) for d in RUNTIME_DIRS for p in (ROOT / d).glob("*.py"))
    with zipfile.ZipFile(PAGE / "runtime.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.writestr(zipfile.ZipInfo(name), (ROOT / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    print(f"checkpoint {len(blob)} B; L1 eval, 4 L3b folds and {len(sentences)} sentences match; "
          f"runtime.zip {(PAGE / 'runtime.zip').stat().st_size} B")


if __name__ == "__main__":
    main()
