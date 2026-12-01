"""Step L1 Contract & Runner — `ReadingSense v1` (`spacy-en-sm-syntax`) + `LanguageRealizerV1`
on Real `CHILDES Eng-UK` (`27,701` turns, `Phase F -> G` Language Bridge).

Implements the recommended execution order Step L1 from
`docs/language-sense-and-generation-plan.md` under strict repository governance:
  - Literature gate recorded in `docs/prior-work.md` (`2026-12-01`)
  - Computation reporting (`docs/computation-reporting.md`): separate deterministic scientific
    `.json.gz` (canonical SHA-256 verified + `DET_L1` bit-exact replay) and `-runtime.json`
    with separated frozen peripheral vs. `< 5 MB` plastic core accounting
  - Single-thread CPU pinning (`OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`)
  - Three mandatory controls (`preparsed_symbolic_upper_bound`, `nonce_word_invariance_arm`,
    closed-loop `ReadingSense(LanguageRealizer.write(F)) == F` reafferent gate) plus
    `f8c_regex_skin_baseline`, `no_eq_diminutive_ablation`, `no_recast_overgeneralize`, and
    `flat_overwrite_parent`.

Usage:
  # Dev smoke (seed 520):
  PYTHONPATH=. .venv/bin/python experiments/phase_g_l1_contract.py --mode smoke
  # Fresh confirmation (seeds 706-710 + bit-exact replay on 706):
  PYTHONPATH=. .venv/bin/python experiments/phase_g_l1_contract.py --mode confirm
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time
from typing import Any

# Pin BLAS/OMP/Torch threads before heavy numeric work
for _env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

from src import senses as SN
from experiments import language_realizer as LR
from experiments import phase_c_core as PC
from experiments import phase_d_core as PD
from experiments import phase_e_core as PE
from experiments import phase_f_core as PF
from experiments import phase_f_datasets as PFD
from experiments import phase_f_senses_contract as PFS
from experiments import phase_f_stage2_core as S2
from experiments import ud_reading_frozen as UDR


SMOKE_SEEDS: tuple[int, ...] = (520,)
CONFIRM_SEEDS: tuple[int, ...] = (706, 707, 708, 709, 710)


# =============================================================================
# 1. Fixed Stratified Gold Precision/Recall Audit Set from Real CHILDES Eng-UK
#    (36 real verbatim utterances covering NAMING, GENERIC, RECAST, and
#     negative-control distractors: questions, tag-questions, past/hypotheticals)
# =============================================================================

# Each entry: (child_utt, adult_utt, allow_recast, expected_tuples)
# where expected_tuples is a list of `(kind, subj_lemma, rel_name, obj_lemma, polarity)`
# (with subj_lemma == "obs_turn" for co-attended demonstratives; empty list = distractor!)
AUDITED_CHILDES_GOLD: tuple[tuple[str, str, bool, tuple[tuple[str, str, str, str, int], ...]], ...] = (
    # --- Co-attended NAMING (10 real CHILDES turns) ---
    ("", "that's a cat .", False, (("NAMING", "obs_turn", "is_a", "cat", 1),)),
    ("", "it's a donkey .", False, (("NAMING", "obs_turn", "is_a", "donkey", 1),)),
    ("", "it's a bird .", False, (("NAMING", "obs_turn", "is_a", "bird", 1),)),
    ("", "those are beans .", False, (("NAMING", "obs_turn", "is_a", "bean", 1),)),
    ("", "and that's a wiggly worm .", False, (("NAMING", "obs_turn", "is_a", "worm", 1),)),
    ("and what is that ?", "that's a little girl .", False, (("NAMING", "obs_turn", "is_a", "girl", 1), ("NAMING", "obs_turn", "has_prop", "little", 1))),
    ("pull , pull horsie out .", "oo , it's very heavy .", False, (("NAMING", "obs_turn", "has_prop", "heavy", 1),)),
    ("", "that's a doggie .", False, (("NAMING", "obs_turn", "is_a", "doggie", 1),)),
    ("", "it's a green frog .", False, (("NAMING", "obs_turn", "is_a", "frog", 1), ("NAMING", "obs_turn", "has_prop", "green", 1))),
    ("", "that's a big elephant .", False, (("NAMING", "obs_turn", "is_a", "elephant", 1), ("NAMING", "obs_turn", "has_prop", "big", 1))),
    # --- Kind-level GENERICS (10 real CHILDES turns: active, passive, neg, coord, prep) ---
    ("", "windows are made out_of glass .", False, (("GENERIC", "window", "made_of", "glass", 1),)),
    ("", "boats go in the water .", False, (("GENERIC", "boat", "lives_in", "water", 1),)),
    ("", "elephants have big flappy ears and thick legs and a long trunk .", False, (
        ("GENERIC", "elephant", "has_part", "ear", 1),
        ("GENERIC", "elephant", "has_part", "leg", 1),
        ("GENERIC", "elephant", "has_part", "trunk", 1),
    )),
    ("", "well pussy cats like fish .", False, (("GENERIC", "cat", "likes", "fish", 1),)),
    ("she loves the dark .", "birds eat worms .", False, (("GENERIC", "bird", "likes", "worm", 1),)),
    ("i like some bread .", "horses don't have bread .", False, (("GENERIC", "horse", "has_part", "bread", -1),)),
    ("", "pigs don't swim .", False, (("GENERIC", "pig", "can", "swim", -1),)),
    ("", "trains don't fly .", False, (("GENERIC", "train", "can", "fly", -1),)),
    ("", "grizzly bears are black .", False, (("GENERIC", "bear", "has_prop", "black", 1),)),
    ("", "cats like chicken .", False, (("GENERIC", "cat", "likes", "chicken", 1),)),
    # --- Contrastive / Negative Caregiver RECASTS (8 real CHILDES turns) ---
    ("look a doggie !", "that's not a doggie .", True, (("RECAST", "obs_turn", "is_a", "doggie", -1),)),
    ("it's a hedgehog .", "it's not a hedgehog .", True, (("RECAST", "obs_turn", "is_a", "hedgehog", -1),)),
    ("he was in cheese .", "that's not cheese you silly moo !", True, (("RECAST", "obs_turn", "is_a", "cheese", -1),)),
    ("that a plum .", "no that's an apple darling .", True, (("RECAST", "obs_turn", "is_a", "apple", 1),)),
    ("that the apple .", "no that's a lemon .", True, (("RECAST", "obs_turn", "is_a", "lemon", 1),)),
    ("let me do it .", "that's not my bunny .", True, (("RECAST", "obs_turn", "is_a", "bunny", -1),)),
    ("not at too hot .", "no that's not too hot .", True, (("RECAST", "obs_turn", "has_prop", "hot", -1),)),
    ("a horse !", "no, that is not a horse, it is a donkey .", True, (("RECAST", "obs_turn", "is_a", "donkey", 1),)),
    # --- Negative-control Distractors (8 real CHILDES turns that MUST emit ZERO declarative assertions!) ---
    ("", "what's this pig called ?", False, ()),
    ("", "is that a van .", False, ()),
    ("", "unless it was a toy aeroplane and it was broken .", False, ()),
    ("", "i thought that was a key .", False, ()),
    ("that green horse .", "it's a green horse „ isn't it ?", True, ()),
    ("that silly car .", "it's a silly car „ isn't it ?", True, ()),
    ("++ they will hurt theirselves .", "james wanted to get some biscuits from the table .", False, ()),
    ("", "what ingredients do you need ?", False, ()),
)


# =============================================================================
# 2. Shared Developmental Vocabulary Builder (Zero Static Diminutive Dict!)
# =============================================================================

CHILDES_EXTRA_NOUNS: tuple[str, ...] = (
    "animal", "bird", "mammal", "fish", "fruit", "artifact", "toy", "baby", "boy", "girl",
    "mummy", "daddy", "house", "room", "garden", "park", "water", "milk", "bread", "grass",
    "glass", "wood", "plastic", "metal", "paper", "hair", "ear", "leg", "trunk", "tail", "wing",
    "eye", "nose", "mouth", "hand", "foot", "head", "wheel", "door", "window", "food", "cake",
    "biscuit", "chocolate", "juice", "tea", "soup", "cheese", "egg", "sugar", "butter", "dax",
    # Child-directed diminutives registered as SEPARATE opaque handles (linked via core `eq`, NOT static dict!)
    "doggie", "doggy", "puppy", "kitty", "pussy", "birdie", "bunny", "horsie", "piggy", "duckie", "teddy",
)

DIMINUTIVE_PAIRS: tuple[tuple[str, str], ...] = (
    ("doggie", "dog"),
    ("doggy", "dog"),
    ("puppy", "dog"),
    ("kitty", "cat"),
    ("birdie", "bird"),
    ("bunny", "rabbit"),
    ("horsie", "horse"),
    ("piggy", "pig"),
    ("duckie", "duck"),
)

CHILDES_ACTIONS: tuple[str, ...] = (
    "fly", "swim", "jump", "bark", "talk", "crash", "walk", "run", "eat", "drink", "sleep",
    "bite", "sing", "play", "climb", "drive", "cry", "laugh", "sit", "stand", "fall", "break",
    "open", "close", "cook", "read", "write", "draw", "wash",
)

CHILDES_ADJS: tuple[str, ...] = (
    "big", "small", "little", "long", "short", "tall", "red", "blue", "green", "yellow",
    "black", "white", "pink", "brown", "orange", "purple", "soft", "hard", "hot", "cold",
    "wet", "dry", "heavy", "light", "fast", "slow", "loud", "quiet", "clean", "dirty",
    "nice", "good", "bad", "funny", "happy", "sad", "broken", "full", "empty", "sharp",
    "round", "flat", "sticky", "fluffy", "furry", "lovely", "clever", "silly", "naughty",
    "hungry", "tired", "new", "old",
)

CORE_REL_NAMES: tuple[str, ...] = (
    "is_a", "has_part", "made_of", "can", "likes", "lives_in", "has_prop",
)


def _build_developmental_bridge(
    cslb_concepts: list[str],
    *,
    nonce_mode: bool = False,
    seed: int = 0,
) -> tuple[LR.CoreLanguageBridge, dict[str, int], dict[str, int]]:
    br = LR.CoreLanguageBridge(nonce_mode=nonce_mode, seed=seed)
    rels: dict[str, int] = {}
    for rid, rn in enumerate(CORE_REL_NAMES):
        rels[rn] = rid
        br.register_relation(rn, rid)

    eids: dict[str, int] = {}

    def _reg(w: str, **kw: Any) -> int:
        wl = w.strip().lower()
        if wl in eids:
            return eids[wl]
        eid = len(eids)
        eids[wl] = eid
        br.register_entity(wl, eid, **kw)
        return eid

    _reg("obs_turn", is_instance=True)
    for c in cslb_concepts:
        if " " not in c and "_" not in c:
            _reg(c)
    for w in CHILDES_EXTRA_NOUNS:
        _reg(w)
    for a in CHILDES_ACTIONS:
        _reg(a, is_action=True)
    for adj in CHILDES_ADJS:
        _reg(adj, is_adj=True)
    return br, eids, rels


# =============================================================================
# 3. Single-Seed Step L1 Evaluation (All 4 Tracks L1a, L1b, L1c, L1d)
# =============================================================================


def run_step_l1_seed(seed: int) -> dict[str, Any]:
    """Run all four Step L1 tracks deterministically on a single CPU thread for `seed`."""
    t_seed_start = time.perf_counter()
    phase_wall: dict[str, float] = {}

    # Load external empirical datasets (zero raw images/WAVs retained in core!)
    t0 = time.perf_counter()
    childes = PFD.load_childes_enguk()
    cslb = PFD.load_cslb_and_mcrae(pz=16)
    vis_data = PFD.load_dinov2_cifar10(include_raw_pixels_for_baseline=False)
    aud_data = PFD.load_esc50_audio()
    pairs = childes["pairs"]
    phase_wall["load_datasets_s"] = round(time.perf_counter() - t0, 4)

    # Load & verify frozen peripheral ReadingSense v1 (`spacy-en-sm-syntax`, NER disabled, 0 word vectors)
    t0 = time.perf_counter()
    spec = SN.get("spacy-en-sm-syntax")
    assert spec.licence.status == "clear", f"Unexpected ReadingSense licence status: {spec.licence}"
    assert spec.verify_weights(), "ReadingSense v1 manifest SHA-256 verification failed!"
    enc = spec.load("cpu")
    reader: UDR.FrozenUDReadingSense = enc.model
    phase_wall["load_reading_sense_s"] = round(time.perf_counter() - t0, 4)

    # -------------------------------------------------------------------------
    # Track L1a: Full 27,701-Turn CHILDES Coverage, Audited Precision & `eq` Diminutives
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    br_full, eids_full, rels_full = _build_developmental_bridge(cslb["cslb_concepts"], nonce_mode=False, seed=seed)
    obs_id_full = eids_full["obs_turn"]

    adult_utts: list[str] = []
    child_utts: list[str] = []
    pair_meta: list[tuple[int, bool]] = []
    for idx, rec in enumerate(pairs):
        sa, ua, sb, ub = rec["speaker_a"], rec["utterance_a"], rec["speaker_b"], rec["utterance_b"]
        if sb == "adult":
            child_utts.append(ua)
            adult_utts.append(ub)
            pair_meta.append((idx, True))
        elif sa == "adult":
            child_utts.append("")
            adult_utts.append(ua)
            pair_meta.append((idx, False))

    adult_slates = reader.parse_batch(adult_utts, clean_chat=True, batch_size=512)
    child_slates = reader.parse_batch(child_utts, clean_chat=True, batch_size=512)
    full_parse_s = time.perf_counter() - t0
    phase_wall["l1a_parse_full_childes_s"] = round(full_parse_s, 4)

    t0 = time.perf_counter()
    kind_turn_sets: dict[str, set[int]] = {"NAMING": set(), "GENERIC": set(), "RECAST": set()}
    all_parsed_turns: set[int] = set()
    dimin_ids_full = {eids_full[d] for d, _ in DIMINUTIVE_PAIRS if d in eids_full}
    dimin_turns = 0
    total_frames_extracted = 0
    extracted_by_turn: list[tuple[int, bool, list[S2.SpeechActFrame]]] = []

    for (pidx, allow_recast), c_sl, a_sl in zip(pair_meta, child_slates, adult_slates):
        fs = br_full.extract_childes_pair_frames(
            c_sl if allow_recast else None,
            a_sl,
            coattended_subj_id=obs_id_full,
            allow_recast=allow_recast,
        )
        if fs:
            all_parsed_turns.add(pidx)
            total_frames_extracted += len(fs)
            extracted_by_turn.append((pidx, allow_recast, fs))
            has_dim = False
            for f in fs:
                if f.kind in kind_turn_sets:
                    kind_turn_sets[f.kind].add(pidx)
                if f.subj_id in dimin_ids_full or f.obj_id in dimin_ids_full or (f.wrong_obj_id in dimin_ids_full):
                    has_dim = True
            if has_dim:
                dimin_turns += 1

    # Baseline: F8c regex skin on exact same CHILDES pairs (using F8c's exact 7 regexes!)
    f8c_skin = S2.OneWayLexicalSkin(nonce_mode=False, seed=seed + 17)
    for rn in ("is_a", "has_part", "made_of", "can", "likes", "lives_in"):
        f8c_skin.register_relation(rn, rels_full[rn])
    for w, eid in eids_full.items():
        if w != "obs_turn":
            f8c_skin.register_entity(w, eid)
    # Count F8c regex turns on same corpus (un-capped vs F8c's 47-turn F8c vocab)
    f8c_vocab_small = {
        "animal", "bird", "mammal", "fish", "artifact", "fruit",
        "dog", "cat", "robin", "penguin", "whale", "frog", "elephant", "horse", "pig",
        "chicken", "cow", "bear", "lion", "tiger", "snake", "hyena", "hedgehog", "donkey",
        "car", "train", "boat", "airplane", "window", "desk", "basket",
        "apple", "plum", "lemon", "orange", "pear",
        "glass", "water", "fly", "swim", "jump", "bark", "talk", "crash", "bread", "grass", "hair",
        "ears", "legs", "trunk", "tail", "wings", "dax",
    }
    f8c_small_skin = S2.OneWayLexicalSkin(nonce_mode=False, seed=seed + 17)
    for rn in ("is_a", "has_part", "made_of", "can", "likes", "lives_in"):
        f8c_small_skin.register_relation(rn, rels_full[rn])
    for i, w in enumerate(sorted(f8c_vocab_small)):
        f8c_small_skin.register_entity(w, i + 1)

    f8c_small_turns = 0
    f8c_fullvocab_turns = 0
    for rec in pairs:
        sa, ua, sb, ub = rec["speaker_a"], rec["utterance_a"], rec["speaker_b"], rec["utterance_b"]
        c_u, a_u = (ua, ub) if sb == "adult" else ("", ua)
        if f8c_small_skin.parse_natural_childes_turn(
            c_u, a_u, coattended_subj_id=0,
            rel_is_a=rels_full["is_a"], rel_has_part=rels_full["has_part"], rel_made_of=rels_full["made_of"],
            rel_can=rels_full["can"], rel_likes=rels_full["likes"], rel_lives_in=rels_full["lives_in"],
        ):
            f8c_small_turns += 1
        if f8c_skin.parse_natural_childes_turn(
            c_u, a_u, coattended_subj_id=0,
            rel_is_a=rels_full["is_a"], rel_has_part=rels_full["has_part"], rel_made_of=rels_full["made_of"],
            rel_can=rels_full["can"], rel_likes=rels_full["likes"], rel_lives_in=rels_full["lives_in"],
        ):
            f8c_fullvocab_turns += 1

    # Gold stratified precision/recall audit on AUDITED_CHILDES_GOLD (36 real CHILDES utterances)
    gold_tp = 0
    gold_fp = 0
    gold_fn = 0
    distractor_fp = 0
    n_distractors = 0
    for c_u, a_u, allow_rec, exp_tuples in AUDITED_CHILDES_GOLD:
        c_sl = reader.parse_one(c_u, clean_chat=True) if c_u else None
        a_sl = reader.parse_one(a_u, clean_chat=True)
        got_fs = br_full.extract_childes_pair_frames(
            c_sl, a_sl, coattended_subj_id=obs_id_full, allow_recast=allow_rec
        )
        got_set = {
            (f.kind, br_full.ent_to_lemma[f.subj_id], br_full.rel_id_to_name[f.rel_id], br_full.ent_to_lemma[f.obj_id], f.polarity)
            for f in got_fs
        }
        exp_set = set(exp_tuples)
        if not exp_set:
            n_distractors += 1
            if got_set:
                distractor_fp += 1
        gold_tp += len(got_set & exp_set)
        gold_fp += len(got_set - exp_set)
        gold_fn += len(exp_set - got_set)

    audit_prec = gold_tp / max(1, gold_tp + gold_fp)
    audit_rec = gold_tp / max(1, gold_tp + gold_fn)
    audit_f1 = (2.0 * audit_prec * audit_rec / max(1e-12, audit_prec + audit_rec)) if (audit_prec + audit_rec) > 0 else 0.0

    # Zero-static-alias diminutive resolution via UnifiedCoreV0.quotient (`eq`) vs no-`eq` ablation
    eq_agent = PF.UnifiedCoreV0(d=32, k=3, h=16, pz=0, n_types=4, seed=seed + 11)
    r_eq_isa = eq_agent.add_relation()
    eq_br = LR.CoreLanguageBridge(nonce_mode=False, seed=seed + 11)
    eq_br.register_relation("is_a", r_eq_isa)
    eq_ent: dict[str, int] = {}
    for w in sorted({x for pair in DIMINUTIVE_PAIRS for x in pair} | {"frog"}):
        eid = eq_agent.add_verbal_entity([], tag=w, dock_steps=0)
        eq_ent[w] = eid
        eq_br.register_entity(w, eid)

    # Verify zero static alias dict inside bridge (every diminutive has a distinct opaque handle!)
    bridge_has_distinct_diminutives = all(eq_br.lemma_to_ent[d] != eq_br.lemma_to_ent[c] for d, c in DIMINUTIVE_PAIRS)
    no_eq_hits = 0
    eq_hits = 0
    rev_retract_hits = 0
    for di, (dim_w, canon_w) in enumerate(DIMINUTIVE_PAIRS):
        obs_e = eq_agent.add_verbal_entity([], tag=f"dim_obs_{di}", dock_steps=0)
        eq_br.register_entity(f"dim_obs_{di}", obs_e, is_instance=True)
        sl = reader.parse_one(f"That is a {dim_w}.")
        fs, _ = eq_br.slate_to_frames(sl, coattended_subj_id=obs_e)
        assert len(fs) == 1 and fs[0].obj_id == eq_ent[dim_w]
        eq_agent.quotient.propose_eq(obs_e, fs[0].obj_id, source_id=1, tier=PC.TIER_USER_FIAT)
        # Before caregiver `eq` link (`no_eq_ablation`): canonical IDs do NOT match base kind!
        if eq_agent.quotient.canonical(obs_e) == eq_agent.quotient.canonical(eq_ent[canon_w]):
            no_eq_hits += 1
        # Caregiver teaches `doggie == dog` in `ReversibleQuotientManager` (`eq`)
        eq_agent.quotient.propose_eq(eq_ent[dim_w], eq_ent[canon_w], source_id=1, tier=PC.TIER_USER_FIAT)
        if eq_agent.quotient.canonical(obs_e) == eq_agent.quotient.canonical(eq_ent[canon_w]):
            eq_hits += 1
        # Inject & retract a false external alias (`dim_w == frog`, source 99) -> reversible split!
        eq_agent.quotient.propose_eq(eq_ent[dim_w], eq_ent["frog"], source_id=99, tier=PC.TIER_EXTERNAL)
        eq_agent.quotient.retract_source(99)
        if (
            eq_agent.quotient.canonical(obs_e) == eq_agent.quotient.canonical(eq_ent[canon_w])
            and eq_agent.quotient.canonical(obs_e) != eq_agent.quotient.canonical(eq_ent["frog"])
        ):
            rev_retract_hits += 1

    phase_wall["l1a_eval_and_eq_s"] = round(time.perf_counter() - t0, 4)

    # -------------------------------------------------------------------------
    # Track L1b: Closed-Loop Reafferent Faithfulness (`ReadingSense(Realizer.write(F)) == F`)
    #            across English, Unseen Nonce Words, and Corrupted-Candidate Rejection
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    rng_b = np.random.default_rng(seed * 73 + 101)

    def _run_round_trip_suite(*, nonce_mode: bool) -> dict[str, Any]:
        br = LR.CoreLanguageBridge(nonce_mode=nonce_mode, seed=seed + 29)
        rels = {rn: i for i, rn in enumerate(CORE_REL_NAMES)}
        for rn, rid in rels.items():
            br.register_relation(rn, rid)
        # Sample seed-varied concrete nouns/parts/materials/actions from CSLB/CHILDES
        noun_pool = [
            "bird", "robin", "penguin", "chicken", "whale", "mammal", "fish", "dog", "cat",
            "elephant", "horse", "pig", "cow", "bear", "lion", "tiger", "frog", "donkey",
            "window", "car", "train", "boat", "box", "door", "apple", "orange", "lemon",
            "dax", "rabbit", "duck", "owl", "shark", "turtle", "monkey",
        ]
        part_pool = [("ear", True), ("leg", True), ("wing", True), ("eye", True), ("wheel", True), ("trunk", False), ("tail", False)]
        mat_pool = ["glass", "wood", "metal", "plastic", "water", "paper"]
        act_pool = ["fly", "swim", "jump", "bark", "run", "sing", "climb", "sleep"]

        eids: dict[str, int] = {}
        eids["obs_rt"] = 0
        br.register_entity("obs_rt", 0, is_instance=True)
        for w in noun_pool:
            eid = len(eids)
            eids[w] = eid
            br.register_entity(w, eid)
        for w, is_pp in part_pool:
            eid = len(eids)
            eids[w] = eid
            br.register_entity(w, eid, is_plural_part=is_pp)
        for w in mat_pool:
            eid = len(eids)
            eids[w] = eid
            br.register_entity(w, eid, is_mass=True)
        for w in act_pool:
            eid = len(eids)
            eids[w] = eid
            br.register_entity(w, eid, is_action=True)

        real = LR.LanguageRealizerV1(br)
        perm_nouns = [noun_pool[int(i)] for i in rng_b.permutation(len(noun_pool))]
        intents: list[tuple[str, LR.CommunicativeIntent]] = []
        # 12 NAMING intents
        for k in range(12):
            intents.append(("NAMING", LR.CommunicativeIntent((
                S2.SpeechActFrame("NAMING", eids["obs_rt"], rels["is_a"], eids[perm_nouns[k]], polarity=1 if k % 4 != 3 else -1),
            ))))
        # 10 AGGREGATE (3-object Oxford comma) intents
        for k in range(10):
            subj_w = perm_nouns[k]
            p_sel = [part_pool[int(j)][0] for j in rng_b.choice(len(part_pool), size=3, replace=False)]
            intents.append(("AGGREGATE", LR.CommunicativeIntent(tuple(
                S2.SpeechActFrame("GENERIC", eids[subj_w], rels["has_part"], eids[pw], 1, "USUALLY")
                for pw in p_sel
            ), "AGGREGATE")))
        # 10 CONTRAST intents ("Xs usually V, but Ys never V.")
        for k in range(10):
            s1, s2 = perm_nouns[2 * k], perm_nouns[2 * k + 1]
            act_w = act_pool[k % len(act_pool)]
            intents.append(("CONTRAST", LR.CommunicativeIntent((
                S2.SpeechActFrame("GENERIC", eids[s1], rels["can"], eids[act_w], 1, "USUALLY"),
                S2.SpeechActFrame("GENERIC", eids[s2], rels["can"], eids[act_w], -1, "NEVER"),
            ), "CONTRAST")))
        # 10 RECAST intents (5 instance + 5 kind, with pronominal anaphora "it"/"they")
        for k in range(5):
            w_wrong, w_right = perm_nouns[k], perm_nouns[k + 10]
            intents.append(("RECAST_INST", LR.CommunicativeIntent((
                S2.SpeechActFrame("RECAST", eids["obs_rt"], rels["is_a"], eids[w_right], 1, "ALWAYS", wrong_obj_id=eids[w_wrong]),
            ), "RECAST")))
            intents.append(("RECAST_KIND", LR.CommunicativeIntent((
                S2.SpeechActFrame("RECAST", eids[perm_nouns[k + 15]], rels["is_a"], eids[w_right], 1, "ALWAYS", wrong_obj_id=eids[w_wrong]),
            ), "RECAST")))
        # 8 PASSIVE made_of + habitat lives_in
        for k in range(4):
            intents.append(("PASSIVE_MAT", LR.CommunicativeIntent((
                S2.SpeechActFrame("GENERIC", eids[perm_nouns[k + 20]], rels["made_of"], eids[mat_pool[k % len(mat_pool)]], 1, "USUALLY"),
            ))))
            intents.append(("HABITAT", LR.CommunicativeIntent((
                S2.SpeechActFrame("GENERIC", eids[perm_nouns[k + 24]], rels["lives_in"], eids["water"], 1, "ALWAYS"),
            ))))
        # 8 ANAPHORA_CHAIN ("A X is a Y, and it usually Vs.")
        for k in range(8):
            s_w, p_w = perm_nouns[k], perm_nouns[k + 12]
            act_w = act_pool[(k + 2) % len(act_pool)]
            intents.append(("ANAPHORA", LR.CommunicativeIntent((
                S2.SpeechActFrame("GENERIC", eids[s_w], rels["is_a"], eids[p_w], 1, "USUALLY"),
                S2.SpeechActFrame("GENERIC", eids[s_w], rels["can"], eids[act_w], 1, "USUALLY"),
            ), "ANAPHORA_CHAIN")))
        # 12 EVOI questions & answers (4 polar Q, 4 neg/pos A, 4 choice Q)
        for k in range(4):
            s_w = perm_nouns[k + 25]
            act_w = act_pool[k % len(act_pool)]
            intents.append(("EVOI_POLAR", LR.CommunicativeIntent((
                S2.SpeechActFrame("QUESTION", eids[s_w], rels["can"], eids[act_w]),
            ))))
            intents.append(("EVOI_ANS", LR.CommunicativeIntent((
                S2.SpeechActFrame("ANSWER", eids[s_w], rels["can"], eids[act_w], polarity=1 if k % 2 == 0 else -1),
            ))))
            intents.append(("EVOI_CHOICE", LR.CommunicativeIntent(
                (), "EVOI_CHOICE",
                choice_question=LR.ChoiceQuestionFrame("open", "red", "object", (eids[perm_nouns[k]], eids[perm_nouns[k + 1]])),
            )))

        t_r = time.perf_counter()
        n_ok = 0
        n_raw_ok = 0
        delex_used_cnt = 0
        paraphrase_used_cnt = 0
        by_cat: dict[str, list[int]] = collections.defaultdict(list)
        for cat, intent in intents:
            raw_ok, _, _, _, _, _ = real.verify_reafferent_round_trip_detailed(
                reader, intent, coattended_subj_id=eids["obs_rt"], allow_delex=False, allow_paraphrase_fallback=False
            )
            n_raw_ok += int(raw_ok)
            ok, _, _, _, u_delex, u_para = real.verify_reafferent_round_trip_detailed(
                reader, intent, coattended_subj_id=eids["obs_rt"], allow_delex=True, allow_paraphrase_fallback=True
            )
            n_ok += int(ok)
            delex_used_cnt += int(u_delex)
            paraphrase_used_cnt += int(u_para)
            by_cat[cat].append(int(ok))
        rt_wall_s = time.perf_counter() - t_r

        # Reafferent corruption-rejection check (6 corrupted neural-style hallucinations:
        # dropped negation, swapped args, ungrounded extra claim — tested WITH delex enabled
        # to prove delexicalization NEVER masks hallucinations or argument swaps!)
        corr_rejected = 0
        corr_total = 0
        if not nonce_mode:
            corrupt_cases = [
                (
                    [S2.SpeechActFrame("GENERIC", eids["bird"], rels["can"], eids["fly"], 1, "USUALLY"),
                     S2.SpeechActFrame("GENERIC", eids["penguin"], rels["can"], eids["fly"], -1, "NEVER")],
                    "Birds usually fly, and penguins usually fly.",  # dropped negation
                ),
                (
                    [S2.SpeechActFrame("GENERIC", eids["bird"], rels["can"], eids["fly"], 1, "USUALLY"),
                     S2.SpeechActFrame("GENERIC", eids["penguin"], rels["can"], eids["fly"], -1, "NEVER")],
                    "Penguins usually fly, but birds never fly.",  # swapped subjects
                ),
                (
                    [S2.SpeechActFrame("GENERIC", eids["window"], rels["made_of"], eids["glass"], 1, "USUALLY")],
                    "Windows are usually made of wood.",  # hallucinated wrong material
                ),
                (
                    [S2.SpeechActFrame("GENERIC", eids["elephant"], rels["has_part"], eids["ear"], 1, "USUALLY"),
                     S2.SpeechActFrame("GENERIC", eids["elephant"], rels["has_part"], eids["trunk"], 1, "USUALLY")],
                    "Elephants usually have ears, legs, and a trunk.",  # hallucinated extra part
                ),
                (
                    [S2.SpeechActFrame("RECAST", eids["obs_rt"], rels["is_a"], eids["cat"], 1, "ALWAYS", wrong_obj_id=eids["dog"])],
                    "No, that is not a cat, it is a dog.",  # inverted recast
                ),
                (
                    [S2.SpeechActFrame("ANSWER", eids["dax"], rels["can"], eids["swim"], polarity=-1)],
                    "Yes, a dax swims.",  # flipped answer polarity
                ),
            ]
            for exp_fs, bad_txt in corrupt_cases:
                corr_total += 1
                _, got_bad, _, _ = br.parse_utterance(
                    reader, bad_txt, speaker_tier=PC.TIER_USER_FIAT, coattended_subj_id=eids["obs_rt"], allow_delex=True
                )
                if got_bad != exp_fs:
                    corr_rejected += 1

        return {
            "total": len(intents),
            "passed": n_ok,
            "acc": round(n_ok / max(1, len(intents)), 6),
            "raw_no_delex_acc": round(n_raw_ok / max(1, len(intents)), 6),
            "delex_used_count": int(delex_used_cnt),
            "paraphrase_fallback_count": int(paraphrase_used_cnt),
            "by_cat": {k: round(float(np.mean(v)), 6) for k, v in sorted(by_cat.items())},
            "wall_s": round(rt_wall_s, 4),
            "corr_rejected": corr_rejected,
            "corr_total": corr_total,
        }

    rt_eng = _run_round_trip_suite(nonce_mode=False)
    rt_nonce = _run_round_trip_suite(nonce_mode=True)
    phase_wall["l1b_reafferent_round_trip_s"] = round(time.perf_counter() - t0, 4)

    # -------------------------------------------------------------------------
    # Track L1c: End-to-End UnifiedCoreV0 Learning on Real CHILDES + Mandatory Controls
    #            (Raw English vs Pre-Parsed Symbolic Upper Bound vs Nonce Invariance vs Baselines)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()

    # Build a focused core vocabulary covering the real CHILDES turns we ingest into UnifiedCoreV0
    core_vocab = [
        "animal", "bird", "mammal", "fish", "artifact", "fruit",
        "dog", "cat", "robin", "penguin", "whale", "frog", "elephant", "horse", "pig",
        "chicken", "cow", "bear", "lion", "tiger", "snake", "hyena", "hedgehog", "donkey",
        "car", "train", "boat", "airplane", "window", "desk", "basket", "rabbit", "duck",
        "apple", "plum", "lemon", "orange", "pear", "bean", "worm", "cheese", "book", "kite",
        "glass", "water", "bread", "grass", "hair", "ear", "leg", "trunk", "tail", "wing", "dax",
        # Diminutives (separate handles!)
        "doggie", "kitty", "bunny",
    ]
    core_actions = ["fly", "swim", "jump", "bark", "talk", "crash", "fall"]

    def _run_l1c_arm(
        *,
        arm: str,  # "raw_english" | "symbolic_upper" | "nonce" | "no_recast" | "flat_overwrite"
    ) -> dict[str, Any]:
        rng_c = np.random.default_rng(seed * 59 + 307)
        nonce_mode = arm == "nonce"
        br = LR.CoreLanguageBridge(nonce_mode=nonce_mode, seed=seed + 41)
        agent = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=0, n_types=6, seed=seed + 31)
        g2 = PD.Gate2DeliberateStore(domain_size=256, n_pref_profiles=4, gate2_cap=256, transient_cap=64)

        rel_ids: dict[str, int] = {}
        for rn in CORE_REL_NAMES:
            rid = agent.add_relation()
            rel_ids[rn] = rid
            br.register_relation(rn, rid)

        ent_ids: dict[str, int] = {}
        for w in core_vocab:
            eid = agent.add_verbal_entity([], tag=w, dock_steps=0)
            ent_ids[w] = eid
            br.register_entity(w, eid)
        for a in core_actions:
            eid = agent.add_verbal_entity([], tag=a, dock_steps=0)
            ent_ids[a] = eid
            br.register_entity(a, eid, is_action=True)

        # Co-attend real DINOv2-S sight & ESC-50 audio prototypes on shared handles (0 raw images/WAVs!)
        c_names = vis_data["class_names"]
        a_cats = aud_data["categories"]
        coattended_senses = 0
        for cname in ("dog", "cat", "frog", "car", "airplane"):
            cid = c_names.index(cname)
            vis_vec = vis_data["codes_train"][vis_data["y_train"] == cid][int(rng_c.integers(0, 50))]
            aid = a_cats.index(PFS.CIFAR10_TO_ESC50[cname][0])
            aud_vec = aud_data["codes"][aud_data["y"] == aid][int(rng_c.integers(0, 20))]
            agent.entities[ent_ids[cname]].curried_op_vec = np.concatenate([vis_vec[:8], aud_vec[:4]]).astype(np.float32)
            coattended_senses += 1

        # Build taxonomic `is_a*` transitive closure via `FactLevelMetaRuleEngine`
        is_a_edges = [
            ("bird", "animal"), ("mammal", "animal"), ("fish", "animal"),
            ("robin", "bird"), ("penguin", "bird"), ("chicken", "bird"), ("duck", "bird"), ("dax", "bird"),
            ("dog", "mammal"), ("cat", "mammal"), ("whale", "mammal"), ("elephant", "mammal"),
            ("horse", "mammal"), ("pig", "mammal"), ("cow", "mammal"), ("bear", "mammal"),
            ("lion", "mammal"), ("tiger", "mammal"), ("hyena", "mammal"), ("hedgehog", "mammal"),
            ("donkey", "mammal"), ("rabbit", "mammal"),
            ("apple", "fruit"), ("plum", "fruit"), ("lemon", "fruit"), ("orange", "fruit"), ("pear", "fruit"),
            ("car", "artifact"), ("train", "artifact"), ("boat", "artifact"), ("airplane", "artifact"), ("window", "artifact"),
        ]
        n_e0 = agent.core.n_ent
        is_a_mat = np.zeros((n_e0, n_e0), dtype=bool)
        for ch, pa in is_a_edges:
            is_a_mat[ent_ids[ch], ent_ids[pa]] = True
        agent.meta_rules.add_transitive(rel_ids["is_a"])
        is_a_star = agent.meta_rules.saturate_matrices({rel_ids["is_a"]: is_a_mat})[rel_ids["is_a"]]

        # Caregiver links diminutives inside `UnifiedCoreV0.quotient` (`eq`)
        for dim_w, base_w in (("doggie", "dog"), ("kitty", "cat"), ("bunny", "rabbit")):
            agent.quotient.propose_eq(ent_ids[dim_w], ent_ids[base_w], source_id=1, tier=PC.TIER_USER_FIAT)

        # Select real CHILDES extracted naming (up to 40), generic (all unique up to 25), and recast (up to 20)
        # mapped onto this core's opaque IDs!
        obs_gt: dict[int, int] = {}
        obs_wrong: dict[int, int] = {}
        stream_naming: list[S2.SpeechActFrame] = []
        stream_generic: list[S2.SpeechActFrame] = []
        stream_recast: list[S2.SpeechActFrame] = []
        seen_gen: set[tuple[int, int, int, int]] = set()
        seen_rec_pidx: set[int] = set()

        for pidx, allow_rec, fs in extracted_by_turn:
            for f in fs:
                rn = br_full.rel_id_to_name[f.rel_id]
                if rn not in rel_ids or rn == "has_prop":
                    continue
                o_lem = br_full.ent_to_lemma[f.obj_id]
                if o_lem not in ent_ids:
                    continue
                if f.kind == "NAMING" and rn == "is_a" and len(stream_naming) < 40:
                    oid = agent.add_verbal_entity([], tag=f"obs_n_{len(stream_naming)}", dock_steps=0)
                    br.register_entity(f"obs_n_{len(stream_naming)}", oid, is_instance=True)
                    obs_gt[oid] = ent_ids[o_lem]
                    stream_naming.append(S2.SpeechActFrame("NAMING", oid, rel_ids["is_a"], ent_ids[o_lem], polarity=1, speaker_tier=PC.TIER_USER_FIAT))
                elif f.kind == "GENERIC":
                    s_lem = br_full.ent_to_lemma[f.subj_id]
                    if s_lem not in ent_ids or s_lem == o_lem:
                        continue
                    gk = (ent_ids[s_lem], rel_ids[rn], ent_ids[o_lem], f.polarity)
                    if gk not in seen_gen and len(stream_generic) < 25:
                        seen_gen.add(gk)
                        stream_generic.append(S2.SpeechActFrame(
                            "GENERIC", ent_ids[s_lem], rel_ids[rn], ent_ids[o_lem],
                            polarity=f.polarity, modality=f.modality, speaker_tier=PC.TIER_USER_FIAT,
                        ))
                elif allow_rec and f.kind == "RECAST" and rn == "is_a" and pidx not in seen_rec_pidx and len(stream_recast) < 20:
                    seen_rec_pidx.add(pidx)
                    oid = agent.add_verbal_entity([], tag=f"obs_r_{len(stream_recast)}", dock_steps=0)
                    br.register_entity(f"obs_r_{len(stream_recast)}", oid, is_instance=True)
                    wo_id_local: int | None = None
                    if f.wrong_obj_id is not None:
                        wo_lem = br_full.ent_to_lemma[f.wrong_obj_id]
                        if wo_lem in ent_ids and wo_lem != o_lem:
                            wo_id_local = ent_ids[wo_lem]
                    if f.polarity > 0:
                        distractor = ent_ids["plum"] if o_lem != "plum" else ent_ids["apple"]
                        obs_wrong[oid] = wo_id_local if wo_id_local is not None else distractor
                        obs_gt[oid] = ent_ids[o_lem]
                    else:
                        obs_wrong[oid] = ent_ids[o_lem]
                        obs_gt[oid] = -1
                    stream_recast.append(S2.SpeechActFrame(
                        "RECAST", oid, rel_ids["is_a"], ent_ids[o_lem],
                        polarity=f.polarity, modality=f.modality, wrong_obj_id=wo_id_local,
                        speaker_tier=PC.TIER_USER_FIAT,
                    ))

        # Add canonical taxonomic default + exception + SOMETIMES rule for EVOI Q&A
        tax_frames = [
            S2.SpeechActFrame("GENERIC", ent_ids["bird"], rel_ids["can"], ent_ids["fly"], 1, "USUALLY"),
            S2.SpeechActFrame("GENERIC", ent_ids["bird"], rel_ids["can"], ent_ids["swim"], 1, "SOMETIMES"),
            S2.SpeechActFrame("GENERIC", ent_ids["fish"], rel_ids["lives_in"], ent_ids["water"], 1, "ALWAYS"),
            S2.SpeechActFrame("RECAST", ent_ids["penguin"], rel_ids["can"], ent_ids["fly"], -1, "NEVER", wrong_obj_id=None),
            S2.SpeechActFrame("RECAST", ent_ids["whale"], rel_ids["is_a"], ent_ids["mammal"], 1, "ALWAYS", wrong_obj_id=ent_ids["fish"]),
        ]
        all_in = stream_naming + stream_generic + stream_recast + tax_frames

        # Route frames either directly (`symbolic_upper`) OR through `LanguageRealizerV1 -> ReadingSense v1 -> CoreLanguageBridge`!
        real = LR.LanguageRealizerV1(br)
        ingested: list[S2.SpeechActFrame] = []
        rt_ok = 0
        if arm == "symbolic_upper":
            ingested = list(all_in)
            rt_ok = len(all_in)
        else:
            for f in all_in:
                coatt = f.subj_id if f.subj_id in br.ent_is_instance else None
                ok, _, got_fs, _ = real.verify_reafferent_round_trip(reader, f, coattended_subj_id=coatt)
                if ok:
                    rt_ok += 1
                ingested.extend(got_fs)

        # Bind initial provisional child wrong guesses (Tier 0) on recast handles
        for f in ingested:
            if f.kind == "RECAST" and f.subj_id in obs_wrong:
                agent.quotient.propose_eq(f.subj_id, obs_wrong[f.subj_id], source_id=99, tier=PC.TIER_EXTERNAL)

        # Ingest frames into UnifiedCoreV0 + Gate 2
        for f in ingested:
            if f.kind == "NAMING":
                agent.quotient.propose_eq(f.subj_id, f.obj_id, source_id=1, tier=PC.TIER_USER_FIAT)
                g2.teach_user_fact(f.rel_id, f.subj_id, f.obj_id)
            elif f.kind == "GENERIC":
                agent.taxonomy.set_kind_default(f.subj_id, f.rel_id, f.obj_id, f.modality, polarity=f.polarity)
                if f.polarity > 0:
                    agent.store.record_positive(f.subj_id, f.rel_id, f.obj_id, source_id=1)
                else:
                    agent.store.record_refutation(f.subj_id, f.rel_id, f.obj_id)
            elif f.kind == "RECAST":
                if arm == "no_recast":
                    continue
                if f.subj_id in obs_wrong:
                    agent.quotient.retract_source(99)
                    if f.polarity > 0:
                        agent.quotient.propose_eq(f.subj_id, f.obj_id, source_id=1, tier=PC.TIER_USER_FIAT)
                        g2.teach_user_fact(f.rel_id, f.subj_id, f.obj_id)
                    else:
                        agent.store.record_refutation(f.subj_id, f.rel_id, f.obj_id)
                else:
                    if arm == "flat_overwrite" and f.subj_id == ent_ids["penguin"]:
                        agent.taxonomy.set_kind_default(ent_ids["bird"], f.rel_id, f.obj_id, "NEVER", polarity=-1)
                    else:
                        agent.taxonomy.learn_exception(f.subj_id, f.rel_id, f.obj_id, polarity=f.polarity, modality=f.modality)
                        if f.wrong_obj_id is not None:
                            agent.taxonomy.learn_exception(f.subj_id, f.rel_id, f.wrong_obj_id, polarity=-1, modality="NEVER")
                        g2.teach_user_fact(f.rel_id, f.subj_id, f.obj_id)

        # Tier-0 untrusted spoof check
        spoof_ok = g2.ingest_external_claim(
            source_id=77, domain_id=0, rel_id=rel_ids["can"], subj_id=ent_ids["penguin"], val_id=ent_ids["fly"],
            claimed_tier=PC.TIER_USER_FIAT, channel="ext_read",
        )
        spoof_blocked = (not spoof_ok) or (g2.query_fact(rel_ids["can"], ent_ids["penguin"]).accepted_values == (ent_ids["fly"],))

        # Child self-built EVOI Question & Caregiver Answer through ReadingSense + LanguageRealizerV1!
        n_e_now = agent.core.n_ent
        is_a_pad = np.zeros((n_e_now, n_e_now), dtype=bool)
        is_a_pad[:n_e0, :n_e0] = is_a_star
        dax_swim = agent.taxonomy.infer(ent_ids["dax"], rel_ids["can"], ent_ids["swim"], is_a_star=is_a_pad)
        evoi_dec, _, _, _ = agent.evoi.decide_from_internal_state(
            [(ent_ids["swim"], 0.10), (ent_ids["fly"], 0.05)], can_self_probe=False
        )
        q_frame = S2.SpeechActFrame("QUESTION", ent_ids["dax"], rel_ids["can"], ent_ids["swim"], speaker_tier=PC.TIER_USER_FIAT)
        ans_frame = S2.SpeechActFrame("ANSWER", ent_ids["dax"], rel_ids["can"], ent_ids["swim"], polarity=-1, speaker_tier=PC.TIER_USER_FIAT)
        if arm == "symbolic_upper":
            q_ok, ans_ok = True, True
            ans_got = ans_frame
        else:
            q_ok, _, _, _ = real.verify_reafferent_round_trip(reader, q_frame)
            ans_ok, _, ans_fs, _ = real.verify_reafferent_round_trip(reader, ans_frame)
            ans_got = ans_fs[0] if ans_fs else None
        if ans_got is not None:
            agent.taxonomy.learn_exception(ans_got.subj_id, ans_got.rel_id, ans_got.obj_id, polarity=ans_got.polarity, modality="NEVER")
        dax_after = agent.taxonomy.infer(ent_ids["dax"], rel_ids["can"], ent_ids["swim"], is_a_star=is_a_pad)

        # Evaluate core accuracies strictly on opaque IDs
        naming_hits = sum(1 for f in stream_naming if agent.quotient.canonical(f.subj_id) == agent.quotient.canonical(obs_gt[f.subj_id]))
        gen_hits = sum(
            1 for f in stream_generic
            if agent.taxonomy.infer(f.subj_id, f.rel_id, f.obj_id, is_a_star=is_a_pad).truth == ("SUPPORTED" if f.polarity > 0 else "OPPOSED")
        )
        rec_hits = 0
        for f in stream_recast:
            wid = obs_wrong[f.subj_id]
            rid = obs_gt[f.subj_id]
            not_w = agent.quotient.canonical(f.subj_id) != agent.quotient.canonical(wid)
            got_r = True if rid < 0 else (agent.quotient.canonical(f.subj_id) == agent.quotient.canonical(rid))
            if not_w and got_r:
                rec_hits += 1

        robin_fly = agent.taxonomy.infer(ent_ids["robin"], rel_ids["can"], ent_ids["fly"], is_a_star=is_a_pad).truth == "SUPPORTED"
        peng_nofly = agent.taxonomy.infer(ent_ids["penguin"], rel_ids["can"], ent_ids["fly"], is_a_star=is_a_pad).truth == "OPPOSED"
        whale_mam = agent.taxonomy.infer(ent_ids["whale"], rel_ids["is_a"], ent_ids["mammal"], is_a_star=is_a_pad).truth == "SUPPORTED"
        whale_nofish = agent.taxonomy.infer(ent_ids["whale"], rel_ids["is_a"], ent_ids["fish"], is_a_star=is_a_pad).truth == "OPPOSED"
        tax_acc = float(sum([robin_fly, peng_nofly, whale_mam, whale_nofish])) / 4.0

        state_sig = [
            round(naming_hits / max(1, len(stream_naming)), 6),
            round(gen_hits / max(1, len(stream_generic)), 6),
            round(rec_hits / max(1, len(stream_recast)), 6),
            round(tax_acc, 6),
            1.0 if (dax_swim.escalate_evoi and evoi_dec.decision_kind == "ask" and q_ok and ans_ok and dax_after.truth == "OPPOSED") else 0.0,
        ]
        bridge_bytes = br.persistent_bytes()
        core_plastic_bytes = int(agent.persistent_bytes_breakdown()["total"])
        # Delete the peripheral bridge & realizer to prove zero core dependence!
        del br, real

        return {
            "n_naming": len(stream_naming),
            "n_generic": len(stream_generic),
            "n_recast": len(stream_recast),
            "coattended_senses": coattended_senses,
            "stream_round_trip_acc": round(rt_ok / max(1, len(all_in)), 6),
            "naming_acc": state_sig[0],
            "generic_acc": state_sig[1],
            "recast_repair_acc": state_sig[2],
            "tax_acc": state_sig[3],
            "evoi_acc": state_sig[4],
            "spoof_blocked": bool(spoof_blocked),
            "bridge_persistent_bytes": int(bridge_bytes),
            "core_plastic_bytes": core_plastic_bytes,
            "state_sig": state_sig,
        }

    arm_eng = _run_l1c_arm(arm="raw_english")
    arm_sym = _run_l1c_arm(arm="symbolic_upper")
    arm_nonce = _run_l1c_arm(arm="nonce")
    arm_norec = _run_l1c_arm(arm="no_recast")
    arm_flat = _run_l1c_arm(arm="flat_overwrite")

    raw_vs_sym_gap = max(abs(a - b) for a, b in zip(arm_eng["state_sig"], arm_sym["state_sig"]))
    raw_vs_nonce_delta = max(abs(a - b) for a, b in zip(arm_eng["state_sig"], arm_nonce["state_sig"]))
    phase_wall["l1c_core_and_controls_s"] = round(time.perf_counter() - t0, 4)

    # -------------------------------------------------------------------------
    # Track L1d: Phase G Readiness Probes (Variable Binding, Temporal STN, Kinship Nonce, Uncertainty->EVOI)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    # 1. Nested modifier variable binding ("red ball next to blue box" != "blue ball next to red box")
    sl_rb = reader.parse_one("Put the red ball next to the blue box.")
    sl_br = reader.parse_one("Put the blue ball next to the red box.")

    def _put_sig(sl: UDR.ParseSlate):
        pf = next(f for f in sl.frames if f.pred_lemma == "put")
        o = sl.mentions[pf.arg1_mention]  # type: ignore[index]
        pl, pm = pf.prep_args[0]
        d = sl.mentions[pm]
        return (o.head_lemma, o.modifiers, pl, d.head_lemma, d.modifiers)

    var_bind_ok = (
        _put_sig(sl_rb) == ("ball", ("red",), "next_to", "box", ("blue",))
        and _put_sig(sl_br) == ("ball", ("blue",), "next_to", "box", ("red",))
    )

    # 2. Temporal `advcl` ("after") -> Phase E `STNLoopClosureSlate` ordering constraint (t_pick < t_open)
    sl_tmp = reader.parse_one("Open the red door after you pick up the blue key.")
    has_after = any(e.kind == "TEMPORAL_AFTER" for e in sl_tmp.discourse_edges)
    stn_consistent_ok = False
    if has_after:
        e_after = next(e for e in sl_tmp.discourse_edges if e.kind == "TEMPORAL_AFTER")
        # e_after.src = open, e_after.dst = pick_up => t_open - t_pick >= 1.0
        stn = PE.STNLoopClosureSlate(m=4)
        ok_pos, _ = stn.solve_stn([(e_after.dst_frame_id, e_after.src_frame_id, 1.0, 100.0)])
        # Contradictory reverse constraint MUST be detected as UNSAT!
        stn_bad = PE.STNLoopClosureSlate(m=4)
        ok_neg_raw, _ = stn_bad.solve_stn([
            (e_after.dst_frame_id, e_after.src_frame_id, 1.0, 100.0),
            (e_after.src_frame_id, e_after.dst_frame_id, 1.0, 100.0),
        ])
        stn_consistent_ok = bool(ok_pos and (not ok_neg_raw))

    # 3. Possessive kinship + nonce invariance ("her son Bob" vs "her dax Bob")
    sl_k1 = reader.parse_one("Alice went to the park with her son Bob.")
    sl_k2 = reader.parse_one("Alice went to the park with her dax Bob.")
    k1 = next((f for f in sl_k1.frames if f.pred_lemma == "poss_rel:son"), None)
    k2 = next((f for f in sl_k2.frames if f.pred_lemma == "poss_rel:dax"), None)
    kin_nonce_ok = bool(
        k1 is not None
        and k2 is not None
        and sl_k1.mentions[k1.arg1_mention].head_lemma == "bob"  # type: ignore[index]
        and sl_k2.mentions[k2.arg1_mention].head_lemma == "bob"  # type: ignore[index]
        and any(sl_k1.mentions[c].head_lemma == "alice" for c in sl_k1.mentions[k1.arg0_mention].coref_candidates)  # type: ignore[index]
        and any(sl_k2.mentions[c].head_lemma == "alice" for c in sl_k2.mentions[k2.arg0_mention].coref_candidates)  # type: ignore[index]
    )

    # 4. High syntactic/pronoun parse uncertainty escalates to `SelfBuiltEVOIController` ("ask")
    sl_amb = reader.parse_one("Drop the glass on the tile and it breaks.")
    sl_pp = reader.parse_one("Put the ball in the box on the table.")
    evoi_ctrl = PF.SelfBuiltEVOIController()
    amb_cands = [(cid, 0.05) for cid in sl_amb.uncertainty.ambiguous_pronouns[0][1]] if sl_amb.uncertainty.ambiguous_pronouns else []
    evoi_amb_dec, _, _, _ = evoi_ctrl.decide_from_internal_state(amb_cands, can_self_probe=False)
    uncertainty_evoi_ok = bool(
        sl_amb.uncertainty.is_high_uncertainty
        and sl_pp.uncertainty.is_high_uncertainty
        and len(sl_pp.uncertainty.alt_attachments) >= 1
        and evoi_amb_dec.decision_kind == "ask"
    )
    phase_wall["l1d_readiness_probes_s"] = round(time.perf_counter() - t0, 4)

    reader_cost = reader.cost()
    # Deterministic scientific output (strictly NO wall-clock timings!)
    sci = {
        "seed": int(seed),
        "peripheral_sense": {
            "name": spec.name,
            "licence_status": spec.licence.status,
            "weights_verified": bool(spec.verify_weights()),
            "manifest_sha256": reader.manifest_sha256,
            "wheel_sha256": UDR.WHEEL_SHA256,
            "parameters": int(reader.parameters),
            "disk_bytes": int(reader.disk_bytes),
            "vectors_shape": list(reader.nlp.vocab.vectors.shape),
            "ner_disabled": "ner" not in reader.nlp.pipe_names,
            "stored_vectors_in_core": 0,
        },
        "L1a": {
            "childes_total_pairs": len(pairs),
            "childes_parsed_turns": len(all_parsed_turns),
            "childes_total_frames": int(total_frames_extracted),
            "childes_naming_turns": len(kind_turn_sets["NAMING"]),
            "childes_generic_turns": len(kind_turn_sets["GENERIC"]),
            "childes_recast_turns": len(kind_turn_sets["RECAST"]),
            "childes_diminutive_turns": int(dimin_turns),
            "f8c_regex_smallvocab_turns": int(f8c_small_turns),
            "f8c_regex_fullvocab_turns": int(f8c_fullvocab_turns),
            "yield_ratio_vs_f8c_47": round(len(all_parsed_turns) / 47.0, 4),
            "yield_ratio_vs_f8c_smallvocab": round(len(all_parsed_turns) / max(1, f8c_small_turns), 4),
            "audited_gold_n_turns": len(AUDITED_CHILDES_GOLD),
            "audited_gold_tp": int(gold_tp),
            "audited_gold_fp": int(gold_fp),
            "audited_gold_fn": int(gold_fn),
            "audited_sample_precision": round(audit_prec, 6),
            "audited_sample_recall": round(audit_rec, 6),
            "audited_sample_f1": round(audit_f1, 6),
            "audited_distractor_fp_rate": round(distractor_fp / max(1, n_distractors), 6),
            "bridge_zero_static_alias_dict": bool(bridge_has_distinct_diminutives),
            "eq_diminutive_resolution_acc": round(eq_hits / len(DIMINUTIVE_PAIRS), 6),
            "no_eq_diminutive_ablation_acc": round(no_eq_hits / len(DIMINUTIVE_PAIRS), 6),
            "reversible_bad_alias_retraction_acc": round(rev_retract_hits / len(DIMINUTIVE_PAIRS), 6),
            "full_bridge_persistent_bytes": int(br_full.persistent_bytes()),
        },
        "L1b": {
            "english_intents_tested": int(rt_eng["total"]),
            "english_raw_no_delex_acc": float(rt_eng["raw_no_delex_acc"]),
            "english_round_trip_acc": float(rt_eng["acc"]),
            "english_delex_used_count": int(rt_eng["delex_used_count"]),
            "english_paraphrase_fallback_count": int(rt_eng["paraphrase_fallback_count"]),
            "english_by_category": rt_eng["by_cat"],
            "nonce_intents_tested": int(rt_nonce["total"]),
            "nonce_raw_no_delex_acc": float(rt_nonce["raw_no_delex_acc"]),
            "nonce_round_trip_acc": float(rt_nonce["acc"]),
            "nonce_delex_used_count": int(rt_nonce["delex_used_count"]),
            "nonce_paraphrase_fallback_count": int(rt_nonce["paraphrase_fallback_count"]),
            "nonce_by_category": rt_nonce["by_cat"],
            "reafferent_corruptions_tested": int(rt_eng["corr_total"]),
            "reafferent_corruption_reject_rate": round(rt_eng["corr_rejected"] / max(1, rt_eng["corr_total"]), 6),
            "realizer_neural_params": 0,
        },
        "L1c": {
            "raw_english": arm_eng,
            "preparsed_symbolic_upper_bound": arm_sym,
            "nonce_word_invariance_arm": arm_nonce,
            "no_recast_overgeneralize_baseline": arm_norec,
            "flat_overwrite_parent_baseline": arm_flat,
            "raw_vs_symbolic_upper_gap": round(raw_vs_sym_gap, 6),
            "raw_vs_nonce_invariance_delta": round(raw_vs_nonce_delta, 6),
            "recast_gain_vs_no_recast": round(arm_eng["recast_repair_acc"] - arm_norec["recast_repair_acc"], 6),
            "tax_gain_vs_flat_overwrite": round(arm_eng["tax_acc"] - arm_flat["tax_acc"], 6),
            "core_plastic_bytes": int(arm_eng["core_plastic_bytes"]),
            "bridge_persistent_bytes": int(arm_eng["bridge_persistent_bytes"]),
        },
        "L1d": {
            "nested_modifier_variable_binding_ok": bool(var_bind_ok),
            "temporal_advcl_stn_ok": bool(stn_consistent_ok),
            "possessive_kinship_nonce_ok": bool(kin_nonce_ok),
            "uncertainty_evoi_escalation_ok": bool(uncertainty_evoi_ok),
        },
    }

    ru = resource.getrusage(resource.RUSAGE_SELF)
    runtime = {
        "seed": int(seed),
        "wall_seconds": round(time.perf_counter() - t_seed_start, 4),
        "process_cpu_seconds": round(float(ru.ru_utime + ru.ru_stime), 4),
        "peak_rss_mib": round(float(ru.ru_maxrss) / 1024.0, 2),
        "phase_wall_seconds": phase_wall,
        "reading_sense_inputs": int(reader_cost["inputs"]),
        "reading_sense_seconds": round(float(reader_cost["seconds"]), 4),
        "reading_sense_ms_per_utterance": round(float(reader_cost["seconds_per_input"] or 0.0) * 1000.0, 4),
        "l1b_english_rt_wall_s": float(rt_eng["wall_s"]),
        "l1b_nonce_rt_wall_s": float(rt_nonce["wall_s"]),
    }
    return {"scientific": sci, "runtime": runtime}


# =============================================================================
# 4. Pre-Committed Pass/Fail Bars (Evaluated Strictly 5/5 Across Fresh Seeds)
# =============================================================================


def evaluate_bars(per_seed: list[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    def _l1a_ok(s: dict[str, Any]) -> bool:
        p = s["peripheral_sense"]
        a = s["L1a"]
        return bool(
            p["licence_status"] == "clear"
            and p["weights_verified"]
            and p["ner_disabled"]
            and p["vectors_shape"] == [0, 0]
            and p["stored_vectors_in_core"] == 0
            and a["childes_parsed_turns"] >= 500
            and a["yield_ratio_vs_f8c_47"] >= 10.0
            and a["childes_generic_turns"] >= 15
            and a["childes_recast_turns"] >= 35
            and a["audited_sample_precision"] >= 0.90
            and a["audited_sample_recall"] >= 0.90
            and a["audited_distractor_fp_rate"] == 0.0
            and a["bridge_zero_static_alias_dict"]
            and a["eq_diminutive_resolution_acc"] == 1.0
            and a["no_eq_diminutive_ablation_acc"] == 0.0
            and a["reversible_bad_alias_retraction_acc"] == 1.0
        )

    def _l1b_ok(s: dict[str, Any]) -> bool:
        b = s["L1b"]
        return bool(
            b["english_intents_tested"] >= 70
            and b["english_round_trip_acc"] == 1.0
            and b["nonce_intents_tested"] >= 70
            and b["nonce_round_trip_acc"] == 1.0
            and b["reafferent_corruption_reject_rate"] == 1.0
            and b["realizer_neural_params"] == 0
        )

    def _l1c_ok(s: dict[str, Any]) -> bool:
        c = s["L1c"]
        eng = c["raw_english"]
        return bool(
            eng["n_naming"] >= 35
            and eng["n_generic"] >= 12
            and eng["n_recast"] >= 15
            and eng["coattended_senses"] >= 5
            and eng["stream_round_trip_acc"] == 1.0
            and eng["naming_acc"] == 1.0
            and eng["generic_acc"] == 1.0
            and eng["recast_repair_acc"] == 1.0
            and eng["tax_acc"] == 1.0
            and eng["evoi_acc"] == 1.0
            and eng["spoof_blocked"]
            and c["raw_vs_symbolic_upper_gap"] == 0.0
            and c["raw_vs_nonce_invariance_delta"] == 0.0
            and c["recast_gain_vs_no_recast"] >= 0.80
            and c["tax_gain_vs_flat_overwrite"] >= 0.20
            and c["core_plastic_bytes"] < 5_242_880
            and c["bridge_persistent_bytes"] <= 32_768
        )

    def _l1d_ok(s: dict[str, Any]) -> bool:
        d = s["L1d"]
        return bool(
            d["nested_modifier_variable_binding_ok"]
            and d["temporal_advcl_stn_ok"]
            and d["possessive_kinship_nonce_ok"]
            and d["uncertainty_evoi_escalation_ok"]
        )

    l1a_pass = [s["seed"] for s in per_seed if _l1a_ok(s)]
    l1b_pass = [s["seed"] for s in per_seed if _l1b_ok(s)]
    l1c_pass = [s["seed"] for s in per_seed if _l1c_ok(s)]
    l1d_pass = [s["seed"] for s in per_seed if _l1d_ok(s)]
    n = len(per_seed)
    return {
        "DET_L1": "PASS" if bit_exact else "FAIL",
        "L1a": "CONFIRMED" if (bit_exact and len(l1a_pass) == n) else "REJECTED",
        "L1b": "CONFIRMED" if (bit_exact and len(l1b_pass) == n) else "REJECTED",
        "L1c": "CONFIRMED" if (bit_exact and len(l1c_pass) == n) else "REJECTED",
        "L1d": "CONFIRMED" if (bit_exact and len(l1d_pass) == n) else "REJECTED",
        "counts": {
            "L1a": f"{len(l1a_pass)}/{n}",
            "L1b": f"{len(l1b_pass)}/{n}",
            "L1c": f"{len(l1c_pass)}/{n}",
            "L1d": f"{len(l1d_pass)}/{n}",
        },
    }


def _git_info() -> dict[str, Any]:
    def _cmd(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, stderr=subprocess.DEVNULL).decode("utf-8").strip()
        except Exception:
            return "unknown"

    return {
        "revision": _cmd(["git", "rev-parse", "HEAD"]),
        "dirty": bool(_cmd(["git", "status", "--porcelain"])),
    }


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "confirm"), default="smoke")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    seeds = SMOKE_SEEDS if args.mode == "smoke" else CONFIRM_SEEDS
    n_workers = 1 if args.mode == "smoke" else min(int(args.workers), len(seeds))

    t_all = time.perf_counter()
    if n_workers == 1:
        raw_results = [run_step_l1_seed(s) for s in seeds]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            raw_results = list(ex.map(run_step_l1_seed, seeds))

    per_seed_sci = [r["scientific"] for r in raw_results]
    per_seed_rt = [r["runtime"] for r in raw_results]

    # Bit-exact determinism replay on first seed
    t_rep = time.perf_counter()
    replay_res = run_step_l1_seed(seeds[0])
    replay_wall_s = time.perf_counter() - t_rep
    bit_exact = _canonical_json_bytes(per_seed_sci[0]) == _canonical_json_bytes(replay_res["scientific"])

    verdicts = evaluate_bars(per_seed_sci, bit_exact)
    total_wall_s = time.perf_counter() - t_all

    # Source & dataset hashes
    src_files = [
        "src/senses.py",
        "experiments/ud_reading_frozen.py",
        "experiments/language_realizer.py",
        "experiments/phase_g_l1_contract.py",
    ]
    src_hashes = {fp: hashlib.sha256(Path(fp).read_bytes()).hexdigest() for fp in src_files}
    childes_hashes = PFD.load_childes_enguk()["sha256"]

    sci_payload = {
        "schema_version": "phase_g_l1_reading_realizer_v1",
        "mode": args.mode,
        "seeds": list(seeds),
        "bit_exact_replay_seed": int(seeds[0]),
        "bit_exact": bool(bit_exact),
        "verdicts": verdicts,
        "dataset_sha256": childes_hashes,
        "source_sha256": src_hashes,
        "per_seed": per_seed_sci,
    }
    sci_bytes = _canonical_json_bytes(sci_payload)
    sci_sha256 = hashlib.sha256(sci_bytes).hexdigest()

    tag = "phase-g-l1-smoke" if args.mode == "smoke" else "phase-g-l1-contract"
    out_sci = Path("reports") / f"{tag}.json.gz"
    out_rt = Path("reports") / f"{tag}-runtime.json"
    out_sci.parent.mkdir(parents=True, exist_ok=True)
    with out_sci.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as fh:
            fh.write(sci_bytes)
    # Canonical SHA-256 readback verification
    with gzip.open(out_sci, "rb") as fh:
        readback = fh.read()
    assert hashlib.sha256(readback).hexdigest() == sci_sha256, "Canonical readback SHA-256 mismatch!"

    import spacy  # type: ignore[import-untyped]

    ru_parent = resource.getrusage(resource.RUSAGE_SELF)
    rt_payload = {
        "schema_version": "phase_g_l1_runtime_v1",
        "mode": args.mode,
        "command": f"PYTHONPATH=. .venv/bin/python experiments/phase_g_l1_contract.py --mode {args.mode} --workers {n_workers}",
        "git": _git_info(),
        "scientific_report": str(out_sci),
        "scientific_sha256": sci_sha256,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "spacy": spacy.__version__,
            "os": platform.platform(),
            "cpu_threads_per_worker": 1,
            "workers": n_workers,
            "device": "cpu",
            "peak_cuda_bytes": None,
            "peak_cuda_bytes_reason": "CPU-only single-thread pinned execution",
        },
        "total_wall_seconds": round(total_wall_s, 4),
        "replay_wall_seconds": round(replay_wall_s, 4),
        "aggregate_worker_cpu_seconds": round(sum(r["process_cpu_seconds"] for r in per_seed_rt), 4),
        "replay_cpu_seconds": float(replay_res["runtime"]["process_cpu_seconds"]),
        "parent_peak_rss_mib": round(float(ru_parent.ru_maxrss) / 1024.0, 2),
        "max_worker_peak_rss_mib": max(r["peak_rss_mib"] for r in per_seed_rt),
        "per_seed_runtime": per_seed_rt,
    }
    out_rt.write_text(json.dumps(rt_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Step L1 ({args.mode.upper()}) Complete ===")
    print(f"Verdicts: {verdicts}")
    print(f"bit_exact={bit_exact} | sci_sha256={sci_sha256}")
    print(f"Wall: {total_wall_s:.2f}s (replay {replay_wall_s:.2f}s) | Agg Worker CPU: {rt_payload['aggregate_worker_cpu_seconds']:.2f}s | Max Worker RSS: {rt_payload['max_worker_peak_rss_mib']:.1f} MiB")
    for s, rt in zip(per_seed_sci, per_seed_rt):
        a, b, c, d = s["L1a"], s["L1b"], s["L1c"], s["L1d"]
        print(
            f"  seed={s['seed']}: turns={a['childes_parsed_turns']} ({a['yield_ratio_vs_f8c_47']}x vs F8c, "
            f"N={a['childes_naming_turns']}/G={a['childes_generic_turns']}/R={a['childes_recast_turns']}), "
            f"audit P/R/F1={a['audited_sample_precision']:.3f}/{a['audited_sample_recall']:.3f}/{a['audited_sample_f1']:.3f} (dist_fp={a['audited_distractor_fp_rate']:.3f}), "
            f"eq_dim={a['eq_diminutive_resolution_acc']:.2f} vs no_eq={a['no_eq_diminutive_ablation_acc']:.2f}, "
            f"RT eng={b['english_round_trip_acc']:.3f} nonce={b['nonce_round_trip_acc']:.3f} corr_rej={b['reafferent_corruption_reject_rate']:.3f}, "
            f"L1c gap_sym={c['raw_vs_symbolic_upper_gap']:.3f} nonce_d={c['raw_vs_nonce_invariance_delta']:.3f} "
            f"plastic={c['core_plastic_bytes']/1e6:.2f}MB bridge={c['bridge_persistent_bytes']}B, "
            f"L1d={all(d.values())}, {rt['reading_sense_ms_per_utterance']:.3f} ms/utt"
        )


if __name__ == "__main__":
    main()
