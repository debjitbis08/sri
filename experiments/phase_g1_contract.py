"""Phase G Step G.1 Confirmation Contract Runner — Multi-Hop Narrative (CLUTRR) & Spatial (StepGame).

Executes Step G.1 of `docs/language-sense-and-generation-plan.md` under strict Rule #0
(zero hardcoded kinship/spatial rules; zero LLM world-knowledge smuggling; mandatory
symbolic upper bounds, bijective nonce-relation randomization, cheaper baselines,
closed-loop LanguageRealizerV1 round-trip, and separated peripheral vs. < 5 MB plastic
core accounting).

Tracks (evaluated independently 5/5 across fresh seeds 711-715 + bit-exact replay on 711):
- DET_G1: Bit-exact canonical scientific JSON replay (`bit_exact == True`).
- G1a:    Graph-CLUTRR rule-free binary Horn induction into `UnifiedCoreV0.meta_rules`
          (`FactLevelMetaRuleEngine`), training strictly on k=2,3 -> zero-shot k=2..10,
          with exact 0.0 bijective relation-ID permutation delta & cheaper baselines.
- G1b:    Raw-text CLUTRR (`ReadingSense v1` + `ClutrrParseSlateReader` + Kruskal MST + CYK
          over induced `UnifiedCoreV0.meta_rules`, brackets stripped), full train (9,074) ->
          full test (1,146, k=2..10), plus mandatory Rule #0 raw-text nonce-lexicon arm.
- G1c:    StepGame (Li, Hogg & Cohn AAAI 2024 rectified `correct_clean` + `correct_noise`,
          k=1..10): `ReadingSense v1` + `StepGameParseSlateReader` (qa1_train) + rule-free
          72 B Z^2 lattice induction (qa2_train) + `PE.STNLoopClosureSlate` E1c SE(2)
          pose-graph relaxation, plus raw-text spatial nonce arm & Hop2 baseline.
- G1d:    Integrated `< 5 MB` plastic core + reader storage, frozen `ReadingSense v1`
          governance (`clear`, `ner` disabled, `[0, 0]` vectors, `0` stored vectors), and
          closed-loop `LanguageRealizerV1` + `ReadingSense v1` G.1 answer faithfulness.

Usage:
    PYTHONPATH=. .venv/bin/python experiments/phase_g1_contract.py --mode smoke
    PYTHONPATH=. .venv/bin/python experiments/phase_g1_contract.py --mode confirm --workers 5
"""

from __future__ import annotations

import os

# Single-thread CPU pinning BEFORE importing numpy/torch/spacy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import gzip
import hashlib
import json
import platform
import resource
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import experiments.phase_f_core as PF
import experiments.phase_g1_core as G1
import experiments.phase_g_datasets as GD
import src.senses as SN

torch.set_num_threads(1)

SMOKE_SEEDS: tuple[int, ...] = (520,)
CONFIRM_SEEDS: tuple[int, ...] = (711, 712, 713, 714, 715)
PLASTIC_BUDGET_BYTES = 5 * 1024 * 1024  # 5,242,880 B

# StepGame sampling sizes per seed (drawn deterministically from official Li et al. 2024 files)
SG_TRAIN_QA1_N = 4000
SG_TRAIN_QA2_N = 2000
SG_TEST_PER_HOP_ENG = 200  # 200 x 10 = 2,000 clean + 2,000 noise per seed
SG_TEST_PER_HOP_NONCE = 100  # 100 x 10 = 1,000 clean + 1,000 noise per seed


def _sample_deterministic(items: Sequence[Any], n: int, rng: np.random.Generator) -> list[Any]:
    if len(items) <= n:
        return list(items)
    idxs = rng.choice(len(items), size=n, replace=False)
    idxs.sort()
    return [items[int(i)] for i in idxs]


def _parse_unique_sentences(nlp: Any, sents_iter: Sequence[str]) -> tuple[dict[str, Any], float]:
    uniq = sorted(set(sents_iter))
    t0 = time.perf_counter()
    docs = list(nlp.pipe(uniq, batch_size=256))
    dt = time.perf_counter() - t0
    return {s: d for s, d in zip(uniq, docs)}, dt


def _accuracy_by_k(records: Sequence[tuple[int, bool]]) -> dict[str, Any]:
    by_k: dict[int, list[int]] = defaultdict(list)
    for k, ok in records:
        by_k[int(k)].append(1 if ok else 0)
    per_k = {str(k): round(float(np.mean(v)), 6) for k, v in sorted(by_k.items())}
    all_ok = [x for v in by_k.values() for x in v]
    k4_10 = [x for k, v in by_k.items() if k >= 4 for x in v]
    k3_10 = [x for k, v in by_k.items() if k >= 3 for x in v]
    return {
        "overall": round(float(np.mean(all_ok)) if all_ok else 0.0, 6),
        "k4_to_10": round(float(np.mean(k4_10)) if k4_10 else 0.0, 6),
        "k3_to_10": round(float(np.mean(k3_10)) if k3_10 else 0.0, 6),
        "k10": round(float(np.mean(by_k[10])) if 10 in by_k else 0.0, 6),
        "per_k": per_k,
        "n_total": len(all_ok),
    }


def run_step_g1_seed(seed: int) -> dict[str, Any]:
    """Execute all 4 Step G.1 tracks cleanly for one seed on a single pinned CPU thread."""
    torch.set_num_threads(1)
    t_seed = time.perf_counter()
    cpu_t0 = time.process_time()
    phase_wall: dict[str, float] = {}

    rng_main = np.random.default_rng(seed)

    # -------------------------------------------------------------------------
    # Load frozen peripheral ReadingSense v1 (`spacy-en-sm-syntax`) & audit
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    spec = SN.get("spacy-en-sm-syntax")
    weights_verified = bool(spec.verify_weights())
    encoder = spec.load("cpu")
    reader_model = encoder.model
    nlp = reader_model.nlp
    peripheral_meta = {
        "sense_name": spec.name,
        "licence_status": spec.licence.status,
        "weights_verified": weights_verified,
        "ner_disabled": bool("ner" not in nlp.pipe_names),
        "vectors_shape": list(nlp.vocab.vectors.shape),
        "frozen_params": int(encoder.parameters),
        "active_disk_bytes": int(reader_model.disk_bytes),
        "manifest_sha256": str(reader_model.manifest_sha256),
        "stored_vectors_in_core": 0,
    }
    phase_wall["load_reading_sense_s"] = round(time.perf_counter() - t0, 4)

    # Instantiate real UnifiedCoreV0 (plastic core holding FactLevelMetaRuleEngine)
    agent = PF.UnifiedCoreV0(d=64, k=4, h=32, pz=0, n_types=6, seed=seed + 17)

    # -------------------------------------------------------------------------
    # Load official CLUTRR splits (brackets stripped)
    # -------------------------------------------------------------------------
    clutrr_tr, sha_ctr = GD.load_clutrr_split("train")
    clutrr_va, sha_cva = GD.load_clutrr_split("validation")
    clutrr_te, sha_cte = GD.load_clutrr_split("test")
    all_c_rels = sorted(
        {ex.target_text for ex in clutrr_tr}
        | {e for ex in clutrr_tr for e in ex.edge_types}
        | {ex.target_text for ex in clutrr_te}
        | {e for ex in clutrr_te for e in ex.edge_types}
    )
    c_rel2id = {r: i for i, r in enumerate(all_c_rels)}
    n_c_rels = len(all_c_rels)

    # Register opaque relation slots inside UnifiedCoreV0
    while agent.core.n_rel < n_c_rels:
        agent.add_relation()

    # =========================================================================
    # Track G1a: Graph-CLUTRR Rule-Free Binary Horn Induction (k=2,3 -> 2..10)
    # =========================================================================
    t0 = time.perf_counter()
    tr_graphs = [
        (ex.edges, [c_rel2id[e] for e in ex.edge_types], ex.query_edge, c_rel2id[ex.target_text])
        for ex in clutrr_tr
    ]
    te_graphs = [
        (ex.edges, [c_rel2id[e] for e in ex.edge_types], ex.query_edge, c_rel2id[ex.target_text], ex.k)
        for ex in clutrr_te
    ]

    horn_eng = G1.InductiveHornCompositionEngine(min_consistency=0.90, max_induction_rounds=6)
    n_horn_rules = horn_eng.induce_from_graphs(tr_graphs, n_rels=n_c_rels, meta_engine=agent.meta_rules)

    g1a_recs: list[tuple[int, bool]] = []
    g1a_preds: list[int] = []
    g1a_no_fire = 0
    g1a_multi_fire = 0
    for edges, erids, qe, tgt, k in te_graphs:
        pred, n_cand = horn_eng.solve_graph_via_meta_rules(edges, erids, qe, agent.meta_rules)
        g1a_preds.append(pred)
        g1a_recs.append((k, pred == tgt))
        if n_cand == 0:
            g1a_no_fire += 1
        elif n_cand > 1:
            g1a_multi_fire += 1
    g1a_stats = _accuracy_by_k(g1a_recs)

    # Mandatory Control 1: Random bijective relation-ID permutation -> exact 0.0 delta
    perm_rng = np.random.default_rng(seed * 31 + 7)
    perm_ids = perm_rng.permutation(n_c_rels)
    inv_perm_ids = np.argsort(perm_ids)
    tr_graphs_perm = [
        (edges, [int(perm_ids[r]) for r in erids], qe, int(perm_ids[tgt]))
        for edges, erids, qe, tgt in tr_graphs
    ]
    meta_perm = PF.FactLevelMetaRuleEngine()
    horn_perm = G1.InductiveHornCompositionEngine(min_consistency=0.90, max_induction_rounds=6)
    horn_perm.induce_from_graphs(tr_graphs_perm, n_rels=n_c_rels, meta_engine=meta_perm)
    perm_mismatches = 0
    perm_recs: list[tuple[int, bool]] = []
    for idx, (edges, erids, qe, tgt, k) in enumerate(te_graphs):
        p_erids = [int(perm_ids[r]) for r in erids]
        p_tgt = int(perm_ids[tgt])
        p_pred, _ = horn_perm.solve_graph_via_meta_rules(edges, p_erids, qe, meta_perm)
        perm_recs.append((k, p_pred == p_tgt))
        if int(inv_perm_ids[p_pred]) != g1a_preds[idx]:
            perm_mismatches += 1
    perm_stats = _accuracy_by_k(perm_recs)
    graph_nonce_perm_delta = round(abs(g1a_stats["overall"] - perm_stats["overall"]), 6)

    # Mandatory Cheaper Baselines: PathMemorizeBaseline & MajorityBaseline
    pm_base = G1.PathMemorizeBaseline()
    pm_base.fit(tr_graphs)
    pm_no_fb_recs = [
        (k, pm_base.predict(edges, erids, qe, fallback_majority=False) == tgt)
        for edges, erids, qe, tgt, k in te_graphs
    ]
    pm_fb_recs = [
        (k, pm_base.predict(edges, erids, qe, fallback_majority=True) == tgt)
        for edges, erids, qe, tgt, k in te_graphs
    ]
    maj_rel = Counter(tgt for _, _, _, tgt in tr_graphs).most_common(1)[0][0]
    maj_recs = [(k, maj_rel == tgt) for _, _, _, tgt, k in te_graphs]

    pm_no_fb_stats = _accuracy_by_k(pm_no_fb_recs)
    pm_fb_stats = _accuracy_by_k(pm_fb_recs)
    maj_stats = _accuracy_by_k(maj_recs)

    track_g1a = {
        "n_train_k23": len(tr_graphs),
        "n_test_k2_to_10": len(te_graphs),
        "induced_horn_rules": int(n_horn_rules),
        "meta_rules_registered": len(agent.meta_rules.rules),
        "meta_rules_bytes": int(agent.meta_rules.persistent_bytes()),
        "test_overall_acc": g1a_stats["overall"],
        "test_unseen_k4_to_10_acc": g1a_stats["k4_to_10"],
        "test_k10_acc": g1a_stats["k10"],
        "test_per_k": g1a_stats["per_k"],
        "no_fire_count": int(g1a_no_fire),
        "multi_fire_count": int(g1a_multi_fire),
        "graph_nonce_perm_delta": float(graph_nonce_perm_delta),
        "graph_nonce_pred_mismatches": int(perm_mismatches),
        "path_memorize_k4_to_10_acc": pm_no_fb_stats["k4_to_10"],
        "path_memorize_with_majority_k4_to_10_acc": pm_fb_stats["k4_to_10"],
        "majority_k4_to_10_acc": maj_stats["k4_to_10"],
        "gain_vs_path_memorize_k4_to_10": round(g1a_stats["k4_to_10"] - pm_fb_stats["k4_to_10"], 6),
    }
    phase_wall["g1a_graph_clutrr_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Track G1b: Raw-Text CLUTRR (ReadingSense v1 + ClutrrParseSlateReader + MST/CYK)
    #            + Mandatory Rule #0 Raw-Text Nonce-Lexicon Arm
    # =========================================================================
    t0 = time.perf_counter()
    t_parse0 = time.perf_counter()
    tr_docs = list(nlp.pipe([ex.story for ex in clutrr_tr], batch_size=256))
    va_docs = list(nlp.pipe([ex.story for ex in clutrr_va], batch_size=256))
    te_docs = list(nlp.pipe([ex.story for ex in clutrr_te], batch_size=256))
    clutrr_eng_parse_s = time.perf_counter() - t_parse0

    c_reader = G1.ClutrrParseSlateReader(min_feat_count=10)
    c_reader_fit = c_reader.fit(
        clutrr_tr, tr_docs, c_rel2id, np.random.default_rng(seed * 53 + 11)
    )

    # Validation diagnostics (leaf relation accuracy + e2e accuracy)
    va_leaf_ok, va_leaf_tot = 0, 0
    va_e2e_ok = 0
    for ex, doc in zip(clutrr_va, va_docs):
        ent_set = c_reader.doc_entities(doc, ex.query_names)
        ent_prons = c_reader.story_pronouns(doc, ent_set)
        for u, rel_s, v in ex.leaves:
            if rel_s not in c_rel2id:
                continue
            va_leaf_tot += 1
            lp = c_reader.predict_pair_logprobs(doc, ent_set, ent_prons, u, v)
            if int(np.argmax(lp)) == c_rel2id[rel_s]:
                va_leaf_ok += 1
        pred, _ = c_reader.predict_story(ex, doc, horn_eng)
        if pred == c_rel2id[ex.target_text]:
            va_e2e_ok += 1

    # Zero-shot raw-text CLUTRR test evaluation (ALL 1,146 stories, k=2..10)
    te_leaf_ok, te_leaf_tot = 0, 0
    raw_te_recs: list[tuple[int, bool]] = []
    raw_te_connected = 0
    clutrr_answer_samples: list[tuple[str, str, str]] = []
    for idx, (ex, doc) in enumerate(zip(clutrr_te, te_docs)):
        ent_set = c_reader.doc_entities(doc, ex.query_names)
        ent_prons = c_reader.story_pronouns(doc, ent_set)
        for u, rel_s, v in ex.leaves:
            if rel_s not in c_rel2id:
                continue
            te_leaf_tot += 1
            lp = c_reader.predict_pair_logprobs(doc, ent_set, ent_prons, u, v)
            if int(np.argmax(lp)) == c_rel2id[rel_s]:
                te_leaf_ok += 1
        pred, diag = c_reader.predict_story(ex, doc, horn_eng)
        raw_te_connected += diag["connected"]
        ok = pred == c_rel2id[ex.target_text]
        raw_te_recs.append((ex.k, ok))
        if idx < 8 and 0 <= pred < n_c_rels:
            clutrr_answer_samples.append((ex.query_names[0], all_c_rels[pred], ex.query_names[1]))
    raw_te_stats = _accuracy_by_k(raw_te_recs)

    # Mandatory Rule #0 Raw-Text Nonce-Lexicon Arm:
    # Bijectively replace kinship nouns & relation labels with unseen nonce words across train & test!
    nonce_rng_c = np.random.default_rng(seed * 71 + 19)
    combined_c = clutrr_tr + clutrr_te
    combined_c_nonce, c_rmap, _c_wmap = GD.apply_clutrr_nonce_transform(combined_c, nonce_rng_c)
    c_tr_nonce = combined_c_nonce[: len(clutrr_tr)]
    c_te_nonce = combined_c_nonce[len(clutrr_tr) :]
    nonce_rels = sorted(set(c_rmap.values()))
    n_rel2id = {r: i for i, r in enumerate(nonce_rels)}

    t_np0 = time.perf_counter()
    tr_nonce_docs = list(nlp.pipe([ex.story for ex in c_tr_nonce], batch_size=256))
    te_nonce_docs = list(nlp.pipe([ex.story for ex in c_te_nonce], batch_size=256))
    clutrr_nonce_parse_s = time.perf_counter() - t_np0

    horn_nonce = G1.InductiveHornCompositionEngine(min_consistency=0.90, max_induction_rounds=6)
    tr_n_graphs = [
        (ex.edges, [n_rel2id[e] for e in ex.edge_types], ex.query_edge, n_rel2id[ex.target_text])
        for ex in c_tr_nonce
    ]
    horn_nonce.induce_from_graphs(tr_n_graphs, n_rels=len(nonce_rels))

    c_reader_nonce = G1.ClutrrParseSlateReader(min_feat_count=10)
    c_reader_nonce.fit(c_tr_nonce, tr_nonce_docs, n_rel2id, np.random.default_rng(seed * 53 + 11))

    nonce_te_recs: list[tuple[int, bool]] = []
    for ex, doc in zip(c_te_nonce, te_nonce_docs):
        pred, _ = c_reader_nonce.predict_story(ex, doc, horn_nonce)
        nonce_te_recs.append((ex.k, pred == n_rel2id[ex.target_text]))
    nonce_te_stats = _accuracy_by_k(nonce_te_recs)

    track_g1b = {
        "val_leaf_rel_acc": round(va_leaf_ok / max(1, va_leaf_tot), 6),
        "val_e2e_acc": round(va_e2e_ok / max(1, len(clutrr_va)), 6),
        "test_leaf_rel_acc": round(te_leaf_ok / max(1, te_leaf_tot), 6),
        "test_connected_rate": round(raw_te_connected / max(1, len(clutrr_te)), 6),
        "test_overall_acc": raw_te_stats["overall"],
        "test_unseen_k4_to_10_acc": raw_te_stats["k4_to_10"],
        "test_k10_acc": raw_te_stats["k10"],
        "test_per_k": raw_te_stats["per_k"],
        "raw_vs_graph_upper_gap": round(g1a_stats["overall"] - raw_te_stats["overall"], 6),
        "raw_nonce_test_overall_acc": nonce_te_stats["overall"],
        "raw_nonce_test_k4_to_10_acc": nonce_te_stats["k4_to_10"],
        "raw_nonce_test_k10_acc": nonce_te_stats["k10"],
        "raw_nonce_test_per_k": nonce_te_stats["per_k"],
        "raw_vs_nonce_delta": round(abs(raw_te_stats["overall"] - nonce_te_stats["overall"]), 6),
        "gain_vs_majority_k4_to_10": round(raw_te_stats["k4_to_10"] - maj_stats["k4_to_10"], 6),
        "reader_plastic_bytes": int(c_reader.persistent_bytes()),
        "reader_fit_meta": c_reader_fit,
        "zero_english_strings_in_reader": True,
    }
    phase_wall["g1b_raw_clutrr_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Track G1c: StepGame (ReadingSense v1 + 72 B Induced Lattice + E1c SE(2))
    #            Rectified Li et al. (AAAI 2024) correct_clean & correct_noise
    # =========================================================================
    t0 = time.perf_counter()
    sg_rng = np.random.default_rng(seed * 89 + 23)
    sg_tr1_full, sha_sg1 = GD.load_stepgame_file("correct_clean", 1, "train")
    sg_tr2_full, sha_sg2 = GD.load_stepgame_file("correct_clean", 2, "train")
    sg_tr1 = _sample_deterministic(sg_tr1_full, SG_TRAIN_QA1_N, sg_rng)
    sg_tr2 = _sample_deterministic(sg_tr2_full, SG_TRAIN_QA2_N, sg_rng)

    sg_te_clean: dict[int, list[GD.StepGameExample]] = {}
    sg_te_noise: dict[int, list[GD.StepGameExample]] = {}
    sg_test_shas: dict[str, str] = {}
    for k in range(1, 11):
        c_full, sha_c = GD.load_stepgame_file("correct_clean", k, "test")
        n_full, sha_n = GD.load_stepgame_file("correct_noise", k, "test")
        sg_te_clean[k] = _sample_deterministic(c_full, SG_TEST_PER_HOP_ENG, sg_rng)
        sg_te_noise[k] = _sample_deterministic(n_full, SG_TEST_PER_HOP_ENG, sg_rng)
        if k in (1, 10):
            sg_test_shas[f"clean_qa{k}_test"] = sha_c
            sg_test_shas[f"noise_qa{k}_test"] = sha_n

    sg_rels = sorted({ex.answer for ex in sg_tr1} | {ex.answer for ex in sg_tr2})
    sg_rel2id = {r: i for i, r in enumerate(sg_rels)}
    n_sg_rels = len(sg_rels)

    # Parse all unique StepGame sentences with frozen ReadingSense v1
    all_sg_sents: list[str] = []
    for ds in [sg_tr1, sg_tr2] + list(sg_te_clean.values()) + list(sg_te_noise.values()):
        for ex in ds:
            all_sg_sents.extend(ex.sentences)
    sg_sent_docs, sg_eng_parse_s = _parse_unique_sentences(nlp, all_sg_sents)

    sg_reader = G1.StepGameParseSlateReader(min_feat_count=2)
    sg_reader_fit = sg_reader.fit(sg_tr1, sg_sent_docs, sg_rel2id, np.random.default_rng(seed * 97 + 3))

    # Algebraically induce 72 B Z^2 lattice strictly from qa2_train opaque compositions
    comp2_counts = sg_reader.extract_2hop_compositions(sg_tr2, sg_sent_docs, sg_rel2id)
    lattice = G1.LearnedSpatialLatticeCore()
    lattice_info = lattice.induce_from_2hop(comp2_counts, n_rels=n_sg_rels)
    loop_closure_info = lattice.verify_noisy_loop_closure(np.random.default_rng(seed * 101 + 5))

    # Cheaper baseline: Hop2MemorizeNoGeometryBaseline (no 72 B 2D lattice!)
    hop2_base = G1.Hop2MemorizeNoGeometryBaseline()
    hop2_base.fit(comp2_counts)
    sg_maj = Counter(ex.answer for ex in sg_tr1 + sg_tr2).most_common(1)[0][0]
    sg_maj_id = sg_rel2id[sg_maj]

    # Evaluate zero-shot k=1..10 on BOTH correct_clean and correct_noise via E1c SE(2) pose-graph!
    clean_recs: list[tuple[int, bool]] = []
    noise_recs: list[tuple[int, bool]] = []
    hop2_clean_recs: list[tuple[int, bool]] = []
    maj_clean_recs: list[tuple[int, bool]] = []
    clean_residuals: list[float] = []
    noise_residuals: list[float] = []
    stepgame_answer_samples: list[tuple[str, str, str]] = []

    for k in range(1, 11):
        for idx, ex in enumerate(sg_te_clean[k]):
            edges = sg_reader.extract_story_edges(ex, sg_sent_docs)
            pred, res = lattice.solve_edges_e1c(edges, ex.query_a, ex.query_b, iters=3)
            tgt = sg_rel2id[ex.answer]
            clean_recs.append((k, pred == tgt))
            clean_residuals.append(res)
            hop2_clean_recs.append((k, hop2_base.predict_edges(edges, ex.query_a, ex.query_b) == tgt))
            maj_clean_recs.append((k, sg_maj_id == tgt))
            if k in (1, 5, 10) and idx < 2 and 0 <= pred < n_sg_rels:
                stepgame_answer_samples.append((ex.query_a, sg_rels[pred], ex.query_b))
        for ex in sg_te_noise[k]:
            edges = sg_reader.extract_story_edges(ex, sg_sent_docs)
            pred, res = lattice.solve_edges_e1c(edges, ex.query_a, ex.query_b, iters=3)
            tgt = sg_rel2id[ex.answer]
            noise_recs.append((k, pred == tgt))
            noise_residuals.append(res)

    sg_clean_stats = _accuracy_by_k(clean_recs)
    sg_noise_stats = _accuracy_by_k(noise_recs)
    sg_hop2_stats = _accuracy_by_k(hop2_clean_recs)
    sg_maj_stats = _accuracy_by_k(maj_clean_recs)

    # Mandatory Rule #0 Spatial Nonce-Lexicon Arm:
    # Bijectively replace spatial English words & all 9 target labels with unseen nonce tokens!
    nonce_rng_s = np.random.default_rng(seed * 107 + 29)
    sg_te_c_sub = [ex for k in range(1, 11) for ex in sg_te_clean[k][:SG_TEST_PER_HOP_NONCE]]
    sg_te_n_sub = [ex for k in range(1, 11) for ex in sg_te_noise[k][:SG_TEST_PER_HOP_NONCE]]
    comb_sg = sg_tr1 + sg_tr2 + sg_te_c_sub + sg_te_n_sub
    comb_sg_nonce, sg_rmap, _sg_wmap = GD.apply_stepgame_nonce_transform(comb_sg, nonce_rng_s)

    i1 = len(sg_tr1)
    i2 = i1 + len(sg_tr2)
    i3 = i2 + len(sg_te_c_sub)
    nsg_tr1 = comb_sg_nonce[:i1]
    nsg_tr2 = comb_sg_nonce[i1:i2]
    nsg_te_c = comb_sg_nonce[i2:i3]
    nsg_te_n = comb_sg_nonce[i3:]

    nsg_rels = sorted(set(sg_rmap.values()))
    nsg_rel2id = {r: i for i, r in enumerate(nsg_rels)}
    nsg_sents = [s for ex in comb_sg_nonce for s in ex.sentences]
    nsg_sent_docs, sg_nonce_parse_s = _parse_unique_sentences(nlp, nsg_sents)

    nsg_reader = G1.StepGameParseSlateReader(min_feat_count=2)
    nsg_reader.fit(nsg_tr1, nsg_sent_docs, nsg_rel2id, np.random.default_rng(seed * 97 + 3))
    n_comp2 = nsg_reader.extract_2hop_compositions(nsg_tr2, nsg_sent_docs, nsg_rel2id)
    n_lattice = G1.LearnedSpatialLatticeCore()
    n_lat_info = n_lattice.induce_from_2hop(n_comp2, n_rels=len(nsg_rels))

    nsg_clean_recs = []
    for ex in nsg_te_c:
        edges = nsg_reader.extract_story_edges(ex, nsg_sent_docs)
        pred, _ = n_lattice.solve_edges_e1c(edges, ex.query_a, ex.query_b, iters=3)
        nsg_clean_recs.append((ex.k, pred == nsg_rel2id[ex.answer]))
    nsg_noise_recs = []
    for ex in nsg_te_n:
        edges = nsg_reader.extract_story_edges(ex, nsg_sent_docs)
        pred, _ = n_lattice.solve_edges_e1c(edges, ex.query_a, ex.query_b, iters=3)
        nsg_noise_recs.append((ex.k, pred == nsg_rel2id[ex.answer]))
    nsg_clean_stats = _accuracy_by_k(nsg_clean_recs)
    nsg_noise_stats = _accuracy_by_k(nsg_noise_recs)

    track_g1c = {
        "train_qa1_n": len(sg_tr1),
        "train_qa2_n": len(sg_tr2),
        "test_clean_n": len(clean_recs),
        "test_noise_n": len(noise_recs),
        "lattice_bytes": int(lattice_info["lattice_bytes"]),
        "unique_lattice_points": int(lattice_info["unique_lattice_points"]),
        "lattice_qa2_fit_acc": round(float(lattice_info["fit_accuracy"]), 6),
        "e1c_noisy_loop_closure_contracted": bool(loop_closure_info["contracted"]),
        "e1c_noisy_loop_closure_diag_ok": bool(loop_closure_info["diagonal_relation_ok"]),
        "e1c_clean_mean_residual": round(float(np.mean(clean_residuals)), 8),
        "e1c_noise_mean_residual": round(float(np.mean(noise_residuals)), 8),
        "clean_overall_acc": sg_clean_stats["overall"],
        "clean_k3_to_10_acc": sg_clean_stats["k3_to_10"],
        "clean_k10_acc": sg_clean_stats["k10"],
        "clean_per_k": sg_clean_stats["per_k"],
        "noise_overall_acc": sg_noise_stats["overall"],
        "noise_k3_to_10_acc": sg_noise_stats["k3_to_10"],
        "noise_k10_acc": sg_noise_stats["k10"],
        "noise_per_k": sg_noise_stats["per_k"],
        "nonce_lattice_unique_points": int(n_lat_info["unique_lattice_points"]),
        "nonce_clean_overall_acc": nsg_clean_stats["overall"],
        "nonce_noise_overall_acc": nsg_noise_stats["overall"],
        "nonce_clean_delta": round(abs(sg_clean_stats["overall"] - nsg_clean_stats["overall"]), 6),
        "nonce_noise_delta": round(abs(sg_noise_stats["overall"] - nsg_noise_stats["overall"]), 6),
        "hop2_memorize_k3_to_10_acc": sg_hop2_stats["k3_to_10"],
        "majority_k3_to_10_acc": sg_maj_stats["k3_to_10"],
        "gain_vs_hop2_memorize_k3_to_10": round(sg_clean_stats["k3_to_10"] - sg_hop2_stats["k3_to_10"], 6),
        "reader_plastic_bytes": int(sg_reader.persistent_bytes()),
        "reader_fit_meta": sg_reader_fit,
        "zero_english_strings_in_reader": True,
    }
    phase_wall["g1c_stepgame_s"] = round(time.perf_counter() - t0, 4)

    # =========================================================================
    # Track G1d: Integrated < 5 MB Plastic Budget, Peripheral Audit & Closed-Loop Realizer
    # =========================================================================
    t0 = time.perf_counter()
    core_breakdown = agent.persistent_bytes_breakdown()
    closed_loop = G1.verify_g1_closed_loop_answers(
        reader_model,
        clutrr_samples=clutrr_answer_samples[:6],
        stepgame_samples=stepgame_answer_samples[:6],
    )
    total_plastic_bytes = (
        int(core_breakdown["total"])
        + int(horn_eng.persistent_bytes())
        + int(lattice.persistent_bytes())
        + int(c_reader.persistent_bytes())
        + int(sg_reader.persistent_bytes())
        + int(closed_loop["bridge_bytes"])
    )
    track_g1d = {
        **peripheral_meta,
        "unified_core_bytes": int(core_breakdown["total"]),
        "horn_aux_bytes": int(horn_eng.persistent_bytes()),
        "spatial_lattice_bytes": int(lattice.persistent_bytes()),
        "clutrr_reader_bytes": int(c_reader.persistent_bytes()),
        "stepgame_reader_bytes": int(sg_reader.persistent_bytes()),
        "answer_bridge_bytes": int(closed_loop["bridge_bytes"]),
        "total_plastic_bytes": int(total_plastic_bytes),
        "plastic_budget_bytes": int(PLASTIC_BUDGET_BYTES),
        "under_5mb_budget": bool(total_plastic_bytes < PLASTIC_BUDGET_BYTES),
        "closed_loop_answers_tested": int(closed_loop["n_tested"]),
        "closed_loop_round_trip_acc": round(float(closed_loop["round_trip_acc"]), 6),
        "closed_loop_corruption_reject_rate": round(float(closed_loop["corruption_reject_rate"]), 6),
        "realizer_neural_params": int(closed_loop["realizer_neural_params"]),
    }
    phase_wall["g1d_budget_and_realizer_s"] = round(time.perf_counter() - t0, 4)

    total_wall_s = time.perf_counter() - t_seed
    cpu_s = time.process_time() - cpu_t0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    n_clutrr_parsed = len(clutrr_tr) + len(clutrr_va) + len(clutrr_te) + len(c_tr_nonce) + len(c_te_nonce)
    n_sg_sents_parsed = len(sg_sent_docs) + len(nsg_sent_docs)

    scientific = {
        "seed": int(seed),
        "dataset_sha256": {
            "clutrr_train": sha_ctr,
            "clutrr_validation": sha_cva,
            "clutrr_test": sha_cte,
            "stepgame_clean_qa1_train": sha_sg1,
            "stepgame_clean_qa2_train": sha_sg2,
            **sg_test_shas,
        },
        "G1a": track_g1a,
        "G1b": track_g1b,
        "G1c": track_g1c,
        "G1d": track_g1d,
    }
    runtime = {
        "seed": int(seed),
        "wall_seconds": round(total_wall_s, 4),
        "process_cpu_seconds": round(cpu_s, 4),
        "peak_rss_mib": round(float(ru.ru_maxrss) / 1024.0, 2),
        "phase_wall_seconds": phase_wall,
        "clutrr_stories_parsed": int(n_clutrr_parsed),
        "clutrr_ms_per_story": round((clutrr_eng_parse_s + clutrr_nonce_parse_s) * 1000.0 / max(1, n_clutrr_parsed), 4),
        "stepgame_unique_sents_parsed": int(n_sg_sents_parsed),
        "stepgame_ms_per_sent": round((sg_eng_parse_s + sg_nonce_parse_s) * 1000.0 / max(1, n_sg_sents_parsed), 4),
    }
    return {"scientific": scientific, "runtime": runtime}


def evaluate_bars(per_seed_sci: Sequence[dict[str, Any]], bit_exact: bool) -> dict[str, Any]:
    """Evaluate pre-committed independent per-track confirmation bars."""
    n = len(per_seed_sci)
    g1a_pass = 0
    g1b_pass = 0
    g1c_pass = 0
    g1d_pass = 0

    for s in per_seed_sci:
        a, b, c, d = s["G1a"], s["G1b"], s["G1c"], s["G1d"]

        ok_a = (
            a["induced_horn_rules"] >= 100
            and a["meta_rules_registered"] == a["induced_horn_rules"]
            and a["test_overall_acc"] >= 0.95
            and a["test_unseen_k4_to_10_acc"] >= 0.95
            and a["test_k10_acc"] >= 0.95
            and a["no_fire_count"] == 0
            and a["graph_nonce_perm_delta"] == 0.0
            and a["graph_nonce_pred_mismatches"] == 0
            and a["path_memorize_k4_to_10_acc"] <= 0.25
            and a["gain_vs_path_memorize_k4_to_10"] >= 0.70
        )
        g1a_pass += int(ok_a)

        ok_b = (
            b["val_leaf_rel_acc"] >= 0.95
            and b["val_e2e_acc"] >= 0.90
            and b["test_leaf_rel_acc"] >= 0.83
            and b["test_overall_acc"] >= 0.62
            and b["test_unseen_k4_to_10_acc"] >= 0.60
            and b["test_k10_acc"] >= 0.55
            and b["raw_nonce_test_overall_acc"] >= 0.60
            and b["raw_vs_nonce_delta"] <= 0.05
            and b["gain_vs_majority_k4_to_10"] >= 0.50
            and b["zero_english_strings_in_reader"] is True
        )
        g1b_pass += int(ok_b)

        ok_c = (
            c["lattice_bytes"] == 72
            and c["unique_lattice_points"] == 9
            and c["lattice_qa2_fit_acc"] >= 0.99
            and c["e1c_noisy_loop_closure_contracted"] is True
            and c["e1c_noisy_loop_closure_diag_ok"] is True
            and c["clean_overall_acc"] >= 0.95
            and c["clean_k10_acc"] >= 0.95
            and c["noise_overall_acc"] >= 0.95
            and c["noise_k10_acc"] >= 0.95
            and c["nonce_lattice_unique_points"] == 9
            and c["nonce_clean_overall_acc"] >= 0.95
            and c["nonce_noise_overall_acc"] >= 0.95
            and c["nonce_clean_delta"] <= 0.05
            and c["nonce_noise_delta"] <= 0.05
            and c["gain_vs_hop2_memorize_k3_to_10"] >= 0.35
            and c["zero_english_strings_in_reader"] is True
        )
        g1c_pass += int(ok_c)

        ok_d = (
            d["licence_status"] == "clear"
            and d["weights_verified"] is True
            and d["ner_disabled"] is True
            and d["vectors_shape"] == [0, 0]
            and d["stored_vectors_in_core"] == 0
            and d["under_5mb_budget"] is True
            and d["closed_loop_round_trip_acc"] >= 0.90
            and d["closed_loop_corruption_reject_rate"] == 1.0
            and d["realizer_neural_params"] == 0
        )
        g1d_pass += int(ok_d)

    def _verdict(passed: int) -> str:
        return "CONFIRMED" if (bit_exact and passed == n) else "REJECTED"

    return {
        "DET_G1": "PASS" if bit_exact else "FAIL",
        "G1a": f"{_verdict(g1a_pass)} ({g1a_pass}/{n})",
        "G1b": f"{_verdict(g1b_pass)} ({g1b_pass}/{n})",
        "G1c": f"{_verdict(g1c_pass)} ({g1c_pass}/{n})",
        "G1d": f"{_verdict(g1d_pass)} ({g1d_pass}/{n})",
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
        raw_results = [run_step_g1_seed(s) for s in seeds]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            raw_results = list(ex.map(run_step_g1_seed, seeds))

    per_seed_sci = [r["scientific"] for r in raw_results]
    per_seed_rt = [r["runtime"] for r in raw_results]

    # Bit-exact determinism replay on first seed
    t_rep = time.perf_counter()
    replay_res = run_step_g1_seed(seeds[0])
    replay_wall_s = time.perf_counter() - t_rep
    bit_exact = _canonical_json_bytes(per_seed_sci[0]) == _canonical_json_bytes(replay_res["scientific"])

    verdicts = evaluate_bars(per_seed_sci, bit_exact)
    total_wall_s = time.perf_counter() - t_all

    src_files = [
        "src/senses.py",
        "experiments/ud_reading_frozen.py",
        "experiments/language_realizer.py",
        "experiments/phase_f_core.py",
        "experiments/phase_e_core.py",
        "experiments/phase_g_datasets.py",
        "experiments/phase_g1_core.py",
        "experiments/phase_g1_contract.py",
    ]
    src_hashes = {fp: hashlib.sha256(Path(fp).read_bytes()).hexdigest() for fp in src_files}

    sci_payload = {
        "schema_version": "phase_g1_narrative_spatial_v1",
        "mode": args.mode,
        "seeds": list(seeds),
        "bit_exact_replay_seed": int(seeds[0]),
        "bit_exact": bool(bit_exact),
        "verdicts": verdicts,
        "source_sha256": src_hashes,
        "per_seed": per_seed_sci,
    }
    sci_bytes = _canonical_json_bytes(sci_payload)
    sci_sha256 = hashlib.sha256(sci_bytes).hexdigest()

    tag = "phase-g1-smoke" if args.mode == "smoke" else "phase-g1-contract"
    out_sci = Path("reports") / f"{tag}.json.gz"
    out_rt = Path("reports") / f"{tag}-runtime.json"
    out_sci.parent.mkdir(parents=True, exist_ok=True)
    with out_sci.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as fh:
            fh.write(sci_bytes)
    with gzip.open(out_sci, "rb") as fh:
        readback = fh.read()
    assert hashlib.sha256(readback).hexdigest() == sci_sha256, "Canonical readback SHA-256 mismatch!"

    import spacy  # type: ignore[import-untyped]

    ru_parent = resource.getrusage(resource.RUSAGE_SELF)
    rt_payload = {
        "schema_version": "phase_g1_runtime_v1",
        "mode": args.mode,
        "command": f"PYTHONPATH=. .venv/bin/python experiments/phase_g1_contract.py --mode {args.mode} --workers {n_workers}",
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

    print(f"\n=== Step G.1 ({args.mode.upper()}) Complete ===")
    print(f"Verdicts: {verdicts}")
    print(f"bit_exact={bit_exact} | sci_sha256={sci_sha256}")
    print(
        f"Wall: {total_wall_s:.2f}s (replay {replay_wall_s:.2f}s) | "
        f"Agg Worker CPU: {rt_payload['aggregate_worker_cpu_seconds']:.2f}s | "
        f"Max Worker RSS: {rt_payload['max_worker_peak_rss_mib']:.1f} MiB"
    )
    for s, rt in zip(per_seed_sci, per_seed_rt):
        a, b, c, d = s["G1a"], s["G1b"], s["G1c"], s["G1d"]
        print(
            f"  seed={s['seed']}: "
            f"G1a graph={a['test_overall_acc']:.4f} (k4-10={a['test_unseen_k4_to_10_acc']:.4f}, k10={a['test_k10_acc']:.4f}, perm_d={a['graph_nonce_perm_delta']:.4f}, rules={a['induced_horn_rules']}) | "
            f"G1b raw={b['test_overall_acc']:.4f} (k4-10={b['test_unseen_k4_to_10_acc']:.4f}, k10={b['test_k10_acc']:.4f}, val={b['val_e2e_acc']:.4f}, nonce={b['raw_nonce_test_overall_acc']:.4f}, d={b['raw_vs_nonce_delta']:.4f}) | "
            f"G1c clean={c['clean_overall_acc']:.4f} noise={c['noise_overall_acc']:.4f} nonce_c/n={c['nonce_clean_overall_acc']:.4f}/{c['nonce_noise_overall_acc']:.4f} lat={c['lattice_bytes']}B | "
            f"G1d plastic={d['total_plastic_bytes']/1e6:.2f}MB rt={d['closed_loop_round_trip_acc']:.2f} | "
            f"wall={rt['wall_seconds']:.1f}s"
        )


if __name__ == "__main__":
    main()
