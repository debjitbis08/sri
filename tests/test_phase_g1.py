"""Unit tests for Phase G Step G.1 (CLUTRR + StepGame rule-free induction & ReadingSense v1)."""

from __future__ import annotations

import unittest
from collections import Counter

import numpy as np

import experiments.phase_f_core as PF
import experiments.phase_g1_core as G1
import experiments.phase_g_datasets as GD
import src.senses as SN


def _synthetic_group_graphs(perm: np.ndarray | None = None):
    """Build synthetic opaque k=2,3 training graphs & k=10 test chains over Z_5 addition group.

    Relation r in {0..4} composes via (r1 + r2) mod 5 — completely non-English, opaque algebra!
    """
    p = np.arange(5) if perm is None else perm
    train = []
    for a in range(5):
        for b in range(5):
            train.append(([(0, 1), (1, 2)], [int(p[a]), int(p[b])], (0, 2), int(p[(a + b) % 5])))
    for a in range(5):
        for b in range(5):
            c = (a + 2 * b) % 5
            train.append(([(0, 1), (1, 2), (2, 3)], [int(p[a]), int(p[b]), int(p[c])], (0, 3), int(p[(a + b + c) % 5])))

    rng = np.random.default_rng(42)
    test = []
    for _ in range(30):
        seq = rng.integers(0, 5, size=10).tolist()
        edges = [(i, i + 1) for i in range(10)]
        rids = [int(p[x]) for x in seq]
        tgt = int(p[sum(seq) % 5])
        test.append((edges, rids, (0, 10), tgt))
    return train, test


class TestPhaseG1Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = SN.get("spacy-en-sm-syntax")
        cls.encoder = cls.spec.load("cpu")

    def test_horn_induction_zero_shot_k10_and_permutation_invariance(self) -> None:
        train0, test0 = _synthetic_group_graphs(None)
        meta0 = PF.FactLevelMetaRuleEngine()
        eng0 = G1.InductiveHornCompositionEngine()
        n_rules0 = eng0.induce_from_graphs(train0, n_rels=5, meta_engine=meta0)
        self.assertEqual(n_rules0, 25)
        self.assertEqual(len(meta0.rules), 25)

        preds0 = []
        hits0 = 0
        for edges, rids, qe, tgt in test0:
            pred, n_cand = eng0.solve_graph_via_meta_rules(edges, rids, qe, meta0)
            self.assertEqual(n_cand, 1)
            preds0.append(pred)
            if pred == tgt:
                hits0 += 1
        self.assertEqual(hits0, len(test0))

        # Cheaper baseline memorizes k=2,3 only -> 0.0 on k=10
        base = G1.PathMemorizeBaseline()
        base.fit(train0)
        base_hits = sum(base.predict(e, r, qe, fallback_majority=False) == tgt for e, r, qe, tgt in test0)
        self.assertEqual(base_hits, 0)

        # Random bijective permutation of opaque relation IDs -> exact 0.0 delta
        rng = np.random.default_rng(123)
        perm = rng.permutation(5)
        inv_perm = np.argsort(perm)
        train1, test1 = _synthetic_group_graphs(perm)
        meta1 = PF.FactLevelMetaRuleEngine()
        eng1 = G1.InductiveHornCompositionEngine()
        self.assertEqual(eng1.induce_from_graphs(train1, n_rels=5, meta_engine=meta1), 25)

        for idx, (edges, rids, qe, tgt) in enumerate(test1):
            pred, _ = eng1.solve_graph_via_meta_rules(edges, rids, qe, meta1)
            self.assertEqual(pred, tgt)
            self.assertEqual(int(inv_perm[pred]), preds0[idx])

    def test_learned_spatial_lattice_72b_e1c_and_permutation_invariance(self) -> None:
        true_vecs = [
            (0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
            (1, 1), (1, -1), (-1, 1), (-1, -1),
        ]
        vec2r = {v: i for i, v in enumerate(true_vecs)}

        def _build_comp(perm: np.ndarray) -> Counter[tuple[int, int, int]]:
            cc: Counter[tuple[int, int, int]] = Counter()
            for r1, (x1, y1) in enumerate(true_vecs):
                for r2, (x2, y2) in enumerate(true_vecs):
                    sx = 1 if x1 + x2 > 0 else (-1 if x1 + x2 < 0 else 0)
                    sy = 1 if y1 + y2 > 0 else (-1 if y1 + y2 < 0 else 0)
                    ro = vec2r[(sx, sy)]
                    cc[(int(perm[r1]), int(perm[r2]), int(perm[ro]))] += 5
            return cc

        rng = np.random.default_rng(999)
        perm = rng.permutation(9)
        inv_perm = np.argsort(perm)

        lat = G1.LearnedSpatialLatticeCore()
        info = lat.induce_from_2hop(_build_comp(perm), n_rels=9)
        self.assertEqual(info["unique_lattice_points"], 9)
        self.assertEqual(info["fit_accuracy"], 1.0)
        self.assertEqual(info["lattice_bytes"], 72)
        self.assertEqual(lat.zero_rel, int(perm[0]))

        lc = lat.verify_noisy_loop_closure(np.random.default_rng(7))
        self.assertTrue(lc["contracted"])
        self.assertTrue(lc["diagonal_relation_ok"])

        edges = []
        pos_x, pos_y = 0, 0
        nodes = [chr(ord("A") + i) for i in range(11)]
        steps = [1, 3, 5, 1, 2, 4, 6, 3, 1, 5]
        for i, st in enumerate(steps):
            vx, vy = true_vecs[st]
            pos_x += vx
            pos_y += vy
            edges.append((nodes[i + 1], nodes[i], int(perm[st])))
        edges.append(("Z", "Y", int(perm[7])))
        sx = 1 if pos_x > 0 else (-1 if pos_x < 0 else 0)
        sy = 1 if pos_y > 0 else (-1 if pos_y < 0 else 0)
        expected = int(perm[vec2r[(sx, sy)]])
        pred, mean_res = lat.solve_edges_e1c(edges, nodes[10], nodes[0])
        self.assertEqual(pred, expected)
        self.assertEqual(int(inv_perm[pred]), vec2r[(sx, sy)])
        self.assertLess(mean_res, 1e-5)

    def test_reading_sense_and_closed_loop_g1_answers(self) -> None:
        self.assertEqual(self.encoder.model.nlp.vocab.vectors.shape, (0, 0))
        self.assertNotIn("ner", self.encoder.model.nlp.pipe_names)

        doc = self.encoder.model.nlp("G is at the 6 o'clock position relative to R.")
        self.assertEqual(G1.StepGameParseSlateReader.distinct_agents(doc), ["G", "R"])

        res = G1.verify_g1_closed_loop_answers(
            self.encoder.model,
            clutrr_samples=[("Donald", "aunt", "Dorothy"), ("Jennifer", "grandfather", "Jason")],
            stepgame_samples=[("B", "upper-left", "H"), ("X", "left", "K")],
        )
        self.assertEqual(res["realizer_neural_params"], 0)
        self.assertEqual(res["round_trip_acc"], 1.0)
        self.assertEqual(res["corruption_reject_rate"], 1.0)

    def test_bijective_nonce_transforms(self) -> None:
        rng = np.random.default_rng(17)
        ex_c = GD.ClutrrExample(
            story_id="0",
            story="Dorothy's brother Michael is the father of Donald.",
            edges=((0, 1), (1, 2)),
            edge_types=("father", "sister"),
            query_edge=(0, 2),
            query_names=("Donald", "Dorothy"),
            target_text="aunt",
            leaves=(("Donald", "father", "Michael"), ("Michael", "sister", "Dorothy")),
            k=2,
        )
        nc, rmap, wmap = GD.apply_clutrr_nonce_transform([ex_c], rng)
        self.assertNotIn("brother", nc[0].story.lower())
        self.assertNotIn("father", nc[0].story.lower())
        self.assertEqual(nc[0].target_text, rmap["aunt"])
        self.assertEqual(len(set(rmap.values())), len(rmap))
        self.assertEqual(len(set(wmap.values())), len(wmap))

        ex_s = GD.StepGameExample(
            sentences=("B is to the upper-left of H.",),
            query_a="B",
            query_b="H",
            answer="upper-left",
            k=1,
        )
        ns, s_rmap, _ = GD.apply_stepgame_nonce_transform([ex_s], rng)
        self.assertNotIn("upper-left", ns[0].sentences[0].lower())
        self.assertEqual(ns[0].answer, s_rmap["upper-left"])
        self.assertEqual(len(set(s_rmap.values())), len(s_rmap))


if __name__ == "__main__":
    unittest.main()
