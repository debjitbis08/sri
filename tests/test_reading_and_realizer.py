"""Unit tests for Step L1: Frozen Peripheral ReadingSense v1 (`spacy-en-sm-syntax`),
structured `ParseSlate` extraction, Stage 1 compositional `LanguageRealizerV1`,
closed-loop reafferent round-trip faithfulness, nonce-word invariance, and
`ReversibleQuotientManager` (`eq`) diminutive resolution (zero static alias dict).
"""
from __future__ import annotations

import unittest

from src import senses as SN
from experiments import language_realizer as LR
from experiments import phase_c_core as PC
from experiments import phase_f_core as PF
from experiments import phase_f_stage2_core as S2
from experiments import ud_reading_frozen as UDR


class TestReadingSenseV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = SN.get("spacy-en-sm-syntax")
        cls.encoder = cls.spec.load("cpu")
        cls.reader = cls.encoder.model

    def test_licence_manifest_and_rule0_invariants(self) -> None:
        self.assertEqual(self.spec.sense, "reading")
        self.assertEqual(self.spec.licence.status, "clear")
        self.assertTrue(self.spec.verify_weights())
        self.assertNotIn("ner", self.reader.nlp.pipe_names)
        self.assertEqual(self.reader.nlp.vocab.vectors.shape, (0, 0))
        self.assertEqual(self.reader.parameters, UDR.EXPECTED_ACTIVE_PARAMS)
        self.assertEqual(self.reader.disk_bytes, UDR.EXPECTED_ACTIVE_DISK_BYTES)

    def test_bit_exact_determinism(self) -> None:
        sents = [
            "Elephants have big flappy ears, thick legs, and a long trunk.",
            "Open the red door after you pick up the blue key.",
            "Alice went to the park with her dax Bob.",
        ]
        s1 = self.encoder(sents)
        s2 = self.encoder(sents)
        self.assertEqual(s1, s2)

    def test_nested_modifier_variable_binding_separation(self) -> None:
        s_rb = self.reader.parse_one("Put the red ball next to the blue box.")
        s_br = self.reader.parse_one("Put the blue ball next to the red box.")

        def _extract_put_binding(sl: UDR.ParseSlate):
            pf = next(f for f in sl.frames if f.pred_lemma == "put")
            obj = sl.mentions[pf.arg1_mention]  # type: ignore[index]
            prep_l, p_mid = pf.prep_args[0]
            dst = sl.mentions[p_mid]
            return (obj.head_lemma, obj.modifiers, prep_l, dst.head_lemma, dst.modifiers)

        b1 = _extract_put_binding(s_rb)
        b2 = _extract_put_binding(s_br)
        self.assertEqual(b1, ("ball", ("red",), "next_to", "box", ("blue",)))
        self.assertEqual(b2, ("ball", ("blue",), "next_to", "box", ("red",)))
        self.assertNotEqual(b1, b2)

    def test_temporal_advcl_discourse_edge(self) -> None:
        sl = self.reader.parse_one("Open the red door after you pick up the blue key.")
        preds = [f.pred_lemma for f in sl.frames]
        self.assertIn("open", preds)
        self.assertIn("pick_up", preds)
        self.assertTrue(any(e.kind == "TEMPORAL_AFTER" and e.marker == "after" for e in sl.discourse_edges))
        f_open = next(f for f in sl.frames if f.pred_lemma == "open")
        f_pick = next(f for f in sl.frames if f.pred_lemma == "pick_up")
        self.assertEqual(sl.mentions[f_open.arg1_mention].head_lemma, "door")  # type: ignore[index]
        self.assertIn("red", sl.mentions[f_open.arg1_mention].modifiers)  # type: ignore[index]
        self.assertEqual(sl.mentions[f_pick.arg1_mention].head_lemma, "key")  # type: ignore[index]
        self.assertIn("blue", sl.mentions[f_pick.arg1_mention].modifiers)  # type: ignore[index]

    def test_possessive_kinship_and_nonce_structural_invariance(self) -> None:
        sl_son = self.reader.parse_one("Alice went to the park with her son Bob.")
        sl_dax = self.reader.parse_one("Alice went to the park with her dax Bob.")

        def _kin_frame(sl: UDR.ParseSlate):
            kf = next(f for f in sl.frames if f.pred_lemma.startswith("poss_rel:"))
            rel_w = kf.pred_lemma.split(":", 1)[1]
            poss_m = sl.mentions[kf.arg0_mention]  # type: ignore[index]
            targ_m = sl.mentions[kf.arg1_mention]  # type: ignore[index]
            coref_lemmas = [sl.mentions[c].head_lemma for c in poss_m.coref_candidates]
            return rel_w, poss_m.head_lemma, targ_m.head_lemma, coref_lemmas

        r1, p1, t1, c1 = _kin_frame(sl_son)
        r2, p2, t2, c2 = _kin_frame(sl_dax)
        self.assertEqual((r1, p1, t1), ("son", "her", "bob"))
        self.assertEqual((r2, p2, t2), ("dax", "her", "bob"))
        self.assertIn("alice", c1)
        self.assertIn("alice", c2)

    def test_parse_uncertainty_signals(self) -> None:
        sl_pp = self.reader.parse_one("Put the ball in the box on the table.")
        self.assertTrue(len(sl_pp.uncertainty.alt_attachments) >= 1)
        self.assertTrue(sl_pp.uncertainty.is_high_uncertainty)

        sl_pron = self.reader.parse_one("Drop the glass on the tile and it breaks.")
        self.assertTrue(len(sl_pron.uncertainty.ambiguous_pronouns) >= 1)

        sl_oov = self.reader.parse_one("Does a dax swim?")
        sl_clean = self.reader.parse_one("Birds usually fly.")
        self.assertLess(sl_oov.uncertainty.min_tag_margin, sl_clean.uncertainty.min_tag_margin)


class TestLanguageRealizerAndReafferentGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = SN.get("spacy-en-sm-syntax").load("cpu").model

    def _make_bridge(self, *, nonce_mode: bool):
        br = LR.CoreLanguageBridge(nonce_mode=nonce_mode, seed=520)
        rels = {rn: i for i, rn in enumerate(["is_a", "has_part", "made_of", "can", "likes", "lives_in"])}
        for rn, rid in rels.items():
            br.register_relation(rn, rid)
        specs = [
            ("obs_1", False, False, True, False),
            ("bird", False, False, False, False),
            ("robin", False, False, False, False),
            ("penguin", False, False, False, False),
            ("whale", False, False, False, False),
            ("mammal", False, False, False, False),
            ("fish", False, False, False, False),
            ("dog", False, False, False, False),
            ("cat", False, False, False, False),
            ("elephant", False, False, False, False),
            ("ear", False, True, False, False),
            ("leg", False, True, False, False),
            ("trunk", False, False, False, False),
            ("window", False, False, False, False),
            ("glass", True, False, False, False),
            ("water", True, False, False, False),
            ("dax", False, False, False, False),
            ("box", False, False, False, False),
            ("door", False, False, False, False),
            ("fly", False, False, False, True),
            ("swim", False, False, False, True),
        ]
        eids = {}
        for i, (w, is_m, is_pp, is_inst, is_act) in enumerate(specs):
            eids[w] = i
            br.register_entity(w, i, is_mass=is_m, is_plural_part=is_pp, is_instance=is_inst, is_action=is_act)
        return br, LR.LanguageRealizerV1(br), rels, eids

    def test_closed_loop_round_trip_english_and_nonce(self) -> None:
        for nonce_mode in (False, True):
            br, real, rels, eids = self._make_bridge(nonce_mode=nonce_mode)
            intents = [
                LR.CommunicativeIntent((S2.SpeechActFrame("NAMING", eids["obs_1"], rels["is_a"], eids["cat"], 1),)),
                LR.CommunicativeIntent((
                    S2.SpeechActFrame("GENERIC", eids["elephant"], rels["has_part"], eids["ear"], 1, "USUALLY"),
                    S2.SpeechActFrame("GENERIC", eids["elephant"], rels["has_part"], eids["leg"], 1, "USUALLY"),
                    S2.SpeechActFrame("GENERIC", eids["elephant"], rels["has_part"], eids["trunk"], 1, "USUALLY"),
                ), "AGGREGATE"),
                LR.CommunicativeIntent((
                    S2.SpeechActFrame("GENERIC", eids["bird"], rels["can"], eids["fly"], 1, "USUALLY"),
                    S2.SpeechActFrame("GENERIC", eids["penguin"], rels["can"], eids["fly"], -1, "NEVER"),
                ), "CONTRAST"),
                LR.CommunicativeIntent((
                    S2.SpeechActFrame("RECAST", eids["obs_1"], rels["is_a"], eids["cat"], 1, "ALWAYS", wrong_obj_id=eids["dog"]),
                ), "RECAST"),
                LR.CommunicativeIntent((
                    S2.SpeechActFrame("RECAST", eids["whale"], rels["is_a"], eids["mammal"], 1, "ALWAYS", wrong_obj_id=eids["fish"]),
                ), "RECAST"),
                LR.CommunicativeIntent((
                    S2.SpeechActFrame("GENERIC", eids["window"], rels["made_of"], eids["glass"], 1, "USUALLY"),
                )),
                LR.CommunicativeIntent((
                    S2.SpeechActFrame("GENERIC", eids["robin"], rels["is_a"], eids["bird"], 1, "USUALLY"),
                    S2.SpeechActFrame("GENERIC", eids["robin"], rels["can"], eids["fly"], 1, "USUALLY"),
                ), "ANAPHORA_CHAIN"),
                LR.CommunicativeIntent((S2.SpeechActFrame("QUESTION", eids["dax"], rels["can"], eids["swim"]),)),
                LR.CommunicativeIntent((S2.SpeechActFrame("ANSWER", eids["dax"], rels["can"], eids["swim"], polarity=-1),)),
                LR.CommunicativeIntent(
                    (), "EVOI_CHOICE",
                    choice_question=LR.ChoiceQuestionFrame("open", "red", "object", (eids["box"], eids["door"])),
                ),
            ]
            for intent in intents:
                ok, txt, gf, gcq = real.verify_reafferent_round_trip(
                    self.reader, intent, coattended_subj_id=eids["obs_1"]
                )
                self.assertTrue(ok, f"nonce={nonce_mode} failed on {txt!r}: got={gf}, cq={gcq}")

    def test_reafferent_gate_rejects_unfaithful_surface_string(self) -> None:
        br, _, rels, eids = self._make_bridge(nonce_mode=False)
        true_intent = [
            S2.SpeechActFrame("GENERIC", eids["bird"], rels["can"], eids["fly"], 1, "USUALLY"),
            S2.SpeechActFrame("GENERIC", eids["penguin"], rels["can"], eids["fly"], -1, "NEVER"),
        ]
        # Corrupted candidate drops negation on penguin (must be rejected even WITH delexicalization enabled!)
        _, got_bad, _, _ = br.parse_utterance(
            self.reader, "Birds usually fly, and penguins usually fly.", allow_delex=True
        )
        self.assertNotEqual(got_bad, true_intent)

    def test_parser_agnostic_delex_and_paraphrase_fallback(self) -> None:
        br, real, rels, eids = self._make_bridge(nonce_mode=True)
        # Unseen nonce question triggers uncertainty-driven syntactic delexicalization (zero per-parser patches!)
        q_intent = LR.CommunicativeIntent((S2.SpeechActFrame("QUESTION", eids["dax"], rels["can"], eids["swim"]),))
        ok_q, _, _, _, used_delex, _ = real.verify_reafferent_round_trip_detailed(self.reader, q_intent)
        self.assertTrue(ok_q)
        self.assertTrue(used_delex)

        # Affirmative action ANSWER where 3sg verb `-s` collides with plural noun triggers reafferent paraphrase fallback
        br_en, real_en, rels_en, eids_en = self._make_bridge(nonce_mode=False)
        ans_intent = LR.CommunicativeIntent((S2.SpeechActFrame("ANSWER", eids_en["mammal"], rels_en["can"], eids_en["swim"], polarity=1),))
        ok_a, chosen_txt, _, _, _, _ = real_en.verify_reafferent_round_trip_detailed(self.reader, ans_intent)
        self.assertTrue(ok_a, f"Failed on {chosen_txt!r}")

    def test_diminutive_resolved_via_core_reversible_eq_not_static_dict(self) -> None:
        br = LR.CoreLanguageBridge(nonce_mode=False, seed=520)
        agent = PF.UnifiedCoreV0(d=32, k=3, h=16, pz=0, n_types=4, seed=520)
        r_is_a = agent.add_relation()
        br.register_relation("is_a", r_is_a)
        id_dog = agent.add_verbal_entity([], tag="dog", dock_steps=0)
        id_doggie = agent.add_verbal_entity([], tag="doggie", dock_steps=0)
        id_obs = agent.add_verbal_entity([], tag="obs_1", dock_steps=0)
        br.register_entity("dog", id_dog)
        br.register_entity("doggie", id_doggie)
        br.register_entity("obs_1", id_obs, is_instance=True)

        # Bridge itself keeps `dog` and `doggie` distinct (zero static alias dict!)
        self.assertNotEqual(br.lemma_to_ent["dog"], br.lemma_to_ent["doggie"])
        sl = self.reader.parse_one("That is a doggie.")
        fs, _ = br.slate_to_frames(sl, coattended_subj_id=id_obs)
        self.assertEqual(len(fs), 1)
        self.assertEqual(fs[0].obj_id, id_doggie)

        # Caregiver teaches `doggie == dog` via ReversibleQuotientManager (`eq`)
        agent.quotient.propose_eq(id_obs, fs[0].obj_id, source_id=1, tier=PC.TIER_USER_FIAT)
        self.assertNotEqual(agent.quotient.canonical(id_obs), agent.quotient.canonical(id_dog))
        agent.quotient.propose_eq(id_doggie, id_dog, source_id=1, tier=PC.TIER_USER_FIAT)
        self.assertEqual(agent.quotient.canonical(id_obs), agent.quotient.canonical(id_dog))

        # And a bad external alias is cleanly reversible on retraction!
        id_cat = agent.add_verbal_entity([], tag="cat", dock_steps=0)
        agent.quotient.propose_eq(id_doggie, id_cat, source_id=99, tier=PC.TIER_EXTERNAL)
        agent.quotient.retract_source(99)
        self.assertEqual(agent.quotient.canonical(id_obs), agent.quotient.canonical(id_dog))
        self.assertNotEqual(agent.quotient.canonical(id_obs), agent.quotient.canonical(id_cat))

    def test_uninflected_reafferent_fallback_avoids_lemmatizer_rule_collisions(self) -> None:
        """Closed-loop reafferent gate automatically selects uninflected singular phrasing when
        a parser's lemmatizer fails to invert pluralized -us/-is/proper-name/nonce stems
        (zero hardcoded exception rules; parser-swap safe).
        """
        br = LR.CoreLanguageBridge(nonce_mode=False, seed=0)
        for i, rn in enumerate(("is_a", "has_part", "made_of", "can", "likes", "lives_in")):
            br.register_relation(rn, i)
        stems = ("agentu", "agenti", "cactus", "radius", "lewis", "basis", "oasis", "dax", "zorp")
        for i, w in enumerate(stems):
            br.register_entity(w, i + 1)
        br.register_entity("lowerrightl", 50)
        br.register_entity("fly", 51, is_action=True)
        real = LR.LanguageRealizerV1(br)

        for sid, stem in enumerate(stems, start=1):
            for rel_id, oid in ((5, 50), (3, 51)):
                frame = S2.SpeechActFrame("GENERIC", sid, rel_id, oid, 1, "ALWAYS", speaker_tier=PC.TIER_USER_FIAT)
                ok, chosen_txt, _, _, _, used_para = real.verify_reafferent_round_trip_detailed(self.reader, frame)
                self.assertTrue(ok, f"Failed on stem={stem!r}, rel={rel_id}, text={chosen_txt!r}")
                if stem in ("agentu", "agenti") and rel_id == 5:
                    # Confirm reafferent fallback bypassed the broken plural ("Agentus"/"Agentis")
                    self.assertTrue(used_para)
                    self.assertIn(stem, chosen_txt.lower())


if __name__ == "__main__":
    unittest.main()
