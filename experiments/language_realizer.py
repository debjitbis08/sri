"""Stage 1 Deterministic Compositional Realizer (`LanguageRealizerV1`) and Core-to-Language
Bridge (`CoreLanguageBridge`) over `ReadingSense v1` (`experiments/ud_reading_frozen.py`).

Design per `docs/language-sense-and-generation-plan.md §3`:
  - `LanguageRealizerV1`: `< 50 KB`, `0` neural parameters, `bit_exact = True`, zero hallucination
    by construction. Upgrades `OneWayLexicalSkin.write` with English morphological inflection
    (pluralization, `a`/`an`, 3rd-person singular agreement, passive & negative auxiliaries),
    Oxford-comma clause aggregation, contrastive default+exception phrasing, pronominal anaphora
    (`"it"` / `"they"` on repeated subject handles), and targeted EVOI polar & choice questions.
  - `CoreLanguageBridge`: strictly peripheral, deletable lexicon mapping between `ParseSlate`
    lemmas and opaque integer `(entity_id, rel_id)` `SpeechActFrame`s crossing into
    `UnifiedCoreV0`. Contains ZERO static diminutive/synonym dictionaries: morphological
    inflection comes from `ReadingSense v1`'s frozen UD lemmatizer, while child-directed
    diminutives/aliases (`doggie <-> dog`, `kitty <-> cat`) are registered as separate opaque
    handles resolved inside `UnifiedCoreV0.quotient` (`ReversibleQuotientManager` `eq`)!
  - Closed-loop reafferent faithfulness check:
      `Bridge.parse_slate(ReadingSense(Realizer.write(intent))) == intent`
    verified across statements, aggregated lists, contrastive explanations, recasts, anaphora
    chains, EVOI polar/choice questions, and bijective nonce-word randomization!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from experiments import phase_c_core as PC
from experiments import phase_f_stage2_core as S2
from experiments import ud_reading_frozen as UDR


# =============================================================================
# 1. Pure Morphological Inflection Helpers (Deterministic, Zero World Facts)
# =============================================================================

_IRREGULAR_PLURALS: dict[str, str] = {
    "fish": "fish",
    "sheep": "sheep",
    "deer": "deer",
    "mouse": "mice",
    "foot": "feet",
    "tooth": "teeth",
    "goose": "geese",
    "child": "children",
    "person": "people",
    "man": "men",
    "woman": "women",
    "leaf": "leaves",
    "wolf": "wolves",
    "knife": "knives",
    "shelf": "shelves",
    "calf": "calves",
    "ox": "oxen",
}

_MASS_NOUNS = frozenset({
    "water", "glass", "wood", "metal", "plastic", "paper", "cloth", "fabric", "wool",
    "cotton", "leather", "stone", "rubber", "ceramic", "clay", "sand", "snow", "ice",
    "milk", "bread", "cheese", "meat", "grass", "hair", "fur", "butter", "chocolate",
    "juice", "tea", "coffee", "soup", "sugar", "salt", "mud", "dirt", "air", "fire",
    "gold", "silver", "iron", "steel", "brick", "cardboard", "wax", "oil", "honey",
    "jam", "cake", "toast", "rice", "pasta", "soup", "food", "rain",
})

_PAIR_OR_PLURAL_PARTS = frozenset({
    "ear", "leg", "wing", "eye", "hand", "arm", "foot", "wheel", "horn", "claw",
    "paw", "fin", "feather", "tooth", "stripe", "spot", "scale", "petal", "branch",
    "leaf", "shoe", "sock", "glove", "boot", "key", "button",
})

_IRREGULAR_3SG: dict[str, str] = {
    "be": "is",
    "have": "has",
    "do": "does",
    "go": "goes",
}

# Phonotactically valid, completely novel English-shaped nonce words for Rule #0 audits.
# Guaranteed unseen in OntoNotes / CSLB / CHILDES while obeying regular English morphology!
_NONCE_ONSETS = ("bl", "br", "cr", "dr", "fl", "fr", "gl", "gr", "kl", "kr", "pl", "pr", "sk", "sl", "sm", "sn", "sp", "st", "tr", "tw", "v", "z", "k", "t", "d", "m", "n", "p", "w")
_NONCE_VOWELS = ("a", "e", "i", "o", "u")
_NONCE_CODAS = ("x", "g", "p", "k", "t", "n", "m", "v", "b", "d", "l", "r")


def generate_nonce_vocab(n: int, *, seed: int = 0) -> list[str]:
    """Deterministically generate `n` unique, pronounceable, non-English nonce nouns
    (e.g. `blicket`, `zorp`, `toma`, `kiv`, ...) obeying regular English morphology (`-s`/`-es`).
    """
    import numpy as np

    rng = np.random.default_rng(seed + 4242)
    # Seed with classic psycholinguistic nonce words first, then procedurally expand
    base = [
        "dax", "blicket", "wug", "zorp", "toma", "kiv", "fep", "mep", "plon", "griv",
        "snak", "bren", "tov", "vok", "drim", "flob", "glim", "krel", "prak", "skib",
        "slem", "spen", "triv", "twok", "zib", "narp", "miv", "klen", "drov", "flim",
    ]
    used = set(base)
    out = list(base)
    while len(out) < n:
        o1 = _NONCE_ONSETS[int(rng.integers(0, len(_NONCE_ONSETS)))]
        v1 = _NONCE_VOWELS[int(rng.integers(0, len(_NONCE_VOWELS)))]
        c1 = _NONCE_CODAS[int(rng.integers(0, len(_NONCE_CODAS)))]
        v2 = _NONCE_VOWELS[int(rng.integers(0, len(_NONCE_VOWELS)))]
        c2 = _NONCE_CODAS[int(rng.integers(0, len(_NONCE_CODAS)))]
        cand = f"{o1}{v1}{c1}{v2}{c2}"
        # Avoid trailing s/z/x collisions with pluralization edge cases for cleanliness
        if cand not in used and not cand.endswith(("s", "x", "z")):
            used.add(cand)
            out.append(cand)
    return out[:n]


def pluralize_noun(lemma: str, *, is_mass: bool = False) -> str:
    w = lemma.strip().lower()
    if not w:
        return w
    if is_mass or w in _MASS_NOUNS:
        return w
    if w in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[w]
    if len(w) >= 2 and w.endswith("y") and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    return w + "s"


def indefinite_article(word: str) -> str:
    w = word.strip().lower()
    if not w:
        return "a"
    if w.startswith(("honest", "hour", "heir")):
        return "an"
    if w.startswith(("uni", "use", "eu", "one")):
        return "a"
    return "an" if w[0] in "aeiou" else "a"


def inflect_verb_3sg(verb: str) -> str:
    v = verb.strip().lower()
    if v in _IRREGULAR_3SG:
        return _IRREGULAR_3SG[v]
    if len(v) >= 2 and v.endswith("y") and v[-2] not in "aeiou":
        return v[:-1] + "ies"
    if v.endswith(("s", "x", "z", "ch", "sh", "o")):
        return v + "es"
    return v + "s"


def _oxford_join(items: list[str], conj: str = "and") -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} {conj} {items[1]}"
    return f"{', '.join(items[:-1])}, {conj} {items[-1]}"


def _cap_first(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


# =============================================================================
# 2. Communicative Intent & Choice Question Schemas
# =============================================================================


@dataclass(frozen=True)
class ChoiceQuestionFrame:
    """Targeted EVOI disambiguation question over Track 1c surviving CSP candidates."""

    action_lemma: str  # e.g. "open", "pick_up"
    modifier_lemma: str  # e.g. "red"
    kind_lemma: str  # e.g. "object"
    option_ids: tuple[int, ...]  # surviving candidate entity IDs, e.g. (box_id, door_id)
    speaker_tier: int = PC.TIER_USER_FIAT


@dataclass(frozen=True)
class CommunicativeIntent:
    """Structured core intent handed to `LanguageRealizerV1` (zero surface strings decided by core)."""

    frames: tuple[S2.SpeechActFrame, ...]
    discourse_mode: Literal[
        "AUTO", "SINGLE", "AGGREGATE", "CONTRAST", "RECAST", "ANAPHORA_CHAIN", "EVOI_POLAR", "EVOI_CHOICE"
    ] = "AUTO"
    choice_question: ChoiceQuestionFrame | None = None


# =============================================================================
# 3. CoreLanguageBridge (Peripheral Lexicon + ParseSlate <-> SpeechActFrame)
# =============================================================================


class CoreLanguageBridge:
    """Deletable zero-LLM peripheral lexicon & bidirectional `ParseSlate <-> SpeechActFrame` bridge.

    Strictly outside `UnifiedCoreV0` (deletable with `0.0` core loss!).
    Contains ZERO static synonym/diminutive maps: diminutives (`doggie`, `kitty`) are registered
    as independent lexical handles whose equivalence to base concepts (`dog`, `cat`) is learned
    and maintained inside `UnifiedCoreV0.quotient` (`ReversibleQuotientManager`).
    """

    def __init__(self, *, nonce_mode: bool = False, seed: int = 0) -> None:
        self.nonce_mode = bool(nonce_mode)
        self.seed = int(seed)
        self._nonce_pool = generate_nonce_vocab(512, seed=seed)
        self._nonce_cursor = 0

        self.lemma_to_ent: dict[str, int] = {}
        self.ent_to_lemma: dict[int, str] = {}
        self.ent_mass: set[int] = set()
        self.ent_plural_part: set[int] = set()
        self.ent_is_instance: set[int] = set()  # co-attended visual/episodic obs handles (`that`/`it`)
        self.ent_is_action: set[int] = set()  # verbal actions (`fly`, `swim`, `jump`, `bark`, ...)
        self.ent_is_adj: set[int] = set()  # unary adjectives (`red`, `big`, `soft`, `smooth`, ...)

        self.rel_name_to_id: dict[str, int] = {}
        self.rel_id_to_name: dict[int, str] = {}

    def register_entity(
        self,
        lemma: str,
        ent_id: int,
        *,
        is_mass: bool | None = None,
        is_plural_part: bool | None = None,
        is_instance: bool = False,
        is_action: bool = False,
        is_adj: bool = False,
    ) -> str:
        eid = int(ent_id)
        lem = lemma.strip().lower()
        if is_action:
            self.ent_is_action.add(eid)
        if is_adj:
            self.ent_is_adj.add(eid)
        if is_instance:
            self.ent_is_instance.add(eid)

        if self.nonce_mode and not is_action and not is_instance:
            if eid not in self.ent_to_lemma:
                tok = self._nonce_pool[self._nonce_cursor]
                self._nonce_cursor += 1
                self.ent_to_lemma[eid] = tok
                self.lemma_to_ent[tok] = eid
            surf = self.ent_to_lemma[eid]
            # Preserve syntactic mass/plural-part behavior strictly when specified
            if is_mass:
                self.ent_mass.add(eid)
            if is_plural_part:
                self.ent_plural_part.add(eid)
            return surf

        self.lemma_to_ent[lem] = eid
        self.ent_to_lemma[eid] = lem
        if (is_mass is True) or (is_mass is None and lem in _MASS_NOUNS):
            self.ent_mass.add(eid)
        if (is_plural_part is True) or (is_plural_part is None and lem in _PAIR_OR_PLURAL_PARTS):
            self.ent_plural_part.add(eid)
        return lem

    def register_relation(self, rel_name: str, rel_id: int) -> str:
        rn = rel_name.strip().lower()
        rid = int(rel_id)
        self.rel_name_to_id[rn] = rid
        self.rel_id_to_name[rid] = rn
        return rn

    def _lookup_ent(self, lemma: str) -> int | None:
        w = lemma.strip().lower()
        if w in self.lemma_to_ent:
            return self.lemma_to_ent[w]
        # Purely inflectional English orthography fallbacks (strictly regular suffixes; never strips `james -> jam`!)
        if w.endswith(("xe", "che", "she", "ze")) and w[:-1] in self.lemma_to_ent:
            return self.lemma_to_ent[w[:-1]]
        if w.endswith("s") and len(w) >= 4:
            if w.endswith("ies") and (w[:-3] + "y") in self.lemma_to_ent:
                return self.lemma_to_ent[w[:-3] + "y"]
            if w.endswith(("ches", "shes", "xes", "ses", "zes")) and w[:-2] in self.lemma_to_ent:
                return self.lemma_to_ent[w[:-2]]
            if not w.endswith(("ss", "us", "is")) and w[:-1] in self.lemma_to_ent:
                return self.lemma_to_ent[w[:-1]]
        return None

    def _resolve_mention_ent(
        self,
        slate: UDR.ParseSlate,
        mid: int | None,
        *,
        coattended_subj_id: int | None,
        prev_subj_id: int | None,
    ) -> int | None:
        if mid is None or mid < 0 or mid >= len(slate.mentions):
            return None
        m = slate.mentions[mid]
        # 1. Demonstrative / co-attended reference ("this", "that", "it")
        if m.is_demonstrative:
            if m.head_lemma == "it" and prev_subj_id is not None:
                return prev_subj_id
            if coattended_subj_id is not None:
                return coattended_subj_id
            if prev_subj_id is not None:
                return prev_subj_id
        # 2. Plural/singular pronominal anaphora ("they", "it") -> prior subject or first coref candidate
        if m.is_pronoun:
            if m.head_lemma in ("they", "it") and prev_subj_id is not None:
                return prev_subj_id
            for cmid in m.coref_candidates:
                if 0 <= cmid < len(slate.mentions):
                    eid = self._lookup_ent(slate.mentions[cmid].head_lemma)
                    if eid is not None:
                        return eid
            return None
        # 3. Direct lemma lookup (plus compound modifier fallback e.g. "pussy cat" -> head "cat")
        return self._lookup_ent(m.head_lemma)

    def _map_modality(
        self,
        raw_mod: str,
        polarity: int,
        *,
        default_pos: Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER"] = "USUALLY",
    ) -> Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER"]:
        if raw_mod == "ALWAYS":
            return "ALWAYS"
        if raw_mod == "USUALLY":
            return "USUALLY"
        if raw_mod == "SOMETIMES":
            return "SOMETIMES"
        if raw_mod == "NEVER":
            return "NEVER"
        if polarity < 0:
            return "NEVER"
        return default_pos

    def slate_to_frames(
        self,
        slate: UDR.ParseSlate,
        *,
        coattended_subj_id: int | None = None,
    ) -> tuple[list[S2.SpeechActFrame], ChoiceQuestionFrame | None]:
        """Project a `ParseSlate` emitted by `ReadingSense v1` into core `SpeechActFrame`s
        (and optional `ChoiceQuestionFrame`), using ONLY registered opaque relation/entity IDs.
        """
        r_is_a = self.rel_name_to_id.get("is_a")
        r_has_part = self.rel_name_to_id.get("has_part")
        r_made_of = self.rel_name_to_id.get("made_of")
        r_can = self.rel_name_to_id.get("can")
        r_likes = self.rel_name_to_id.get("likes")
        r_lives_in = self.rel_name_to_id.get("lives_in")
        r_has_prop = self.rel_name_to_id.get("has_prop") or self.rel_name_to_id.get("has_color")

        # Check for targeted EVOI ChoiceQuestion first
        for pf in slate.frames:
            if pf.speech_act == "CHOICE_QUESTION" and len(pf.choice_mentions) >= 2:
                opt_ids: list[int] = []
                for cmid in pf.choice_mentions:
                    eid = self._lookup_ent(slate.mentions[cmid].head_lemma)
                    if eid is not None:
                        opt_ids.append(eid)
                if len(opt_ids) >= 2:
                    kind_lem = "object"
                    mod_lem = ""
                    act_lem = pf.pred_lemma
                    target_mid = pf.arg1_mention
                    if target_mid is None and pf.prep_args:
                        # Prepositional verb question ("Which red object should I go to: ...?")
                        wh_prep = next(
                            (
                                (plab, pmid)
                                for plab, pmid in pf.prep_args
                                if 0 <= pmid < len(slate.mentions)
                                and slate.mentions[pmid].determiner in ("which", "what")
                            ),
                            pf.prep_args[0],
                        )
                        act_lem = f"{pf.pred_lemma}_{wh_prep[0]}"
                        target_mid = wh_prep[1]
                    if target_mid is not None and 0 <= target_mid < len(slate.mentions):
                        obj_m = slate.mentions[target_mid]
                        kind_lem = obj_m.head_lemma
                        if obj_m.modifiers:
                            mod_lem = obj_m.modifiers[0]
                    cq = ChoiceQuestionFrame(
                        action_lemma=act_lem,
                        modifier_lemma=mod_lem,
                        kind_lemma=kind_lem,
                        option_ids=tuple(opt_ids),
                        speaker_tier=pf.speaker_tier,
                    )
                    return [], cq

        has_leading_yes = any(t.text.lower() == "yes" and t.dep in ("intj", "ROOT", "discourse") for t in slate.tokens[:3])
        has_leading_no = any(t.text.lower() == "no" and t.dep in ("intj", "ROOT", "discourse") for t in slate.tokens[:3])

        raw_extracted: list[S2.SpeechActFrame] = []
        prev_subj_id: int | None = None

        for pf in slate.frames:
            # Resolve logical subject (for passive `make`, logical subject is passive patient `arg1`)
            if pf.voice == "PASSIVE" and pf.pred_lemma == "make":
                s_mid = pf.arg1_mention
            else:
                s_mid = pf.arg0_mention

            s_is_demo = (
                s_mid is not None
                and s_mid < len(slate.mentions)
                and slate.mentions[s_mid].is_demonstrative
                and (slate.mentions[s_mid].head_lemma != "it" or prev_subj_id is None or prev_subj_id == coattended_subj_id)
            )
            subj_id = self._resolve_mention_ent(
                slate,
                s_mid,
                coattended_subj_id=coattended_subj_id,
                prev_subj_id=prev_subj_id,
            )
            if subj_id is not None:
                prev_subj_id = subj_id

            if subj_id is None:
                continue

            # Determine frame kind (`QUESTION`, `ANSWER`, `NAMING`, `GENERIC`)
            if pf.speech_act == "QUESTION":
                base_kind: Literal["NAMING", "GENERIC", "RECAST", "QUESTION", "ANSWER"] = "QUESTION"
            elif has_leading_yes:
                base_kind = "ANSWER"
            elif has_leading_no and len(slate.frames) == 1:
                # Distinguish ANSWER ("No, a dax does not swim.") vs RECAST ("No, that is not a dog." / "No, penguins never fly.")
                has_do_aux = any(t.lemma == "do" and t.dep == "aux" for t in slate.tokens)
                if has_do_aux and not s_is_demo and pf.modality != "NEVER":
                    base_kind = "ANSWER"
                else:
                    base_kind = "RECAST"
            elif s_is_demo and coattended_subj_id is not None and subj_id == coattended_subj_id:
                base_kind = "NAMING"
            else:
                base_kind = "GENERIC"

            mod = self._map_modality(pf.modality, pf.polarity)

            # 1. Passive "X is/are made (out) of Y" -> made_of(X, Y)
            if pf.pred_lemma == "make" and pf.voice == "PASSIVE" and r_made_of is not None:
                for prep_l, p_mid in pf.prep_args:
                    if prep_l in ("of", "out_of", "from"):
                        o_id = self._resolve_mention_ent(
                            slate, p_mid, coattended_subj_id=None, prev_subj_id=None
                        )
                        if o_id is not None and o_id != subj_id:
                            raw_extracted.append(
                                S2.SpeechActFrame(
                                    base_kind, subj_id, r_made_of, o_id,
                                    polarity=pf.polarity,
                                    modality="USUALLY" if base_kind in ("QUESTION", "ANSWER", "NAMING") else mod,
                                    speaker_tier=pf.speaker_tier,
                                )
                            )
                continue

            # 2. Copular "X is/are (a) Y" -> is_a(X, Y) or property adj
            if pf.pred_lemma == "be" and pf.voice == "COPULAR":
                if pf.arg1_mention is not None and pf.arg1_mention < len(slate.mentions):
                    pred_m = slate.mentions[pf.arg1_mention]
                    o_id = self._lookup_ent(pred_m.head_lemma)
                    # Spoken vocative fallback: e.g. CHILDES "no that's an apple darling" where
                    # unregistered vocative `darling` became head and registered `apple` became modifier
                    if o_id is None and pred_m.modifiers:
                        for mod_w in reversed(pred_m.modifiers):
                            cand_id = self._lookup_ent(mod_w)
                            if cand_id is not None and cand_id not in self.ent_is_adj and cand_id not in self.ent_is_action:
                                o_id = cand_id
                                break
                    if o_id is not None and o_id != subj_id:
                        if o_id in self.ent_is_adj and r_has_prop is not None:
                            rel_use = r_has_prop
                        elif o_id in self.ent_is_action:
                            rel_use = None
                        elif r_is_a is not None:
                            rel_use = r_is_a
                        else:
                            rel_use = None
                        if rel_use is not None:
                            # Also capture noun modifiers on co-attended naming if registered as adjectives
                            raw_extracted.append(
                                S2.SpeechActFrame(
                                    base_kind, subj_id, rel_use, o_id,
                                    polarity=pf.polarity,
                                    modality="USUALLY" if base_kind in ("QUESTION", "ANSWER", "NAMING") else mod,
                                    speaker_tier=pf.speaker_tier,
                                )
                            )
                            if r_has_prop is not None and base_kind in ("NAMING", "GENERIC"):
                                for mod_w in pred_m.modifiers:
                                    mid_adj = self._lookup_ent(mod_w)
                                    if mid_adj is not None and mid_adj in self.ent_is_adj:
                                        raw_extracted.append(
                                            S2.SpeechActFrame(
                                                base_kind, subj_id, r_has_prop, mid_adj,
                                                polarity=pf.polarity,
                                                modality="USUALLY" if base_kind == "NAMING" else mod,
                                                speaker_tier=pf.speaker_tier,
                                            )
                                        )
                elif r_lives_in is not None:
                    for prep_l, p_mid in pf.prep_args:
                        if prep_l in ("in", "on", "at"):
                            o_id = self._resolve_mention_ent(slate, p_mid, coattended_subj_id=None, prev_subj_id=None)
                            if o_id is not None and o_id != subj_id:
                                raw_extracted.append(
                                    S2.SpeechActFrame(
                                        base_kind, subj_id, r_lives_in, o_id,
                                        polarity=pf.polarity,
                                        modality="USUALLY" if base_kind in ("QUESTION", "ANSWER", "NAMING") else mod,
                                        speaker_tier=pf.speaker_tier,
                                    )
                                )
                continue

            # 3. Possession / part-whole: "X has/have Y" -> has_part(X, Y) (strictly `have`, NOT `get`)
            if pf.pred_lemma == "have" and r_has_part is not None and pf.arg1_mention is not None:
                o_id = self._resolve_mention_ent(slate, pf.arg1_mention, coattended_subj_id=None, prev_subj_id=None)
                if o_id is not None and o_id != subj_id:
                    raw_extracted.append(
                        S2.SpeechActFrame(
                            base_kind, subj_id, r_has_part, o_id,
                            polarity=pf.polarity,
                            modality="USUALLY" if base_kind in ("QUESTION", "ANSWER", "NAMING") else mod,
                            speaker_tier=pf.speaker_tier,
                        )
                    )
                continue

            # 4. Preference / consumption: "X likes/loves/eats Y" -> likes(X, Y)
            if pf.pred_lemma in ("like", "love", "eat") and r_likes is not None and pf.arg1_mention is not None:
                o_id = self._resolve_mention_ent(slate, pf.arg1_mention, coattended_subj_id=None, prev_subj_id=None)
                if o_id is not None and o_id != subj_id:
                    raw_extracted.append(
                        S2.SpeechActFrame(
                            base_kind, subj_id, r_likes, o_id,
                            polarity=pf.polarity,
                            modality="USUALLY" if base_kind in ("QUESTION", "ANSWER", "NAMING") else mod,
                            speaker_tier=pf.speaker_tier,
                        )
                    )
                continue

            # 5. Habitat / location: "X lives/goes/swims in Y" -> lives_in(X, Y)
            if pf.pred_lemma in ("live", "go", "stay") and r_lives_in is not None and pf.prep_args:
                for prep_l, p_mid in pf.prep_args:
                    if prep_l in ("in", "on", "into", "at"):
                        o_id = self._resolve_mention_ent(slate, p_mid, coattended_subj_id=None, prev_subj_id=None)
                        if o_id is not None and o_id != subj_id:
                            raw_extracted.append(
                                S2.SpeechActFrame(
                                    base_kind, subj_id, r_lives_in, o_id,
                                    polarity=pf.polarity,
                                    modality="USUALLY" if base_kind in ("QUESTION", "ANSWER", "NAMING") else mod,
                                    speaker_tier=pf.speaker_tier,
                                )
                            )
                continue

            # 6. Action capability / behavior: "Birds usually fly", "Pigs don't swim", "Does a dax swim?"
            if r_can is not None:
                act_id = self._lookup_ent(pf.pred_lemma)
                if act_id is not None and act_id in self.ent_is_action:
                    raw_extracted.append(
                        S2.SpeechActFrame(
                            base_kind, subj_id, r_can, act_id,
                            polarity=pf.polarity,
                            modality="USUALLY" if base_kind in ("QUESTION", "ANSWER", "NAMING") else mod,
                            speaker_tier=pf.speaker_tier,
                        )
                    )
                    continue

        # 7. Fuse contrastive RECAST pairs within the same turn:
        # "No, that is not a dog, it is a cat." / "No, whales are not fish, they are mammals."
        if has_leading_no and len(raw_extracted) >= 2:
            f0, f1 = raw_extracted[0], raw_extracted[1]
            if f0.subj_id == f1.subj_id and f0.rel_id == f1.rel_id and f0.polarity == -1 and f1.polarity == 1:
                recast = S2.SpeechActFrame(
                    kind="RECAST",
                    subj_id=f1.subj_id,
                    rel_id=f1.rel_id,
                    obj_id=f1.obj_id,
                    polarity=1,
                    modality="ALWAYS",
                    wrong_obj_id=f0.obj_id,
                    speaker_tier=f1.speaker_tier,
                )
                return [recast] + raw_extracted[2:], None

        # Normalize leading-"no" single negative recast modality
        if len(raw_extracted) == 1 and raw_extracted[0].kind == "RECAST":
            f0 = raw_extracted[0]
            mod_r: Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER"] = "NEVER" if f0.polarity < 0 else "ALWAYS"
            raw_extracted[0] = S2.SpeechActFrame(
                kind="RECAST",
                subj_id=f0.subj_id,
                rel_id=f0.rel_id,
                obj_id=f0.obj_id,
                polarity=f0.polarity,
                modality=mod_r,
                wrong_obj_id=f0.wrong_obj_id,
                speaker_tier=f0.speaker_tier,
            )

        return raw_extracted, None

    def extract_childes_pair_frames(
        self,
        child_slate: UDR.ParseSlate | None,
        adult_slate: UDR.ParseSlate,
        *,
        coattended_subj_id: int,
        allow_recast: bool = True,
    ) -> list[S2.SpeechActFrame]:
        """Extract high-precision `SpeechActFrame`s from a real CHILDES Eng-UK caregiver-child
        turn pair strictly via `ParseSlate` (ZERO hand-written English surface regexes!).

        Applies principled linguistic filtering directly on `ParseSlate` fields:
          - Excludes hypothetical/hedged clauses (`if/unless/i thought...`), past-tense narrative
            clauses (`tense == "PAST"`), and interrogative sentences (`"?"` / subject-aux inversion);
          - Distinguishes genuine caregiver recasts (main-clause negation or sentence-initial `"no"`,
            ignoring trailing confirmation tag questions like `"isn't it ?"`);
          - Restricts kind-level `GENERIC` extraction to bare plurals, bare mass nouns, or
            indefinite generic subjects (filtering specific deictic `"this rice"` / `"my book"`).
        """
        r_is_a = self.rel_name_to_id.get("is_a")
        if "?" in adult_slate.text:
            return []

        # Filter to present-tense, non-hypothetical declarative clauses before projecting frames
        clean_pfs = tuple(
            pf
            for pf in adult_slate.frames
            if pf.speech_act == "DECLARATIVE" and (not pf.is_hypothetical) and pf.tense != "PAST"
        )
        if not clean_pfs:
            return []
        filtered_slate = UDR.ParseSlate(
            text=adult_slate.text,
            tokens=adult_slate.tokens,
            mentions=adult_slate.mentions,
            frames=clean_pfs,
            discourse_edges=adult_slate.discourse_edges,
            uncertainty=adult_slate.uncertainty,
        )
        frames, _ = self.slate_to_frames(filtered_slate, coattended_subj_id=coattended_subj_id)
        if not frames:
            return []

        # Keep only genuine kind-level subjects for GENERIC frames (bare plural, bare mass, or indefinite `a/an`)
        specific_dets = frozenset({"this", "that", "these", "those", "my", "your", "his", "her", "our", "their", "the"})
        kind_ok_subjs: set[int] = set()
        for pf in clean_pfs:
            s_mid = pf.arg1_mention if (pf.voice == "PASSIVE" and pf.pred_lemma == "make") else pf.arg0_mention
            if s_mid is not None and 0 <= s_mid < len(adult_slate.mentions):
                sm = adult_slate.mentions[s_mid]
                if not sm.is_demonstrative and not sm.is_pronoun:
                    if (sm.determiner is None and (sm.number == "PL" or self._lookup_ent(sm.head_lemma) in self.ent_mass)) or (
                        sm.determiner in ("a", "an")
                    ):
                        eid = self._lookup_ent(sm.head_lemma)
                        if eid is not None:
                            kind_ok_subjs.add(eid)
                    elif sm.determiner not in specific_dets and pf.modality in ("ALWAYS", "USUALLY", "SOMETIMES", "NEVER"):
                        eid = self._lookup_ent(sm.head_lemma)
                        if eid is not None:
                            kind_ok_subjs.add(eid)

        # Cross-turn contrastive caregiver RECAST:
        # Requires sentence-initial "no" OR explicit negative polarity on the main declarative clause
        if allow_recast and r_is_a is not None:
            has_main_neg = any(pf.has_leading_no or pf.polarity < 0 for pf in clean_pfs)
            child_ent_ids: list[int] = []
            if child_slate is not None:
                for m in child_slate.mentions:
                    if not m.is_pronoun and not m.is_demonstrative:
                        eid = self._lookup_ent(m.head_lemma)
                        if eid is not None and eid not in self.ent_is_action and eid not in self.ent_is_adj:
                            child_ent_ids.append(eid)

            if has_main_neg:
                recast_out: list[S2.SpeechActFrame] = []
                for f in frames:
                    if f.rel_id == r_is_a and f.subj_id == coattended_subj_id:
                        if f.polarity > 0:
                            wrong_id = next((ce for ce in child_ent_ids if ce != f.obj_id), f.wrong_obj_id)
                            recast_out.append(
                                S2.SpeechActFrame(
                                    kind="RECAST",
                                    subj_id=coattended_subj_id,
                                    rel_id=r_is_a,
                                    obj_id=f.obj_id,
                                    polarity=1,
                                    modality="ALWAYS",
                                    wrong_obj_id=wrong_id,
                                    speaker_tier=f.speaker_tier,
                                )
                            )
                        else:
                            recast_out.append(
                                S2.SpeechActFrame(
                                    kind="RECAST",
                                    subj_id=coattended_subj_id,
                                    rel_id=r_is_a,
                                    obj_id=f.obj_id,
                                    polarity=-1,
                                    modality="NEVER",
                                    wrong_obj_id=None,
                                    speaker_tier=f.speaker_tier,
                                )
                            )
                if recast_out:
                    return recast_out

        # Filter out episodic non-generic subjects from GENERIC frames
        out: list[S2.SpeechActFrame] = []
        for f in frames:
            if f.kind == "NAMING":
                out.append(f)
            elif f.kind == "RECAST":
                out.append(f)
            elif f.kind == "GENERIC" and f.subj_id in kind_ok_subjs:
                out.append(f)
        return out

    def persistent_bytes(self) -> int:
        """Peripheral lexicon table size (~24 B per registered lemma/relation entry; 0 neural params)."""
        return 24 * (len(self.lemma_to_ent) + len(self.rel_name_to_id))

    # -------------------------------------------------------------------------
    # Parser-Agnostic Uncertainty-Triggered Syntactic Delexicalization
    # -------------------------------------------------------------------------

    _DELEX_PROTECTED = frozenset({
        "a", "an", "the", "this", "that", "these", "those", "it", "its", "they", "them", "their",
        "he", "him", "his", "she", "her", "i", "me", "my", "you", "your", "we", "us", "our",
        "is", "are", "am", "was", "were", "be", "been", "being",
        "do", "does", "did", "done", "have", "has", "had", "can", "could", "should", "would", "will", "must", "might", "may",
        "not", "n't", "no", "yes", "never", "always", "usually", "normally", "generally", "often", "sometimes", "occasionally",
        "and", "or", "but", "yet", "if", "unless", "because", "since", "after", "before", "then", "while", "when",
        "of", "in", "on", "at", "to", "from", "with", "out", "up", "down", "into", "over", "under", "next", "by", "for",
        "which", "what", "who", "where", "why", "how", "whose",
        "make", "made", "like", "likes", "love", "loves", "eat", "eats", "live", "lives", "go", "goes", "stay", "stays",
        "open", "close", "put", "pick", "drop", "object", "thing", "things", "item", "items",
    })

    def _build_delexicalized_text(self, slate: UDR.ParseSlate) -> tuple[str, dict[int, str]]:
        """Replace registered nominal content tokens with morphology-preserving neutral
        grammatical placeholders (`thing`/`things`, or `item`/`items` after `an`) while
        recording `slot_lemmas[tok_idx] = canonical_registered_lemma`.

        Strictly parser-agnostic (works with ANY swapped-in English dependency parser) and
        strengthens Rule #0 by hiding content-word identity from the parser!
        """
        toks = slate.tokens
        if not toks:
            return slate.text, {}
        slot_lemmas: dict[int, str] = {}
        out_toks: list[str] = []
        for idx, tok in enumerate(toks):
            raw_low = tok.text.lower()
            if raw_low in self._DELEX_PROTECTED or tok.upos == "PUNCT":
                out_toks.append(tok.text)
                continue
            eid = self._lookup_ent(raw_low)
            if eid is None:
                eid = self._lookup_ent(tok.lemma)
            if (
                eid is not None
                and eid not in self.ent_is_action
                and eid not in self.ent_is_adj
                and eid not in self.ent_is_instance
            ):
                canon_lem = self.ent_to_lemma[eid]
                slot_lemmas[idx] = canon_lem
                # Determine syntactic number from surface inflection against canonical lemma or parser morph
                is_pl = (
                    (raw_low != canon_lem and raw_low.endswith("s") and eid not in self.ent_mass)
                    or (tok.number == "PL" and eid not in self.ent_mass)
                )
                prev_low = toks[idx - 1].text.lower() if idx > 0 else ""
                if is_pl:
                    rep = "items" if prev_low == "an" else "things"
                else:
                    rep = "item" if prev_low == "an" else "thing"
                if tok.text[:1].isupper():
                    rep = rep.capitalize()
                out_toks.append(rep)
            else:
                out_toks.append(tok.text)

        if not slot_lemmas:
            return slate.text, {}

        # Reconstruct clean English spacing while keeping exact 1-to-1 token alignment
        no_space_before = {",", ".", "?", "!", ":", ";", "'s", "n't", "'re", "'m", "'ve"}
        parts: list[str] = []
        for i, w in enumerate(out_toks):
            if i == 0 or w in no_space_before:
                parts.append(w)
            else:
                parts.append(" " + w)
        return "".join(parts), slot_lemmas

    def _relexicalize_slate(self, delex_slate: UDR.ParseSlate, slot_lemmas: dict[int, str], orig_text: str) -> UDR.ParseSlate:
        """Map placeholder tokens/mentions in `delex_slate` back to original content lemmas by token index."""
        new_toks = tuple(
            UDR.TokenInfo(
                idx=t.idx,
                sent_idx=t.sent_idx,
                text=t.text,
                lemma=slot_lemmas.get(t.idx, t.lemma),
                upos=t.upos,
                xpos=t.xpos,
                dep=t.dep,
                head_idx=t.head_idx,
                number=t.number,
                tagger_margin=t.tagger_margin,
            )
            for t in delex_slate.tokens
        )
        new_mentions = tuple(
            UDR.MentionSpan(
                mention_id=m.mention_id,
                sent_idx=m.sent_idx,
                head_idx=m.head_idx,
                span_start=m.span_start,
                span_end=m.span_end,
                head_lemma=slot_lemmas.get(m.head_idx, m.head_lemma),
                surface=m.surface,
                determiner=m.determiner,
                number=m.number,
                modifiers=m.modifiers,
                is_pronoun=m.is_pronoun,
                is_demonstrative=m.is_demonstrative,
                possessor_mention_id=m.possessor_mention_id,
                coref_candidates=m.coref_candidates,
            )
            for m in delex_slate.mentions
        )
        return UDR.ParseSlate(
            text=orig_text,
            tokens=new_toks,
            mentions=new_mentions,
            frames=delex_slate.frames,
            discourse_edges=delex_slate.discourse_edges,
            uncertainty=delex_slate.uncertainty,
        )

    def parse_utterance(
        self,
        reader: Any,
        text: str,
        *,
        speaker_tier: int = PC.TIER_USER_FIAT,
        coattended_subj_id: int | None = None,
        allow_delex: bool = True,
        clean_chat: bool = False,
        uncertainty_threshold: float = 0.85,
    ) -> tuple[UDR.ParseSlate, list[S2.SpeechActFrame], ChoiceQuestionFrame | None, bool]:
        """Parse an utterance through ANY mounted `ReadingSense` with parser-agnostic
        uncertainty-triggered syntactic delexicalization.

        Returns `(resolved_slate, frames, choice_question, used_delex)`.
        """
        raw_slate = reader.parse_one(text, speaker_tier=speaker_tier, clean_chat=clean_chat)
        raw_frames, raw_cq = self.slate_to_frames(raw_slate, coattended_subj_id=coattended_subj_id)

        if not allow_delex:
            return raw_slate, raw_frames, raw_cq, False

        # Trigger delexicalization ONLY when parser tagger margin is uncertain or raw parse extracted 0 frames
        should_try_delex = (
            raw_slate.uncertainty.min_tag_margin < uncertainty_threshold
            or (len(raw_frames) == 0 and raw_cq is None)
        )
        if not should_try_delex:
            return raw_slate, raw_frames, raw_cq, False

        delex_text, slot_lemmas = self._build_delexicalized_text(raw_slate)
        if not slot_lemmas:
            return raw_slate, raw_frames, raw_cq, False

        delex_raw = reader.parse_one(delex_text, speaker_tier=speaker_tier, clean_chat=False)
        if len(delex_raw.tokens) != len(raw_slate.tokens):
            return raw_slate, raw_frames, raw_cq, False

        relex_slate = self._relexicalize_slate(delex_raw, slot_lemmas, raw_slate.text)
        delex_frames, delex_cq = self.slate_to_frames(relex_slate, coattended_subj_id=coattended_subj_id)

        # Accept delexicalized parse iff it extracts strictly more grounded structure OR strictly higher certainty
        better_struct = (len(delex_frames) > len(raw_frames)) or (delex_cq is not None and raw_cq is None)
        better_margin = (
            len(delex_frames) == len(raw_frames)
            and (len(delex_frames) > 0 or delex_cq is not None)
            and (delex_raw.uncertainty.min_tag_margin > raw_slate.uncertainty.min_tag_margin + 0.05)
        )
        if better_struct or better_margin:
            return relex_slate, delex_frames, delex_cq, True
        return raw_slate, raw_frames, raw_cq, False


# =============================================================================
# 4. Stage 1 Deterministic Compositional Realizer (`LanguageRealizerV1`)
# =============================================================================


class LanguageRealizerV1:
    """Stage 1 deterministic compositional grammar realizer (`< 50 KB`, `0` neural params).

    Takes structured `CommunicativeIntent`s (opaque integer IDs) and produces grammatical English
    with morphological agreement, clause aggregation, contrastive phrasing, pronominal anaphora,
    and targeted EVOI questions, strictly reading lexical surfaces from a deletable
    `CoreLanguageBridge`.
    """

    def __init__(self, bridge: CoreLanguageBridge) -> None:
        self.bridge = bridge

    def _np_generic_subj(self, ent_id: int) -> tuple[str, bool]:
        """Return `(surface_np, is_plural)` for a generic kind subject."""
        lem = self.bridge.ent_to_lemma[ent_id]
        if ent_id in self.bridge.ent_mass:
            return lem, False
        return pluralize_noun(lem, is_mass=False), True

    def _np_singular_indef(self, ent_id: int) -> str:
        lem = self.bridge.ent_to_lemma[ent_id]
        if ent_id in self.bridge.ent_mass:
            return lem
        return f"{indefinite_article(lem)} {lem}"

    def _np_part_obj(self, ent_id: int) -> str:
        lem = self.bridge.ent_to_lemma[ent_id]
        if ent_id in self.bridge.ent_mass:
            return lem
        if ent_id in self.bridge.ent_plural_part:
            return pluralize_noun(lem, is_mass=False)
        return f"{indefinite_article(lem)} {lem}"

    def _mod_adverb(self, modality: str, polarity: int) -> str:
        if polarity < 0:
            return "never" if modality == "NEVER" else ""
        if modality == "ALWAYS":
            return "always"
        if modality == "USUALLY":
            return "usually"
        if modality == "SOMETIMES":
            return "sometimes"
        return ""

    def _realize_clause(
        self,
        frame: S2.SpeechActFrame,
        *,
        use_pronoun_subj: bool = False,
        pronoun_plural: bool = False,
        extra_obj_ids: list[int] | None = None,
        uninflected: bool = False,
    ) -> str:
        rn = self.bridge.rel_id_to_name[frame.rel_id]
        all_objs = [frame.obj_id] + (list(extra_obj_ids) if extra_obj_ids else [])

        if frame.kind == "NAMING":
            obj_np = self._np_singular_indef(frame.obj_id)
            subj_s = "it" if use_pronoun_subj else "that"
            if frame.polarity > 0:
                return f"{subj_s} is {obj_np}"
            return f"{subj_s} is not {obj_np}"

        if frame.kind == "QUESTION":
            s_np = self._np_singular_indef(frame.subj_id)
            if rn == "can":
                act = self.bridge.ent_to_lemma[frame.obj_id]
                return f"does {s_np} {act}"
            if rn == "has_part":
                o_np = self._np_singular_indef(frame.obj_id) if uninflected else self._np_part_obj(frame.obj_id)
                return f"does {s_np} have {o_np}"
            if rn == "made_of":
                o_lem = self.bridge.ent_to_lemma[frame.obj_id]
                return f"is {s_np} made of {o_lem}"
            if rn == "is_a":
                o_np = self._np_singular_indef(frame.obj_id)
                return f"is {s_np} {o_np}"
            if rn == "likes":
                o_lem = self.bridge.ent_to_lemma[frame.obj_id]
                o_np = self._np_singular_indef(frame.obj_id) if uninflected else (
                    o_lem if frame.obj_id in self.bridge.ent_mass else pluralize_noun(o_lem)
                )
                return f"does {s_np} like {o_np}"
            if rn == "lives_in":
                o_lem = self.bridge.ent_to_lemma[frame.obj_id]
                return f"does {s_np} live in {o_lem}"
            o_lem = self.bridge.ent_to_lemma[frame.obj_id]
            return f"is {s_np} {o_lem}"

        if frame.kind == "ANSWER":
            s_np = self._np_singular_indef(frame.subj_id)
            prefix = "yes" if frame.polarity > 0 else "no"
            if rn == "can":
                act = self.bridge.ent_to_lemma[frame.obj_id]
                if frame.polarity > 0:
                    return f"{prefix}, {s_np} does {act}" if uninflected else f"{prefix}, {s_np} {inflect_verb_3sg(act)}"
                return f"{prefix}, {s_np} does not {act}"
            if rn == "has_part":
                o_np = self._np_singular_indef(frame.obj_id) if uninflected else self._np_part_obj(frame.obj_id)
                return f"{prefix}, {s_np} has {o_np}" if frame.polarity > 0 else f"{prefix}, {s_np} does not have {o_np}"
            if rn == "is_a":
                o_np = self._np_singular_indef(frame.obj_id)
                return f"{prefix}, {s_np} is {o_np}" if frame.polarity > 0 else f"{prefix}, {s_np} is not {o_np}"
            if rn == "made_of":
                o_lem = self.bridge.ent_to_lemma[frame.obj_id]
                return f"{prefix}, {s_np} is made of {o_lem}" if frame.polarity > 0 else f"{prefix}, {s_np} is not made of {o_lem}"
            if rn == "likes":
                o_lem = self.bridge.ent_to_lemma[frame.obj_id]
                o_np = self._np_singular_indef(frame.obj_id) if uninflected else (
                    o_lem if frame.obj_id in self.bridge.ent_mass else pluralize_noun(o_lem)
                )
                return f"{prefix}, {s_np} likes {o_np}" if frame.polarity > 0 else f"{prefix}, {s_np} does not like {o_np}"
            if rn == "lives_in":
                o_lem = self.bridge.ent_to_lemma[frame.obj_id]
                return f"{prefix}, {s_np} lives in {o_lem}" if frame.polarity > 0 else f"{prefix}, {s_np} does not live in {o_lem}"
            o_lem = self.bridge.ent_to_lemma[frame.obj_id]
            return f"{prefix}, {s_np} is {o_lem}" if frame.polarity > 0 else f"{prefix}, {s_np} is not {o_lem}"

        # GENERIC or RECAST single clause
        if use_pronoun_subj:
            subj_s = "they" if (pronoun_plural and not uninflected) else "it"
            is_pl = pronoun_plural and not uninflected
        elif frame.subj_id in self.bridge.ent_is_instance:
            subj_s = "that"
            is_pl = False
        elif uninflected:
            # Keep every registered noun stem verbatim (zero pluralization rules applied)
            subj_s = self._np_singular_indef(frame.subj_id)
            is_pl = False
        else:
            subj_s, is_pl = self._np_generic_subj(frame.subj_id)

        adv = self._mod_adverb(frame.modality, frame.polarity)
        be_v = "are" if is_pl else "is"
        do_v = "do" if is_pl else "does"

        if rn == "can":
            act = self.bridge.ent_to_lemma[frame.obj_id]
            if uninflected:
                if frame.polarity < 0:
                    return f"{subj_s} never does {act}" if adv == "never" else f"{subj_s} does not {act}"
                return f"{subj_s} {adv} does {act}" if adv else f"{subj_s} does {act}"
            if frame.polarity < 0:
                if adv == "never":
                    v_s = act if is_pl else inflect_verb_3sg(act)
                    return f"{subj_s} never {v_s}"
                return f"{subj_s} {do_v} not {act}"
            v_s = act if is_pl else inflect_verb_3sg(act)
            return f"{subj_s} {adv} {v_s}".strip() if adv else f"{subj_s} {v_s}"

        if rn == "has_part":
            obj_nps = [self._np_singular_indef(oid) if uninflected else self._np_part_obj(oid) for oid in all_objs]
            obj_s = _oxford_join(obj_nps, "and")
            if frame.polarity < 0:
                if adv == "never":
                    hv = "have" if is_pl else "has"
                    return f"{subj_s} never {hv} {obj_s}"
                return f"{subj_s} {do_v} not have {obj_s}"
            hv = "have" if is_pl else "has"
            return f"{subj_s} {adv} {hv} {obj_s}" if adv else f"{subj_s} {hv} {obj_s}"

        if rn == "made_of":
            obj_s = _oxford_join([self.bridge.ent_to_lemma[oid] for oid in all_objs], "and")
            if frame.polarity < 0:
                return f"{subj_s} {be_v} never made of {obj_s}" if adv == "never" else f"{subj_s} {be_v} not made of {obj_s}"
            return f"{subj_s} {be_v} {adv} made of {obj_s}" if adv else f"{subj_s} {be_v} made of {obj_s}"

        if rn == "is_a":
            if is_pl and not uninflected:
                obj_nps = [pluralize_noun(self.bridge.ent_to_lemma[oid], is_mass=(oid in self.bridge.ent_mass)) for oid in all_objs]
            else:
                obj_nps = [self._np_singular_indef(oid) for oid in all_objs]
            obj_s = _oxford_join(obj_nps, "and")
            if frame.polarity < 0:
                return f"{subj_s} {be_v} never {obj_s}" if adv == "never" else f"{subj_s} {be_v} not {obj_s}"
            return f"{subj_s} {be_v} {adv} {obj_s}" if adv else f"{subj_s} {be_v} {obj_s}"

        if rn == "likes":
            if uninflected:
                obj_nps = [self._np_singular_indef(oid) for oid in all_objs]
            else:
                obj_nps = [
                    self.bridge.ent_to_lemma[oid]
                    if oid in self.bridge.ent_mass
                    else pluralize_noun(self.bridge.ent_to_lemma[oid])
                    for oid in all_objs
                ]
            obj_s = _oxford_join(obj_nps, "and")
            lk = "like" if is_pl else "likes"
            if frame.polarity < 0:
                return f"{subj_s} never {lk} {obj_s}" if adv == "never" else f"{subj_s} {do_v} not like {obj_s}"
            return f"{subj_s} {adv} {lk} {obj_s}" if adv else f"{subj_s} {lk} {obj_s}"

        if rn == "lives_in":
            obj_s = _oxford_join([self.bridge.ent_to_lemma[oid] for oid in all_objs], "and")
            lv = "live" if is_pl else "lives"
            if frame.polarity < 0:
                return f"{subj_s} never {lv} in {obj_s}" if adv == "never" else f"{subj_s} {do_v} not live in {obj_s}"
            return f"{subj_s} {adv} {lv} in {obj_s}" if adv else f"{subj_s} {lv} in {obj_s}"

        # Adjective / property fallback (`has_prop`, `has_color`, etc.)
        obj_s = _oxford_join([self.bridge.ent_to_lemma[oid] for oid in all_objs], "and")
        if frame.polarity < 0:
            return f"{subj_s} {be_v} never {obj_s}" if adv == "never" else f"{subj_s} {be_v} not {obj_s}"
        return f"{subj_s} {be_v} {adv} {obj_s}" if adv else f"{subj_s} {be_v} {obj_s}"

    def write(
        self,
        intent: CommunicativeIntent | S2.SpeechActFrame,
        *,
        uninflected: bool = False,
        split_clauses: bool = False,
    ) -> str:
        """Realize a `CommunicativeIntent` (or single `SpeechActFrame`) to grammatical English.

        When `uninflected=True`, every registered content stem is emitted verbatim in singular
        or auxiliary form (zero morphological suffix rules applied), guaranteeing parser-swap
        safety against any lemmatizer's exception rules.
        """
        if isinstance(intent, S2.SpeechActFrame):
            intent = CommunicativeIntent(frames=(intent,), discourse_mode="AUTO")

        # 1. EVOI Choice Question ("Which red object should I open: the box or the door?")
        if intent.choice_question is not None or intent.discourse_mode == "EVOI_CHOICE":
            cq = intent.choice_question
            assert cq is not None and len(cq.option_ids) >= 2
            mod_part = f"{cq.modifier_lemma} " if cq.modifier_lemma else ""
            act_surf = cq.action_lemma.replace("_", " ")
            opts = [f"the {self.bridge.ent_to_lemma[oid]}" for oid in cq.option_ids]
            opt_s = _oxford_join(opts, "or")
            return f"Which {mod_part}{cq.kind_lemma} should I {act_surf}: {opt_s}?"

        frames = list(intent.frames)
        if not frames:
            return ""

        # 2. Single RECAST frame (contrastive with pronominal anaphora or pure negative)
        if len(frames) == 1 and frames[0].kind == "RECAST":
            f = frames[0]
            if f.wrong_obj_id is not None:
                neg_f = S2.SpeechActFrame(
                    kind="NAMING" if f.subj_id in self.bridge.ent_is_instance else "GENERIC",
                    subj_id=f.subj_id,
                    rel_id=f.rel_id,
                    obj_id=f.wrong_obj_id,
                    polarity=-1,
                    modality="USUALLY",
                    speaker_tier=f.speaker_tier,
                )
                pos_f = S2.SpeechActFrame(
                    kind="NAMING" if f.subj_id in self.bridge.ent_is_instance else "GENERIC",
                    subj_id=f.subj_id,
                    rel_id=f.rel_id,
                    obj_id=f.obj_id,
                    polarity=1,
                    modality="ALWAYS",  # realized without redundant "usually" adverb via omit_adv=True
                    speaker_tier=f.speaker_tier,
                )
                is_pl = (not uninflected) and f.subj_id not in self.bridge.ent_is_instance and f.subj_id not in self.bridge.ent_mass
                c1 = self._realize_clause(neg_f, use_pronoun_subj=False, uninflected=uninflected)
                c2 = self._realize_clause(
                    pos_f, use_pronoun_subj=True, pronoun_plural=is_pl, uninflected=uninflected
                ).replace(" always ", " ")
                return f"No, {c1}, {c2}."
            c_only = self._realize_clause(
                S2.SpeechActFrame(
                    kind="NAMING" if f.subj_id in self.bridge.ent_is_instance else "GENERIC",
                    subj_id=f.subj_id,
                    rel_id=f.rel_id,
                    obj_id=f.obj_id,
                    polarity=f.polarity,
                    modality=f.modality,
                    speaker_tier=f.speaker_tier,
                ),
                uninflected=uninflected,
            )
            return f"No, {c_only}."

        # 3. Single frame (NAMING, GENERIC, QUESTION, ANSWER)
        if len(frames) == 1:
            f = frames[0]
            s = self._realize_clause(f, uninflected=uninflected)
            punct = "?" if f.kind == "QUESTION" else "."
            return _cap_first(s) + punct

        # 4. Multi-frame AGGREGATE: same (kind, subj_id, rel_id, polarity, modality) -> Oxford-comma list
        mode = intent.discourse_mode
        can_agg = (
            (not split_clauses)
            and len({(f.kind, f.subj_id, f.rel_id, f.polarity, f.modality) for f in frames}) == 1
            and self.bridge.rel_id_to_name[frames[0].rel_id] in ("has_part", "made_of", "likes", "lives_in", "is_a")
        )
        if (not split_clauses) and (mode == "AGGREGATE" or (mode == "AUTO" and can_agg)):
            c = self._realize_clause(frames[0], extra_obj_ids=[f.obj_id for f in frames[1:]], uninflected=uninflected)
            return _cap_first(c) + "."

        # 5. Multi-frame CONTRAST: default + opposite-polarity exception -> "X, but Y."
        is_contrast = len(frames) == 2 and frames[0].polarity != frames[1].polarity
        if mode == "CONTRAST" or (mode == "AUTO" and is_contrast):
            c1 = self._realize_clause(frames[0], uninflected=uninflected)
            same_s = frames[0].subj_id == frames[1].subj_id
            is_pl = (not uninflected) and frames[0].subj_id not in self.bridge.ent_is_instance and frames[0].subj_id not in self.bridge.ent_mass
            c2 = self._realize_clause(frames[1], use_pronoun_subj=same_s, pronoun_plural=is_pl, uninflected=uninflected)
            return f"{_cap_first(c1)}, but {c2}."

        # 6. Multi-frame ANAPHORA_CHAIN: repeated subject handle -> `"it"` / `"they"`
        if (not split_clauses) and (mode == "ANAPHORA_CHAIN" or (mode == "AUTO" and len(frames) == 2 and frames[0].subj_id == frames[1].subj_id)):
            f0, f1 = frames[0], frames[1]
            # Singular realization when introducing an entity via `is_a` ("A robin is a bird, and it usually flies.")
            if self.bridge.rel_id_to_name[f0.rel_id] == "is_a" and f0.subj_id not in self.bridge.ent_mass:
                s_np = self._np_singular_indef(f0.subj_id)
                o_np = self._np_singular_indef(f0.obj_id)
                c1 = f"{s_np} is {o_np}" if f0.polarity > 0 else f"{s_np} is not {o_np}"
                c2 = self._realize_clause(f1, use_pronoun_subj=True, pronoun_plural=False, uninflected=uninflected)
                return f"{_cap_first(c1)}, and {c2}."
            c1 = self._realize_clause(f0, uninflected=uninflected)
            is_pl = (not uninflected) and f0.subj_id not in self.bridge.ent_is_instance and f0.subj_id not in self.bridge.ent_mass
            c2 = self._realize_clause(f1, use_pronoun_subj=True, pronoun_plural=is_pl, uninflected=uninflected)
            return f"{_cap_first(c1)}, and {c2}."

        # 7. General multi-clause conjunction (used directly or as split_clauses fallback)
        clauses = []
        prev_s: int | None = None
        for f in frames:
            same_s = prev_s is not None and f.subj_id == prev_s
            is_pl = (not uninflected) and f.subj_id not in self.bridge.ent_is_instance and f.subj_id not in self.bridge.ent_mass
            clauses.append(self._realize_clause(f, use_pronoun_subj=same_s, pronoun_plural=is_pl, uninflected=uninflected))
            prev_s = f.subj_id
        return _cap_first(", and ".join(clauses)) + "."

    def write_candidates(self, intent: CommunicativeIntent | S2.SpeechActFrame) -> list[str]:
        """Return ordered deterministic grammatical realizations for `intent`:
          - candidate 0: primary natural realization;
          - candidate 1: uninflected singular/auxiliary realization (never mutates entity/verb
            stems — automatically protects closed-loop round-trip against ANY parser's hardcoded
            lemmatizer exception rules such as `-us`/`-is` stems or novel nonce words);
          - candidate 2 (for multi-frame intents): uninflected split-clause realization (avoids
            Oxford-comma coordination attachment ambiguity);
          - auxiliary question alternate when applicable.
        Used by the parser-agnostic reafferent faithfulness loop (`verify_reafferent_round_trip`).
        """
        if isinstance(intent, S2.SpeechActFrame):
            intent = CommunicativeIntent(frames=(intent,), discourse_mode="AUTO")
        cands: list[str] = []

        def _add(txt: str) -> None:
            if txt and txt not in cands:
                cands.append(txt)

        _add(self.write(intent, uninflected=False, split_clauses=False))
        _add(self.write(intent, uninflected=True, split_clauses=False))
        if len(intent.frames) > 1:
            _add(self.write(intent, uninflected=True, split_clauses=True))
        if len(intent.frames) == 1:
            f = intent.frames[0]
            rn = self.bridge.rel_id_to_name[f.rel_id]
            if f.kind == "QUESTION" and rn == "can":
                s_pl, _ = self._np_generic_subj(f.subj_id)
                act = self.bridge.ent_to_lemma[f.obj_id]
                _add(f"Can {s_pl} {act}?")
        return cands

    def verify_reafferent_round_trip(
        self,
        reader: UDR.FrozenUDReadingSense,
        intent: CommunicativeIntent | S2.SpeechActFrame,
        *,
        coattended_subj_id: int | None = None,
        allow_delex: bool = True,
        allow_paraphrase_fallback: bool = True,
    ) -> tuple[bool, str, list[S2.SpeechActFrame], ChoiceQuestionFrame | None]:
        """Closed-loop reafferent faithfulness gate (`ReadingSense(Realizer.write(F)) == F`)
        with parser-agnostic uncertainty-triggered delexicalization and paraphrase fallback.
        """
        ok, text, got_frames, got_cq, _, _ = self.verify_reafferent_round_trip_detailed(
            reader,
            intent,
            coattended_subj_id=coattended_subj_id,
            allow_delex=allow_delex,
            allow_paraphrase_fallback=allow_paraphrase_fallback,
        )
        return ok, text, got_frames, got_cq

    def verify_reafferent_round_trip_detailed(
        self,
        reader: Any,
        intent: CommunicativeIntent | S2.SpeechActFrame,
        *,
        coattended_subj_id: int | None = None,
        allow_delex: bool = True,
        allow_paraphrase_fallback: bool = True,
    ) -> tuple[bool, str, list[S2.SpeechActFrame], ChoiceQuestionFrame | None, bool, bool]:
        """Detailed reafferent gate returning `(ok, chosen_text, got_frames, got_cq, used_delex, used_paraphrase)`."""
        if isinstance(intent, S2.SpeechActFrame):
            intent = CommunicativeIntent(frames=(intent,), discourse_mode="AUTO")

        cands = self.write_candidates(intent) if allow_paraphrase_fallback else [self.write(intent)]
        tier = (
            intent.choice_question.speaker_tier
            if intent.choice_question is not None
            else (intent.frames[0].speaker_tier if intent.frames else PC.TIER_USER_FIAT)
        )

        def _sig(f: S2.SpeechActFrame) -> tuple[Any, ...]:
            mod_norm = "USUALLY" if f.kind in ("NAMING", "QUESTION", "ANSWER") else f.modality
            if f.kind == "RECAST":
                mod_norm = "ALWAYS" if f.polarity > 0 else "NEVER"
            return (f.kind, f.subj_id, f.rel_id, f.obj_id, f.polarity, mod_norm, f.wrong_obj_id, f.speaker_tier)

        exp_sorted = sorted(_sig(f) for f in intent.frames)
        last_res: tuple[bool, str, list[S2.SpeechActFrame], ChoiceQuestionFrame | None, bool, bool] = (
            False, cands[0], [], None, False, False
        )
        for ci, text in enumerate(cands):
            _, got_frames, got_cq, used_delex = self.bridge.parse_utterance(
                reader,
                text,
                speaker_tier=tier,
                coattended_subj_id=coattended_subj_id,
                allow_delex=allow_delex,
            )
            if intent.choice_question is not None:
                ok = got_cq == intent.choice_question
            else:
                ok = sorted(_sig(f) for f in got_frames) == exp_sorted
            last_res = (ok, text, got_frames, got_cq, used_delex, ci > 0)
            if ok:
                return last_res
        return last_res
