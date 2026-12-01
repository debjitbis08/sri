"""Frozen peripheral ReadingSense v1 (`spacy-en-sm-syntax`) behind `src/senses.py`.

Wraps Explosion's official MIT-licensed `en_core_web_sm-3.8.0` syntactic pipeline
with Named Entity Recognition (`ner`) explicitly disabled for Rule #0 compliance
(zero LLM / transformer pretraining, zero static word vectors: `vocab.vectors.shape == (0, 0)`).

Active frozen components:
  - `tok2vec` (HashEmbed CNN over surface norm/prefix/suffix/shape: 1,565,664 params)
  - `tagger` (UPOS / XPOS / morphology: 4,850 params)
  - `parser` (transition-based dependency parser: 79,786 params)
  - `attribute_ruler` + `lemmatizer` (rule/table morphological lemmatization)
Total active frozen parameters: `1,650,300`; active disk footprint (excl. `ner`): `9,075,464 B` (`9.08 MB`).

Official wheel provenance (fetched outside the repository):
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
  wheel SHA-256: 1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85
  active-files manifest SHA-256: 174331f967419293800f6f97ce1c7b738f688e5dcdbfa18e40acf50d85c15c19

Emits structured, core-agnostic `ParseSlate` objects (`mentions`, `frames`,
`discourse_edges`, `parse_uncertainty`) rather than a single dense sentence vector,
preserving variable binding, nested modifiers, multi-clause temporal/contrastive
structure, and syntactic uncertainty (docs/language-sense-and-generation-plan.md §2).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import time
from typing import Any, Literal

import numpy as np


WHEEL_SHA256 = "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
SHA256 = "174331f967419293800f6f97ce1c7b738f688e5dcdbfa18e40acf50d85c15c19"
EXPECTED_ACTIVE_PARAMS = 1_650_300
EXPECTED_ACTIVE_DISK_BYTES = 9_075_464


def _resolve_model_dir() -> Path:
    env_dir = os.environ.get("SPACY_EN_SM_DIR")
    if env_dir:
        return Path(env_dir)
    try:
        import en_core_web_sm  # type: ignore[import-untyped]

        pkg_dir = Path(en_core_web_sm.__file__).resolve().parent
        sub = pkg_dir / "en_core_web_sm-3.8.0"
        return sub if sub.exists() else pkg_dir
    except Exception:
        return Path("/data/external-downloads/spacy/en_core_web_sm-3.8.0-py3-none-any.whl")


WEIGHTS = _resolve_model_dir()


def compute_active_manifest(model_dir: Path | None = None) -> tuple[str, int, int]:
    """Return `(manifest_sha256, disk_bytes, n_files)` across all active model files (excluding `ner`)."""
    root = WEIGHTS if model_dir is None else Path(model_dir)
    if not root.exists() or not root.is_dir():
        return "", 0, 0
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and "ner" not in p.relative_to(root).parts
    )
    h = hashlib.sha256()
    disk_bytes = 0
    for p in files:
        rel = p.relative_to(root).as_posix()
        b = p.read_bytes()
        disk_bytes += len(b)
        h.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(b).digest())
    return h.hexdigest(), disk_bytes, len(files)


def verify_manifest(model_dir: Path | None = None) -> bool:
    """Verify exact SHA-256 manifest of active `en_core_web_sm-3.8.0` syntactic pipeline weights."""
    digest, disk_bytes, n_files = compute_active_manifest(model_dir)
    return digest == SHA256 and disk_bytes == EXPECTED_ACTIVE_DISK_BYTES and n_files > 0


# =============================================================================
# Core-Agnostic Structured ParseSlate Schema
# =============================================================================


@dataclass(frozen=True)
class TokenInfo:
    idx: int
    sent_idx: int
    text: str
    lemma: str
    upos: str
    xpos: str
    dep: str
    head_idx: int
    number: Literal["SG", "PL", "UNK"]
    tagger_margin: float


@dataclass(frozen=True)
class MentionSpan:
    """Surface entity mention with morphological lemma, modifiers, and local coref candidates."""

    mention_id: int
    sent_idx: int
    head_idx: int
    span_start: int
    span_end: int
    head_lemma: str
    surface: str
    determiner: str | None
    number: Literal["SG", "PL", "UNK"]
    modifiers: tuple[str, ...]
    is_pronoun: bool
    is_demonstrative: bool
    possessor_mention_id: int | None = None
    coref_candidates: tuple[int, ...] = ()


@dataclass(frozen=True)
class PredicateFrame:
    """Candidate predicate-argument tuple emitted by ReadingSense v1 (uninterpreted lemmas)."""

    frame_id: int
    sent_idx: int
    clause_head_idx: int
    pred_lemma: str
    speech_act: Literal["DECLARATIVE", "IMPERATIVE", "QUESTION", "CHOICE_QUESTION"]
    arg0_mention: int | None
    arg1_mention: int | None
    prep_args: tuple[tuple[str, int], ...]
    polarity: int  # +1 affirmative / -1 negated
    modality: Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER", "CAN", "NONE"]
    voice: Literal["ACTIVE", "PASSIVE", "COPULAR"]
    speaker_tier: int
    has_leading_no: bool = False
    choice_mentions: tuple[int, ...] = ()
    tense: Literal["PRES", "PAST", "UNK"] = "PRES"
    is_hypothetical: bool = False


@dataclass(frozen=True)
class DiscourseEdge:
    """Inter-clause temporal, contrastive, conditional, or conjunctive edge."""

    kind: Literal["TEMPORAL_AFTER", "TEMPORAL_BEFORE", "TEMPORAL_THEN", "CONTRAST", "CONJ", "CONDITIONAL", "CAUSAL"]
    src_frame_id: int
    dst_frame_id: int
    marker: str


@dataclass(frozen=True)
class ParseUncertainty:
    """Parser uncertainty signals (neural tagger margin + structural ambiguity alternatives)."""

    min_tag_margin: float
    mean_tag_margin: float
    alt_attachments: tuple[tuple[int, int, int], ...]  # (prep_tok_idx, chosen_head_idx, alt_head_idx)
    ambiguous_pronouns: tuple[tuple[int, tuple[int, ...]], ...]  # (mention_id, candidate_ids)
    is_high_uncertainty: bool


@dataclass(frozen=True)
class ParseSlate:
    """Structured core-agnostic reading output for an utterance or multi-sentence passage."""

    text: str
    tokens: tuple[TokenInfo, ...]
    mentions: tuple[MentionSpan, ...]
    frames: tuple[PredicateFrame, ...]
    discourse_edges: tuple[DiscourseEdge, ...]
    uncertainty: ParseUncertainty


# =============================================================================
# Pure Morphological Normalization (Inflectional Rules Only — Zero Semantic Aliases)
# =============================================================================

_CHAT_CLEAN_RE = re.compile(r"[‡„+<>]|&~[a-z:]+")
_PAREN_FRAG_RE = re.compile(r"\(([a-z]+)\)")
_MULTI_SPACE_RE = re.compile(r"\s+")

_PRONOUN_WORDS = frozenset(
    {"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his", "its", "our", "their"}
)
_DEMO_WORDS = frozenset({"this", "that", "these", "those", "it"})
_NEG_WORDS = frozenset({"not", "n't", "never", "no"})
_MODAL_ADV_MAP: dict[str, Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER"]] = {
    "always": "ALWAYS",
    "usually": "USUALLY",
    "normally": "USUALLY",
    "generally": "USUALLY",
    "often": "USUALLY",
    "sometimes": "SOMETIMES",
    "occasionally": "SOMETIMES",
    "never": "NEVER",
}


def clean_childes_surface(text: str) -> str:
    """Strip CHAT transcription markers (`‡`, `„`, `+<`, `&~...`, `(be)cause`, `out_of`) cleanly."""
    s = text.strip()
    s = _CHAT_CLEAN_RE.sub(" ", s)
    # Restore parenthesized spoken elisions: `(be)cause` -> `because`, `(un)til` -> `until`
    s = _PAREN_FRAG_RE.sub(r"\1", s)
    # Expand CHAT underscore multi-word expressions (`out_of` -> `out of`, `as_well` -> `as well`)
    s = s.replace("_", " ")
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def _regular_oov_singular(word_lower: str, lemma_lower: str, xpos: str, upos: str) -> str:
    """Purely inflectional English singularization fallback for OOV plural nouns (`NNS`)
    that the rule lemmatizer left un-lemmatized (e.g. nonce words `zorps -> zorp`, `daxes -> dax`).
    Contains ZERO semantic synonyms or diminutive mappings!
    """
    if lemma_lower != word_lower:
        return lemma_lower
    if xpos in ("NNS", "NNPS") or (upos == "NOUN" and word_lower.endswith("s") and len(word_lower) >= 4):
        if len(word_lower) >= 5 and word_lower.endswith("ies"):
            return word_lower[:-3] + "y"
        if len(word_lower) >= 5 and word_lower.endswith(("ches", "shes", "xes", "ses", "zes")):
            return word_lower[:-2]
        if len(word_lower) >= 4 and word_lower.endswith("s") and not word_lower.endswith(("ss", "us", "is", "as")):
            return word_lower[:-1]
    return lemma_lower


def _tok_number(tok: Any) -> Literal["SG", "PL", "UNK"]:
    nums = tok.morph.get("Number")
    if "Plur" in nums or tok.tag_ in ("NNS", "NNPS") or tok.text.lower() in ("they", "them", "these", "those", "we"):
        return "PL"
    if "Sing" in nums or tok.tag_ in ("NN", "NNP") or tok.text.lower() in ("it", "he", "she", "this", "that", "i"):
        return "SG"
    return "UNK"


def _clean_lemma(tok: Any) -> str:
    txt = tok.text.strip().lower()
    lem = tok.lemma_.strip().lower()
    if txt in ("n't", "not"):
        return "not"
    if txt in ("'s", "’s") and tok.pos_ == "AUX":
        return "be"
    if txt in ("'re", "’re"):
        return "be"
    if txt in ("'m", "’m"):
        return "be"
    if txt in ("'ve", "’ve"):
        return "have"
    if txt in ("ca",) and any(c.text.lower() == "n't" for c in tok.head.children):
        return "can"
    return _regular_oov_singular(txt, lem, tok.tag_, tok.pos_)


def _tagger_margins(nlp: Any, docs: list[Any]) -> list[np.ndarray]:
    """Compute exact per-token top1-top2 softmax margins from frozen `tagger.model`."""
    if not docs:
        return []
    tagger = nlp.get_pipe("tagger")
    non_empty_idx = [i for i, d in enumerate(docs) if len(d) > 0]
    out: list[np.ndarray] = [np.zeros(0, dtype=np.float32) for _ in docs]
    if not non_empty_idx:
        return out
    sub_docs = [docs[i] for i in non_empty_idx]
    scores_list = tagger.model.predict(sub_docs)
    for idx, sc in zip(non_empty_idx, scores_list):
        arr = np.asarray(sc, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            out[idx] = np.ones(len(docs[idx]), dtype=np.float32)
            continue
        mx = arr.max(axis=1, keepdims=True)
        ex = np.exp(arr - mx)
        p = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        if p.shape[1] >= 2:
            part = np.partition(p, -2, axis=1)
            margins = (part[:, -1] - part[:, -2]).astype(np.float32)
        else:
            margins = np.ones(p.shape[0], dtype=np.float32)
        out[idx] = margins
    return out


# =============================================================================
# Deterministic UD / ClearNLP -> ParseSlate Projector
# =============================================================================


def _expand_conj_chain(tok: Any) -> list[Any]:
    """Return `[tok]` plus all transitively coordinated siblings via `conj` edges
    (and Oxford-comma list `appos` nodes that carry `cc`/`conj` siblings, never `poss` kinship appositives).
    """
    out = [tok]
    queue = [tok]
    seen = {tok.i}
    while queue:
        cur = queue.pop(0)
        cur_has_poss = any(c.dep_ == "poss" for c in cur.children)
        cur_has_coord = any(c.dep_ in ("cc", "conj") for c in cur.children)
        for ch in cur.children:
            if ch.i in seen:
                continue
            is_conj = ch.dep_ == "conj"
            is_list_appos = (
                ch.dep_ == "appos"
                and (not cur_has_poss)
                and (cur_has_coord or any(gc.dep_ in ("cc", "conj") for gc in ch.children))
            )
            if is_conj or is_list_appos:
                seen.add(ch.i)
                out.append(ch)
                queue.append(ch)
    return out


def _extract_prep_chain(prep_tok: Any) -> list[tuple[str, Any]]:
    """Follow nested prepositions (e.g. `out -> of -> glass`, `next -> to -> box`) to target nominals."""
    results: list[tuple[str, Any]] = []

    def _walk(p_tok: Any, prefix: list[str]) -> None:
        pl = p_tok.text.strip().lower()
        chain = prefix + [pl]
        found_inner = False
        for ch in p_tok.children:
            if ch.dep_ == "prep":
                found_inner = True
                _walk(ch, chain)
            elif ch.dep_ == "pobj":
                found_inner = True
                label = "_".join(chain)
                for c_obj in _expand_conj_chain(ch):
                    results.append((label, c_obj))
        if not found_inner and p_tok.dep_ == "pcomp":
            for ch in p_tok.children:
                if ch.dep_ in ("pobj", "dobj"):
                    for c_obj in _expand_conj_chain(ch):
                        results.append(("_".join(chain), c_obj))

    _walk(prep_tok, [])
    return results


def _collect_noun_modifiers(head_tok: Any, *, exclude_indices: set[int] | None = None) -> tuple[str, ...]:
    """Collect ordered unary modifiers (`amod`, `compound`, `nummod`) attached to a mention head."""
    ex = exclude_indices or set()
    mods: list[tuple[int, str]] = []
    for ch in head_tok.children:
        if ch.i in ex:
            continue
        if ch.dep_ in ("amod", "compound", "nummod"):
            lem = _clean_lemma(ch)
            if lem and lem not in _PRONOUN_WORDS and lem not in _DEMO_WORDS:
                mods.append((ch.i, lem))
    mods.sort(key=lambda t: t[0])
    return tuple(m for _, m in mods)


_HYPOTHETICAL_MARKS = frozenset({"if", "unless", "whether", "though", "although"})
_EPISTEMIC_HEDGE_VERBS = frozenset({"think", "wonder", "pretend", "suppose", "guess", "wish", "hope", "say", "ask"})


def _clause_tense_and_hypothetical(ch_tok: Any) -> tuple[Literal["PRES", "PAST", "UNK"], bool]:
    tense: Literal["PRES", "PAST", "UNK"] = "UNK"
    # Check finite auxiliaries first (critical for passive voice: "windows are made of glass" -> `are` is PRES, `made` is VBN!)
    for c in ch_tok.children:
        if c.dep_ in ("aux", "auxpass"):
            ct = c.morph.get("Tense")
            if "Past" in ct or c.tag_ == "VBD":
                tense = "PAST"
                break
            if "Pres" in ct or c.tag_ in ("VBP", "VBZ"):
                tense = "PRES"
                break
    if tense == "UNK":
        tenses = ch_tok.morph.get("Tense")
        if ch_tok.tag_ == "VBD" or ("Past" in tenses and ch_tok.tag_ != "VBN"):
            tense = "PAST"
        elif "Pres" in tenses or ch_tok.tag_ in ("VBP", "VBZ"):
            tense = "PRES"
    is_hyp = False
    for c in ch_tok.children:
        if c.dep_ == "mark" and c.text.lower() in _HYPOTHETICAL_MARKS:
            is_hyp = True
            break
    if ch_tok.dep_ in ("ccomp", "xcomp", "advcl") and _clean_lemma(ch_tok.head) in _EPISTEMIC_HEDGE_VERBS:
        is_hyp = True
    return tense, is_hyp


def _is_inverted_question(ch_tok: Any, subj_toks: list[Any], sent_toks: list[Any]) -> bool:
    """Detect English subject-auxiliary inversion questions even when spoken transcripts omit `?`
    (e.g. CHILDES `"is that a van ."`, `"does it fly ."`, `"what is that ."`).
    """
    if not sent_toks:
        return False
    first_w = sent_toks[0].text.lower()
    if first_w in ("what", "who", "where", "when", "why", "how", "which", "whose"):
        return True
    if not subj_toks:
        return False
    s0 = subj_toks[0]
    # Copula or auxiliary preceding the subject near the start of the clause
    if _clean_lemma(ch_tok) == "be" and ch_tok.i < s0.i and ch_tok.i <= sent_toks[0].i + 1:
        return True
    for c in ch_tok.children:
        if c.dep_ in ("aux", "auxpass") and c.i < s0.i and c.i <= sent_toks[0].i + 1:
            return True
    return False


def _clause_polarity_and_modality(
    head_tok: Any,
    sent_tokens: list[Any],
) -> tuple[int, Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER", "CAN", "NONE"], bool]:
    """Determine clause polarity (+1/-1), epistemic modality, and leading-'no' recast flag."""
    pol = 1
    mod: Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER", "CAN", "NONE"] = "NONE"
    has_leading_no = False

    # Check sentence-initial "no," discourse marker (recast/answer cue)
    for t in sent_tokens[:3]:
        if t.text.lower() == "no" and t.dep_ in ("intj", "ROOT", "discourse"):
            has_leading_no = True
            break

    # Check children on the clause head (and auxiliary/subject/object determiners)
    for ch in head_tok.children:
        cl = _clean_lemma(ch)
        if ch.dep_ == "neg" or cl in ("not", "never"):
            pol = -1
            if cl == "never":
                mod = "NEVER"
        elif ch.dep_ == "advmod" and cl in _MODAL_ADV_MAP:
            m_val = _MODAL_ADV_MAP[cl]
            mod = m_val
            if m_val == "NEVER":
                pol = -1
        elif ch.dep_ == "aux":
            if cl in ("can", "could"):
                if mod == "NONE":
                    mod = "CAN"
            elif cl in ("must",):
                mod = "ALWAYS"
            elif cl in ("might", "may"):
                mod = "SOMETIMES"
        elif ch.dep_ in ("attr", "dobj", "nsubj", "nsubjpass"):
            for gc in ch.children:
                if gc.dep_ == "det" and gc.text.lower() == "no":
                    pol = -1
                    if mod == "NONE":
                        mod = "NEVER"
                elif gc.dep_ == "neg":
                    pol = -1

    # Also check head's own negation (e.g. coordinated verb inheriting `can`/`usually` or own `never`)
    if head_tok.text.lower() in ("no", "not", "never"):
        pol = -1
    return pol, mod, has_leading_no


def project_doc_to_slate(
    doc: Any,
    margins: np.ndarray,
    *,
    speaker_tier: int = 2,
    raw_text: str | None = None,
) -> ParseSlate:
    """Deterministic UD/ClearNLP-to-`ParseSlate` projector (~220 lines).

    Covers active/passive voice, copular generics & naming, prepositional chains,
    coordinated objects & clauses, nested modifiers, possessive/appositive kinship
    (`"her son Bob"` and `"her dax Bob"`), negation/modality, polar & choice questions,
    temporal/contrastive discourse edges, local pronoun coreference candidates, and
    structural PP-attachment ambiguity.
    """
    text = doc.text if raw_text is None else raw_text
    sents = list(doc.sents) if len(doc) > 0 else []
    tok_to_sent: dict[int, int] = {}
    for si, s in enumerate(sents):
        for t in s:
            tok_to_sent[t.i] = si

    tok_infos = tuple(
        TokenInfo(
            idx=int(t.i),
            sent_idx=int(tok_to_sent.get(t.i, 0)),
            text=t.text,
            lemma=_clean_lemma(t),
            upos=t.pos_,
            xpos=t.tag_,
            dep=t.dep_,
            head_idx=int(t.head.i),
            number=_tok_number(t),
            tagger_margin=round(float(margins[t.i]) if t.i < len(margins) else 1.0, 5),
        )
        for t in doc
    )

    # 1. Build MentionSpans for all nominal / pronominal / predicate-adjective heads
    mentions_list: list[MentionSpan] = []
    tok_to_mention: dict[int, int] = {}

    def _ensure_mention(
        tok: Any,
        *,
        exclude_mod_indices: set[int] | None = None,
        poss_mid: int | None = None,
    ) -> int:
        if tok.i in tok_to_mention:
            return tok_to_mention[tok.i]
        mid = len(mentions_list)
        det_tok = next((c for c in tok.children if c.dep_ in ("det", "poss")), None)
        det_str = det_tok.text.lower() if det_tok is not None else None
        # Compute local NP span excluding trailing clauses/prepositions
        span_indices = [tok.i]
        for c in tok.children:
            if c.dep_ in ("det", "poss", "amod", "compound", "nummod"):
                span_indices.append(c.i)
        s_start, s_end = min(span_indices), max(span_indices) + 1
        lem = _clean_lemma(tok)
        low = tok.text.lower()
        is_pron = tok.pos_ == "PRON" or low in _PRONOUN_WORDS
        is_demo = low in _DEMO_WORDS
        mods = _collect_noun_modifiers(tok, exclude_indices=exclude_mod_indices)
        # Resolve possessor mention if not already supplied
        resolved_poss = poss_mid
        if resolved_poss is None:
            poss_ch = next((c for c in tok.children if c.dep_ == "poss"), None)
            if poss_ch is not None and poss_ch.i != tok.i:
                resolved_poss = _ensure_mention(poss_ch)
        m = MentionSpan(
            mention_id=mid,
            sent_idx=int(tok_to_sent.get(tok.i, 0)),
            head_idx=int(tok.i),
            span_start=int(s_start),
            span_end=int(s_end),
            head_lemma=lem,
            surface=doc[s_start:s_end].text,
            determiner=det_str,
            number=_tok_number(tok),
            modifiers=mods,
            is_pronoun=is_pron,
            is_demonstrative=is_demo,
            possessor_mention_id=resolved_poss,
            coref_candidates=(),
        )
        mentions_list.append(m)
        tok_to_mention[tok.i] = mid
        return mid

    # First pass: create mentions for all nominal/pronoun heads in left-to-right token order
    for t in doc:
        if t.pos_ in ("NOUN", "PROPN", "PRON") and t.dep_ not in ("compound",):
            _ensure_mention(t)
        elif t.dep_ in ("attr", "acomp", "nsubj", "nsubjpass", "dobj", "pobj", "appos"):
            if t.pos_ not in ("PUNCT", "AUX", "DET", "CCONJ", "SCONJ"):
                _ensure_mention(t)

    # 2. Extract PredicateFrames clause by clause (per sentence)
    frames_list: list[PredicateFrame] = []
    clause_head_to_frame: dict[int, int] = {}
    discourse_edges: list[DiscourseEdge] = []

    def _add_frame(
        *,
        sent_idx: int,
        clause_head_idx: int,
        pred_lemma: str,
        speech_act: Literal["DECLARATIVE", "IMPERATIVE", "QUESTION", "CHOICE_QUESTION"],
        arg0_m: int | None,
        arg1_m: int | None,
        prep_args: list[tuple[str, int]],
        polarity: int,
        modality: Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER", "CAN", "NONE"],
        voice: Literal["ACTIVE", "PASSIVE", "COPULAR"],
        has_leading_no: bool = False,
        choice_mentions: tuple[int, ...] = (),
        tense: Literal["PRES", "PAST", "UNK"] = "PRES",
        is_hypothetical: bool = False,
    ) -> int:
        fid = len(frames_list)
        frames_list.append(
            PredicateFrame(
                frame_id=fid,
                sent_idx=sent_idx,
                clause_head_idx=clause_head_idx,
                pred_lemma=pred_lemma,
                speech_act=speech_act,
                arg0_mention=arg0_m,
                arg1_mention=arg1_m,
                prep_args=tuple(prep_args),
                polarity=polarity,
                modality=modality,
                voice=voice,
                speaker_tier=speaker_tier,
                has_leading_no=has_leading_no,
                choice_mentions=choice_mentions,
                tense=tense,
                is_hypothetical=is_hypothetical,
            )
        )
        clause_head_to_frame.setdefault(clause_head_idx, fid)
        return fid

    for si, sent in enumerate(sents):
        sent_toks = list(sent)
        is_question_sent = any(t.text == "?" for t in sent_toks)

        # (2a) Special pattern: Polar question with OOV/nonce noun attached to action verb:
        # Case 1: "Does a dax swim?" -> aux("do"/"can") + det + compound(subj) + ROOT(pred)
        # Case 2: "Does a flob swim?" -> ROOT("do"/"can") + nsubj(det + amod/compound(subj) + pred)
        root_tok = next((t for t in sent_toks if t.dep_ == "ROOT"), None)
        if root_tok is not None and is_question_sent:
            aux_ch = [c for c in root_tok.children if c.dep_ == "aux"]
            has_subj = any(c.dep_ in ("nsubj", "nsubjpass") for c in root_tok.children)
            comp_ch = [c for c in root_tok.children if c.dep_ in ("compound", "amod")]
            if aux_ch and not has_subj and comp_ch and root_tok.pos_ in ("NOUN", "VERB"):
                aux_lem = _clean_lemma(aux_ch[0])
                if aux_lem in ("do", "can", "could", "will", "should"):
                    subj_tok = comp_ch[-1]
                    subj_mid = _ensure_mention(subj_tok)
                    mod_q: Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER", "CAN", "NONE"] = (
                        "CAN" if aux_lem in ("can", "could") else "NONE"
                    )
                    pol_q, mod_adv, lead_no = _clause_polarity_and_modality(root_tok, sent_toks)
                    if mod_adv != "NONE":
                        mod_q = mod_adv
                    _add_frame(
                        sent_idx=si,
                        clause_head_idx=root_tok.i,
                        pred_lemma=_clean_lemma(root_tok),
                        speech_act="QUESTION",
                        arg0_m=subj_mid,
                        arg1_m=None,
                        prep_args=[],
                        polarity=pol_q,
                        modality=mod_q,
                        voice="ACTIVE",
                        has_leading_no=lead_no,
                    )
                    continue
            if _clean_lemma(root_tok) in ("do", "can", "could") and not any(
                c.dep_ in ("dobj", "xcomp", "ccomp") for c in root_tok.children
            ):
                ns_list = [c for c in root_tok.children if c.dep_ == "nsubj"]
                if len(ns_list) == 1:
                    ns_tok = ns_list[0]
                    sub_mods = [c for c in ns_tok.children if c.dep_ in ("amod", "compound")]
                    if sub_mods:
                        subj_mid = _ensure_mention(sub_mods[-1])
                        mod_q2: Literal["ALWAYS", "USUALLY", "SOMETIMES", "NEVER", "CAN", "NONE"] = (
                            "CAN" if _clean_lemma(root_tok) in ("can", "could") else "NONE"
                        )
                        pol_q2, mod_adv2, lead_no2 = _clause_polarity_and_modality(root_tok, sent_toks)
                        if mod_adv2 != "NONE":
                            mod_q2 = mod_adv2
                        _add_frame(
                            sent_idx=si,
                            clause_head_idx=root_tok.i,
                            pred_lemma=_clean_lemma(ns_tok),
                            speech_act="QUESTION",
                            arg0_m=subj_mid,
                            arg1_m=None,
                            prep_args=[],
                            polarity=pol_q2,
                            modality=mod_q2,
                            voice="ACTIVE",
                            has_leading_no=lead_no2,
                        )
                        continue

        # (2a-bis) Declarative short answer with ambiguous 3sg verb tagged as plural noun:
        # e.g. "Yes, a mammal jumps." / "Yes, a wug flies." -> intj("yes") + det + compound/amod(subj) + ROOT(NOUN, NNS)
        if root_tok is not None and (not is_question_sent) and root_tok.pos_ == "NOUN" and root_tok.tag_ == "NNS":
            has_yes_intj = any(c.dep_ == "intj" and c.text.lower() == "yes" for c in root_tok.children)
            has_det = any(c.dep_ == "det" and c.text.lower() in ("a", "an") for c in root_tok.children)
            sub_mods = [c for c in root_tok.children if c.dep_ in ("compound", "amod")]
            if has_yes_intj and has_det and sub_mods:
                subj_mid = _ensure_mention(sub_mods[-1])
                _add_frame(
                    sent_idx=si,
                    clause_head_idx=root_tok.i,
                    pred_lemma=_clean_lemma(root_tok),
                    speech_act="DECLARATIVE",
                    arg0_m=subj_mid,
                    arg1_m=None,
                    prep_args=[],
                    polarity=1,
                    modality="NONE",
                    voice="ACTIVE",
                    has_leading_no=False,
                    tense="PRES",
                    is_hypothetical=False,
                )
                continue

        # (2b) Collect all clausal heads in this sentence in left-to-right order
        clause_heads: list[Any] = []
        for t in sent_toks:
            is_clause_dep = t.dep_ in ("ROOT", "conj", "advcl", "ccomp", "xcomp", "relcl", "parataxis")
            has_own_subj = any(c.dep_ in ("nsubj", "nsubjpass") for c in t.children)
            has_be_aux = any(c.dep_ in ("aux", "auxpass") and _clean_lemma(c) == "be" for c in t.children)
            is_verb_clause = is_clause_dep and (t.pos_ in ("VERB", "AUX") or has_own_subj or has_be_aux)
            # Also handle "X like Y." where `like` is parsed as `ADP(prep)` under noun ROOT `X` with no verb in sentence
            is_like_prep_root = (
                t.dep_ == "ROOT"
                and t.pos_ in ("NOUN", "PROPN")
                and not any(x.pos_ in ("VERB", "AUX") for x in sent_toks)
                and any(c.dep_ == "prep" and c.text.lower() == "like" for c in t.children)
            )
            if is_verb_clause or is_like_prep_root:
                clause_heads.append(t)

        skip_clause_indices: set[int] = set()
        for ch_tok in clause_heads:
            if ch_tok.i in skip_clause_indices:
                continue
            # Handle verbless "Blickets like wugs." fallback cleanly
            if ch_tok.pos_ in ("NOUN", "PROPN") and not any(
                c.dep_ in ("nsubj", "nsubjpass", "aux", "auxpass") for c in ch_tok.children
            ):
                like_p = next((c for c in ch_tok.children if c.dep_ == "prep" and c.text.lower() == "like"), None)
                if like_p is not None:
                    pobjs = [c for c in like_p.children if c.dep_ == "pobj"]
                    if pobjs:
                        s_mid = _ensure_mention(ch_tok)
                        pol_l, mod_l, lead_no_l = _clause_polarity_and_modality(ch_tok, sent_toks)
                        for po in _expand_conj_chain(pobjs[0]):
                            o_mid = _ensure_mention(po)
                            _add_frame(
                                sent_idx=si,
                                clause_head_idx=ch_tok.i,
                                pred_lemma="like",
                                speech_act="QUESTION" if is_question_sent else "DECLARATIVE",
                                arg0_m=s_mid,
                                arg1_m=o_mid,
                                prep_args=[],
                                polarity=pol_l,
                                modality=mod_l,
                                voice="ACTIVE",
                                has_leading_no=lead_no_l,
                            )
                continue

            # Skip pure auxiliary verbs that have a non-aux verbal head (already handled via their head)
            if ch_tok.pos_ == "AUX" and ch_tok.dep_ in ("aux", "auxpass"):
                continue

            # Disambiguate copular `be` mis-parsed as `aux`/`auxpass` under predicate nominal/adj/OOV-`-s`
            # e.g. "No, kivs are not trivs, they are glims." / "No, prukals are not feps, they are brens."
            be_aux = next(
                (c for c in ch_tok.children if c.dep_ in ("aux", "auxpass") and _clean_lemma(c) == "be"),
                None,
            )
            if be_aux is not None and (
                ch_tok.pos_ in ("NOUN", "PROPN", "ADJ")
                or (ch_tok.tag_ == "VBN" and ch_tok.text.lower().endswith("s"))
            ):
                pol_b, mod_b, lead_no_b = _clause_polarity_and_modality(ch_tok, sent_toks)
                tense_b, hyp_b = _clause_tense_and_hypothetical(ch_tok)
                subj_b = [c for c in ch_tok.children if c.dep_ in ("nsubj", "nsubjpass")]
                if not subj_b:
                    subj_b = [c for c in be_aux.children if c.dep_ in ("nsubj", "nsubjpass")]
                s_mids_b = [_ensure_mention(s) for s in subj_b] if subj_b else [None]
                o_mid_b = _ensure_mention(ch_tok)
                for sm in s_mids_b:
                    _add_frame(
                        sent_idx=si,
                        clause_head_idx=be_aux.i,
                        pred_lemma="be",
                        speech_act="QUESTION" if is_question_sent else "DECLARATIVE",
                        arg0_m=sm,
                        arg1_m=o_mid_b,
                        prep_args=[],
                        polarity=pol_b,
                        modality=mod_b,
                        voice="COPULAR",
                        has_leading_no=lead_no_b,
                        tense=tense_b,
                        is_hypothetical=hyp_b,
                    )
                continue

            # Disambiguate OOV plural subject ending in `-s` mis-tagged as `VERB(ROOT|conj)` governing `never + verb(xcomp/dobj)`
            # e.g. "No, grivs never fly." / "Slems usually swim, but drims never swim." / "Twulols usually bark, but klens never bark."
            if (
                ch_tok.pos_ == "VERB"
                and ch_tok.text.lower().endswith("s")
                and ch_tok.dep_ in ("ROOT", "conj")
                and not any(c.dep_ in ("nsubj", "nsubjpass") for c in ch_tok.children)
            ):
                xc = next((c for c in ch_tok.children if c.dep_ in ("xcomp", "dobj")), None)
                has_neg_here = any(c.dep_ == "neg" for c in ch_tok.children) or (
                    xc is not None and any(c.dep_ == "neg" for c in xc.children)
                )
                if xc is not None and has_neg_here:
                    skip_clause_indices.add(xc.i)
                    pol_x, mod_x, lead_no_x = _clause_polarity_and_modality(xc if any(c.dep_ == "neg" for c in xc.children) else ch_tok, sent_toks)
                    s_mid_x = _ensure_mention(ch_tok)
                    _add_frame(
                        sent_idx=si,
                        clause_head_idx=xc.i,
                        pred_lemma=_clean_lemma(xc),
                        speech_act="DECLARATIVE",
                        arg0_m=s_mid_x,
                        arg1_m=None,
                        prep_args=[],
                        polarity=pol_x,
                        modality=mod_x,
                        voice="ACTIVE",
                        has_leading_no=lead_no_x,
                        tense="PRES",
                        is_hypothetical=False,
                    )
                    continue

            # Disambiguate dangling `like(ADP, prep)` on `nsubj` when OOV object became ROOT (e.g. "Blickets usually like spilivs.")
            if ch_tok.pos_ in ("NOUN", "PROPN", "ADJ") and ch_tok.dep_ == "ROOT":
                ns_like = next(
                    (
                        (s, lp)
                        for s in ch_tok.children
                        if s.dep_ == "nsubj"
                        for lp in s.children
                        if lp.dep_ == "prep" and lp.text.lower() == "like" and not any(gc.dep_ == "pobj" for gc in lp.children)
                    ),
                    None,
                )
                if ns_like is not None:
                    s_tok, lp_tok = ns_like
                    pol_lk, mod_lk, lead_lk = _clause_polarity_and_modality(lp_tok, sent_toks)
                    if mod_lk == "NONE":
                        pol_lk2, mod_lk2, lead_lk2 = _clause_polarity_and_modality(ch_tok, sent_toks)
                        if mod_lk2 != "NONE":
                            mod_lk, pol_lk = mod_lk2, min(pol_lk, pol_lk2)
                        lead_lk = lead_lk or lead_lk2
                    s_mid_lk = _ensure_mention(s_tok)
                    for o_lk in _expand_conj_chain(ch_tok):
                        _add_frame(
                            sent_idx=si,
                            clause_head_idx=lp_tok.i,
                            pred_lemma="like",
                            speech_act="QUESTION" if is_question_sent else "DECLARATIVE",
                            arg0_m=s_mid_lk,
                            arg1_m=_ensure_mention(o_lk),
                            prep_args=[],
                            polarity=pol_lk,
                            modality=mod_lk,
                            voice="ACTIVE",
                            has_leading_no=lead_lk,
                            tense="PRES",
                            is_hypothetical=False,
                        )
                    continue

            # Disambiguate English main-verb `have` mis-parsed as present-perfect `aux` before an OOV plural noun
            # ending in `-s` (an English past participle `VBN` cannot end in `-s`, e.g. "Plons usually have grivs, snaks, and a bren.")
            have_aux = next(
                (
                    c
                    for c in ch_tok.children
                    if c.dep_ == "aux"
                    and _clean_lemma(c) == "have"
                    and any(gc.dep_ == "nsubj" for gc in c.children)
                ),
                None,
            )
            if have_aux is not None and ch_tok.tag_ == "VBN" and ch_tok.text.lower().endswith("s"):
                pol_h, mod_h, lead_no_h = _clause_polarity_and_modality(have_aux, sent_toks)
                subj_list_h = [gc for gc in have_aux.children if gc.dep_ == "nsubj"]
                dobj_list_h = [ch_tok] + [
                    ob for c in ch_tok.children if c.dep_ == "dobj" for ob in _expand_conj_chain(c)
                ]
                for s_h in subj_list_h:
                    s_mid_h = _ensure_mention(s_h)
                    for o_h in dobj_list_h:
                        o_mid_h = _ensure_mention(o_h)
                        _add_frame(
                            sent_idx=si,
                            clause_head_idx=have_aux.i,
                            pred_lemma="have",
                            speech_act="QUESTION" if is_question_sent else "DECLARATIVE",
                            arg0_m=s_mid_h,
                            arg1_m=o_mid_h,
                            prep_args=[],
                            polarity=pol_h,
                            modality=mod_h,
                            voice="ACTIVE",
                            has_leading_no=lead_no_h,
                        )
                continue

            pred_lem = _clean_lemma(ch_tok)
            # Attach phrasal verb particle (`pick up` -> `pick_up`, `put down` -> `put_down`)
            prt_tok = next((c for c in ch_tok.children if c.dep_ == "prt"), None)
            if prt_tok is not None:
                pred_lem = f"{pred_lem}_{prt_tok.text.lower()}"

            pol, mod, lead_no = _clause_polarity_and_modality(ch_tok, sent_toks)
            clause_tense, clause_hyp = _clause_tense_and_hypothetical(ch_tok)

            # Determine subjects (active vs passive)
            nsubj_toks = [c for c in ch_tok.children if c.dep_ == "nsubj"]
            nsubjpass_toks = [c for c in ch_tok.children if c.dep_ == "nsubjpass"]
            is_passive = bool(nsubjpass_toks) or any(c.dep_ == "auxpass" for c in ch_tok.children)

            # Determine direct objects / predicate nominals / predicate adjectives
            dobj_toks = [c for c in ch_tok.children if c.dep_ == "dobj"]
            attr_toks = [c for c in ch_tok.children if c.dep_ == "attr"]
            acomp_toks = [c for c in ch_tok.children if c.dep_ in ("acomp", "oprd")]

            # Determine prepositional arguments (including `next to` via `advmod(next)->prep(to)->pobj`)
            prep_pairs: list[tuple[str, int]] = []
            agent_tok: Any | None = None
            for c in ch_tok.children:
                if c.dep_ == "agent":
                    pobj_a = next((gc for gc in c.children if gc.dep_ == "pobj"), None)
                    if pobj_a is not None:
                        agent_tok = pobj_a
                elif c.dep_ == "prep":
                    for plab, po in _extract_prep_chain(c):
                        prep_pairs.append((plab, _ensure_mention(po)))
                elif c.dep_ == "advmod":
                    for gc in c.children:
                        if gc.dep_ == "prep":
                            for plab, po in _extract_prep_chain(gc):
                                prep_pairs.append((f"{c.text.lower()}_{plab}", _ensure_mention(po)))

            # Speech act classification (including inverted spoken questions missing `?`)
            speech_act: Literal["DECLARATIVE", "IMPERATIVE", "QUESTION", "CHOICE_QUESTION"]
            choice_mids: list[int] = []
            is_q_clause = is_question_sent or _is_inverted_question(ch_tok, nsubj_toks + nsubjpass_toks, sent_toks)
            if is_q_clause:
                # Detect choice questions: "Which red object should I open: the box or the door?"
                has_which = any(t.text.lower() in ("which", "what") and t.dep_ in ("det", "dobj", "attr") for t in sent_toks[:3])
                if has_which:
                    for t in sent_toks:
                        if t.dep_ == "appos" or (t.dep_ == "conj" and any(c.text.lower() == "or" for c in t.head.children)):
                            if t.pos_ in ("NOUN", "PROPN"):
                                for cand in _expand_conj_chain(t):
                                    cmid = _ensure_mention(cand)
                                    if cmid not in choice_mids:
                                        choice_mids.append(cmid)
                speech_act = "CHOICE_QUESTION" if len(choice_mids) >= 2 else "QUESTION"
            elif (
                ch_tok.dep_ == "ROOT"
                and not nsubj_toks
                and not nsubjpass_toks
                and ch_tok.pos_ == "VERB"
                and ch_tok.tag_ in ("VB", "VBP")
            ):
                speech_act = "IMPERATIVE"
            else:
                speech_act = "DECLARATIVE"

            # Inherit subject from matrix clause on coordinated verbs (`conj`) or `xcomp` if omitted
            if not nsubj_toks and not nsubjpass_toks and ch_tok.dep_ in ("conj", "xcomp"):
                head_subjs = [c for c in ch_tok.head.children if c.dep_ == "nsubj"]
                if head_subjs:
                    nsubj_toks = head_subjs

            if is_passive:
                voice: Literal["ACTIVE", "PASSIVE", "COPULAR"] = "PASSIVE"
                subj_list = [c for s in nsubjpass_toks for c in _expand_conj_chain(s)]
                arg0_m = _ensure_mention(agent_tok) if agent_tok is not None else None
                if subj_list:
                    for pat in subj_list:
                        _add_frame(
                            sent_idx=si,
                            clause_head_idx=ch_tok.i,
                            pred_lemma=pred_lem,
                            speech_act=speech_act,
                            arg0_m=arg0_m,
                            arg1_m=_ensure_mention(pat),
                            prep_args=prep_pairs,
                            polarity=pol,
                            modality=mod,
                            voice=voice,
                            has_leading_no=lead_no,
                            choice_mentions=tuple(choice_mids),
                            tense=clause_tense,
                            is_hypothetical=clause_hyp,
                        )
                else:
                    _add_frame(
                        sent_idx=si,
                        clause_head_idx=ch_tok.i,
                        pred_lemma=pred_lem,
                        speech_act=speech_act,
                        arg0_m=arg0_m,
                        arg1_m=None,
                        prep_args=prep_pairs,
                        polarity=pol,
                        modality=mod,
                        voice=voice,
                        has_leading_no=lead_no,
                        choice_mentions=tuple(choice_mids),
                        tense=clause_tense,
                        is_hypothetical=clause_hyp,
                    )
            elif pred_lem == "be" and (attr_toks or acomp_toks or prep_pairs):
                voice = "COPULAR"
                subj_list = [c for s in nsubj_toks for c in _expand_conj_chain(s)]
                pred_targets = [c for o in (attr_toks + acomp_toks) for c in _expand_conj_chain(o)]
                if not subj_list:
                    subj_mids: list[int | None] = [None]
                else:
                    subj_mids = [_ensure_mention(s) for s in subj_list]
                if pred_targets:
                    for sm in subj_mids:
                        for pt in pred_targets:
                            extra_preps = list(prep_pairs)
                            for pc in pt.children:
                                if pc.dep_ == "prep":
                                    for plab, po in _extract_prep_chain(pc):
                                        extra_preps.append((plab, _ensure_mention(po)))
                            _add_frame(
                                sent_idx=si,
                                clause_head_idx=ch_tok.i,
                                pred_lemma="be",
                                speech_act=speech_act,
                                arg0_m=sm,
                                arg1_m=_ensure_mention(pt),
                                prep_args=extra_preps,
                                polarity=pol,
                                modality=mod,
                                voice=voice,
                                has_leading_no=lead_no,
                                choice_mentions=tuple(choice_mids),
                                tense=clause_tense,
                                is_hypothetical=clause_hyp,
                            )
                else:
                    for sm in subj_mids:
                        _add_frame(
                            sent_idx=si,
                            clause_head_idx=ch_tok.i,
                            pred_lemma="be",
                            speech_act=speech_act,
                            arg0_m=sm,
                            arg1_m=None,
                            prep_args=prep_pairs,
                            polarity=pol,
                            modality=mod,
                            voice=voice,
                            has_leading_no=lead_no,
                            choice_mentions=tuple(choice_mids),
                            tense=clause_tense,
                            is_hypothetical=clause_hyp,
                        )
            else:
                voice = "ACTIVE"
                subj_list = [c for s in nsubj_toks for c in _expand_conj_chain(s)]
                obj_list = [c for o in dobj_toks for c in _expand_conj_chain(o)]
                subj_mids = [_ensure_mention(s) for s in subj_list] if subj_list else [None]
                if obj_list:
                    for sm in subj_mids:
                        for ob in obj_list:
                            ob_preps = list(prep_pairs)
                            for pc in ob.children:
                                if pc.dep_ == "prep":
                                    for plab, po in _extract_prep_chain(pc):
                                        ob_preps.append((plab, _ensure_mention(po)))
                            _add_frame(
                                sent_idx=si,
                                clause_head_idx=ch_tok.i,
                                pred_lemma=pred_lem,
                                speech_act=speech_act,
                                arg0_m=sm,
                                arg1_m=_ensure_mention(ob),
                                prep_args=ob_preps,
                                polarity=pol,
                                modality=mod,
                                voice=voice,
                                has_leading_no=lead_no,
                                choice_mentions=tuple(choice_mids),
                                tense=clause_tense,
                                is_hypothetical=clause_hyp,
                            )
                else:
                    for sm in subj_mids:
                        _add_frame(
                            sent_idx=si,
                            clause_head_idx=ch_tok.i,
                            pred_lemma=pred_lem,
                            speech_act=speech_act,
                            arg0_m=sm,
                            arg1_m=None,
                            prep_args=prep_pairs,
                            polarity=pol,
                            modality=mod,
                            voice=voice,
                            has_leading_no=lead_no,
                            choice_mentions=tuple(choice_mids),
                            tense=clause_tense,
                            is_hypothetical=clause_hyp,
                        )

        # (2c) Possessive + Appositive / Compound Kinship / Relation frames:
        # Handles BOTH "her son Bob" (`poss->son, appos->Bob`) AND "her dax Bob" (`poss->Bob, compound->dax`)!
        for t in sent_toks:
            poss_ch = next((c for c in t.children if c.dep_ == "poss"), None)
            if poss_ch is None:
                continue
            appos_ch = next((c for c in t.children if c.dep_ == "appos" and c.pos_ in ("PROPN", "NOUN")), None)
            if appos_ch is not None:
                # Pattern 1: "her son Bob" -> pred_lemma = "son", arg0 = possessor("her"), arg1 = Bob
                _add_frame(
                    sent_idx=si,
                    clause_head_idx=t.i,
                    pred_lemma=f"poss_rel:{_clean_lemma(t)}",
                    speech_act="DECLARATIVE",
                    arg0_m=_ensure_mention(poss_ch),
                    arg1_m=_ensure_mention(appos_ch),
                    prep_args=[],
                    polarity=1,
                    modality="ALWAYS",
                    voice="COPULAR",
                )
            elif t.pos_ == "PROPN":
                # Pattern 2: "her dax Bob" -> `poss` attached to PROPN `Bob` with `compound` `dax`
                comp_rel = next((c for c in t.children if c.dep_ == "compound"), None)
                if comp_rel is not None:
                    _add_frame(
                        sent_idx=si,
                        clause_head_idx=t.i,
                        pred_lemma=f"poss_rel:{_clean_lemma(comp_rel)}",
                        speech_act="DECLARATIVE",
                        arg0_m=_ensure_mention(poss_ch),
                        arg1_m=_ensure_mention(t, exclude_mod_indices={comp_rel.i}),
                        prep_args=[],
                        polarity=1,
                        modality="ALWAYS",
                        voice="COPULAR",
                    )

        # (2d) Inter-clause DiscourseEdges (`advcl` + `mark`, `conj` + `cc`, `advmod="then"`)
        for ch_tok in clause_heads:
            if ch_tok.i not in clause_head_to_frame:
                continue
            dst_fid = clause_head_to_frame[ch_tok.i]
            head_fid = clause_head_to_frame.get(ch_tok.head.i)
            if head_fid is None or head_fid == dst_fid:
                continue
            if ch_tok.dep_ == "advcl":
                mark_tok = next((c for c in ch_tok.children if c.dep_ == "mark"), None)
                mk = mark_tok.text.lower() if mark_tok is not None else ""
                if mk == "after":
                    discourse_edges.append(DiscourseEdge("TEMPORAL_AFTER", head_fid, dst_fid, "after"))
                elif mk == "before":
                    discourse_edges.append(DiscourseEdge("TEMPORAL_BEFORE", head_fid, dst_fid, "before"))
                elif mk == "if":
                    discourse_edges.append(DiscourseEdge("CONDITIONAL", head_fid, dst_fid, "if"))
                elif mk in ("because", "since"):
                    discourse_edges.append(DiscourseEdge("CAUSAL", head_fid, dst_fid, mk))
            elif ch_tok.dep_ == "conj":
                cc_tok = next((c for c in ch_tok.head.children if c.dep_ == "cc"), None)
                if cc_tok is None:
                    cc_tok = next((c for c in ch_tok.children if c.dep_ == "cc"), None)
                mk = cc_tok.text.lower() if cc_tok is not None else "and"
                has_then = any(c.dep_ == "advmod" and c.text.lower() == "then" for c in ch_tok.children)
                if has_then:
                    discourse_edges.append(DiscourseEdge("TEMPORAL_THEN", head_fid, dst_fid, "then"))
                elif mk in ("but", "yet", "whereas", "however"):
                    discourse_edges.append(DiscourseEdge("CONTRAST", head_fid, dst_fid, mk))
                else:
                    discourse_edges.append(DiscourseEdge("CONJ", head_fid, dst_fid, mk))

    # 3. Local coreference candidates for pronouns (`her`, `his`, `he`, `she`, `it`, `they`)
    # Ordered by recency & number compatibility so `UnifiedCoreV0` can disambiguate via world knowledge or EVOI!
    updated_mentions: list[MentionSpan] = []
    ambiguous_pronouns: list[tuple[int, tuple[int, ...]]] = []
    for m in mentions_list:
        if m.is_pronoun and m.head_lemma in ("he", "she", "him", "her", "his", "it", "its", "they", "them", "their"):
            want_pl = m.head_lemma in ("they", "them", "their")
            cands: list[int] = []
            # Scan prior non-pronoun mentions in reverse order (salient recency order)
            for prev in reversed(mentions_list[: m.mention_id]):
                if prev.is_pronoun:
                    continue
                if prev.head_idx == m.head_idx:
                    continue
                if want_pl and prev.number == "SG":
                    continue
                if (not want_pl) and prev.number == "PL":
                    continue
                cands.append(prev.mention_id)
                if len(cands) >= 4:
                    break
            cands_t = tuple(cands)
            if len(cands_t) >= 2:
                ambiguous_pronouns.append((m.mention_id, cands_t))
            updated_mentions.append(
                MentionSpan(
                    mention_id=m.mention_id,
                    sent_idx=m.sent_idx,
                    head_idx=m.head_idx,
                    span_start=m.span_start,
                    span_end=m.span_end,
                    head_lemma=m.head_lemma,
                    surface=m.surface,
                    determiner=m.determiner,
                    number=m.number,
                    modifiers=m.modifiers,
                    is_pronoun=m.is_pronoun,
                    is_demonstrative=m.is_demonstrative,
                    possessor_mention_id=m.possessor_mention_id,
                    coref_candidates=cands_t,
                )
            )
        else:
            updated_mentions.append(m)

    # 4. Structural PP-attachment ambiguity detector + genuine neural tagger margin
    alt_attachments: list[tuple[int, int, int]] = []
    for t in doc:
        if t.dep_ == "prep" and t.i > 0:
            head = t.head
            if head.pos_ == "VERB":
                # Check for an intervening object NP between verb and prep -> alt attachment to object NP
                intervening_objs = [
                    c for c in head.children if c.dep_ in ("dobj", "pobj") and head.i < c.i < t.i
                ]
                if intervening_objs:
                    alt_attachments.append((int(t.i), int(head.i), int(intervening_objs[-1].i)))
            elif head.pos_ in ("NOUN", "PROPN") and head.head.pos_ == "VERB" and head.head.i < t.i:
                # Prep attached to NP whose parent is a verb -> alt attachment to governing verb
                alt_attachments.append((int(t.i), int(head.i), int(head.head.i)))

    min_m = float(np.min(margins)) if len(margins) > 0 else 1.0
    mean_m = float(np.mean(margins)) if len(margins) > 0 else 1.0
    unc = ParseUncertainty(
        min_tag_margin=round(min_m, 5),
        mean_tag_margin=round(mean_m, 5),
        alt_attachments=tuple(alt_attachments),
        ambiguous_pronouns=tuple(ambiguous_pronouns),
        is_high_uncertainty=bool(min_m < 0.50 or len(alt_attachments) > 0 or len(ambiguous_pronouns) > 0),
    )

    return ParseSlate(
        text=text,
        tokens=tok_infos,
        mentions=tuple(updated_mentions),
        frames=tuple(frames_list),
        discourse_edges=tuple(discourse_edges),
        uncertainty=unc,
    )


# =============================================================================
# `src/senses.py` Compatible Frozen ReadingSense Wrapper
# =============================================================================


class FrozenUDReadingSense:
    """Loaded frozen `ReadingSense v1` (`en_core_web_sm-3.8.0`, NER disabled) with cost accounting."""

    def __init__(self, nlp: Any, *, verify: bool = True) -> None:
        self.nlp = nlp
        self.model_dir = Path(nlp.path)
        self.manifest_sha256, self.disk_bytes, self.n_files = compute_active_manifest(self.model_dir)
        if verify:
            assert self.manifest_sha256 == SHA256, (
                f"ReadingSense manifest SHA-256 mismatch: {self.manifest_sha256} != {SHA256}"
            )
        # Rule #0 anti-smuggling invariants
        assert "ner" not in self.nlp.pipe_names, "NER must be disabled in ReadingSense v1 (Rule #0)!"
        assert self.nlp.vocab.vectors.shape == (0, 0), "Static word vectors must be absent (Rule #0)!"

        # Deduplicated frozen parameter count across active neural pipes
        seen: set[int] = set()
        n_params = 0
        for pname in self.nlp.pipe_names:
            pipe = self.nlp.get_pipe(pname)
            m = getattr(pipe, "model", None)
            if m is not None:
                for node in m.walk():
                    for k in node.param_names:
                        p = node.get_param(k)
                        if id(p) not in seen:
                            seen.add(id(p))
                            n_params += int(p.size)
        self.parameters = int(n_params)
        self.seconds = 0.0
        self.inputs = 0

    def parse_one(
        self,
        text: str,
        *,
        speaker_tier: int = 2,
        clean_chat: bool = False,
    ) -> ParseSlate:
        return self.parse_batch([text], speaker_tiers=[speaker_tier], clean_chat=clean_chat)[0]

    def parse_batch(
        self,
        texts: list[str],
        *,
        speaker_tiers: list[int] | None = None,
        clean_chat: bool = False,
        batch_size: int = 256,
    ) -> list[ParseSlate]:
        if not texts:
            return []
        tiers = speaker_tiers if speaker_tiers is not None else [2] * len(texts)
        proc_texts = [clean_childes_surface(t) if clean_chat else t.strip() for t in texts]
        t0 = time.perf_counter()
        docs = list(self.nlp.pipe(proc_texts, batch_size=batch_size))
        margins_list = _tagger_margins(self.nlp, docs)
        slates = [
            project_doc_to_slate(doc, m, speaker_tier=int(tier), raw_text=orig)
            for doc, m, tier, orig in zip(docs, margins_list, tiers, texts)
        ]
        self.seconds += time.perf_counter() - t0
        self.inputs += len(texts)
        return slates

    def cost(self) -> dict[str, Any]:
        return {
            "parameters": int(self.parameters),
            "disk_bytes": int(self.disk_bytes),
            "manifest_sha256": self.manifest_sha256,
            "wheel_sha256": WHEEL_SHA256,
            "vectors_shape": list(self.nlp.vocab.vectors.shape),
            "active_pipes": list(self.nlp.pipe_names),
            "inputs": int(self.inputs),
            "seconds": round(float(self.seconds), 6),
            "seconds_per_input": (self.seconds / self.inputs) if self.inputs else None,
        }


def load(device: str = "cpu", *, verify: bool = True) -> FrozenUDReadingSense:
    """Load frozen `en_core_web_sm-3.8.0` syntactic pipeline on CPU with NER disabled."""
    del device  # CPU-only deterministic sense
    import en_core_web_sm  # type: ignore[import-untyped]

    nlp = en_core_web_sm.load(exclude=["ner"])
    return FrozenUDReadingSense(nlp, verify=verify)


def layers(model: FrozenUDReadingSense, **options: Any):
    """Return callable compatible with `src/senses.py` (`texts -> {'parse_slate': list[ParseSlate]}`)."""
    clean_chat = bool(options.get("clean_chat", False))
    batch_size = int(options.get("batch_size", 256))

    def fn(texts: list[str] | str, speaker_tiers: list[int] | None = None) -> dict[str, list[ParseSlate]]:
        if isinstance(texts, str):
            texts_list = [texts]
        else:
            texts_list = list(texts)
        return {
            "parse_slate": model.parse_batch(
                texts_list,
                speaker_tiers=speaker_tiers,
                clean_chat=clean_chat,
                batch_size=batch_size,
            )
        }

    return fn
