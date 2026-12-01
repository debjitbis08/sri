"""Deterministic dataset loaders & anti-smuggling nonce transforms for Phase G Step G.1.

Covers the two Step G.1 benchmarks:
1. CLUTRR (Sinha et al., EMNLP 2019 — `gen_train23_test2to10` CSV splits in `data/phase_g/clutrr/`):
   - Train/val on k=2,3 hops; zero-shot test across k=2..10 hops.
   - Brackets `[` and `]` are stripped from `story` so `ReadingSense v1` reads raw natural text.
2. StepGame (Shi, Zhang & Lipani, AAAI 2022, rectified by Li, Hogg & Cohn, AAAI 2024 in
   `data/phase_g/stepgame/data/{correct_clean,correct_noise}/`):
   - Train on k=1,2 hops; zero-shot test across k=1..10 hops on BOTH `correct_clean` and
     `correct_noise` (distractor branches).

Also provides deterministic bijective nonce-lexicon and relation-ID permutation transforms
used by the Rule #0 anti-smuggling audits (zero LLM/world-knowledge reliance).
"""

from __future__ import annotations

import ast
import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CLUTRR_DIR = REPO_ROOT / "data" / "phase_g" / "clutrr"
STEPGAME_DIR = REPO_ROOT / "data" / "phase_g" / "stepgame" / "data"

# Pronounceable unseen nonce words for Rule #0 bijective randomization audits
NONCE_POOL: tuple[str, ...] = (
    "dax", "blicket", "wug", "zorp", "toma", "glorp", "snarf", "plim",
    "krel", "vost", "brem", "flintor", "quib", "morf", "dran", "velk",
    "prax", "nolv", "trub", "sken", "galt", "fren", "jorb", "cral",
    "huskir", "lomp", "meb", "norp", "peld", "quor", "rist", "slem",
    "tarn", "ulv", "vrem", "wispel", "yorn", "zelt", "brav", "clor",
    "drem", "falk", "gron", "helt", "jamp", "kest", "lurn", "malk",
    "nisp", "orv", "plon", "quav", "rulk", "spen", "trol", "vask",
)

# Words replaced ONLY inside the Rule #0 nonce-lexicon audit transform (never used by the solver!)
_CLUTRR_AUDIT_KINSHIP_WORDS: tuple[str, ...] = (
    "granddaughter", "grandfather", "grandmother", "grandson",
    "daughter-in-law", "father-in-law", "mother-in-law", "son-in-law",
    "daughter", "brother", "husband", "sister", "father", "mother",
    "nephew", "niece", "uncle", "aunt", "wife", "son",
    "grandma", "grandpa", "granny", "nana", "mama", "papa",
    "mommy", "daddy", "mom", "dad", "bro", "sis",
    "sibling", "parent", "spouse", "child", "children",
)

_STEPGAME_AUDIT_SPATIAL_WORDS: tuple[str, ...] = (
    "upper-left", "upper-right", "lower-left", "lower-right",
    "northwest", "northeast", "southwest", "southeast",
    "diagonally", "horizontal", "vertical", "opposite", "parallel",
    "clockwise", "position", "direction", "directly", "slightly",
    "overlap", "overlapped", "beneath", "below", "above", "under",
    "upper", "lower", "north", "south", "east", "west",
    "left", "right", "top", "bottom", "over", "corner",
    "o'clock", "clock", "plane", "side", "up", "down",
)

_STEPGAME_LINE_RE = re.compile(r"^(\d+)\s+(.*)$")
_STEPGAME_Q_RE = re.compile(r"relation of the agent ([A-Z]) to the agent ([A-Z])")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ClutrrExample:
    story_id: str
    story: str  # raw text with `[` and `]` brackets stripped
    edges: tuple[tuple[int, int], ...]
    edge_types: tuple[str, ...]
    query_edge: tuple[int, int]
    query_names: tuple[str, str]
    target_text: str
    leaves: tuple[tuple[str, str, str], ...]
    k: int


@dataclass(frozen=True)
class StepGameExample:
    sentences: tuple[str, ...]
    query_a: str
    query_b: str
    answer: str
    k: int


def _extract_proof_leaves(proof_str: str) -> tuple[tuple[str, str, str], ...]:
    if not proof_str:
        return ()
    proof = ast.literal_eval(proof_str)
    lhs_set: set[tuple[str, str, str]] = set()
    rhs_all: list[tuple[str, str, str]] = []
    for step_dict in proof:
        for lhs, rhs_list in step_dict.items():
            lhs_t = (str(lhs[0]), str(lhs[1]), str(lhs[2]))
            lhs_set.add(lhs_t)
            for r in rhs_list:
                rhs_all.append((str(r[0]), str(r[1]), str(r[2])))
    seen: set[tuple[str, str, str]] = set()
    leaves: list[tuple[str, str, str]] = []
    for tri in rhs_all:
        if tri not in lhs_set and tri not in seen:
            seen.add(tri)
            leaves.append(tri)
    return tuple(leaves)


def load_clutrr_split(
    split: str,
    *,
    root: Path = CLUTRR_DIR,
    limit: int | None = None,
) -> tuple[list[ClutrrExample], str]:
    """Load official CLUTRR CSV split (`train`, `validation`, or `test`) and return (rows, sha256)."""
    path = root / f"{split}.csv"
    digest = sha256_file(path)
    rows: list[ClutrrExample] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, rec in enumerate(reader):
            if limit is not None and len(rows) >= limit:
                break
            clean_story = rec["story"].replace("[", "").replace("]", "")
            edges = tuple((int(u), int(v)) for u, v in ast.literal_eval(rec["story_edges"]))
            etypes = tuple(str(e) for e in ast.literal_eval(rec["edge_types"]))
            qe_raw = ast.literal_eval(rec["query_edge"])
            q_edge = (int(qe_raw[0]), int(qe_raw[1]))
            qn_raw = ast.literal_eval(rec["query"])
            q_names = (str(qn_raw[0]), str(qn_raw[1]))
            leaves = _extract_proof_leaves(rec.get("proof_state", ""))
            rows.append(
                ClutrrExample(
                    story_id=str(rec.get("id", idx)),
                    story=clean_story,
                    edges=edges,
                    edge_types=etypes,
                    query_edge=q_edge,
                    query_names=q_names,
                    target_text=str(rec["target_text"]).strip(),
                    leaves=leaves,
                    k=len(edges),
                )
            )
    return rows, digest


def load_stepgame_file(
    split_dir: str,
    k: int,
    part: str,
    *,
    root: Path = STEPGAME_DIR,
    limit: int | None = None,
) -> tuple[list[StepGameExample], str]:
    """Load rectified StepGame split (`correct_clean` or `correct_noise`, k=1..10, `train`/`valid`/`test`)."""
    path = root / split_dir / f"qa{k}_{part}.txt"
    digest = sha256_file(path)
    examples: list[StepGameExample] = []
    cur: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            m = _STEPGAME_LINE_RE.match(line)
            if not m:
                continue
            line_idx = int(m.group(1))
            body = m.group(2)
            if line_idx == 1 and cur:
                cur = []
            if "\t" in body:
                q_str, ans_str, _ = body.split("\t", 2)
                mq = _STEPGAME_Q_RE.search(q_str)
                if mq:
                    examples.append(
                        StepGameExample(
                            sentences=tuple(cur),
                            query_a=mq.group(1),
                            query_b=mq.group(2),
                            answer=ans_str.strip(),
                            k=k,
                        )
                    )
                cur = []
                if limit is not None and len(examples) >= limit:
                    break
            else:
                cur.append(body)
    return examples, digest


def make_bijective_word_map(words: Sequence[str], rng: np.random.Generator) -> dict[str, str]:
    """Deterministically map domain words bijectively to unseen nonce words."""
    pool = list(NONCE_POOL)
    rng.shuffle(pool)
    if len(words) > len(pool):
        # Extend deterministically with numbered pronounceable nonces if needed
        for i in range(len(words) - len(pool)):
            pool.append(f"zorp{i}ex")
    return {w: pool[i] for i, w in enumerate(words)}


def _build_word_sub_regex(word_map: dict[str, str]) -> tuple[re.Pattern[str], dict[str, str]]:
    # Sort longest first so hyphenated compounds (`daughter-in-law`) match before substrings (`daughter`)
    keys = sorted(word_map.keys(), key=len, reverse=True)
    # Match optional plural -s as well for kinship/spatial nouns
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in keys) + r")(s?)\b",
        flags=re.IGNORECASE,
    )
    lower_map = {k.lower(): v for k, v in word_map.items()}
    return pattern, lower_map


def _rewrite_text_nonce(text: str, pattern: re.Pattern[str], lower_map: dict[str, str]) -> str:
    def _repl(m: re.Match[str]) -> str:
        stem = m.group(1)
        plural = m.group(2)
        nonce = lower_map[stem.lower()]
        if stem[0].isupper():
            nonce = nonce.capitalize()
        return nonce + plural

    return pattern.sub(_repl, text)


def apply_clutrr_nonce_transform(
    examples: Sequence[ClutrrExample],
    rng: np.random.Generator,
    *,
    rel_map: dict[str, str] | None = None,
    word_map: dict[str, str] | None = None,
) -> tuple[list[ClutrrExample], dict[str, str], dict[str, str]]:
    """Bijectively replace kinship words in stories AND target/edge relation labels with unseen nonces."""
    all_rels = sorted(
        {ex.target_text for ex in examples}
        | {e for ex in examples for e in ex.edge_types}
        | {tri[1] for ex in examples for tri in ex.leaves}
    )
    if rel_map is None:
        r_nonces = make_bijective_word_map(all_rels, rng)
        rel_map = {r: f"rel_{v}" for r, v in r_nonces.items()}
    if word_map is None:
        word_map = make_bijective_word_map(_CLUTRR_AUDIT_KINSHIP_WORDS, rng)
    pattern, lower_map = _build_word_sub_regex(word_map)

    out: list[ClutrrExample] = []
    for ex in examples:
        out.append(
            ClutrrExample(
                story_id=ex.story_id,
                story=_rewrite_text_nonce(ex.story, pattern, lower_map),
                edges=ex.edges,
                edge_types=tuple(rel_map.get(e, e) for e in ex.edge_types),
                query_edge=ex.query_edge,
                query_names=ex.query_names,
                target_text=rel_map.get(ex.target_text, ex.target_text),
                leaves=tuple((u, rel_map.get(r, r), v) for u, r, v in ex.leaves),
                k=ex.k,
            )
        )
    return out, rel_map, word_map


def apply_stepgame_nonce_transform(
    examples: Sequence[StepGameExample],
    rng: np.random.Generator,
    *,
    rel_map: dict[str, str] | None = None,
    word_map: dict[str, str] | None = None,
) -> tuple[list[StepGameExample], dict[str, str], dict[str, str]]:
    """Bijectively replace spatial direction words in sentences AND answer labels with unseen nonces."""
    all_rels = sorted({ex.answer for ex in examples})
    if rel_map is None:
        r_nonces = make_bijective_word_map(all_rels, rng)
        rel_map = {r: f"sp_{v}" for r, v in r_nonces.items()}
    if word_map is None:
        word_map = make_bijective_word_map(_STEPGAME_AUDIT_SPATIAL_WORDS, rng)
    pattern, lower_map = _build_word_sub_regex(word_map)

    out: list[StepGameExample] = []
    for ex in examples:
        out.append(
            StepGameExample(
                sentences=tuple(_rewrite_text_nonce(s, pattern, lower_map) for s in ex.sentences),
                query_a=ex.query_a,
                query_b=ex.query_b,
                answer=rel_map.get(ex.answer, ex.answer),
                k=ex.k,
            )
        )
    return out, rel_map, word_map
