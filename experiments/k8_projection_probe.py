"""Pre-freeze ReadingSense v1 + Numeric ParseSlate adapter projection check.

Emits actual padded `NumericParseSlate` arrays (`K_ALT=2, M_MAX=8, F_MAX=8, E_MAX=8`),
validates padding/ID invariants, and scores discourse-topology coverage and
argument/lexical coverage separately against independent pre-declared gold specs.

Deterministic scientific output is written to `pre-freeze-projection-probe.json`
(zero elapsed seconds, byte-for-byte reproducible); nondeterministic timing is
written separately to `pre-freeze-projection-probe-runtime.json`.
Always run via `experiments/k8_cost_ledger.py`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from experiments import k8_numeric_parseslate as NPS
from experiments import ud_reading_frozen as UDR

ROOT = Path(__file__).resolve().parents[1]
SCIENTIFIC_OUT = ROOT / "runs/phase_k8/pre-freeze-projection-probe.json"
RUNTIME_OUT = ROOT / "runs/phase_k8/pre-freeze-projection-probe-runtime.json"

KNOWN_LEMMAS: tuple[str, ...] = (
    "advance",
    "move",
    "rotate",
    "turn",
    "pick",
    "grab",
    "put",
    "drop",
    "step",
    "key",
    "ball",
    "box",
    "corner",
    "light",
    "heavy",
    "one",
    "two",
    "three",
    "then",
    "after",
    "and",
    "in",
    "with",
    "next_to",
    "you",
    "it",
)


def _decode_tree_topology(nps: NPS.NumericParseSlate, k: int, lt: NPS.LemmaTable) -> Any:
    """Decode emitted binary discourse tree in slot `k` into nested tuple of rel/leaf markers."""
    if nps.alt_valid[k] == 0:
        return None
    edges = {
        int(r[0]): (int(r[1]), int(r[2]), lt.decode(int(r[3])))
        for r in nps.discourse_edges[k]
        if int(r[0]) != 0
    }
    frames = {int(r[0]): lt.decode(int(r[1])) for r in nps.frames[k] if int(r[0]) != 0}

    def build(nid: int) -> Any:
        if nid in frames:
            return "LEAF"
        lc, rc, rel = edges[nid]
        return [rel, build(lc), build(rc)]

    return build(int(nps.root_node_id[k]))


def _decode_frame_lexicals(nps: NPS.NumericParseSlate, k: int, lt: NPS.LemmaTable) -> list[dict[str, Any]]:
    """Decode emitted frames + linked mentions in slot `k` for independent gold lexical comparison."""
    if nps.alt_valid[k] == 0:
        return []
    mentions = {
        int(r[0]): {
            "head": lt.decode(int(r[1])),
            "mod": lt.decode(int(r[2])),
            "num": lt.decode(int(r[3])),
            "is_unseen_head": lt.is_unseen(int(r[1])),
        }
        for r in nps.mentions[k]
        if int(r[0]) != 0
    }
    out = []
    for r in nps.frames[k]:
        if int(r[0]) == 0:
            continue
        out.append(
            {
                "frame_id": int(r[0]),
                "pred": lt.decode(int(r[1])),
                "arg0": mentions.get(int(r[2])),
                "arg1": mentions.get(int(r[3])),
                "prep": lt.decode(int(r[4])),
                "prep_arg": mentions.get(int(r[5])),
                "polarity": int(r[6]),
            }
        )
    return out


# Independent pre-declared gold expectations (never derived from reader output)
PROBE_SUITE: tuple[dict[str, Any], ...] = (
    {
        "id": "1_single_clause",
        "category": "single_clause_unambiguous",
        "text": "advance one step",
        "gold_status": NPS.STATUS_OK,
        "gold_topologies": ["LEAF"],
        "gold_pred_sequence": ["advance"],
        "gold_requires_arg1_num": "one",
    },
    {
        "id": "2_two_clause_and_then",
        "category": "two_clause_then_unambiguous",
        "text": "advance one step and then rotate left",
        "gold_status": NPS.STATUS_OK,
        "gold_topologies": [["then", "LEAF", "LEAF"]],
        "gold_pred_sequence": ["advance", "rotate"],
        "gold_requires_arg1_num": "one",
    },
    {
        "id": "3_two_clause_after",
        "category": "two_clause_after_unambiguous",
        "text": "rotate left after you advance two steps",
        "gold_status": NPS.STATUS_OK,
        "gold_topologies": [["after", "LEAF", "LEAF"]],
        "gold_pred_sequence": ["rotate", "advance"],
        "gold_requires_arg1_num": "two",
    },
    {
        "id": "4a_mixed_ambig_surface",
        "category": "mixed_connective_ambiguous_surface",
        "text": "rotate left and then rotate right after you advance one step",
        "gold_status": NPS.STATUS_OK,
        # Genuinely ambiguous English surface: either right-nested or left-nested is acceptable
        "gold_topologies": [
            ["then", "LEAF", ["after", "LEAF", "LEAF"]],
            ["after", ["then", "LEAF", "LEAF"], "LEAF"],
        ],
        "gold_pred_sequence": ["rotate", "rotate", "advance"],
        "gold_requires_arg1_num": "one",
    },
    {
        "id": "4b_mixed_left_unambiguous",
        "category": "mixed_connective_unambiguous_left",
        "text": "after you advance one step, rotate left and then rotate right",
        "gold_status": NPS.STATUS_OK,
        "gold_topologies": [["after", ["then", "LEAF", "LEAF"], "LEAF"]],
        "gold_pred_sequence": ["advance", "rotate", "rotate"],
        "gold_requires_arg1_num": "one",
    },
    {
        "id": "5_pp_attachment_ambig",
        "category": "ambiguous_pp_attachment",
        "text": "grab the light key in the corner with the ball",
        "gold_status": NPS.STATUS_OK_AMBIGUOUS,
        "gold_topologies": ["LEAF"],
        "gold_pred_sequence": ["grab"],
        "gold_requires_prep_set": ["with", "in"],
    },
    {
        "id": "6_shared_arg_unsupported",
        "category": "unsupported_reentrant_pronoun",
        "text": "pick the light key and drop it in the box",
        "gold_status": NPS.STATUS_UNSUPPORTED_CONSTRUCTION,
        "gold_topologies": [],
        "gold_pred_sequence": [],
    },
    {
        "id": "7_nonce_clause",
        "category": "nonce_words",
        "text": "put three dax in the blicket after you grab the wug",
        "gold_status": NPS.STATUS_OK_AMBIGUOUS,
        "gold_topologies": [["after", "LEAF", "LEAF"]],
        "gold_pred_sequence": ["put", "grab"],
        "gold_requires_unseen_heads": ["dax", "blicket", "wug"],
    },
    {
        "id": "8_bare_then_disconnected",
        "category": "known_reader_coverage_miss",
        "text": "move forward once then turn left once",
        "gold_status": NPS.STATUS_OK,
        "gold_topologies": [["then", "LEAF", "LEAF"]],
        "gold_pred_sequence": ["move", "turn"],
    },
)


def _score_item(
    item: dict[str, Any],
    nps: NPS.NumericParseSlate,
    lt: NPS.LemmaTable,
) -> dict[str, Any]:
    gold_status = int(item["gold_status"])
    status_match = nps.projection_status == gold_status

    # Expected rejection item (e.g., Item 6 unsupported construction)
    if gold_status in (
        NPS.STATUS_UNSUPPORTED_GRAPH,
        NPS.STATUS_UNSUPPORTED_CONSTRUCTION,
        NPS.STATUS_EMPTY_PARSE,
    ):
        return {
            "status_match": status_match,
            "topology_alt0_match": None,
            "topology_any_alt_match": None,
            "listed_lexical_probes_alt0_pass": None,
            "listed_lexical_probes_any_alt_pass": None,
            "pp_alt_candidate_covered": None,
            "expected_rejection_pass": status_match,
        }

    topos = [_decode_tree_topology(nps, k, lt) for k in range(NPS.K_ALT) if nps.alt_valid[k] == 1]
    lexes = [_decode_frame_lexicals(nps, k, lt) for k in range(NPS.K_ALT) if nps.alt_valid[k] == 1]

    topo_ok = [t in item["gold_topologies"] for t in topos]

    def lex_ok_for(frames_dec: list[dict[str, Any]]) -> bool:
        preds = [f["pred"] for f in frames_dec]
        if preds != item["gold_pred_sequence"]:
            return False
        req_num = item.get("gold_requires_arg1_num")
        if req_num is not None:
            has_num = any(
                (f["arg1"] is not None and f["arg1"]["num"] == req_num) for f in frames_dec
            )
            if not has_num:
                return False
        req_unseen = item.get("gold_requires_unseen_heads")
        if req_unseen is not None:
            seen_unseen = set()
            for f in frames_dec:
                for slot in ("arg0", "arg1", "prep_arg"):
                    m = f[slot]
                    if m is not None and m["is_unseen_head"]:
                        seen_unseen.add(m["head"])
            if not set(req_unseen).issubset(seen_unseen):
                return False
        return True

    lex_ok = [lex_ok_for(lx) for lx in lexes]
    # PP-attachment candidate coverage requires a valid alt 1 representing the alternate attachment
    if "gold_requires_prep_set" in item:
        pp_cov: bool | None = (
            len(lexes) >= 2
            and set(item["gold_requires_prep_set"]).issubset({lx[0]["prep"] for lx in lexes if lx})
        )
    else:
        pp_cov = None

    return {
        "status_match": status_match,
        "topology_alt0_match": bool(topo_ok[0]) if topo_ok else False,
        "topology_any_alt_match": any(topo_ok),
        "listed_lexical_probes_alt0_pass": bool(lex_ok[0]) if lex_ok else False,
        "listed_lexical_probes_any_alt_pass": any(lex_ok),
        "pp_alt_candidate_covered": pp_cov,
        "expected_rejection_pass": None,
    }


def main() -> None:
    reader = UDR.load(device="cpu", verify=True)
    slates = reader.parse_batch([item["text"] for item in PROBE_SUITE])
    lt = NPS.LemmaTable(KNOWN_LEMMAS)

    results = []
    supported_count = 0
    topo_alt0_pass = 0
    topo_any_pass = 0
    lex_alt0_pass = 0
    lex_any_pass = 0
    reject_total = 0
    reject_pass = 0
    validation_pass = 0

    for item, slate in zip(PROBE_SUITE, slates):
        nps, diag = NPS.project_parseslate_to_numeric(slate, lt)
        val_errors = NPS.validate_numeric_parseslate(nps)
        val_ok = len(val_errors) == 0
        validation_pass += int(val_ok)

        scores = _score_item(item, nps, lt)
        if scores["expected_rejection_pass"] is not None:
            reject_total += 1
            reject_pass += int(scores["expected_rejection_pass"])
        else:
            supported_count += 1
            topo_alt0_pass += int(bool(scores["topology_alt0_match"]))
            topo_any_pass += int(bool(scores["topology_any_alt_match"]))
            lex_alt0_pass += int(bool(scores["listed_lexical_probes_alt0_pass"]))
            lex_any_pass += int(bool(scores["listed_lexical_probes_any_alt_pass"]))

        rec = {
            "id": item["id"],
            "category": item["category"],
            "text": item["text"],
            "reader_output": {
                "mentions": [dataclasses.asdict(m) for m in slate.mentions],
                "frames": [dataclasses.asdict(f) for f in slate.frames],
                "discourse_edges": [dataclasses.asdict(e) for e in slate.discourse_edges],
                "uncertainty": dataclasses.asdict(slate.uncertainty),
            },
            "numeric_parseslate": {
                "projection_status": nps.projection_status,
                "projection_status_name": NPS.STATUS_NAMES[nps.projection_status],
                "alt_valid": nps.alt_valid.tolist(),
                "root_node_id": nps.root_node_id.tolist(),
                "tag_margin": round(nps.tag_margin, 6),
                "mentions": nps.mentions.tolist(),
                "frames": nps.frames.tolist(),
                "discourse_edges": nps.discourse_edges.tolist(),
                "adapter_diag": diag,
                "validation_passed": val_ok,
                "validation_errors": val_errors,
            },
            "decoded_alt0_topology": _decode_tree_topology(nps, 0, lt),
            "decoded_alt0_frames": _decode_frame_lexicals(nps, 0, lt),
            "decoded_alt1_frames": _decode_frame_lexicals(nps, 1, lt) if nps.alt_valid[1] == 1 else None,
            "gold_scores": scores,
        }
        results.append(rec)
        print(
            f"{item['id']:28s} | status={NPS.STATUS_NAMES[nps.projection_status]:24s} "
            f"| val={val_ok} | topo0={scores['topology_alt0_match']} "
            f"| lex_probe0={scores['listed_lexical_probes_alt0_pass']} "
            f"| pp_alt={scores['pp_alt_candidate_covered']} "
            f"| rej={scores['expected_rejection_pass']} | unrep_alts={diag['n_unrepresented_alts']}"
        )

    reader_meta = reader.cost()
    # Deterministic scientific payload (zero wall-clock / elapsed seconds)
    scientific_payload = {
        "reader_static": {
            "parameters": reader_meta["parameters"],
            "disk_bytes": reader_meta["disk_bytes"],
            "manifest_sha256": reader_meta["manifest_sha256"],
            "wheel_sha256": reader_meta["wheel_sha256"],
            "vectors_shape": reader_meta["vectors_shape"],
            "active_pipes": reader_meta["active_pipes"],
            "inputs": reader_meta["inputs"],
        },
        "perimeter_shapes": {
            "K_ALT": NPS.K_ALT,
            "M_MAX": NPS.M_MAX,
            "F_MAX": NPS.F_MAX,
            "E_MAX": NPS.E_MAX,
        },
        "lemma_table": {
            "v_known": lt.v_known,
            "entries": lt.snapshot(),
        },
        "summary": {
            "total_items": len(PROBE_SUITE),
            "validation_passed": validation_pass,
            "supported_items": supported_count,
            "topology_alt0_exact": topo_alt0_pass,
            "topology_any_alt_covered": topo_any_pass,
            "listed_lexical_probes_alt0_pass": lex_alt0_pass,
            "listed_lexical_probes_any_alt_pass": lex_any_pass,
            "expected_rejection_items": reject_total,
            "expected_rejection_passed": reject_pass,
        },
        "items": results,
    }
    runtime_payload = {
        "inputs": reader_meta["inputs"],
        "seconds": reader_meta["seconds"],
        "seconds_per_input": reader_meta["seconds_per_input"],
    }

    SCIENTIFIC_OUT.parent.mkdir(parents=True, exist_ok=True)
    SCIENTIFIC_OUT.write_text(json.dumps(scientific_payload, indent=2, sort_keys=True) + "\n")
    RUNTIME_OUT.write_text(json.dumps(runtime_payload, indent=2, sort_keys=True) + "\n")
    print(f"Summary: {scientific_payload['summary']}")
    print(f"Wrote {SCIENTIFIC_OUT.relative_to(ROOT)} and {RUNTIME_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
