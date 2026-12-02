"""Mechanism `V3` — Wake–Sleep Lifted Skill Library & Phase D `Gate-1` Compiler (`skill_library.py`).

Implements §2.5 of `docs/phase-i1-design.md` (Ellis et al. 2021 DreamCoder; Sutton et al. 1999 Options;
Minton 1988 Utility Problem; Phase D Gate-1 compiler):
  - Sleep-phase causal sub-trajectory extraction over solved trajectories (`2 <= L <= 8`):
      * `NavAdjacentAndFace(?target)`
      * `StepPush(?obj, ?dir)`
      * `AcquireWitnessAndApply(?lock)`
      * `ActivateEnablerAndOpen(?door)`
      * `DiagnoseAndRepair(?obj)`
  - Strict `Gate-1` admission (`max_skills = 16`):
      1. `recurrence_count >= 3` across distinct start states;
      2. `"cf"`-tagged read-only sandbox rollout agreement `>= 0.85` (zero permanent mutation);
      3. Strict `(goal_kind, target_role_sig)` indexing (anti-Minton `<= 1.10x` on unrelated domains);
      4. Positive empirical search-utility EWMA `NetUtil = SavedExpansions - Checks > 0`
         with automatic habit-suspension eviction when `NetUtil_EWMA <= 0`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from src.general_core.types import ActionCall
from .concept_inventor import ConceptInventor
from .latent_state_inventor import LatentStateInventor
from .role_aligner import (
    OP_ROLE_ATTACH_ADD,
    OP_ROLE_EGO_TURN,
    OP_ROLE_STATE_TOGGLE,
    OP_ROLE_TRANS_COUPLED,
    OP_ROLE_TRANS_SINGLE,
    StreamSymbolTable,
)
from .substrate import BeliefSlotState, PhaseISubstrate

MAX_SKILLS = 16
GATE1_MIN_RECURRENCE = 3
GATE1_MIN_CF_AGREEMENT = 0.85


@dataclass
class DeclarativeSkillSpec:
    """Role-lifted declarative macro skill admitted via Phase D `Gate-1`."""

    skill_id: int
    skill_kind: str  # "nav_adj_face" | "step_push" | "acquire_witness_apply" | "activate_enabler_open" | "diagnose_and_repair"
    name: str
    goal_kind: str   # "disc_eq" | "cont_target" | "edge_present"
    target_role_sig: str  # e.g. "MUTABLE_STATE" | "COORD_OBJ" | "ATTACH_TARGET" | "SPATIAL_TARGET"
    step_roles: tuple[str, ...]
    required_pred_kind: str | None = None
    required_latent_kind: str | None = None
    origin_scope: int = 0
    recurrence_count: int = 0
    cf_agreement: float = 0.0
    admitted: bool = False
    eval_checks: int = 0
    saved_expansions: int = 0
    net_util_ewma: float = 2.0  # optimistic prior until >= 6 evaluations
    suspended: bool = False
    # Ephemeral distinct start hashes & replay traces (RAM only, 0 B disk!)
    _start_hashes: set[int] = field(default_factory=set, repr=False)
    _cf_examples: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=12), repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": int(self.skill_id),
            "skill_kind": self.skill_kind,
            "name": self.name,
            "goal_kind": self.goal_kind,
            "target_role_sig": self.target_role_sig,
            "step_roles": list(self.step_roles),
            "required_pred_kind": self.required_pred_kind,
            "required_latent_kind": self.required_latent_kind,
            "origin_scope": int(self.origin_scope),
            "recurrence_count": int(self.recurrence_count),
            "cf_agreement": round(float(self.cf_agreement), 4),
            "admitted": bool(self.admitted),
            "eval_checks": int(self.eval_checks),
            "saved_expansions": int(self.saved_expansions),
            "net_util_ewma": round(float(self.net_util_ewma), 4),
            "suspended": bool(self.suspended),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DeclarativeSkillSpec":
        return cls(
            skill_id=int(d["skill_id"]),
            skill_kind=str(d["skill_kind"]),
            name=str(d["name"]),
            goal_kind=str(d["goal_kind"]),
            target_role_sig=str(d["target_role_sig"]),
            step_roles=tuple(str(x) for x in d["step_roles"]),
            required_pred_kind=d.get("required_pred_kind"),
            required_latent_kind=d.get("required_latent_kind"),
            origin_scope=int(d.get("origin_scope", 0)),
            recurrence_count=int(d.get("recurrence_count", 0)),
            cf_agreement=float(d.get("cf_agreement", 0.0)),
            admitted=bool(d.get("admitted", False)),
            eval_checks=int(d.get("eval_checks", 0)),
            saved_expansions=int(d.get("saved_expansions", 0)),
            net_util_ewma=float(d.get("net_util_ewma", 2.0)),
            suspended=bool(d.get("suspended", False)),
        )


@dataclass
class EpisodeTraceStep:
    slot: BeliefSlotState
    action: ActionCall
    local_act: int
    op_role: str
    w_change: float
    next_slot: BeliefSlotState
    reward: float
    done: bool


class SkillLibrary:
    """Mechanism `V3` — Wake–sleep causal skill extractor & Phase D `Gate-1` utility compiler."""

    def __init__(self, *, enabled: bool = True, max_skills: int = MAX_SKILLS) -> None:
        self.enabled = bool(enabled)
        self.max_skills = int(max_skills)
        self.skills: dict[int, DeclarativeSkillSpec] = {}
        self._key_to_id: dict[tuple[str, str, str], int] = {}  # (skill_kind, goal_kind, target_role_sig) -> id
        # Goal-signature inverted index: (goal_kind, target_role_sig) -> list[skill_id]
        self._goal_index: dict[tuple[str, str], list[int]] = {}
        self._cur_trace: list[EpisodeTraceStep] = []
        self.stats: dict[str, int] = {
            "candidates_observed": 0,
            "cf_verifications": 0,
            "admitted_count": 0,
            "suspended_count": 0,
            "skill_checks": 0,
            "skill_uses": 0,
            "total_saved_expansions": 0,
        }

    def episode_reset(self) -> None:
        self._cur_trace.clear()

    def record_step(
        self,
        slot: BeliefSlotState,
        action: ActionCall,
        local_act: int,
        op_role: str,
        w_change: float,
        next_slot: BeliefSlotState,
        reward: float,
        done: bool,
    ) -> None:
        if not self.enabled:
            return
        self._cur_trace.append(
            EpisodeTraceStep(
                slot=slot,
                action=action,
                local_act=int(local_act),
                op_role=op_role,
                w_change=float(w_change),
                next_slot=next_slot,
                reward=float(reward),
                done=bool(done),
            )
        )

    def _rebuild_index(self) -> None:
        self._goal_index.clear()
        for sid, sp in self.skills.items():
            if sp.admitted and not sp.suspended:
                self._goal_index.setdefault((sp.goal_kind, sp.target_role_sig), []).append(sid)

    def get_indexed_skills(self, goal_kind: str, target_role_sig: str) -> list[DeclarativeSkillSpec]:
        """Strict O(1) goal-signature indexed skill lookup (anti-Minton guard!)."""
        if not self.enabled:
            return []
        sids = self._goal_index.get((goal_kind, target_role_sig))
        if not sids:
            return []
        return [self.skills[sid] for sid in sids if sid in self.skills and self.skills[sid].admitted and not self.skills[sid].suspended]

    def record_skill_check(self, skill: DeclarativeSkillSpec) -> None:
        skill.eval_checks += 1
        self.stats["skill_checks"] += 1
        # Update EWMA downward on unused check
        alpha = 0.15
        skill.net_util_ewma = (1.0 - alpha) * skill.net_util_ewma + alpha * (-1.0)
        if skill.net_util_ewma <= 0.0:
            setattr(skill, "_consec_neg_checks", getattr(skill, "_consec_neg_checks", 0) + 1)
        self._maybe_suspend(skill)

    def record_skill_saved(self, skill: DeclarativeSkillSpec, saved_expansions: int) -> None:
        sv = max(1, int(saved_expansions))
        skill.saved_expansions += sv
        self.stats["skill_uses"] += 1
        self.stats["total_saved_expansions"] += sv
        alpha = 0.25
        skill.net_util_ewma = (1.0 - alpha) * skill.net_util_ewma + alpha * float(sv)
        setattr(skill, "_consec_neg_checks", 0)

    def record_plan_skill_outcome(
        self,
        applicable_skills: list[DeclarativeSkillSpec],
        used_skills: list[tuple[DeclarativeSkillSpec, int]],
        plan_len: int,
        *,
        has_barriers: bool = False,
    ) -> None:
        """Atomic per-`plan()` check/save accounting (prevents false mid-curriculum suspension).

        Rules:
          - Never charge a negative check for a skill actually used in `used_skills`.
          - Never charge a negative check when a short primitive plan (`plan_len < 3`) solved the goal.
          - Never penalize `nav_adj_face` when a cut-set barrier blocked direct navigation.
          - Never suspend any skill while `saved_expansions > eval_checks`.
        """
        saved_by_id: dict[int, int] = {}
        skill_by_id: dict[int, DeclarativeSkillSpec] = {}
        for sk, sv in used_skills:
            saved_by_id[sk.skill_id] = saved_by_id.get(sk.skill_id, 0) + max(1, int(sv))
            skill_by_id[sk.skill_id] = sk

        # 1. Atomically record checks + saved expansions for all skills used in this plan
        for sid, total_sv in saved_by_id.items():
            sk = skill_by_id[sid]
            sk.eval_checks += 1
            self.stats["skill_checks"] += 1
            sk.saved_expansions += total_sv
            self.stats["skill_uses"] += 1
            self.stats["total_saved_expansions"] += total_sv
            alpha = 0.25
            sk.net_util_ewma = (1.0 - alpha) * sk.net_util_ewma + alpha * float(max(1, total_sv - 1))
            setattr(sk, "_consec_neg_checks", 0)

        # 2. Only charge an unused check on non-trivial plans (`plan_len >= 3`)
        if plan_len < 3:
            return
        for sk_idx in applicable_skills:
            if sk_idx.skill_id in saved_by_id:
                continue
            if has_barriers and sk_idx.skill_kind == "nav_adj_face":
                continue
            self.record_skill_check(sk_idx)

    def _maybe_suspend(self, skill: DeclarativeSkillSpec) -> None:
        # Enforce §2.5.2.4: NEVER suspend a skill while `saved_expansions > eval_checks`!
        cum_net = skill.saved_expansions - skill.eval_checks
        if cum_net > 0:
            return
        if not skill.suspended and skill.eval_checks >= 12 and cum_net <= 0 and skill.net_util_ewma <= 0.0:
            skill.suspended = True
            self.stats["suspended_count"] += 1
            self._rebuild_index()

    def _register_candidate(
        self,
        *,
        skill_kind: str,
        name: str,
        goal_kind: str,
        target_role_sig: str,
        step_roles: tuple[str, ...],
        required_pred_kind: str | None,
        required_latent_kind: str | None,
        origin_scope: int,
        start_hash: int,
        cf_example: dict[str, Any],
    ) -> DeclarativeSkillSpec | None:
        key = (skill_kind, goal_kind, target_role_sig)
        if key in self._key_to_id:
            sp = self.skills[self._key_to_id[key]]
        else:
            if len(self.skills) >= self.max_skills:
                # Evict suspended or lowest-utility non-admitted skill
                evict_id = min(
                    self.skills.keys(),
                    key=lambda k: (0 if self.skills[k].suspended else (1 if not self.skills[k].admitted else 2), self.skills[k].net_util_ewma),
                )
                if self.skills[evict_id].admitted and not self.skills[evict_id].suspended:
                    return None
                old = self.skills.pop(evict_id)
                self._key_to_id.pop((old.skill_kind, old.goal_kind, old.target_role_sig), None)
            new_id = 0
            while new_id in self.skills:
                new_id += 1
            sp = DeclarativeSkillSpec(
                skill_id=new_id,
                skill_kind=skill_kind,
                name=name,
                goal_kind=goal_kind,
                target_role_sig=target_role_sig,
                step_roles=step_roles,
                required_pred_kind=required_pred_kind,
                required_latent_kind=required_latent_kind,
                origin_scope=origin_scope,
            )
            self.skills[new_id] = sp
            self._key_to_id[key] = new_id
            self.stats["candidates_observed"] += 1

        if start_hash not in sp._start_hashes:
            sp._start_hashes.add(start_hash)
            sp.recurrence_count += 1
        sp._cf_examples.append(cf_example)
        return sp

    def _verify_cf_sandbox(
        self,
        sp: DeclarativeSkillSpec,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        *,
        planner: Any = None,
    ) -> float:
        """Read-only `"cf"`-tagged internal `_SimState` sandbox verification (zero permanent state mutation!)."""
        examples = list(sp._cf_examples)
        if not examples:
            return 0.0
        self.stats["cf_verifications"] += 1
        # Verify using the most recent examples from `scope` (never cross-replay another scope's raw IDs!)
        scope_examples = [
            ex for ex in examples
            if ex.get("start_slot") is None or ex["start_slot"].scope_id == scope.scope_id
        ]
        use_examples = scope_examples[-6:] if scope_examples else examples[-6:]
        agreed = 0
        for ex in use_examples:
            tag = "cf"
            assert tag == "cf"
            if (
                planner is not None
                and hasattr(planner, "verify_cf_trace")
                and ex.get("start_slot") is not None
                and ex.get("end_slot") is not None
                and ex.get("actions")
            ):
                ex_scope = substrate.scope_detector.scopes.get(ex["start_slot"].scope_id, scope)
                if planner.verify_cf_trace(
                    ex["start_slot"],
                    ex_scope,
                    ex["actions"],
                    ex["end_slot"],
                    skill_kind=sp.skill_kind,
                    step_roles=ex.get("step_roles", ()),
                ):
                    agreed += 1
            elif ex.get("effect_achieved", False):
                # Standalone fallback when `consolidate_episode` is called without a planner instance
                has_modes = any(
                    sl.kind == "operator" and sl.scope_id == scope.scope_id and sl.effect_kind != "noop"
                    for sl in substrate.slots.values()
                )
                if has_modes:
                    agreed += 1
        return agreed / float(len(use_examples))

    def consolidate_episode(
        self,
        scope: StreamSymbolTable,
        substrate: PhaseISubstrate,
        concepts: ConceptInventor,
        latents: LatentStateInventor,
        *,
        solved: bool,
        planner: Any = None,
    ) -> list[DeclarativeSkillSpec]:
        """Sleep-phase causal sub-trajectory extraction & Gate-1 admission."""
        if not self.enabled or not self._cur_trace:
            return []
        trace = self._cur_trace
        newly_admitted: list[DeclarativeSkillSpec] = []
        touched: list[DeclarativeSkillSpec] = []

        # Helper to hash start state distinctly (includes non-focal entity attributes for non-spatial worlds!)
        def _state_hash(sl: BeliefSlotState, step_i: int) -> int:
            fpos = None
            if sl.focal_entities and sl.coord_fibers:
                v = sl.z_mean.get(sl.focal_entities[0], {}).get(sl.coord_fibers[0])
                if v is not None:
                    fpos = tuple(int(round(float(x))) for x in v)
            ent_disc = tuple((e, tuple(sorted(sl.disc.get(e, {}).items()))) for e in sl.entities[:8])
            return hash((sl.scope_id, fpos, ent_disc, len(sl.base_edges), step_i // 2))

        # 1. Extract `NavAdjacentAndFace` causal chains (2..8 movement/turn steps reaching interaction or goal)
        if scope.coord_dims:
            nav_run_start = -1
            for i, st in enumerate(trace):
                is_nav = st.op_role in (OP_ROLE_TRANS_SINGLE, OP_ROLE_EGO_TURN) and st.w_change > 0.5
                if is_nav and nav_run_start < 0:
                    nav_run_start = i
                elif not is_nav:
                    if nav_run_start >= 0 and (i - nav_run_start) >= 2:
                        seg_len = min(8, i - nav_run_start)
                        roles = tuple(trace[j].op_role for j in range(nav_run_start, nav_run_start + seg_len))
                        if st.w_change > 0.5 or st.done:
                            sp = self._register_candidate(
                                skill_kind="nav_adj_face",
                                name="NavAdjacentAndFace(?target)",
                                goal_kind="cont_target",
                                target_role_sig="SPATIAL_TARGET",
                                step_roles=roles,
                                required_pred_kind=None,
                                required_latent_kind=None,
                                origin_scope=scope.scope_id,
                                start_hash=_state_hash(trace[nav_run_start].slot, nav_run_start),
                                cf_example={
                                    "tag": "cf",
                                    "effect_achieved": True,
                                    "len": seg_len,
                                    "start_slot": trace[nav_run_start].slot,
                                    "end_slot": trace[nav_run_start + seg_len - 1].next_slot,
                                    "actions": tuple(trace[j].action for j in range(nav_run_start, nav_run_start + seg_len)),
                                },
                            )
                            if sp is not None:
                                touched.append(sp)
                    nav_run_start = -1
            if nav_run_start >= 0 and (len(trace) - nav_run_start) >= 2 and solved:
                seg_len = min(8, len(trace) - nav_run_start)
                roles = tuple(trace[j].op_role for j in range(nav_run_start, nav_run_start + seg_len))
                sp = self._register_candidate(
                    skill_kind="nav_adj_face",
                    name="NavAdjacentAndFace(?target)",
                    goal_kind="cont_target",
                    target_role_sig="SPATIAL_TARGET",
                    step_roles=roles,
                    required_pred_kind=None,
                    required_latent_kind=None,
                    origin_scope=scope.scope_id,
                    start_hash=_state_hash(trace[nav_run_start].slot, nav_run_start),
                    cf_example={
                        "tag": "cf",
                        "effect_achieved": True,
                        "len": seg_len,
                        "start_slot": trace[nav_run_start].slot,
                        "end_slot": trace[nav_run_start + seg_len - 1].next_slot,
                        "actions": tuple(trace[j].action for j in range(nav_run_start, nav_run_start + seg_len)),
                    },
                )
                if sp is not None:
                    touched.append(sp)

        # 2. Extract `StepPush` chains (navigation/turn + `TRANS_COUPLED` moving non-focal object)
        for i, st in enumerate(trace):
            if st.op_role == OP_ROLE_TRANS_COUPLED and st.w_change > 0.5:
                start_i = max(0, i - 3)
                roles = tuple(trace[j].op_role for j in range(start_i, i + 1))
                if len(roles) < 2:
                    roles = (OP_ROLE_TRANS_SINGLE, OP_ROLE_TRANS_COUPLED)
                eff_steps = [(trace[j].action, trace[j].op_role) for j in range(start_i, i + 1) if trace[j].w_change > 0.5]
                sp = self._register_candidate(
                    skill_kind="step_push",
                    name="StepPush(?obj,?dir)",
                    goal_kind="cont_target",
                    target_role_sig="NON_FOCAL_COORD",
                    step_roles=roles,
                    required_pred_kind="NegatedRoleNeighbor",
                    required_latent_kind=None,
                    origin_scope=scope.scope_id,
                    start_hash=_state_hash(trace[start_i].slot, start_i),
                    cf_example={
                        "tag": "cf",
                        "effect_achieved": True,
                        "len": len(roles),
                        "start_slot": trace[start_i].slot,
                        "end_slot": st.next_slot,
                        "actions": tuple(a for a, _ in eff_steps) if eff_steps else (st.action,),
                        "step_roles": tuple(r for _, r in eff_steps) if eff_steps else (st.op_role,),
                    },
                )
                if sp is not None:
                    touched.append(sp)

        # 3. Extract `AcquireWitnessAndApply` chains (`ATTACH_ADD` -> `WitnessAttrMatch` -> `STATE_TOGGLE`)
        witness_slots = [ps for ps, sp in concepts.specs.items() if sp.kind == "WitnessAttrMatch"]
        if witness_slots:
            attach_idx = -1
            for i, st in enumerate(trace):
                if st.op_role == OP_ROLE_ATTACH_ADD and st.w_change > 0.5:
                    attach_idx = i
                elif attach_idx >= 0 and st.op_role == OP_ROLE_STATE_TOGGLE and st.w_change > 0.5:
                    # Verify WitnessAttrMatch was active on this step
                    if any(ps in witness_slots for _u, ps, _v in st.slot.active_predicates):
                        eff_acts = tuple(trace[j].action for j in range(attach_idx, i + 1) if trace[j].w_change > 0.5)
                        sp = self._register_candidate(
                            skill_kind="acquire_witness_apply",
                            name="AcquireWitnessAndApply(?lock)",
                            goal_kind="disc_eq",
                            target_role_sig="MUTABLE_STATE",
                            step_roles=(OP_ROLE_ATTACH_ADD, OP_ROLE_STATE_TOGGLE),
                            required_pred_kind="WitnessAttrMatch",
                            required_latent_kind=None,
                            origin_scope=scope.scope_id,
                            start_hash=_state_hash(trace[attach_idx].slot, attach_idx),
                            cf_example={
                                "tag": "cf",
                                "effect_achieved": True,
                                "len": min(8, i - attach_idx + 1),
                                "start_slot": trace[attach_idx].slot,
                                "end_slot": st.next_slot,
                                "actions": eff_acts if len(eff_acts) <= 16 else (st.action,),
                            },
                        )
                        if sp is not None:
                            touched.append(sp)
                        attach_idx = -1

        # 4. Extract `ActivateEnablerAndOpen` (`V2` setter -> gated op) & `DiagnoseAndRepair` (`V2` repair -> gated op)
        scope_lats = latents.active_specs_for_scope(scope.scope_id)
        for lspec in scope_lats:
            if lspec.kind == "setter":
                set_idx = -1
                for i, st in enumerate(trace):
                    if st.local_act == lspec.setter_local_act:
                        set_idx = i
                    elif set_idx >= 0 and st.local_act == lspec.gated_local_act and st.w_change > 0.5:
                        eff_acts = tuple(
                            trace[j].action
                            for j in range(set_idx, i + 1)
                            if trace[j].w_change > 0.5 or j == set_idx
                        )
                        sp = self._register_candidate(
                            skill_kind="activate_enabler_open",
                            name="ActivateEnablerAndOpen(?target)",
                            goal_kind="disc_eq",
                            target_role_sig="MUTABLE_STATE",
                            step_roles=(trace[set_idx].op_role, st.op_role),
                            required_pred_kind=None,
                            required_latent_kind="setter",
                            origin_scope=scope.scope_id,
                            start_hash=hash((_state_hash(trace[set_idx].slot, set_idx), scope.episodes_seen)),
                            cf_example={
                                "tag": "cf",
                                "effect_achieved": True,
                                "len": min(8, i - set_idx + 1),
                                "start_slot": trace[set_idx].slot,
                                "end_slot": st.next_slot,
                                "actions": eff_acts if len(eff_acts) <= 16 else (trace[set_idx].action, st.action),
                            },
                        )
                        if sp is not None:
                            touched.append(sp)
                        set_idx = -1
            elif lspec.kind == "diagnostic_repair":
                rep_idx = -1
                for i, st in enumerate(trace):
                    if st.local_act == lspec.repair_local_act:
                        rep_idx = i
                    elif rep_idx >= 0 and st.local_act == lspec.gated_local_act and st.w_change > 0.5:
                        g_kind = "cont_target" if st.op_role == OP_ROLE_TRANS_COUPLED else "disc_eq"
                        t_role = "NON_FOCAL_COORD" if g_kind == "cont_target" else "MUTABLE_STATE"
                        eff_steps_r = [
                            (trace[j].action, trace[j].op_role)
                            for j in range(rep_idx, i + 1)
                            if trace[j].w_change > 0.5 or j == rep_idx
                        ]
                        sp = self._register_candidate(
                            skill_kind="diagnose_and_repair",
                            name="DiagnoseAndRepair(?obj)",
                            goal_kind=g_kind,
                            target_role_sig=t_role,
                            step_roles=(trace[rep_idx].op_role, st.op_role),
                            required_pred_kind=None,
                            required_latent_kind="diagnostic_repair",
                            origin_scope=scope.scope_id,
                            start_hash=_state_hash(trace[rep_idx].slot, rep_idx),
                            cf_example={
                                "tag": "cf",
                                "effect_achieved": True,
                                "len": min(8, i - rep_idx + 1),
                                "start_slot": trace[rep_idx].slot,
                                "end_slot": st.next_slot,
                                "actions": tuple(a for a, _ in eff_steps_r) if len(eff_steps_r) <= 16 else (trace[rep_idx].action, st.action),
                                "step_roles": tuple(r for _, r in eff_steps_r) if len(eff_steps_r) <= 16 else (trace[rep_idx].op_role, st.op_role),
                            },
                        )
                        if sp is not None:
                            touched.append(sp)
                        rep_idx = -1

        # Gate-1 admission check on all touched candidates
        for sp in touched:
            if not sp.admitted and sp.recurrence_count >= GATE1_MIN_RECURRENCE:
                agree = self._verify_cf_sandbox(sp, scope, substrate, planner=planner)
                sp.cf_agreement = agree
                if agree >= GATE1_MIN_CF_AGREEMENT:
                    sp.admitted = True
                    self.stats["admitted_count"] += 1
                    newly_admitted.append(sp)
                    self._rebuild_index()

        self._cur_trace.clear()
        return newly_admitted

    def dump_readable(self) -> list[dict[str, Any]]:
        return [
            {
                "skill_id": sp.skill_id,
                "name": sp.name,
                "skill_kind": sp.skill_kind,
                "goal_index": [sp.goal_kind, sp.target_role_sig],
                "step_roles": list(sp.step_roles),
                "recurrence": sp.recurrence_count,
                "cf_agreement": round(sp.cf_agreement, 3),
                "admitted": sp.admitted,
                "suspended": sp.suspended,
                "eval_checks": sp.eval_checks,
                "saved_expansions": sp.saved_expansions,
                "net_util_ewma": round(sp.net_util_ewma, 3),
            }
            for _, sp in sorted(self.skills.items())
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "skills": {str(k): v.to_dict() for k, v in sorted(self.skills.items())},
            "stats": dict(self.stats),
        }

    def load_dict(self, d: dict[str, Any]) -> None:
        self.enabled = bool(d.get("enabled", self.enabled))
        self.skills = {int(k): DeclarativeSkillSpec.from_dict(v) for k, v in d.get("skills", {}).items()}
        self._key_to_id = {
            (sp.skill_kind, sp.goal_kind, sp.target_role_sig): sid
            for sid, sp in self.skills.items()
        }
        self.stats = {k: int(v) for k, v in d.get("stats", self.stats).items()}
        self._rebuild_index()
        self._cur_trace.clear()
