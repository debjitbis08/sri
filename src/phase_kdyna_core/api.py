"""K-Dyna agent (fork of the frozen K.3 agent, docs/phase-k-dyna-q-design.md): perception -> scope/alignment ->
prior + overrides -> factored relational planning -> learning.

planner_mode 0 (PM_ASTAR) is frozen K.3 unchanged (weighted A* + bounded backward sweep). planner_mode 1 (PM_DYNA2)
is table-free Neural-Relational Dyna-2 (permanent relational potential V_theta + 16 KiB fast causal-delta w_fast +
256-slot state-indexed priority ring) coupled with temporary-to-permanent Entity Analogy (analogy.py). In PM_DYNA2,
every planning/exploration request (XT_GOAL / XT_FREE / XT_ANY / XT_NOVEL / XT_IX) routes through `_dyna_consult`
with zero calls to PL.astar, PL.Sweep, PL.Search, or PL.h_rel. Direct probes, waits, causal interventions, the value
policy (GK_MAX_VAL), the prompt decoder and the local fallback keep their positions. Every executed action is tagged
with the controller that supplied it (CT_*).

Episode protocol: begin_episode(); loop { a = select(obs); observe(next_obs) }; end_episode().
weights_frozen disables Role A/C/V1/prompt training, effect-slot creation, canonical-bank writes, persistent scope
creation, persistent override / reward / commit-identification / causal / prompt writes; live state (the ephemeral
scope and its causal contexts, the episode contact table, the episode override table, the episodic chemistry belief,
sweep values, plans) keeps updating from observed transitions. The ephemeral scope carries over between consecutive
frozen episodes with the same raw action set (one unseen domain); a different action set replaces it.
learn_transitions = 0 additionally disables every kinematic table update (untrained control).

Goals: GK_POS / GK_ATTR (the focal's or another entity's attribute) / GK_PROMPT (the referent of an opaque token
prompt, chosen by the ordered prompt grounder and then reached like GK_POS) use weighted A* over the factored node
(+ bounded backward sweep, bypass-admissible h_rel); GK_MAX_VAL maximizes the exact undiscounted predicted return over
the remaining budget (value.dp_plan) with terminal actions as terminal choices. Rank scopes plan with two-sided
optimistic frontier payouts and write payout overrides only at grounded ranks (spec §1.1).
Interactions (acquire, drop, set-state) are learned per (action, partner prototype) context with V1 carry guards,
interventional V2 setter gating (causal.py) and COUPLED side-effect overrides; aligned scopes reuse canonical
interaction rows through raw-action -> canonical-column maps (partner-role similarity or observed effect type).
"""

from __future__ import annotations

import time

import numpy as np

from . import align as AL
from . import analogy as AN
from . import causal as CA
from . import chem as CH
from . import dyna as DY
from . import interface as IO
from . import override as OV
from . import persist as PZ
from . import planner as PL
from . import value as VL
from .effects import K_CV, MP, NULL, RW_CAP, Kinematics
from .prompt import PromptStats, pad_pairs
from .relcore import D, G, NCAND, RelCore, TabCore, snorm, phi_rows
from .state import (A_MAX, C_MAX, D_MAX, EPH, GK_ATTR, GK_MAX_VAL, GK_POS, GK_PROMPT, M_MAX, NE_ACT, PAIR_CAP,
                    POS_BITS, PROTO_CAP, SCOPE_CAP, Rng, hash_rows, lookup, mix64, pack_pos, pair_code_v, perceive)

PERSISTENT_BUDGET_BYTES = 5 * 1024 * 1024
(ST_STEPS, ST_INFER, ST_PROBES, ST_SURPRISE, ST_PLANS, ST_EXPANSIONS, ST_SWEEP_POPS, ST_MAX_SWEEPS_STEP, ST_LRTA,
 ST_RANDOM, ST_OPT, ST_CANON_W, ST_OVR_W, ST_DESTRUCT, ST_EPISODES, ST_ROWS, ST_CTX, ST_EXPLORE, ST_MAX_EXP,
 ST_OVR_FIRED, ST_OVR_MISS, ST_VALUE_OVR, ST_CHEM_EXPLORE, ST_DP, ST_IX_ATT, ST_IX_ROWS, ST_COUPLED, ST_TRIALS,
 ST_PROMPT_W, ST_SLICE_VISITS, ST_SLICE_MAX, ST_VALUE_OVR_UNGROUNDED, ST_PERSIST_W) = range(33)
N_ST = 33
(EP_STEPS, EP_PROBES, EP_SURPRISE, EP_ALIGN_DONE, EP_PLANS, EP_FALLBACK, EP_EXPLORE, EP_SWEEP_POPS,
 EP_IDENTIFIED, EP_COMMITS, EP_TRIALS, EP_PICKUPS, EP_IX, EP_SLICE_VISITED, EP_TRIAL_MODE) = range(15)
N_EP = 15
LRTA_CAP = 8192
ATT_CAP = 2048
ROLE_C_STEPS = 400
TR_CAP_LSTD = 512
B_DEFAULT = 32  # planning horizon when the world reports no budget
TRAJ_CAP = 256  # trajectory rows kept for the backward slice
SIM_ROLE = 0.25  # embedding cosine above which an unseen partner plays a canonical partner's role
V1_ACCEPT = 0.5  # Role A V1 probability above which an unseen carried prototype is planned as satisfying a guard
RARE_PROTO = 3  # prototypes with more scene instances than this are structure (walls), never active entities
TRIAL_NONE, TRIAL_ACTIVE, TRIAL_CONTROL = 0, 1, 2
IXM_SLOTS = 8  # fixed-rank interaction-rule cache slots (per episode)
PM_ASTAR, PM_DYNA2 = 0, 1  # planner modes (0 = frozen K.3 parent, 1 = table-free Neural-Relational Dyna-2)
PM_DYNA = PM_DYNA2
# controller that supplied the executed action
(CT_NONE, CT_PROBE, CT_WAIT, CT_VALUE, CT_FOLLOW, CT_ASTAR_GOAL, CT_ASTAR_EXPLORE, CT_KIN_PROBE, CT_IX_PROBE, CT_RANDOM,
 CT_LRTA, CT_Q_GOAL, CT_Q_FREE, CT_Q_ANY, CT_Q_NOVEL, CT_Q_IX) = range(16)
N_CT = 16
CT_Q0 = CT_Q_GOAL  # CT_Q0 + XT_* mode
# per-episode Dyna-2 readings
(EQ_SUPPLY, EQ_EPS, EQ_SUPPLY_SNAPSHOT, EQ_FIRST_CTL, EQ_ILLEGAL, EQ_REQUESTS, EQ_ATTAIN, EQ_OFFPOLICY) = range(8)
N_EQ = 8
# Dyna-2 + Analogy counters
(DC_REAL_UPDATES, DC_SIM_BACKUPS, DC_LOOKAHEAD, DC_ANA_UPDATES, DC_ANA_CONTRA,
 DC_CONSOLIDATED, DC_REGISTERED) = range(7)
N_DC = 7


class Config:
    FIELDS = 25

    def __init__(self, seed: int = 0, backend: int = 0, use_align: int = 1, use_override: int = 1, sweep: int = 1,
                 planner_lrta: int = 0, ewc_mode: int = 0, destructive: int = 0, canon_write: int = 1,
                 freeze_weights: int = 0, curiosity: int = 1, learn_transitions: int = 1, portal_term: int = 1,
                 use_replay: int = 1, clear_ep_on_trial_reset: int = 0, use_rew_regression: int = 1,
                 value_mode: int = 0, use_her_slice: int = 1, use_prompt: int = 1, require_intervention: int = 1,
                 planner_mode: int = 0, dyna_b: int = 192, row_horizon: int = 1,
                 use_entity_analogy: int = 1, consolidate_analogy: int = 1, dyna_uniform: int = 0) -> None:
        self.seed = int(seed)
        self.backend = int(backend)
        self.use_align = int(use_align)
        self.use_override = int(use_override)
        self.sweep = int(sweep)
        self.planner_lrta = int(planner_lrta)
        self.ewc_mode = int(ewc_mode)
        self.destructive = int(destructive)
        self.canon_write = int(canon_write)
        self.freeze_weights = int(freeze_weights)
        self.curiosity = int(curiosity)
        self.learn_transitions = int(learn_transitions)
        self.portal_term = int(portal_term)
        self.use_replay = int(use_replay)
        self.clear_ep_on_trial_reset = int(clear_ep_on_trial_reset)
        self.use_rew_regression = int(use_rew_regression)
        self.value_mode = int(value_mode)
        self.use_her_slice = int(use_her_slice)
        self.use_prompt = int(use_prompt)
        self.require_intervention = int(require_intervention)
        self.planner_mode = int(planner_mode)
        self.dyna_b = int(dyna_b)
        self.row_horizon = int(row_horizon)
        self.use_entity_analogy = int(use_entity_analogy)
        self.consolidate_analogy = int(consolidate_analogy)
        # Runtime-only G-D4 ablation (not persisted in PI06): uniform instead of prioritized replay backups
        self.dyna_uniform = int(dyna_uniform)

    def vector(self) -> np.ndarray:
        return np.array([self.seed, self.backend, self.use_align, self.use_override, self.sweep, self.planner_lrta,
                         self.ewc_mode, self.destructive, self.canon_write, self.freeze_weights, self.curiosity,
                         self.learn_transitions, self.portal_term, self.use_replay, self.clear_ep_on_trial_reset,
                         self.use_rew_regression, self.value_mode, self.use_her_slice, self.use_prompt,
                         self.require_intervention, self.planner_mode, self.dyna_b, self.row_horizon,
                         self.use_entity_analogy, self.consolidate_analogy], dtype=np.int64)

    def load(self, v: np.ndarray) -> None:
        (self.seed, self.backend, self.use_align, self.use_override, self.sweep, self.planner_lrta, self.ewc_mode,
         self.destructive, self.canon_write, self.freeze_weights, self.curiosity, self.learn_transitions,
         self.portal_term, self.use_replay, self.clear_ep_on_trial_reset, self.use_rew_regression,
         self.value_mode, self.use_her_slice, self.use_prompt, self.require_intervention, self.planner_mode,
         self.dyna_b, self.row_horizon, self.use_entity_analogy,
         self.consolidate_analogy) = (int(x) for x in v.tolist())


class PhaseKDynaAgent:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.qm = int(cfg.planner_mode)
        self.kin = Kinematics(TR_CAP_LSTD if cfg.value_mode == 1 else 1)
        use_dyna_v = int(self.qm != PM_ASTAR)
        self.core = TabCore(cfg.seed) if cfg.backend == 2 else RelCore(cfg.backend, cfg.seed, cfg.ewc_mode,
                                                                       cfg.use_replay, use_dyna_v=use_dyna_v)
        self.ovr = OV.OverrideTable()
        self.ovr_ep = OV.OverrideTable()
        self.cz = CA.Causal()
        self.ps = PromptStats()
        self.rng = Rng(cfg.seed * 1_000_003 + 17)
        self.stats = np.zeros(N_ST, dtype=np.int64)
        self.last_scope = np.full(1, -1, dtype=np.int64)
        self.weights_frozen = bool(cfg.freeze_weights)
        self.step_latencies_ms: list[float] = []
        # A* mode: one preallocated A* workspace reused by every planning call; Dyna-2 allocates neither
        self.sweep = PL.Sweep() if self.qm == PM_ASTAR else None
        self._ws = PL.Search() if self.qm == PM_ASTAR else None
        # Dyna-2 + Entity Analogy (transient STM = 0 PI06 bytes; concept bank < 24 KiB in PI06)
        self.bank = AN.EntityConceptBank() if self.qm != PM_ASTAR else None
        self.ana = AN.TempEntityAnalogy() if self.qm != PM_ASTAR else None
        self.dyna = DY.Dyna2Planner(cfg.seed, uniform_backups=bool(cfg.dyna_uniform)) if self.qm != PM_ASTAR else None
        self.dyna_cnt = np.zeros(N_DC, dtype=np.int64)
        self.pos_scale = np.ones(SCOPE_CAP, dtype=np.float64)
        self.pos_scale_locked = np.zeros(SCOPE_CAP, dtype=np.uint8)
        self._ctx_seq = 0
        self.lrta_key = np.zeros(LRTA_CAP, dtype=np.int64)
        self.lrta_h = np.zeros(LRTA_CAP)
        self.lrta_n = 0
        self.eph_eff = None  # ephemeral-scope contact table carried between consecutive frozen episodes
        self.eph_seen = None
        self._ep_reset()

    # ------------------------------------------------------------------ episode protocol
    def set_frozen(self, frozen: bool) -> None:
        self.weights_frozen = bool(frozen) or bool(self.cfg.freeze_weights)
        self.kin._frozen = self.weights_frozen

    def _ep_reset(self) -> None:
        self.scope = -1
        self.ep = np.zeros(N_EP, dtype=np.int64)
        self.ep[EP_ALIGN_DONE] = -1
        self.ep[EP_IDENTIFIED] = -1
        self.ep_eff = np.full((PROTO_CAP, 2), -1, dtype=np.int64)  # observed effect slot per (prototype, beyond_empty)
        self.ep_eff_ver = 0
        self.ep_seen = np.zeros((PROTO_CAP, 2), dtype=bool)  # contact tried per (prototype, beyond_empty)
        self.ent_proto = np.zeros(0, dtype=np.int64)
        self.act_e = np.zeros(0, dtype=np.int64)  # opaque ids of the active entities of this episode
        self.chem_c = -1
        self.chem_ok = np.zeros((A_MAX, C_MAX, 2), dtype=np.uint8)
        self.chem_null = np.zeros(A_MAX, dtype=np.uint8)
        self.chem_ver = 0
        self.rows_pu: list[np.ndarray] = []
        self.rows_pv: list[np.ndarray] = []
        self.rows_g: list[np.ndarray] = []
        self.rows_y: list[int] = []
        # K.3 episode state
        self.ep_exec_a: list[int] = []  # executed interaction contexts (raw action, partner prototype, step)
        self.ep_exec_k: list[int] = []
        self.ep_exec_h: list[int] = []
        self.ep_exec_t: list[int] = []
        self.ep_att: list[tuple] = []  # buffered attempt rows (ctx, y, carry hash, t, bits, states, eff, res hash)
        self.ix_tried = np.zeros(0, dtype=np.int64)  # (action, partner proto, carried proto) keys tried
        self.ix_fail_t = np.zeros(0, dtype=np.int64)  # last failure step per tried key (-1: never failed)
        self.ix_tri = np.zeros((0, 3), dtype=np.int64)  # (action, partner proto, carried proto + 1) per tried key
        self._ep_unattr_ix = np.zeros((64, 5), dtype=np.int64)  # (a, c, kp, kc+1, t) pre-locus failures
        self._ep_unattr_n = 0
        self.ix_last_t = -1  # step of the last executed interaction
        self.traj = np.zeros((TRAJ_CAP, CA.TR_W), dtype=np.int64)
        self.traj_a = np.full(TRAJ_CAP, -1, dtype=np.int64)
        self.traj_n = 0
        self.trial_mode = TRIAL_NONE
        self.trial_row = -1
        self.trial_tgt = -1
        self.trial_done = True
        self.trial_seen: list[int] = []  # setter rows whose outcome this episode already contributed
        self.pr_choice = -1  # GK_PROMPT: opaque id of the chosen referent
        self.pr_scene = None
        self.pr_entered = -1
        self.pr_reward = 0
        self.ep_solved = 0
        self._forbid = np.zeros(0, dtype=bool)
        self._event = np.array([-1, -1], dtype=np.int64)
        self._sweep_walls = np.zeros(0, dtype=np.int64)
        self._ep_pkey = np.zeros(PROTO_CAP, dtype=np.int64)
        self._ep_ppairs = np.zeros((PROTO_CAP, PAIR_CAP), dtype=np.int64)
        self._ep_pn = 0
        self._ep_prompt_rows = 0
        self._ep_v1_rows = 0
        self._ix_explained = False
        self._nd_cur = None
        self._nd_step = -1
        self._snap_pending = False
        self._proto_count = None
        self._exp_step = -1
        self._exp_used = 0
        self._sim_memo: dict = {}
        self._v1_memo: dict = {}
        self._pred_memo: dict = {}
        self._pairs_memo: dict = {}
        # Fixed-rank interaction-rule cache keyed by a 64-bit hash of the rule inputs (no host-language dicts)
        self._ixm_key = np.zeros(IXM_SLOTS, dtype=np.int64)
        self._ixm_na = np.zeros(IXM_SLOTS, dtype=np.int64)
        self._ixm_type = np.zeros((IXM_SLOTS, A_MAX, PL.PC), dtype=np.int64)
        self._ixm_new = np.zeros((IXM_SLOTS, A_MAX, PL.PC), dtype=np.int64)
        self._ixm_need = np.zeros((IXM_SLOTS, A_MAX, PL.PC), dtype=np.int64)
        self._ixm_set = np.zeros((IXM_SLOTS, A_MAX, PL.PC), dtype=np.int64)
        self._ixm_ok = np.zeros((IXM_SLOTS, A_MAX, PL.PC, PL.PC + 1), dtype=bool)
        self._ixm_next = 0
        self.ep_ctl = np.zeros(N_CT, dtype=np.int64)
        self.ep_q = np.zeros(N_EQ, dtype=np.int64)
        self.ep_q[EQ_FIRST_CTL] = -1
        self.ep_qmode = np.zeros((2, 5), dtype=np.int64)  # consults and supplied actions per XT_* request mode
        self.ctl = CT_NONE
        self._last_exec = (-1, -1)
        self._trial_reset_tables()
        self.kin.end_episode()
        if self.sweep is not None:
            self.sweep.reset()
        self.lrta_key[:] = 0
        self.lrta_h[:] = 0.0
        self.lrta_n = 0
        self.ovr_ep.clear()

    def _trial_reset_tables(self) -> None:
        """Planning caches and attempt keys (cleared at every episode start and every trial reset)."""
        self.ep_att_k = np.zeros(ATT_CAP, dtype=np.int64)  # keys of (pose, raw state, action) tried this episode
        self.ep_att_n = 0
        self.ep_att_ver = 0
        self.ctx = None
        self.ctx_ver = None
        self.plan_a = np.zeros(0, dtype=np.int64)
        self.plan_k = np.zeros(0, dtype=np.int64)
        self.plan_i = 0
        self.plan_goal = False
        self.plan_ver = None
        self._free_cache = (-1, False, None, None)
        self.pre = None
        self._memo = None
        self._search_step = -1
        self._search_res = None
        self._fail_key = None
        self._succ_cache = None
        self._succ1 = None
        self._trial_start = True
        self._focal_hash = 0
        self._last_a = -1
        self._last_moved = False

    def begin_episode(self) -> None:
        self._ep_reset()
        if self.dyna is not None:
            self.dyna.reset_episode()
        if self.ana is not None:
            self.ana.reset(-1)
        self._dyna_couplings = np.zeros((64, 3), dtype=np.int64)
        self._dyna_couplings_n = 0
        self._dver_key = None
        self._dver_val = 0
        self._ana_sync_sig = (-1, -1, -1, -1)
        self._dyna_step_vec: tuple = ()
        self._dyna_e_eff = np.zeros((0, D), dtype=np.float64)
        self._dyna_focal_e = np.zeros(0, dtype=np.float64)

    def _persist_ok(self, s: int) -> bool:
        """May this step write persistent knowledge of scope s? (never while frozen, except the ephemeral scope's live
        tables)."""
        return not self.weights_frozen or s == EPH

    def end_episode(self) -> None:
        s = self.scope
        if s >= 0 and (self._snap_pending or self.cz.scope_contexts(s).size):
            self._maybe_snapshot(s)
        if s >= 0:
            self._end_causal(s)
            self._end_prompt(s)
        if not self.weights_frozen and s >= 0 and s != EPH:
            pu = np.stack(self.rows_pu) if self.rows_pu else np.zeros((0, PAIR_CAP), dtype=np.int64)
            pv = np.stack(self.rows_pv) if self.rows_pv else np.zeros((0, PAIR_CAP), dtype=np.int64)
            g = np.stack(self.rows_g) if self.rows_g else np.zeros((0, G))
            y = np.asarray(self.rows_y, dtype=np.int64)
            self.core.n_slots[0] = self.kin.sl_n[0]
            if self._ep_prompt_rows > 0 and self.cfg.backend != 2:
                self._refresh_prompts()
            tr_steps = 96 if self._ep_prompt_rows > 0 else 40
            self.stats[ST_OPT] += self.core.train(s, pu, pv, g, y, self.rng, steps=tr_steps,
                                                  use_prompt=self._ep_prompt_rows > 0, use_v1=self._ep_v1_rows > 0)
            self._snapshot_interactions(s)
            if self.qm != PM_ASTAR:
                self._dyna_end_episode(s)
        self.stats[ST_EPISODES] += 1
        if s == EPH:
            self.eph_eff, self.eph_seen = self.ep_eff.copy(), self.ep_seen.copy()
        else:
            self.eph_eff, self.eph_seen = None, None
        self._ep_reset()

    # ------------------------------------------------------------------ scope entry and alignment
    def _enter_scope(self, p) -> int:
        kin = self.kin
        s = kin.find_scope(p.raw_acts)
        if s == EPH and self.weights_frozen and self.eph_eff is not None:
            self.ep_eff[:] = self.eph_eff
            self.ep_seen[:] = self.eph_seen
            self.ep_eff_ver += 1
        elif s == EPH and self.weights_frozen:
            s = -1
        if s < 0:
            commit = np.where(p.term > 0, 2, 1).astype(np.int64)
            s = kin.add_scope(p.raw_acts, commit, p.d, p.dv, ephemeral=self.weights_frozen,
                              partner=(p.arity == 2).astype(np.int64))
            self.cz.reset_scope(s)
            if self.cfg.use_align and int(kin.c_n[0]) > 0:
                self._align_to_bank(s, p)
        if not self.weights_frozen:
            if int(self.last_scope[0]) >= 0 and s != int(self.last_scope[0]):
                self.core.consolidate_scope()
            self.last_scope[0] = s
        return s

    def _align_to_bank(self, s: int, p=None) -> bool:
        kin = self.kin
        kin.s_tried[s] = int(kin.c_version[0])
        order = []
        na = int(kin.s_meta[s, 0])
        for c in range(int(kin.c_n[0])):
            if kin.eligible(s, c) and int(kin.c_meta[c, 3]) != s:
                ix_mismatch = int(self.qm == PM_ASTAR and p is not None and self.cz.canon_rows(c).size > 0
                                  and not self._scene_matches_canon(s, p, c))
                order.append((ix_mismatch, abs(int(kin.c_meta[c, 0]) - na), kin.soft_prior(s, c), -c, c))
        for _, _, _, _, c in sorted(order):
            if kin.start_alignment(s, c, identity=False):
                return True
        kin.s_canon[s] = -1
        kin.version[s] += 1
        return False

    def _closure_ready(self, s: int) -> bool:
        return self.kin.emp_closed(s) or (self.kin.inplace_closable(s) and self._verified_ix(s))

    def _maybe_snapshot(self, s: int) -> None:
        kin = self.kin
        if self.weights_frozen or s == EPH or not self.cfg.canon_write or kin.aligned(s):
            return
        if np.any((kin.s_par[s] > 0) & (kin.s_ar[s] == 1)) and not self._verified_ix(s):
            return
        if not self._closure_ready(s):
            return
        if self._chem_entry(s) >= 0:
            return
        if (self.cfg.use_align and int(kin.c_n[0]) > 0 and int(kin.s_tried[s]) != int(kin.c_version[0])
                and self._align_to_bank(s)):
            return
        kin.s_tried[s] = int(kin.c_version[0])
        c = kin.write_canon(s)
        if c < 0:
            return
        self._after_canon_write(s, c)
        kin.snapshot_rewards(s, final=kin.design_identifiable(s))

    def _verified_ix(self, s: int) -> bool:
        """The scope has verified a state-setting interaction (>= 2 successes) and no setter candidate is PROVISIONAL."""
        cz = self.cz
        ctxs = cz.scope_contexts(s)
        if ctxs.size == 0:
            return False
        if not np.any((cz.cx_eff[ctxs, 0] == CA.EF_SET) & (cz.cx_eff[ctxs, 2] >= 2)):
            return False
        n = int(cz.st_n[0])
        for j in np.flatnonzero((cz.st_meta[:n, 1] == s) & (cz.st_meta[:n, 4] == CA.PROVISIONAL)).tolist():
            tgt = int(cz.st_meta[j, 0])
            if cz.identified(tgt).size > 0 and int(cz.st_cnt[j, 0]) == 0 and int(cz.st_cnt[j, 1]) >= 1:
                continue
            return False
        return True

    def _after_canon_write(self, s: int, c: int) -> None:
        kin = self.kin
        self.stats[ST_CANON_W] += 1
        self.stats[ST_PERSIST_W] += 1
        na, ns = int(kin.c_meta[c, 0]), int(kin.c_meta[c, 1])
        kin.c_J[c] = self.cz.interaction_J(s, kin.c_J[c], na)
        self.core.set_canonical(c, kin.c_T[c], na, ns, s, (kin.c_commit[c] == 0))
        self.core.n_slots[0] = kin.sl_n[0]
        self.stats[ST_OPT] += self.core.train_roleC(s, ROLE_C_STEPS, 0.02, self.rng)
        kin.start_alignment(s, c, identity=True)
        kin.s_tried[s] = int(kin.c_version[0])
        self.cz.ix_ent[s] = c
        self.cz.ix_col[s] = np.arange(A_MAX)

    def _snapshot_interactions(self, s: int) -> None:
        """An aligned scope that learned interaction effects gets its own canonical entry (from its complete aligned
        model); the source scope of an entry refreshes the entry's canonical interaction rows."""
        kin, cz = self.kin, self.cz
        if self.weights_frozen or s == EPH or not self.cfg.canon_write:
            return
        ctxs = cz.scope_contexts(s)
        has_ix = bool(np.any(cz.cx_eff[ctxs, 2] > 0)) if ctxs.size else False
        if (has_ix and kin.aligned(s) and not int(kin.s_ident[s]) and int(kin.s_mode[s]) == 0
                and kin.identified(s) and cz.canon_rows(int(kin.s_canon[s])).size == 0):
            c = kin.write_canon_from_model(s)
            if c >= 0:
                self._after_canon_write(s, c)
        c = int(kin.s_canon[s])
        if c >= 0 and int(kin.s_ident[s]) and ctxs.size:
            kin.c_J[c] = cz.interaction_J(s, kin.c_J[c], int(kin.c_meta[c, 0]))
            cz.write_canon_rows(c, self._canon_ix_rows(s, c))

    def _canon_ix_rows(self, s: int, c: int) -> np.ndarray:
        """Canonical interaction rows of entry c from the contexts of its source scope s (columns = raw actions)."""
        cz = self.cz
        rows = []
        for i in cz.scope_contexts(s).tolist():
            if int(cz.cx_eff[i, 2]) == 0:
                continue
            a, ph = int(cz.cx_meta[i, 1]), int(cz.cx_meta[i, 2])
            gk, gv, _ = cz.v1_guard(i)
            if gk < 0:
                R = cz.rows(i)
                yr = R[:, CA.RC_Y] > 0
                if int(yr.sum()) >= 2 and bool(np.all(R[yr, CA.RC_CARRY] != 0)):
                    uh = np.unique(R[yr, CA.RC_CARRY])
                    if uh.size == 1:
                        gk, gv = CA.G_CARRY_EQ, int(uh[0])
                if gk < 0 and cz.outcome(i) == 2:
                    gk, gv = -2, 0  # bimodal, unexplained by a carry guard
            scol, sph = -1, 0
            ids = cz.identified(i)
            if ids.size:
                j = int(ids[0])
                scol, sph = int(cz.st_meta[j, 2]), int(cz.st_meta[j, 3])
            res = int(cz.cx_eff[i, 1])
            rp = self._hash_pass(s, res)
            pb = -self._hash_pass(s, ph)
            lb = int(cz.loc_col[s, a])
            rows.append([c, a, ph, int(cz.cx_eff[i, 0]), res, gk, gv, lb, scol, sph, rp, pb])
        return np.asarray(rows, dtype=np.int64).reshape(-1, CA.CI_W)

    def _hash_pass(self, s: int, h: int) -> int:
        """+1 if the prototype with hash h was entered, -1 if it blocked the focal, 0 if unknown (this scope)."""
        k = self._proto_index(s, h)
        if k <= 0:
            return 0
        if self.kin.p_seen[s, k].any() or (self.ep_eff[k] >= 0).any():
            sl = int(self.ep_eff[k, 1]) if self.ep_eff[k, 1] >= 0 else int(self.ep_eff[k, 0])
            if sl < 0:
                ps1, ps0 = int(self.kin.p_seen[s, k, 1]), int(self.kin.p_seen[s, k, 0])
                sl = ps1 - 2 if ps1 >= 2 else (ps0 - 2 if ps0 >= 2 else -1)
            if sl >= 0:
                return 1 if int(self.kin.sl[sl, 0]) == 1 else -1
        return 0

    def _p_table(self, s: int) -> tuple[int, np.ndarray, np.ndarray]:
        base = int(self.kin.p_n[s])
        if self._ep_pn == 0:
            return base, self.kin.p_key[s], self.kin.p_pairs[s]
        n = min(base + self._ep_pn, PROTO_CAP)
        pk = self.kin.p_key[s].copy()
        pp = self.kin.p_pairs[s].copy()
        pk[base:n] = self._ep_pkey[: n - base]
        pp[base:n] = self._ep_ppairs[: n - base]
        return n, pk, pp

    def _proto_index(self, s: int, h: int) -> int:
        n, pk, _ = self._p_table(s)
        hit = np.flatnonzero(pk[1:n] == h)
        return int(hit[0]) + 1 if hit.size else -1

    def _alloc_proto(self, s: int, h: int, pairs: np.ndarray) -> int:
        if not self.weights_frozen or s == EPH:
            return self.kin.proto(s, h, pairs)
        k = self._proto_index(s, h)
        if k > 0:
            return k
        base = int(self.kin.p_n[s])
        if base + self._ep_pn >= PL.VIRT_GOAL - 1:
            return max(base - 1, 1)
        idx = self._ep_pn
        self._ep_pkey[idx] = h
        self._ep_ppairs[idx] = pairs
        self._ep_pn = idx + 1
        return base + idx

    def _pairs_of(self, s: int, h: int) -> np.ndarray:
        if h == 0:
            return np.zeros(PAIR_CAP, dtype=np.int64)
        mkey = (int(s), int(h))
        cached = self._pairs_memo.get(mkey)
        if cached is not None:
            return cached
        pr = self.cz.pairs_of(h)
        if pr.any():
            self._pairs_memo[mkey] = pr
            return pr
        n, pk, pp = self._p_table(s)
        hit = np.flatnonzero(pk[1:n] == h)
        if hit.size:
            out = pp[int(hit[0]) + 1].copy()
            self._pairs_memo[mkey] = out
            return out
        return pr

    # ------------------------------------------------------------------ context (model + map) assembly
    def _has_ix_prior(self, s: int) -> bool:
        """True iff scope s has cross-domain interaction transfer prior (K.3 ix_ent in PM_ASTAR; EntityConceptBank in PM_DYNA2)."""
        if self.qm == PM_ASTAR:
            return int(self.cz.ix_ent[s]) >= 0
        return bool(self.cfg.use_entity_analogy and self.bank is not None and self.bank.count() > 0)

    def _perceive(self, arr: tuple, pos_scale: float = 1.0):
        m = self._memo
        if m is not None and m[2] == pos_scale and all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(arr, m[0])):
            return m[1]
        p = perceive(*arr, pos_scale=pos_scale)
        self._memo = (arr, p, pos_scale)
        return p

    def _protos(self, s: int, p) -> None:
        """Prototype index of every entity (created on first sight; attribute codes remembered for role similarity)."""
        u, first, inv = np.unique(p.ehash, return_index=True, return_inverse=True)
        ids = np.zeros(u.size, dtype=np.int64)
        rem = not self.weights_frozen and s != EPH
        for i in range(u.size):
            ids[i] = self._alloc_proto(s, int(u[i]), p.xd[first[i]])
            if rem:
                self.cz.remember(int(u[i]), p.xd[first[i]])
        self.ent_proto = ids[inv].reshape(-1)
        self.ent_proto[p.f] = 0

    def _ensure_proto_hash(self, s: int, h: int) -> int:
        """Prototype index of a hash seen elsewhere (a result state, a goal state); created with its known codes."""
        k = self._proto_index(s, h)
        if k > 0:
            return k
        pairs = self._pairs_of(s, h)
        return self._alloc_proto(s, int(h), pairs)

    def _effect_pattern(self, s: int, p, k: int, b: int) -> tuple[int, int, int]:
        """(k_f, k_p, novel) for the focal acting on prototype k with beyond_empty = b.

        Context separation (K.1-v2 B1 fix): an observed contact under b = 1 that left both entities in place
        ([0, 0]) also predicts b = 0; a contact under b = 0 never predicts b = 1, and seen flags are per (k, b)."""
        sl = int(self.ep_eff[k, b])
        if sl < 0 and b == 0:
            o = int(self.ep_eff[k, 1])
            if o >= 0 and int(self.kin.sl[o, 0]) == 0 and int(self.kin.sl[o, 1]) == 0:
                sl = o
        if sl < 0 and not self.cfg.destructive:
            ps = int(self.kin.p_seen[s, k, b])
            if ps >= 2:
                sl = ps - 2
            elif b == 0 and int(self.kin.p_seen[s, k, 1]) >= 2:
                o2 = int(self.kin.p_seen[s, k, 1]) - 2
                if int(self.kin.sl[o2, 0]) == 0 and int(self.kin.sl[o2, 1]) == 0:
                    sl = o2
        if sl >= 0:
            return int(self.kin.sl[sl, 0]), int(self.kin.sl[sl, 1]), 0
        if not self.cfg.destructive:
            _, pkey_s, _ = self._p_table(s)
            hk = int(pkey_s[k]) if 0 < k < PROTO_CAP else 0
            if hk != 0:
                if self.qm == PM_ASTAR and int(self.cz.ix_ent[s]) >= 0:
                    rc_ = self.cz.canon_rows(int(self.cz.ix_ent[s]))
                    if rc_.size and np.any((self.cz.ci[rc_, CA.CI_PH] == hk) & (self.cz.ci[rc_, CA.CI_PBLOCK] == 1)):
                        return 0, 0, 0
                if p.d > 0:
                    for ic in self.cz.scope_contexts(s).tolist():
                        if int(self.cz.cx_meta[ic, 2]) == hk and self.cz.counts(ic)[0] > 0:
                            typ_c, res_c = self.cz.effect(ic)
                            if typ_c == CA.EF_SET and res_c != 0 and res_c != hk and self._hash_pass(s, res_c) >= 0:
                                return 0, 0, 0
        if int(self.kin.sl_n[0]) > 0 and self._pred_fam[k, b]:
            pr = self._pred[k, b]
            j = int(np.argmax(pr))
            if pr[j] >= 0.5:
                return int(self.kin.sl[j, 0]), int(self.kin.sl[j, 1]), 0
        if int(self.kin.sl_n[0]) > 0 and b == 0 and self._pred_fam[k, 1]:
            pr = self._pred[k, 1]
            j = int(np.argmax(pr))
            if pr[j] >= 0.5 and int(self.kin.sl[j, 0]) == 0 and int(self.kin.sl[j, 1]) == 0:
                return 0, 0, 0  # blocked with free space behind => blocked with an entity behind
        seen = bool(self.ep_seen[k, b]) or bool(self.kin.p_seen[s, k, b])
        return 1, 0, int(not seen)

    def contact_prediction(self, p, e: int) -> np.ndarray:
        """Predicted (k_f, k_p) of entity e for b = 0 and b = 1 (diagnostic: first-contact accuracy)."""
        s = self.scope
        k = int(self.ent_proto[e])
        npro, _, _ = self._p_table(s)
        self._batch_predict(s, p, npro)
        out = np.zeros((2, 2), dtype=np.int64)
        for b in (0, 1):
            f_, p_, _ = self._effect_pattern(s, p, k, b)
            out[b] = (f_, p_)
        return out

    def _batch_predict(self, s: int, p, npro: int) -> None:
        """Role A effect-slot probabilities for every familiar prototype and both contexts in one call."""
        from .relcore import S_CAP
        if int(self.kin.sl_n[0]) == 0:
            self._pred = np.zeros((PROTO_CAP, 2, S_CAP))
            self._pred_fam = np.zeros((PROTO_CAP, 2), dtype=bool)
            return
        fu = self.kin.focal_invariant(s, p.xd[p.f], False)
        mkey = (int(s), int(npro), int(self.kin.sl_n[0]), tuple(fu.tolist()))
        cached = self._pred_memo.get(mkey)
        if cached is not None:
            self._pred, self._pred_fam = cached
            return
        self._pred = np.zeros((PROTO_CAP, 2, S_CAP))
        self._pred_fam = np.zeros((PROTO_CAP, 2), dtype=bool)
        _, _, ppairs = self._p_table(s)
        for k in range(1, npro):
            for b in (0, 1):
                self._pred_fam[k, b] = self.core.familiar(ppairs[k], b)
        ks = [k for k in range(1, npro) if self._pred_fam[k].any()]
        if not ks:
            self._pred_memo[mkey] = (self._pred, self._pred_fam)
            return
        self.core.n_slots[0] = self.kin.sl_n[0]
        kk = np.repeat(np.asarray(ks, dtype=np.int64), 2)
        bb = np.tile(np.array([0.0, 1.0]), len(ks))
        fu_c, pv_c = self.core.clean_contact_pairs(fu, ppairs[kk], bb)
        pr = self.core.predict(s, np.repeat(fu_c[None, :], kk.size, axis=0), pv_c, np.stack([np.ones(kk.size), bb], axis=1))
        self._pred[kk, bb.astype(np.int64)] = pr
        self._pred_memo[mkey] = (self._pred, self._pred_fam)
        self.stats[ST_INFER] += 1

    # ------------------------------------------------------------------ active entities
    def _select_active(self, s: int, p) -> None:
        """Up to NE_ACT non-focal entities the factored node tracks: the carried entity, named partners, prompt
        candidates, the goal entity, entities with interaction knowledge or mutable state, movables, then rare
        positioned entities nearest the focal (prototypes with many instances are structure)."""
        n = p.n
        pri = np.full(n, 99, dtype=np.int64)
        c_score = np.zeros(n, dtype=np.float64)
        protos = self.ent_proto
        cnt = np.bincount(protos, minlength=PROTO_CAP)
        self._proto_count = cnt
        known_h = self._known_partner_hashes(s)
        mut = self.kin.s_mut[s]
        for e in range(n):
            if e == p.f:
                continue
            k = int(protos[e])
            if e == p.carry:
                pri[e] = 0
            elif np.any(p.partner == e) or (p.goal_kind == GK_ATTR and e == p.goal_ent and e != p.f):
                pri[e] = 1
            elif p.goal_kind == GK_PROMPT and int(p.haspos[e]) and self._prompt_cand(s, e, k):
                pri[e] = 1
            elif (np.any(known_h == int(p.ehash[e]))
                  or (mut[mut != 0].size and np.any(np.isin(p.xk[e], mut[mut != 0])))
                  or (self.qm != PM_ASTAR and self.bank is not None and 0 <= s < SCOPE_CAP and 0 < k < PROTO_CAP
                      and int(cnt[k]) <= RARE_PROTO and int(self.bank.proto_concept[s, k]) >= 0)
                  or (self.qm != PM_ASTAR and self._dyna_is_blocker(s, p, e, k, cnt))):
                pri[e] = 2
            elif int(p.haspos[e]) and p.d > 0 and (self._kp_any[k] if k < self._kp_any.size else False):
                pri[e] = 3
                if self.qm != PM_ASTAR:
                    c_score[e] = self._dyna_causal_score(k)
            elif self.qm != PM_ASTAR and p.goal_kind == GK_POS and e == p.goal_ent and e != p.f:
                pri[e] = 3
            elif (self.qm != PM_ASTAR and int(p.haspos[e]) and p.d > 0 and 0 < k < PL.PC
                  and int(cnt[k]) <= RARE_PROTO and self.ctx is not None and not bool(self.ctx.pass_any[k])):
                pri[e] = 3
                c_score[e] = self._dyna_causal_score(k)
            elif int(p.haspos[e]) and p.d > 0 and k > 0 and int(cnt[k]) <= RARE_PROTO:
                pri[e] = 4
                if self.qm != PM_ASTAR:
                    c_score[e] = self._dyna_causal_score(k)
        dist = np.abs(p.pos[:, : p.d] - p.pos[p.f, : p.d][None, :]).sum(axis=1) if p.d else np.zeros(n)
        if self.qm != PM_ASTAR:
            order = np.lexsort((p.ids, dist, c_score, pri))
        else:
            order = np.lexsort((p.ids, dist, pri))
        sel = [int(e) for e in order.tolist() if pri[e] < 99][:NE_ACT]
        self.act_e = p.ids[np.asarray(sel, dtype=np.int64)] if sel else np.zeros(0, dtype=np.int64)

    def _dyna_is_blocker(self, s: int, p, e: int, k: int, cnt: np.ndarray) -> bool:
        """True iff entity e has empirically observed blocking contact in this episode (never unconfirmed Role A guesses)."""
        if k <= 0 or k >= PROTO_CAP or not int(p.haspos[e]) or p.d <= 0 or int(cnt[k]) > RARE_PROTO:
            return False
        return any(x >= 0 and int(self.kin.sl[x, 0]) == 0 for x in (int(self.ep_eff[k, 0]), int(self.ep_eff[k, 1])))

    def _dyna_causal_score(self, k: int) -> float:
        """Continuous negative expected causal mass above the analytical null floor for lexsort priority."""
        if (self.ana is None or self.bank is None or not self.cfg.use_entity_analogy
                or k <= 0 or k >= self.ana.n_protos or self.bank.count() == 0):
            return 0.0
        eb = self.ana.expected_beta(k, self.bank)
        raw_m = max(float(eb[AN.B_ACQ]), float(eb[AN.B_MUT]), float(eb[AN.B_V1]),
                    float(eb[AN.B_V2]), float(eb[AN.B_MOVES]))
        # Subtract analytical null/prior floor (P_PRIOR_FEAT[1:] = 0.05) so random projections stay at 0.0
        return -max(0.0, raw_m - 0.05)

    def _known_partner_hashes(self, s: int) -> np.ndarray:
        cz = self.cz
        ctxs = cz.scope_contexts(s)
        hs = [cz.cx_meta[ctxs, 2]]
        ent = int(cz.ix_ent[s])
        if ent >= 0:
            r = cz.canon_rows(ent)
            hs.append(cz.ci[r, CA.CI_PH])
            hs.append(cz.ci[r, CA.CI_RES])
        return np.concatenate(hs) if hs else np.zeros(0, dtype=np.int64)

    def _act_idx(self, p) -> np.ndarray:
        """Entity index in percept p of every active entity (-1 if it is not observed)."""
        out = np.full(self.act_e.size, -1, dtype=np.int64)
        for j, eid in enumerate(self.act_e.tolist()):
            hit = np.flatnonzero(p.ids == eid)
            if hit.size:
                out[j] = int(hit[0])
        return out

    def _prompt_cand(self, s: int, e: int, k: int) -> bool:
        """GK_PROMPT candidate referent: a positioned entity whose prototype is not scene structure (more than
        RARE_PROTO instances, e.g. walls) and did not block the focal in this episode. Contact predictions that Role A
        generalizes from shared attribute codes do not exclude a candidate."""
        if k <= 0 or self._proto_count is None or int(self._proto_count[k]) > RARE_PROTO:
            return False
        return not any(x >= 0 and int(self.kin.sl[x, 0]) == 0 for x in (int(self.ep_eff[k, 0]), int(self.ep_eff[k, 1])))

    # ------------------------------------------------------------------ interaction tables
    def _sim(self, pa: np.ndarray, pb: np.ndarray, ha: int, hb: int) -> float:
        """Role similarity of two prototypes: 1 for equal hashes; else the cosine of the shared entity embeddings
        (backends 0 / 1); the symbolic backend only matches exact hashes. Memoized per episode (weights only change
        at episode ends)."""
        if ha == hb and ha != 0:
            return 1.0
        if self.cfg.backend == 2 or not pa.any() or not pb.any():
            return 0.0
        key = (int(ha), int(hb))
        if key in self._sim_memo:
            return self._sim_memo[key]
        ph = phi_rows(np.stack([pa, pb]))[:, :-1]  # attribute buckets only (the shared bias would dominate)
        e, _ = snorm(ph @ self.core.W_e[:-1])
        # Keep the evidence of an exactly shared attribute when dense embeddings
        # put an unrelated recombinant closer to the source role.
        left, right = pa[pa != 0], pb[pb != 0]
        overlap = np.intersect1d(left, right).size / np.sqrt(left.size * right.size)
        out = float(overlap + (1.0 - overlap) * (e[0] @ e[1]))
        self._sim_memo[key] = out
        return out

    def _v1p(self, s: int, hc: int, hp: int) -> float:
        """Role A V1 probability that carrying prototype hc satisfies a guard on partner hp (memoized per episode)."""
        key = (int(hc), int(hp))
        if key not in self._v1_memo:
            self._v1_memo[key] = float(self.core.v1_prob(self._pairs_of(s, hc)[None], self._pairs_of(s, hp)[None])[0])
        return self._v1_memo[key]

    def _ix_rules(self, s: int, p, ctx: PL.Ctx, protos: list[int], trial_pending: bool) -> None:
        """Per (raw action, partner prototype) interaction effects, guards, required and set V2 bits."""
        kin, cz = self.kin, self.cz
        na, P = ctx.na, PL.PC
        goal_k = int(self.ent_proto[p.goal_ent]) if (p.goal_kind == GK_ATTR and p.goal_ent >= 0 and p.goal_ent != p.f) else -1
        ana_ver = int(self.dyna_cnt[DC_ANA_UPDATES]) if self.qm != PM_ASTAR else 0
        pr_arr = np.asarray(protos, dtype=np.int64)
        ik_parts = np.concatenate([
            np.array([s, int(cz.version[0]), int(p.goal_kind), goal_k, int(bool(trial_pending)), ana_ver, na,
                      pr_arr.size], dtype=np.int64),
            pr_arr, ctx.ix_cand[:na].astype(np.int64),
            ctx.cls[pr_arr, 0].astype(np.int64) if pr_arr.size else np.zeros(0, dtype=np.int64)])
        ikey = 0x6A09E667F3BCC908
        for xv in ik_parts.tolist():
            ikey = mix64(ikey ^ (int(xv) + 0x9E3779B9))
        ikey = ikey if ikey != 0 else 1
        hit_m = np.flatnonzero((self._ixm_key == ikey) & (self._ixm_na == na))
        if hit_m.size:
            m = int(hit_m[0])
            ctx.ix_type = self._ixm_type[m, :na].copy()
            ctx.ix_new = self._ixm_new[m, :na].copy()
            ctx.ix_need = self._ixm_need[m, :na].copy()
            ctx.ix_set = self._ixm_set[m, :na].copy()
            ctx.ix_ok = self._ixm_ok[m, :na].copy()
            ctx.ix_ok_base = self._ixm_ok[m, :na].copy()
            return
        ctx.ix_type = np.zeros((na, P), dtype=np.int64)
        ctx.ix_new = np.zeros((na, P), dtype=np.int64)
        ctx.ix_ok = np.ones((na, P, P + 1), dtype=bool)
        ctx.ix_need = np.zeros((na, P), dtype=np.int64)
        ctx.ix_set = np.zeros((na, P), dtype=np.int64)
        _, pkey, _ = self._p_table(s)
        hk = np.zeros(PL.PC, dtype=np.int64)
        for k in protos:
            hk[k] = int(pkey[k]) if 0 < k < PROTO_CAP else 0
        carry_opts = [k for k in protos if int(hk[k]) != 0]
        bit_next = [0]
        used_bits = cz.st_meta[: int(cz.st_n[0]), 5][(cz.st_meta[: int(cz.st_n[0]), 1] == s)
                                                    & (cz.st_meta[: int(cz.st_n[0]), 4] == CA.IDENTIFIED)]
        bit_next[0] = int(used_bits.max()) + 1 if used_bits.size else 0
        if self.qm != PM_ASTAR:
            for a in range(na):
                if not ctx.ix_cand[a]:
                    continue
                for k in protos:
                    h = int(hk[k])
                    if h == 0:
                        continue
                    i = cz.find(s, a, h)
                    if i >= 0 and sum(cz.counts(i)) > 0 and cz.outcome(i) >= 1:
                        self._local_rule(s, ctx, a, k, i, carry_opts, hk, trial_pending, bit_next, -1)
            if self.cfg.use_entity_analogy and self.ana is not None and self.bank is not None and self.bank.count() > 0:
                self._analogy_ix_rules(s, p, ctx, protos, carry_opts, hk, goal_k, bit_next)
            ctx.ix_ok_base = ctx.ix_ok.copy()
            self._ixm_store(ikey, na, ctx)
            return
        ent, cols = int(cz.ix_ent[s]), cz.ix_col[s]
        source = ent >= 0 and int(kin.c_meta[ent, 3]) == s and int(kin.s_ident[s]) == 1
        rows_c = cz.canon_rows(ent) if (ent >= 0 and not source) else np.zeros(0, dtype=np.int64)
        for a in range(na):
            if not ctx.ix_cand[a]:
                continue
            for k in protos:
                h = int(hk[k])
                if h == 0:
                    continue
                i = cz.find(s, a, h)
                local = i >= 0 and sum(cz.counts(i)) > 0
                r = self._canon_match(s, a, k, h, rows_c, cols, ctx) if rows_c.size else -1
                if local and cz.outcome(i) >= 1:
                    keep_tr = r >= 0 and int(cz.ci[r, CA.CI_SCOL]) >= 0 and cz.outcome(i) == 1 and cz.identified(i).size == 0
                    if not keep_tr:
                        self._local_rule(s, ctx, a, k, i, carry_opts, hk, trial_pending, bit_next, r)
                        continue
                if r >= 0:
                    self._transfer_rule(s, ctx, a, k, r, carry_opts, hk, goal_k, bit_next)
                    if local:  # local failures rule out the carried prototypes they were tried with
                        for row in cz.rows(i):
                            kc = self._proto_index(s, int(row[CA.RC_CARRY])) if int(row[CA.RC_CARRY]) else 0
                            if kc >= 0 and not int(row[CA.RC_Y]):
                                ctx.ix_ok[a, k, kc + 1 if kc > 0 else 0] = False
        if int(cz.ix_ent[s]) >= 0 and not int(self.kin.s_ident[s]):
            dr_acts = np.flatnonzero(np.any(ctx.ix_type[:na] == CA.EF_DROP, axis=1))
            for da in dr_acts.tolist():
                for kc in carry_opts:
                    if ctx.ix_type[da, kc] == CA.EF_NONE:
                        ctx.ix_type[da, kc] = CA.EF_DROP
                        ctx.ix_ok[da, kc, :] = True
        ctx.ix_ok_base = ctx.ix_ok.copy()
        self._ixm_store(ikey, na, ctx)

    def _ixm_store(self, ikey: int, na: int, ctx: PL.Ctx) -> None:
        m = int(self._ixm_next) % IXM_SLOTS
        self._ixm_next = (m + 1) % IXM_SLOTS
        self._ixm_key[m] = ikey
        self._ixm_na[m] = na
        self._ixm_type[m, :na] = ctx.ix_type
        self._ixm_new[m, :na] = ctx.ix_new
        self._ixm_need[m, :na] = ctx.ix_need
        self._ixm_set[m, :na] = ctx.ix_set
        self._ixm_ok[m, :na] = ctx.ix_ok_base

    def _ix_dynamic(self, ctx: PL.Ctx) -> None:
        """This episode's tried interaction keys and the vetoes of failed attempts that are not retryable, applied to
        the built context in place (no rebuild); the expansion memo and search caches are dropped only when a veto
        actually changes the successor function."""
        sig = (self.ix_tried.size, self.ix_last_t, int(self.ix_fail_t.sum()) if self.ix_fail_t.size else 0)
        if ctx.ix_sig == sig:
            return
        ctx.ix_sig = sig
        keep = self._retry_mask() if self.ix_tried.size else np.zeros(0, dtype=bool)
        tried = self.ix_tried[keep] if self.ix_tried.size else np.zeros(0, dtype=np.int64)
        ctx.ix_tried = np.sort(np.concatenate([tried, ctx.ix_haz_keys]))
        ok = ctx.ix_ok_base.copy()
        na, P = ok.shape[0], PL.PC
        for q in np.flatnonzero(keep & (self.ix_fail_t >= 0)).tolist():
            a_, k_, kc_ = int(self.ix_tri[q, 0]), int(self.ix_tri[q, 1]), int(self.ix_tri[q, 2])
            if 0 <= a_ < na and 0 <= k_ < P and 0 <= kc_ <= P and int(ctx.ix_need[a_, k_]) == 0:
                ok[a_, k_, kc_] = False
        if not np.array_equal(ok, ctx.ix_ok):
            ctx.ix_ok = ok
            ctx._hk_n = 0
            ctx._prep = ()
            for qi in range(ctx.bar_j.size):
                kb = int(ctx.bar_closed[qi])
                acts = ctx.ix_type[:na, kb] == CA.EF_SET
                if acts.any():
                    ctx.bar_key[qi] = np.any(ok[acts, kb], axis=0)
                    ctx.bar_free[qi] = bool(ctx.bar_key[qi, 0])
            ctx.mc_rows = ()
            self._fail_key = None
            self._search_step = -1
            self._succ1 = None
            self._succ_cache = None
            self.plan_ver = None

    def _local_rule(self, s: int, ctx: PL.Ctx, a: int, k: int, i: int, carry_opts: list, hk: np.ndarray,
                    trial_pending: bool, bit_next: list, r: int = -1) -> None:
        cz = self.cz
        typ, res = cz.effect(i)
        ctx.ix_type[a, k] = typ
        if typ == CA.EF_SET:
            ctx.ix_new[a, k] = self._ensure_proto_hash(s, res)
        gk, gv, _ = cz.v1_guard(i)
        okv = np.ones(PL.PC + 1, dtype=bool)
        if gk == CA.G_CARRY_EQ:
            okv[:] = False
            R = cz.rows(i)
            tried = set(int(x) for x in R[:, CA.RC_CARRY].tolist())
            for kc in carry_opts:
                hc = hk[kc]
                if hc == gv:
                    okv[kc + 1] = True
                elif hc not in tried:
                    okv[kc + 1] = self._v1p(s, hc, hk[k]) >= V1_ACCEPT
        elif gk == CA.G_CARRY_NONE:
            okv[:] = False
            okv[0] = True
        else:
            R = cz.rows(i)
            y = R[:, CA.RC_Y] > 0
            if y.any() and bool(np.all(R[y, CA.RC_CARRY] != 0)):
                okv[:] = False
                pos_h = set(int(x) for x in R[y, CA.RC_CARRY].tolist())
                tried = set(int(x) for x in R[:, CA.RC_CARRY].tolist())
                ph_ref = int(cz.ci[r, CA.CI_PH]) if (r >= 0 and int(cz.ci[r, CA.CI_GK]) == CA.G_CARRY_EQ) else hk[k]
                gv_ref = int(cz.ci[r, CA.CI_GV]) if (r >= 0 and int(cz.ci[r, CA.CI_GK]) == CA.G_CARRY_EQ) else 0
                pgv_r = self._pairs_of(s, gv_ref) if gv_ref != 0 else np.zeros(PAIR_CAP, dtype=np.int64)
                for kc in carry_opts:
                    hc = hk[kc]
                    if hc in pos_h:
                        okv[kc + 1] = True
                    elif hc not in tried:
                        sm_ok = (self.cfg.backend == 2 or gv_ref == 0 or not pgv_r.any()
                                 or self._sim(self._pairs_of(s, hc), pgv_r, hc, gv_ref) >= 0.05)
                        okv[kc + 1] = bool(sm_ok and self._v1p(s, hc, ph_ref) >= V1_ACCEPT)
        ctx.ix_ok[a, k] = okv
        need = 0
        for j in cz.identified(i).tolist():
            b = int(cz.st_meta[j, 5])
            need |= 1 << b
            kc_ = self._ensure_proto_hash(s, int(cz.st_meta[j, 3]))
            if 0 < kc_ < PL.PC:
                ctx.ix_set[int(cz.st_meta[j, 2]), kc_] |= 1 << b
        if not trial_pending:
            for j in cz.setter_rows(i).tolist():
                if int(cz.st_meta[j, 4]) != CA.PROVISIONAL or bit_next[0] >= CA.V2_BITS:
                    continue
                b = bit_next[0]
                bit_next[0] += 1
                need |= 1 << b
                kc_ = self._ensure_proto_hash(s, int(cz.st_meta[j, 3]))
                if 0 < kc_ < PL.PC:
                    ctx.ix_set[int(cz.st_meta[j, 2]), kc_] |= 1 << b
        if need == 0 and not trial_pending and r >= 0 and int(cz.ci[r, CA.CI_SCOL]) >= 0 and bit_next[0] < CA.V2_BITS:
            scol, sph = int(cz.ci[r, CA.CI_SCOL]), int(cz.ci[r, CA.CI_SPH])
            psph = self._pairs_of(s, sph)
            psph_nz = psph[psph != 0]
            b = bit_next[0]
            placed = False
            for a2 in np.flatnonzero(cz.ix_col[s, : ctx.na] == scol).tolist():
                for k2 in carry_opts:
                    h2 = int(hk[k2])
                    if h2:
                        pa2 = self._pairs_of(s, h2)
                        sh2 = self.cfg.backend != 2 and psph_nz.size > 0 and np.intersect1d(pa2[pa2 != 0], psph_nz).size > 0
                        if self._sim(pa2, psph, h2, sph) >= self._role_thr(pa2, psph) or sh2:
                            ctx.ix_set[a2, k2] |= 1 << b
                            placed = True
            if placed:
                bit_next[0] += 1
                need |= 1 << b
        ctx.ix_need[a, k] = need

    @staticmethod
    def _role_thr(pa: np.ndarray, pb: np.ndarray) -> float:
        m = max(int((pa != 0).sum()), int((pb != 0).sum()), 2)
        return 2.0 * SIM_ROLE / float(m)

    def _canon_match(self, s: int, a: int, k: int, h: int, rows_c: np.ndarray, cols: np.ndarray, ctx: PL.Ctx) -> int:
        """Canonical interaction row that predicts (a, k) in this scope: the row of a's canonical column whose
        partner plays k's role (exact hash or embedding similarity), else a barrier role (k blocks the focal and the
        row opened a blocking partner)."""
        cz = self.cz
        col = int(cols[a])
        if col < 0:
            return -1
        rr = rows_c[cz.ci[rows_c, CA.CI_COL] == col]
        if rr.size == 0:
            return -1
        pk = self._pairs_of(s, h)
        best, bs = -1, -1.0
        for r in rr.tolist():
            pb = self._pairs_of(s, int(cz.ci[r, CA.CI_PH]))
            thr = self._role_thr(pk, pb)
            sim = self._sim(pk, pb, h, int(cz.ci[r, CA.CI_PH]))
            sh = int(self.cfg.backend != 2 and np.intersect1d(pk[pk != 0], pb[pb != 0]).size > 0)
            if (sim >= thr or sh) and max(sim, 0.5 * sh) >= bs:
                best, bs = r, max(sim, 0.5 * sh)
        if best >= 0:
            return best
        if ctx.d > 0 and 0 < k < PL.PC and np.all(ctx.cls[k] == PL.CL_BLOCK):
            if np.any(ctx.ix_type[:, k] == CA.EF_ACQUIRE):
                return -1
            for j_ in cz.scope_contexts(s).tolist():
                if int(cz.cx_meta[j_, 2]) == h and cz.effect(j_)[0] == CA.EF_ACQUIRE:
                    return -1
            iloc = cz.find(s, a, h)
            if iloc >= 0 and cz.counts(iloc)[0] == 0 and cz.counts(iloc)[1] > 0:
                return -1
            for r in rr.tolist():
                if int(cz.ci[r, CA.CI_EFF]) == CA.EF_SET and int(cz.ci[r, CA.CI_PBLOCK]) == 1 and int(cz.ci[r, CA.CI_RPASS]) == 1:
                    return r
        return -1

    def _transfer_rule(self, s: int, ctx: PL.Ctx, a: int, k: int, r: int, carry_opts: list, hk: np.ndarray, goal_k: int,
                       bit_next: list) -> None:
        cz = self.cz
        row = cz.ci[r]
        typ = int(row[CA.CI_EFF])
        ctx.ix_type[a, k] = typ
        if typ == CA.EF_SET:
            res = int(row[CA.CI_RES])
            if int(row[CA.CI_PH]) == hk[k]:
                ctx.ix_new[a, k] = self._ensure_proto_hash(s, res)
            elif k == goal_k:
                ctx.ix_new[a, k] = PL.VIRT_GOAL
            elif int(row[CA.CI_RPASS]) == 1:
                ctx.ix_new[a, k] = PL.VIRT_PASS
            else:
                ctx.ix_type[a, k] = CA.EF_NONE
        gk, gv = int(row[CA.CI_GK]), int(row[CA.CI_GV])
        okv = np.ones(PL.PC + 1, dtype=bool)
        if gk == CA.G_CARRY_EQ:
            okv[:] = False
            pgv = self._pairs_of(s, gv)
            pgv_nz = pgv[pgv != 0]
            for kc in carry_opts:
                hc = hk[kc]
                if hc == gv:
                    okv[kc + 1] = True
                else:
                    phc = self._pairs_of(s, hc)
                    sh_g = self.cfg.backend != 2 and pgv_nz.size > 0 and np.intersect1d(phc[phc != 0], pgv_nz).size > 0
                    okv[kc + 1] = bool(self._v1p(s, hc, int(row[CA.CI_PH])) >= V1_ACCEPT or sh_g)
        elif gk == CA.G_CARRY_NONE:
            okv[:] = False
            okv[0] = True
        ctx.ix_ok[a, k] = okv
        scol, sph = int(row[CA.CI_SCOL]), int(row[CA.CI_SPH])
        if scol >= 0 and bit_next[0] < CA.V2_BITS:
            b = bit_next[0]
            placed = False
            psph = self._pairs_of(s, sph)
            psph_nz = psph[psph != 0]
            for a2 in np.flatnonzero(self.cz.ix_col[s, : ctx.na] == scol).tolist():
                for k2 in carry_opts:
                    h2 = int(hk[k2])
                    if h2:
                        pa2 = self._pairs_of(s, h2)
                        sh2 = self.cfg.backend != 2 and psph_nz.size > 0 and np.intersect1d(pa2[pa2 != 0], psph_nz).size > 0
                        if self._sim(pa2, psph, h2, sph) >= self._role_thr(pa2, psph) or sh2:
                            ctx.ix_set[a2, k2] |= 1 << b
                            placed = True
            if placed:
                bit_next[0] += 1
                ctx.ix_need[a, k] |= 1 << b

    def _ix_candidates(self, s: int, ctx: PL.Ctx) -> np.ndarray:
        """Raw actions that may be interactions: non-terminal and identity on the focal wherever known."""
        na = ctx.na
        out = np.zeros(na, dtype=bool)
        for a in range(na):
            if ctx.commit.size and ctx.commit[a]:
                continue
            c = int(ctx.act_c[a])
            if c < 0:
                out[a] = True
                continue
            kn = ctx.known[a, : ctx.nst]
            if not kn.any():
                out[a] = True
                continue
            vs = np.flatnonzero(kn)
            out[a] = bool(np.all(ctx.T[c, vs] == vs) and not np.any(ctx.Dw[c, vs]))
        if self.kin.s_par[s, :na].any():
            out |= (self.kin.s_par[s, :na] > 0) & ~ctx.commit[:na]
        return out

    # ------------------------------------------------------------------ context assembly
    def _refresh_effects(self, s: int, p) -> None:
        """Per-prototype contact predictions (k_f, k_p, novel) for every prototype of the scope."""
        npro, _, _ = self._p_table(s)
        self._batch_predict(s, p, npro)
        kfp = np.zeros((PL.PC, 2, 2), dtype=np.int64)
        kfp[:, :, 0] = 1
        novel = np.zeros((PL.PC, 2), dtype=bool)
        for k in range(1, min(npro, PL.VIRT_GOAL)):
            for b in (0, 1):
                f_, p_, nv_ = self._effect_pattern(s, p, k, b)
                kfp[k, b] = (f_, p_)
                novel[k, b] = bool(nv_)
        self._kfp, self._novel = kfp, novel
        self._kp_any = (kfp[:, :, 1] != 0).any(axis=1)
        self._blk = (kfp[:, :, 0] == 0).all(axis=1)

    def _build_ctx(self, s: int, p) -> PL.Ctx:
        kin = self.kin
        ctx = PL.Ctx()
        self._ctx_seq += 1
        ctx.ctx_id = self._ctx_seq
        act_c, T, Dw, known, nd, nst, _ = kin.model(s)
        self.stats[ST_INFER] += 1
        na, d = int(kin.s_meta[s, 0]), p.d
        ctx.d, ctx.na, ctx.nst, ctx.ncols = d, na, max(nst, 1), NULL + 1
        ctx.act_c = act_c[:na].copy()
        ctx.T = T
        ctx.Dw = Dw
        ctx.known = known[:na, : ctx.nst].copy()
        ctx.nd = nd[:na, : ctx.nst].copy()
        kc = np.zeros((NULL + 1, ctx.nst), dtype=bool)
        for a in range(na):
            if act_c[a] >= 0:
                kc[act_c[a]] |= ctx.known[a]
        kc[NULL] = True
        ctx.known_col = kc
        ctx.commit = kin.s_ar[s, :na] == 2
        npro, pkey_s, _ = self._p_table(s)
        self._refresh_effects(s, p)
        ctx.kfp = self._kfp.copy()
        ctx.novel = self._novel.copy()
        ctx.kfp[PL.VIRT_PASS] = (1, 0)
        ctx.kfp[PL.VIRT_GOAL] = (1, 0)
        # a state produced by a set-state interaction is untested until the focal tries to enter it: the contact
        # prediction its shared attribute codes inherit from the old state does not apply (opening hypothesis)
        for k in self._result_protos(s):
            if 0 < k < PL.VIRT_GOAL:
                for b in (0, 1):
                    if self.ep_eff[k, b] < 0 and not self.kin.p_seen[s, k, b] and not self.ep_seen[k, b]:
                        ctx.kfp[k, b] = (1, 0)
                        ctx.novel[k, b] = True
        ctx.cls = np.where(ctx.kfp[:, :, 0] == 1, PL.CL_PASS, PL.CL_BLOCK)
        ctx.pass_any = (ctx.cls == PL.CL_PASS).any(axis=1)
        if self.qm != PM_ASTAR:
            self._sync_analogy(s, p, pass_any=ctx.pass_any)
        # active entities and the static map (every other positioned non-focal entity)
        ai = self._act_idx(p)
        ctx.ne = int(self.act_e.size)
        acts = set(int(x) for x in ai[ai >= 0].tolist())
        if self.qm != PM_ASTAR:
            self._proto_count = np.bincount(self.ent_proto, minlength=PROTO_CAP)
        ents = np.flatnonzero((p.haspos > 0) & (np.arange(p.n) != p.f))
        if d == 0:
            ents = ents[:0]
        st = np.asarray([e for e in ents.tolist() if e not in acts], dtype=np.int64)
        o = np.argsort(p.pkey[st], kind="stable") if st.size else np.zeros(0, dtype=np.int64)
        ctx.s_keys = p.pkey[st][o] if st.size else np.zeros(0, dtype=np.int64)
        ctx.s_proto = self.ent_proto[st][o] if st.size else np.zeros(0, dtype=np.int64)
        tabs = [self.ovr, self.ovr_ep] if self.cfg.use_override else []
        pk = np.zeros(PL.PC, dtype=np.int64)
        pk[:PROTO_CAP] = pkey_s
        surf, loc, locv, disc, portal, hazard, _ = OV.dense_tables(tabs, s, pk, npro, NULL + 1, ctx.nst)
        ctx.surf, ctx.loc, ctx.locv, ctx.disc, ctx.hazard = surf, loc, locv, disc, hazard
        if d == 0:
            for tab in tabs:
                hs, ops, nh = tab.state_rows(s)
                for h_, op_, n_ in zip(hs.tolist(), ops.tolist(), nh.tolist()):
                    u = self._planner_state_of_hash(s, h_)
                    w = self._planner_state_of_hash(s, n_)
                    if 0 <= op_ <= NULL and 0 <= u < ctx.nst and 0 <= w < ctx.nst:
                        ctx.disc[0, op_, u] = w
        ctx.exit_pos = np.zeros((PL.PC, D_MAX), dtype=np.int64)
        ctx.has_exit = np.zeros(PL.PC, dtype=bool)
        pu, pv = [], []
        for k in np.flatnonzero(portal).tolist():
            hit = np.flatnonzero((p.ehash == int(portal[k])) & (p.haspos > 0))
            if hit.size == 1:
                ctx.exit_pos[k] = p.pos[int(hit[0])]
                ctx.has_exit[k] = True
                for e in np.flatnonzero((self.ent_proto == k) & (p.haspos > 0)).tolist():
                    pu.append(p.pos[e])
                    pv.append(p.pos[int(hit[0])])
        ctx.portal_u = np.asarray(pu, dtype=np.int64).reshape(-1, D_MAX)
        ctx.portal_v = np.asarray(pv, dtype=np.int64).reshape(-1, D_MAX)
        if self.cfg.use_override:
            ex = OV.exact_rows(self.ovr_ep, s)
            o2 = np.argsort(ex[:, 0], kind="stable")
            ctx.ex_in = ex[o2, 0]
            ctx.ex_out = np.zeros((ex.shape[0], D_MAX), dtype=np.int64)
            for i in range(ex.shape[0]):
                ctx.ex_out[i] = PL.unpack(int(ex[o2[i], 1]), d)
            ctx.has_loc_ovr = bool(np.any(ctx.loc != 0) or np.any(ctx.disc >= 0))
            ctx.has_surf_ovr = bool(np.any(ctx.surf != 0))
            ctx.has_slide = bool(np.any(ctx.surf == OV.M_SLIDE))
            ctx.has_portal = bool(np.any(ctx.has_exit))
            ctx.has_hazard = bool(np.any(ctx.hazard))
        # interactions
        ctx.ix_cand = self._ix_candidates(s, ctx)
        # an interaction action that left the focal in place wherever it was observed (or mapped from a canonical
        # interaction column) is planned as in-place at the focal states where it was not tried yet
        ctx.known_obs = ctx.known.copy()  # observed (or aligned) knowledge: completeness, probing, closure
        ix_seen = self.cz.ix_col[s, :na] >= 0
        for i in self.cz.scope_contexts(s).tolist():
            ai_ = int(self.cz.cx_meta[i, 1])
            if 0 <= ai_ < na and (int(self.cz.cx_eff[i, 2]) > 0 if self.qm == PM_ASTAR else self.cz.counts(i)[0] > 0):
                ix_seen[ai_] = True
        idn = ctx.ix_cand & ((ctx.known[:, : ctx.nst].any(axis=1) & ~ctx.known[:, : ctx.nst].all(axis=1)) | ix_seen)
        if idn.any():
            ctx.T = ctx.T.copy()
            ctx.T[NULL, : ctx.nst] = np.arange(ctx.nst)
            for a in np.flatnonzero(idn).tolist():
                c = int(ctx.act_c[a])
                if c < 0:
                    c = NULL
                    ctx.act_c[a] = NULL
                un = np.flatnonzero(~ctx.known[a, : ctx.nst])
                if un.size:
                    ctx.T[c, un] = un
                    ctx.known[a, un] = True
                    ctx.known_col[c, un] = True
        lr = self.cz.loc_col[s, :na].copy()
        for a in range(na):
            if lr[a] < 0 and int(self.cz.loc_rs[s, a]) >= 0:
                vl = kin.canon_state(s, int(self.cz.loc_rs[s, a]))
                if 0 <= vl < ctx.nst:
                    off = self.cz.loc_off[s, a]
                    acts_l = [b for b in range(na) if int(act_c[b]) >= 0 and ctx.known[b, vl] and off.any()
                              and np.array_equal(Dw[int(act_c[b]), vl], off)]
                    if acts_l:
                        lr[a] = int(acts_l[0])
                        if self._persist_ok(s):
                            self.cz.loc_col[s, a] = int(acts_l[0])
        if self.qm == PM_ASTAR and int(self.cz.ix_ent[s]) >= 0:
            rc_ = self.cz.canon_rows(int(self.cz.ix_ent[s]))
            if rc_.size:
                for a in range(na):
                    if lr[a] < 0 and int(self.cz.ix_col[s, a]) >= 0:
                        hr = rc_[self.cz.ci[rc_, CA.CI_COL] == int(self.cz.ix_col[s, a])]
                        if hr.size and int(self.cz.ci[int(hr[0]), CA.CI_LOC]) >= 0:
                            cl = int(self.cz.ci[int(hr[0]), CA.CI_LOC])
                            for b in range(na):
                                if lr[b] >= 0 and int(self.cz.ix_col[s, b]) >= 0:
                                    hb = rc_[self.cz.ci[rc_, CA.CI_COL] == int(self.cz.ix_col[s, b])]
                                    if hb.size and int(self.cz.ci[int(hb[0]), CA.CI_LOC]) == cl:
                                        lr[a] = int(lr[b])
                                        break
        if self.qm == PM_ASTAR and int(self.cz.ix_ent[s]) >= 0 and not int(kin.s_ident[s]) and np.any(lr >= 0):
            rc_ = self.cz.canon_rows(int(self.cz.ix_ent[s]))
            if rc_.size:
                locs_all = self.cz.ci[rc_, CA.CI_LOC]
                u_loc = np.unique(locs_all[locs_all >= 0])
                if u_loc.size == 1:
                    b_loc = int(lr[lr >= 0][0])
                    for a in range(na):
                        if lr[a] < 0 and (int(self.cz.ix_col[s, a]) >= 0 or ctx.ix_cand[a]):
                            lr[a] = b_loc
        if self.qm != PM_ASTAR and np.any(lr >= 0):
            # Locus hypothesis for unbound unary interaction verbs (no causal-model observations in this scope yet):
            # the most common locus of the verbs already bound here, so predicted transitions are simulated at a cell
            # instead of as self-loops. A verb's own observed locus replaces the hypothesis once it binds.
            bound = np.zeros(na, dtype=bool)
            for ci in self.cz.scope_contexts(s).tolist():
                a_i = int(self.cz.cx_meta[ci, 1])
                if 0 <= a_i < na and sum(self.cz.counts(ci)) > 0:
                    bound[a_i] = True
            vals, cnts = np.unique(lr[lr >= 0], return_counts=True)
            b_loc = int(vals[int(np.argmax(cnts))])
            for a in range(na):
                if (lr[a] < 0 and ctx.ix_cand[a] and not bound[a]
                        and (a >= p.partner.size or int(p.partner[a]) < 0)):
                    lr[a] = b_loc
        ctx.locc = np.where(lr >= 0, act_c[np.clip(lr, 0, na - 1)], -1).astype(np.int64)
        ctx.part = np.full(na, -1, dtype=np.int64)
        for a in range(na):
            e = int(p.partner[a]) if a < p.partner.size else -1
            if e >= 0:
                hit = np.flatnonzero(ai == e)
                ctx.part[a] = int(hit[0]) if hit.size else -1
        ctx.forbid = self._forbid.copy() if self._forbid.size == na else np.zeros(na, dtype=bool)
        protos = sorted(set(int(self.ent_proto[e]) for e in ai[ai >= 0].tolist()) | set(self._result_protos(s)))
        protos = [k for k in protos if 0 < k < PL.VIRT_GOAL]
        trial_pending = self.trial_mode != TRIAL_NONE and not self.trial_done
        self._ix_rules(s, p, ctx, protos, trial_pending)
        self._coupled(s, ctx, protos)
        # goals
        ctx.goal_kind = PL.GK_FOCAL_POS if p.goal_kind in (GK_POS, GK_PROMPT) else (PL.GK_FOCAL_ATTR if p.goal_kind == GK_ATTR else -1)
        ctx.goal_pos = p.goal_pos.copy()
        ctx.goal_states = np.zeros(ctx.nst, dtype=bool)
        rank_scope = bool(kin.aligned(s) and int(kin.s_mode[s]) == 1)
        ms = kin.rank_model(s)[1] if rank_scope else ctx.nst
        if p.goal_kind == GK_ATTR and p.goal_ent >= 0 and p.goal_ent != p.f:
            ctx.goal_kind = PL.GK_ENT
            hit = np.flatnonzero(ai == p.goal_ent)
            ctx.goal_j = int(hit[0]) if hit.size else -1
            gk_ = self._ensure_proto_hash(s, int(p.goal_hash))
            if 0 < gk_ < PL.PC:
                ctx.goal_protos[gk_] = True
            ctx.goal_protos[PL.VIRT_GOAL] = True
        elif p.goal_kind == GK_ATTR:
            rs = kin.state_slot(s, p.goal_hash, create=False)
            vg = kin.canon_state(s, rs)
            if vg >= 0:
                ctx.goal_states[vg] = True
            elif kin.aligned(s):
                for v in range(min(ctx.nst, ms)):
                    ctx.goal_states[v] = kin.raw_of(s, v) < 0
        if p.goal_kind == GK_PROMPT:
            self._prompt_goal(p, ctx, ai)
        if self._event[0] >= 0:
            ctx.goal_kind = PL.GK_EVENT
            ctx.ev_a, ctx.ev_k = int(self._event[0]), int(self._event[1])
        ctx.rank_h = rank_scope
        ctx.goal_ranks = np.flatnonzero(ctx.goal_states[:ms]) if rank_scope else np.zeros(0, dtype=np.int64)
        ctx.use_ovr_sweep = bool(self.cfg.use_override)
        mv = known[:na, : ctx.nst]
        cols = np.clip(act_c[:na], 0, NULL)
        D_all = Dw[cols][:, : ctx.nst][mv]
        D_all = D_all[np.any(D_all != 0, axis=1)]
        ctx.disp_set = np.unique(D_all, axis=0) if D_all.size else np.zeros((0, D_MAX), dtype=np.int64)
        ctx.vmax = float(np.abs(ctx.disp_set).sum(axis=1).max()) if ctx.disp_set.shape[0] else 1.0
        if rank_scope:
            stp = np.abs(kin.steps_of(int(kin.s_canon[s]))[np.clip(act_c[:na], 0, NULL)])
            stp = stp[(act_c[:na] >= 0) & ~ctx.commit]
            ctx.vmax = float(max(int(stp.max()) if stp.size else 1, 1))
        ctx.disp_rank = int(np.linalg.matrix_rank(ctx.disp_set[:, :d].astype(np.float64))) if d and ctx.disp_set.shape[0] else 0
        self._barriers(ctx, p, ai)
        self.stats[ST_CTX] += 1
        return ctx

    def _result_protos(self, s: int) -> list[int]:
        """Prototypes that interactions of this scope can produce (set-state results, coupled side effects)."""
        cz = self.cz
        out = []
        for i in cz.scope_contexts(s).tolist():
            typ_, res_ = cz.effect(i)
            if typ_ == CA.EF_SET and cz.counts(i)[0] > 0:
                k = self._ensure_proto_hash(s, res_)
                if k > 0:
                    out.append(k)
        if self.cfg.use_override:
            for tab in (self.ovr, self.ovr_ep):
                _, _, tg, nw, _ = tab.coupled_rows(s)
                for h in nw.tolist():
                    k = self._ensure_proto_hash(s, int(h))
                    if k > 0:
                        out.append(k)
        return out

    def _coupled(self, s: int, ctx: PL.Ctx, protos: list[int]) -> None:
        """COUPLED override rows as (action, partner proto, carried proto + 1, target proto, new proto) entries."""
        ca, ck, kc_, ct, cn = [], [], [], [], []
        hz_keys: list[int] = []
        if self.cfg.use_override:
            _, pkey_s, _ = self._p_table(s)
            hk = [(k, int(pkey_s[k])) for k in protos]
            for tab in (self.ovr, self.ovr_ep):
                ph, op, tg, nw, hz = tab.coupled_rows(s)
                for q in range(ph.size):
                    kt = self._ensure_proto_hash(s, int(tg[q]))
                    kn = self._ensure_proto_hash(s, int(nw[q]))
                    if kt <= 0 or kn <= 0:
                        continue
                    if bool(hz[q]) and kn < PL.PC:
                        # a hazardous side-effect state is a dead end: blocking, and no interaction undoes it
                        ctx.kfp[kn] = (0, 0)
                        ctx.cls[kn] = PL.CL_BLOCK
                        ctx.pass_any[kn] = False
                        ctx.ix_type[:, kn] = CA.EF_NONE
                        ctx.ix_new[:, kn] = 0
                        ctx.ix_ok[:, kn, :] = False
                        ctx.ix_ok_base[:, kn, :] = False
                    for k, h in hk:
                        for kc, hc in [(-1, 0)] + hk:
                            if OV.OverrideTable.pair_hash(h, hc) == int(ph[q]):
                                ca.append(int(op[q]))
                                ck.append(k)
                                kc_.append(kc + 1)
                                ct.append(kt)
                                cn.append(kn)
                                if bool(hz[q]) and 0 <= int(op[q]) < ctx.na and 0 < k < PL.PC:
                                    # a context that triggers a hazardous coupled outcome is vetoed in planning and exploration
                                    ctx.ix_set[int(op[q]), k] = 0
                                    if 0 <= kc + 1 <= PL.PC:
                                        ctx.ix_ok[int(op[q]), k, kc + 1] = False
                                        ctx.ix_ok_base[int(op[q]), k, kc + 1] = False
                                    hz_keys.append(int(PL.ix_key(np.array([int(op[q])]), np.array([k]), np.array([kc + 1]))[0]))
        if hz_keys:
            settable = int(np.bitwise_or.reduce(ctx.ix_set.reshape(-1))) if ctx.ix_set.size else 0
            ctx.ix_need &= settable  # bits no remaining non-hazardous setter can set are dropped
        ctx.ix_haz_keys = np.asarray(hz_keys, dtype=np.int64)
        ctx.cp_a, ctx.cp_k, ctx.cp_kc = (np.asarray(x, dtype=np.int64) for x in (ca, ck, kc_))
        ctx.cp_tgt, ctx.cp_new = np.asarray(ct, dtype=np.int64), np.asarray(cn, dtype=np.int64)
        self.stats[ST_COUPLED] = max(int(self.stats[ST_COUPLED]), len(ca))

    def _barriers(self, ctx: PL.Ctx, p, ai: np.ndarray) -> None:
        """Closed openable barriers for h_rel: active entities that block the focal and have a set-state interaction
        whose result is passable; their guards' carried prototypes; sweep walls = every blocking active entity that
        cannot be acquired (acquirable items may be removed, so passing them stays a lower bound)."""
        bj, bc, bk, bf, walls = [], [], [], [], []
        for j in range(ctx.ne):
            e = int(ai[j])
            if e < 0 or not int(p.haspos[e]) or ctx.d == 0:
                continue
            k = int(self.ent_proto[e])
            if not (0 < k < PL.PC) or ctx.cls[k].max() != PL.CL_BLOCK:
                continue
            acq = bool(np.any(ctx.ix_type[:, k] == CA.EF_ACQUIRE))
            opens = np.flatnonzero((ctx.ix_type[:, k] == CA.EF_SET)
                                   & (ctx.cls[np.clip(ctx.ix_new[:, k], 0, PL.PC - 1), 1] == PL.CL_PASS))
            if opens.size and not acq:
                okm = ctx.ix_ok[opens, k].any(axis=0)
                bj.append(j)
                bc.append(k)
                bk.append(okm)
                bf.append(bool(okm[0]))
                walls.append(int(p.pkey[e]))
            elif not acq and ctx.cls[k].min() == PL.CL_BLOCK:
                walls.append(int(p.pkey[e]))
        ctx.bar_j = np.asarray(bj, dtype=np.int64)
        ctx.bar_closed = np.asarray(bc, dtype=np.int64)
        ctx.bar_key = np.asarray(bk, dtype=bool).reshape(-1, PL.PC + 1)
        ctx.bar_free = np.asarray(bf, dtype=bool)
        ctx.bar_front = np.ones(len(bj), dtype=bool)
        if (len(bj) >= 2 and ctx.goal_kind == PL.GK_FOCAL_POS and ctx.vmax <= 1.0 + 1e-9
                and not ctx.has_portal and not ctx.has_slide and not ctx.ex_in.size and ctx.disp_rank == ctx.d):
            imp = (~ctx.pass_any[ctx.s_proto]) & (ctx.surf[ctx.s_proto, ctx.ncols] != OV.M_SLIDE) & (~ctx.has_exit[ctx.s_proto])
            blk = set(ctx.s_keys[imp].tolist()) | {int(p.pkey[int(ai[j])]) for j in bj}
            gk = int(pack_pos(ctx.goal_pos[None, :], ctx.d)[0])
            f0 = p.pos[p.f].copy()
            k0 = int(pack_pos(f0[None, :], ctx.d)[0])
            vis = {k0}
            que = [f0]
            head = 0
            hit_g = k0 == gk
            while head < len(que) and len(vis) < 256 and not hit_g:
                cur = que[head]
                head += 1
                for di in range(ctx.d):
                    for sgn in (1, -1):
                        nb = cur.copy()
                        nb[di] += sgn
                        nk = int(pack_pos(nb[None, :], ctx.d)[0])
                        if nk == gk:
                            hit_g = True
                            break
                        if nk not in blk and nk not in vis:
                            vis.add(nk)
                            que.append(nb)
                    if hit_g:
                        break
            if head == len(que) and not hit_g:
                fr = np.zeros(len(bj), dtype=bool)
                for qi, j in enumerate(bj):
                    bp = p.pos[int(ai[j])]
                    for di in range(ctx.d):
                        for sgn in (1, -1):
                            nb = bp.copy()
                            nb[di] += sgn
                            if int(pack_pos(nb[None, :], ctx.d)[0]) in vis:
                                fr[qi] = True
                if fr.any():
                    ctx.bar_front = fr
        ctx.acq_ok = np.any(ctx.ix_type == CA.EF_ACQUIRE, axis=0)
        ctx.h_bar = True
        self._sweep_walls = np.asarray(sorted(walls), dtype=np.int64)

    def _planner_state_of_hash(self, s: int, h: int) -> int:
        rs = self.kin.state_slot(s, int(h), create=False)
        return self.kin.canon_state(s, rs)

    @staticmethod
    def _costs_only_rose(a: PL.Ctx, b: PL.Ctx) -> bool:
        """True when the new model can only lengthen position-level paths (no new moves, passages or shortcuts)."""
        if a.d != b.d or a.d == 0 or not np.array_equal(a.disp_set, b.disp_set) or a.goal_kind != b.goal_kind:
            return False
        if not np.array_equal(a.goal_pos, b.goal_pos) or not np.array_equal(a.s_keys, b.s_keys):
            return False
        if np.any(~a.pass_any & b.pass_any) or np.any(a.hazard & ~b.hazard):
            return False
        if np.any(b.has_exit & ~a.has_exit) or not np.array_equal(a.surf[:, -1] == OV.M_SLIDE, b.surf[:, -1] == OV.M_SLIDE):
            return False
        return b.ex_in.size == a.ex_in.size

    @staticmethod
    def _sweep_inputs_equal(a: PL.Ctx, b: PL.Ctx) -> bool:
        """Same goal, translation set, static map, passability, hazards, slides and portal exits (d > 0)."""
        if a.d != b.d or a.d == 0 or a.goal_kind != b.goal_kind or a.ncols != b.ncols or a.cls.shape != b.cls.shape:
            return False
        pairs = ((a.goal_pos, b.goal_pos), (a.disp_set, b.disp_set), (a.s_keys, b.s_keys), (a.s_proto, b.s_proto),
                 (a.pass_any, b.pass_any), (a.hazard, b.hazard), (a.has_exit, b.has_exit), (a.exit_pos, b.exit_pos),
                 (a.surf[:, -1], b.surf[:, -1]), (a.novel, b.novel))
        return all(x.shape == y.shape and np.array_equal(x, y) for x, y in pairs)

    def _ctx_version(self, s: int, p) -> tuple:
        ai = self._act_idx(p)
        sig = tuple(int(self.ent_proto[e]) if e >= 0 else -1 for e in ai.tolist())
        base = (int(self.kin.version[s]), int(self.ovr.version[0]), int(self.ovr_ep.version[0]), self.ep_eff_ver,
                int(self.kin.sl_n[0]), len(self.kin.pend), int(self.kin.c_version[0]), int(self.cz.version[0]), sig,
                self.trial_mode, self.trial_done, int(self._event[0]), int(self._event[1]), self.pr_choice,
                tuple(self._forbid.tolist()),)
        if self.qm != PM_ASTAR:
            return base + (int(self._p_table(s)[0]), int(self.dyna_cnt[DC_ANA_UPDATES]))
        return base

    def _ensure_ctx(self, s: int, p) -> PL.Ctx:
        ctx = self._ensure_ctx_full(s, p)
        self._ix_dynamic(ctx)
        return ctx

    def _ensure_ctx_full(self, s: int, p) -> PL.Ctx:
        ver = self._ctx_version(s, p)
        if self.ctx is None or ver != self.ctx_ver:
            old = self.ctx
            self.ctx = self._build_ctx(s, p)
            self.ctx_ver = ver
            if self.cfg.sweep and self.qm == PM_ASTAR:
                if old is not None and self._sweep_inputs_equal(old, self.ctx) and np.array_equal(self._sweep_walls, self.sweep.block_keys):
                    return self.ctx
                if old is not None and self._costs_only_rose(old, self.ctx):
                    self.sweep.keep_lower_bounds()
                else:
                    self.sweep.drop_lower_bounds()
                self.sweep.start(self.ctx, self._sweep_walls)
        return self.ctx

    # ------------------------------------------------------------------ the factored node
    def _node(self, p, s: int) -> tuple:
        rs = self.kin.state_slot(s, p.focal_hash, create=self._learn_live(s))
        v = self.kin.canon_state(s, rs)
        ai = self._act_idx(p)
        ne = self.act_e.size
        es = np.zeros((1, NE_ACT), dtype=np.int64)
        ep = np.full((1, NE_ACT, D_MAX), PL.POS_NONE, dtype=np.int64)
        car = -1
        for j in range(ne):
            e = int(ai[j])
            if e < 0:
                continue
            es[0, j] = int(self.ent_proto[e])
            if int(p.haspos[e]):
                ep[0, j] = p.pos[e]
            if e == p.carry:
                car = j
        v2 = 0
        ctx = self.ctx
        for a, k in zip(self.ep_exec_a, self.ep_exec_k):
            if ctx is not None and a < ctx.ix_set.shape[0] and 0 <= k < PL.PC:
                v2 |= int(ctx.ix_set[a, k])
        return (p.pos[p.f].copy()[None, :], np.array([v], dtype=np.int64), np.array([car], dtype=np.int64), es, ep,
                np.array([v2], dtype=np.int64))

    def _learn_live(self, s: int) -> bool:
        return bool(self.cfg.learn_transitions) and (not self.weights_frozen or s == EPH)

    # ------------------------------------------------------------------ action selection
    def select(self, obs) -> int:
        t0 = time.perf_counter()
        self.ctl = CT_NONE
        q_sup = False
        enc = IO.encode(obs)
        sc_p = float(self.pos_scale[self.scope]) if (self.qm != PM_ASTAR and self.scope >= 0) else 1.0
        p = self._perceive(enc, pos_scale=sc_p)
        first = self.scope < 0
        if first:
            self.scope = self._enter_scope(p)
        s = self.scope
        if self.qm != PM_ASTAR:
            if p.is_cont and abs(float(self.pos_scale[s]) - 1.0) <= 1e-9:
                self.pos_scale[s] = float(p.pos_scale)
            elif abs(float(self.pos_scale[s]) - 1.0) > 1e-9 and abs(sc_p - float(self.pos_scale[s])) > 1e-9:
                p = self._perceive(enc, pos_scale=float(self.pos_scale[s]))
        self._protos(s, p)
        if first:
            self._refresh_effects(s, p)
            if self.qm != PM_ASTAR:
                self._sync_analogy(s, p)
            self._select_active(s, p)
        live = self._learn_live(s)
        if p.trial_reset:
            self.ep[EP_TRIALS] += 1
            if live:
                self.kin.s_trial[s] = 1
            if self.ep[EP_STEPS] > 0:
                self._new_trial()
                sc_t = float(self.pos_scale[s]) if self.qm != PM_ASTAR else 1.0
                p = self._perceive(IO.encode(obs), pos_scale=sc_t)
                if p.goal_kind == GK_PROMPT:
                    # a new prompt trial: record the finished one immediately; refresh + Adam run at episode end
                    self._end_prompt(s)
                    self.pr_choice, self.pr_scene, self.pr_entered, self.pr_reward = -1, None, -1, 0
                    self._protos(s, p)
                    self._refresh_effects(s, p)
                    self._select_active(s, p)
                    self._choose_referent(s, p)
        self.kin.state_slot(s, p.focal_hash, create=live, cv=p.cv[p.f])
        self.kin.focal_invariant(s, p.xd[p.f], live)
        self.kin.opt = p.goal_kind == GK_MAX_VAL
        if self.chem_c < 0 and self._chem_entry(s) >= 0:
            self._chem_init(s)
        if first and self.cfg.use_align and int(self.cz.ix_ent[s]) < 0 and self.qm == PM_ASTAR:
            if (self.kin.aligned(s) and self.cz.canon_rows(int(self.kin.s_canon[s])).size
                    and self._scene_matches_canon(s, p, int(self.kin.s_canon[s]))):
                self.cz.ix_ent[s] = int(self.kin.s_canon[s])
            if (not int(self.kin.s_ident[s]) and np.any((p.arity == 2) & (p.term == 0))
                    and self.cz.scope_contexts(s).size == 0):
                self.map_partner_roles(s, p)
        if first and p.goal_kind == GK_PROMPT:
            self._choose_referent(s, p)
        self._controller(s, p, first)
        if self.qm != PM_ASTAR:
            self._sync_analogy(s, p)
            self._dyna_begin_step(p)
        ctx = self._ensure_ctx(s, p)
        nd = self._node(p, s)
        self._nd_cur = nd
        if self.qm != PM_ASTAR and not self.dyna.has_init:
            self.dyna.set_init_entities(nd[3][0], nd[4][0], ctx.ne)
        v = int(nd[1][0])
        self._focal_hash = p.focal_hash
        pops = self.sweep.step(ctx, PL.B_SWEEP) if (self.cfg.sweep and self.qm == PM_ASTAR) else 0
        self.stats[ST_SWEEP_POPS] += pops
        self.ep[EP_SWEEP_POPS] += pops
        self.stats[ST_MAX_SWEEPS_STEP] = max(int(self.stats[ST_MAX_SWEEPS_STEP]), pops)
        if self.ep[EP_ALIGN_DONE] < 0 and self.kin.complete(ctx.known_obs, ctx.act_c, ctx.na, ctx.nst) and v >= 0:
            self.ep[EP_ALIGN_DONE] = self.ep[EP_STEPS]
        if self.ep[EP_IDENTIFIED] < 0 and self.kin.aligned(s) and self.kin.identified(s):
            self.ep[EP_IDENTIFIED] = self.ep[EP_PROBES]
        a = -1
        if p.goal_kind == GK_MAX_VAL:
            a = self._value_action(p, s, ctx, nd, v)
            self.ctl = CT_VALUE
        else:
            a = self._wait_action(s, ctx, nd)
            if a >= 0:
                self.ctl = CT_WAIT
            closing = (self._learn_live(s) and self.cfg.canon_write and not self.kin.aligned(s)
                       and not self._closure_ready(s) and not self.weights_frozen)
            need_kc = closing and (p.d > 0 or (self._verified_ix(s) and (int(p.budget) <= 0 or int(p.budget) > 6)))
            has_ix_prior = self._has_ix_prior(s)
            exploit = ((self._navigable(s, ctx, v) and not need_kc)
                       or (v >= 0 and ctx.goal_kind in (PL.GK_ENT, PL.GK_EVENT)
                           and (not need_kc or has_ix_prior or ctx.goal_kind == PL.GK_EVENT)))
            if a < 0 and not self._following(ctx, nd):
                gp_loc = self._local_gen_probe(p, s, ctx, nd, v)
                all_d = (p.d > 0 and self._navigable(s, ctx, v) and has_ix_prior
                         and all(bool((ctx.disp_set[:, di] > 0).any() and (ctx.disp_set[:, di] < 0).any()) for di in range(p.d)))
                if gp_loc >= 0:
                    a = gp_loc
                elif exploit and self.qm:
                    qa_pre = self._dyna_consult(ctx, nd, PL.XT_GOAL)
                    need_hit_d0 = (ctx.d == 0 and not self.kin.complete(ctx.known_obs, ctx.act_c, ctx.na, ctx.nst))
                    if qa_pre >= 0 and (not need_hit_d0 or self.kin.aligned(s)):
                        a = qa_pre
                        q_sup = True
                        self.ctl = CT_Q_GOAL
                    elif all_d:
                        a = -1
                    elif self._unranked(s, v):
                        a = self._link_action(p, s, ctx, nd)
                    else:
                        a = self._probe_action(p, s, ctx, nd, v)
                elif exploit and not self.qm and (self._goal_plan(ctx, nd) or self._goal_progress(ctx, nd) or all_d):
                    a = -1
                elif self._unranked(s, v):
                    a = self._link_action(p, s, ctx, nd)
                else:
                    a = self._probe_action(p, s, ctx, nd, v)
                if a >= 0 and not q_sup:
                    self.ctl = CT_PROBE
                    self.stats[ST_PROBES] += 1
                    self.ep[EP_PROBES] += 1
            if a >= 0:
                pass
            elif self.cfg.planner_lrta:
                a = self._lrta(ctx, nd, v)
                self.ctl = CT_LRTA
            else:
                a = self._plan_action(ctx, nd, v)
        if self.qm:
            self._dyna_end_select(s, p, ctx, nd, a)
        self.ep_ctl[self.ctl] += 1
        if int(self.ep_q[EQ_FIRST_CTL]) < 0:
            self.ep_q[EQ_FIRST_CTL] = self.ctl
        self.pre = (s, nd, a, p)
        self._focal_hash = p.focal_hash
        self.stats[ST_STEPS] += 1
        self.ep[EP_STEPS] += 1
        self._t_select = time.perf_counter() - t0
        return int(p.raw_acts[a])

    def _new_trial(self) -> None:
        """A trial reset inside the episode: plans and attempt keys restart; under clear_ep_on_trial_reset every
        episode-local table (chemistry belief, contacts, episode overrides, sweep, LRTA*) is cleared as well."""
        self._trial_reset_tables()
        if self.dyna is not None:
            self.dyna.reset_episode()
        self._dyna_e_eff = np.zeros((0, D), dtype=np.float64)
        self._dyna_focal_e = np.zeros(0, dtype=np.float64)
        if self.cfg.clear_ep_on_trial_reset:
            self.chem_c = -1
            self.chem_ok[...] = 0
            self.chem_null[...] = 0
            self.ep_eff[...] = -1
            self.ep_seen[...] = False
            self.ep_eff_ver += 1
            self.ovr_ep.clear()
            if self.sweep is not None:
                self.sweep.reset()
            self.lrta_key[:] = 0
            self.lrta_h[:] = 0.0
            self.lrta_n = 0
            self.kin.end_episode()

    # ------------------------------------------------------------------ interventional trial controller (V2)
    def _controller(self, s: int, p, first: bool) -> None:
        """Episode protocol for PROVISIONAL setter candidates (require_intervention = 1): an isolated active trial
        (execute c, no other candidate, then the target at t >= t_ref(c)) or a matched-delay control (no candidate and
        no IDENTIFIED setter before the target at t >= t_ref(c)); after the trial attempt the episode recovers."""
        na = int(self.kin.s_meta[s, 0])
        if first:
            self._forbid = np.zeros(na, dtype=bool)
            self._event = np.array([-1, -1], dtype=np.int64)
            self.trial_mode, self.trial_done = TRIAL_NONE, True
            if self.cfg.require_intervention and self._learn_live(s) and self.cfg.curiosity:
                self._schedule_trial(s)
        cz = self.cz
        forbid = np.zeros(na, dtype=bool)
        if self.cfg.require_intervention and int(cz.st_n[0]) > 0:
            rows = cz.st_meta[: int(cz.st_n[0])]
            confounded = (rows[:, 1] == s) & (rows[:, 4] == CA.CONFOUNDED)
            for row in rows[confounded]:
                act = int(row[2])
                partner = int(p.partner[act])
                if partner >= 0 and int(p.ehash[partner]) == int(row[3]):
                    forbid[act] = True
        if self.trial_mode == TRIAL_NONE or self.trial_done:
            self._forbid = forbid
            self._event = np.array([-1, -1], dtype=np.int64)
            return
        i, j = self.trial_tgt, self.trial_row
        for jj in cz.setter_rows(i).tolist():
            st = int(cz.st_meta[jj, 4])
            ac = int(cz.st_meta[jj, 2])
            if ac >= na:
                continue
            if self.trial_mode == TRIAL_ACTIVE and st == CA.PROVISIONAL and jj != j:
                forbid[ac] = True
            if self.trial_mode == TRIAL_CONTROL and (st == CA.PROVISIONAL or st == CA.IDENTIFIED):
                forbid[ac] = True
        a_c, h_c = int(cz.st_meta[j, 2]), int(cz.st_meta[j, 3])
        done_c = any(x == a_c and h == h_c for x, h in zip(self.ep_exec_a, self.ep_exec_h))
        if self.trial_mode == TRIAL_ACTIVE and not done_c:
            ev = (a_c, self._ensure_proto_hash(s, h_c))
        else:
            ev = (int(cz.cx_meta[i, 1]), self._ensure_proto_hash(s, int(cz.cx_meta[i, 2])))
            if self.trial_mode == TRIAL_ACTIVE:
                forbid[a_c] = False
        forbid[int(cz.cx_meta[i, 1])] = False
        self._forbid = forbid
        self._event = np.array(ev, dtype=np.int64)

    def _schedule_trial(self, s: int) -> None:
        cz = self.cz
        best = None
        for i in cz.scope_contexts(s).tolist():
            has_id = cz.identified(i).size > 0
            rows = [j for j in cz.setter_rows(i).tolist() if int(cz.st_meta[j, 4]) == CA.PROVISIONAL
                    and not (has_id and int(cz.st_cnt[j, 0]) == 0 and int(cz.st_cnt[j, 1]) >= 1)]
            if not rows:
                continue
            for j in rows:
                need_a, need_c = cz.wants_trial(j)
                k1, n1, k0, n0 = (int(x) for x in cz.st_cnt[j])
                ready_c = k1 >= CA.MIN_TRIALS and n0 < CA.MIN_TRIALS
                if need_c and (len(rows) == 1 and n0 < n1 or not need_a or ready_c):
                    cand = (0 if ready_c else 1, 0, n0, 1, j, i, TRIAL_CONTROL)
                elif need_a:
                    cand = (n1 - k1, -k1, n1, 0, j, i, TRIAL_ACTIVE)
                else:
                    continue
                if best is None or cand[:5] < best[:5]:
                    best = cand
        if best is None:
            return
        _, _, _, _, j, i, mode = best
        self.trial_mode, self.trial_row, self.trial_tgt, self.trial_done = mode, j, i, False
        self.ep[EP_TRIAL_MODE] = mode
        self.stats[ST_TRIALS] += 1

    def _wait_action(self, s: int, ctx: PL.Ctx, nd: tuple) -> int:
        """Matched delay: while a trial is pending, do not attempt the target before t_ref(c)."""
        if self.trial_mode == TRIAL_NONE or self.trial_done:
            return -1
        cz = self.cz
        i, j = self.trial_tgt, self.trial_row
        a_t = int(cz.cx_meta[i, 1])
        t = int(self.ep[EP_STEPS])
        if t >= cz.t_ref(j):
            return -1
        if self.trial_mode == TRIAL_ACTIVE:
            a_c, h_c = int(cz.st_meta[j, 2]), int(cz.st_meta[j, 3])
            if not any(x == a_c and h == h_c for x, h in zip(self.ep_exec_a, self.ep_exec_h)):
                return -1
        if self.qm:
            if self._dyna_consult(ctx, nd, PL.XT_GOAL) != a_t:
                return -1
        else:
            nxt = int(self.plan_a[self.plan_i]) if (self.plan_goal and self.plan_i < self.plan_a.size) else -1
            acts, _, out, _, _ = self._goal_search(ctx, nd)
            if nxt != a_t and not (acts.size == 1 and int(acts[0]) == a_t and out == PL.EX_GOAL):
                return -1
        for a in range(ctx.na):
            if a == a_t or ctx.forbid[a] or (ctx.commit.size and ctx.commit[a]) or ctx.part[a] >= 0:
                continue
            c = int(ctx.act_c[a])
            v = int(nd[1][0])
            if c >= 0 and v >= 0 and ctx.known[a, v] and int(ctx.T[c, v]) == v and not ctx.Dw[c, v].any():
                return a
        return -1

    # ------------------------------------------------------------------ prompt goals
    def _prompt_scene(self, s: int, p) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(candidate entity indices, attribute codes, cardinal adjacency) of the current scene."""
        ai = self._act_idx(p)
        cand = [int(e) for e in ai.tolist() if e >= 0 and int(p.haspos[e]) and self._prompt_cand(s, e, int(self.ent_proto[e]))]
        cand = np.asarray(cand[:NCAND], dtype=np.int64)
        pairs = p.xd[cand] if cand.size else np.zeros((0, PAIR_CAP), dtype=np.int64)
        if cand.size:
            dpos = np.abs(p.pos[cand][:, None, : p.d] - p.pos[cand][None, :, : p.d]).sum(axis=2)
            adj = (dpos == 1).astype(np.uint8)
        else:
            adj = np.zeros((0, 0), dtype=np.uint8)
        return cand, pairs, adj

    def prompt_scores(self, p, cand_pairs: np.ndarray, adj: np.ndarray) -> np.ndarray:
        """Grounder scores of candidate referents for the percept's prompt (both backends; diagnostics too)."""
        if self.cfg.backend == 2:
            return self.ps.tab_scores(p.prompt, cand_pairs, adj)
        slots, w, rho = self.ps.spans(p.prompt)
        return self.core.prompt_scores(slots, w, rho, cand_pairs, adj)

    def _choose_referent(self, s: int, p) -> None:
        cand, pairs, adj = self._prompt_scene(s, p)
        self.pr_scene = (p.prompt.copy(), p.ids[cand].copy(), pairs.copy(), adj.copy())
        if cand.size == 0:
            return
        if self.cfg.use_prompt:
            sc = self.prompt_scores(p, pairs, adj)
            self.stats[ST_INFER] += 1
            top = np.flatnonzero(sc >= sc.max() - 1e-9)
        else:
            top = np.arange(cand.size)
        self.pr_choice = int(p.ids[cand[int(top[self.rng.integers(top.size)])]])
        self.pr_entered = -1

    def _prompt_goal(self, p, ctx: PL.Ctx, ai: np.ndarray) -> None:
        ctx.goal_kind = PL.GK_FOCAL_POS
        if self.pr_choice < 0 or self.pr_scene is None:
            ctx.goal_kind = -1
            return
        hit = np.flatnonzero(p.ids == self.pr_choice)
        if hit.size == 0:
            ctx.goal_kind = -1
            return
        ctx.goal_pos = p.pos[int(hit[0])].copy()
        kch = int(self.ent_proto[int(hit[0])])
        if 0 < kch < PL.PC and not any(x >= 0 and int(self.kin.sl[x, 0]) == 0 for x in self.ep_eff[kch].tolist()):
            ctx.kfp[kch] = (1, 0)  # the referent is entered (GK_PROMPT semantics), whatever shared codes predict
            ctx.cls[kch] = PL.CL_PASS
            ctx.pass_any[kch] = True
        for j in range(ctx.ne):
            e = int(ai[j])
            if e >= 0 and int(p.ids[e]) != self.pr_choice and np.any(self.pr_scene[1] == int(p.ids[e])):
                ctx.avoid_j[j] = True

    def _rank_scope(self, s: int) -> bool:
        return bool(self.kin.aligned(s) and int(self.kin.s_mode[s]) == 1)

    def _unranked(self, s: int, v: int) -> bool:
        """Rank scope whose current state has no rank yet (unvisited or not linked to the ranked chain)."""
        return self._rank_scope(s) and (v < 0 or v >= int(self.kin.rank_model(s)[1]))

    def _link_action(self, p, s: int, ctx: PL.Ctx, nd: tuple) -> int:
        """Unranked current state of a rank scope: step with the smallest identified rank shift (upward first) until
        a transition links the state to a ranked one."""
        kin = self.kin
        pos = nd[0][0]
        if not self.cfg.learn_transitions:
            return -1
        c = int(kin.s_canon[s])
        st = kin.steps_of(c)
        n = int(kin.rk_n[s])
        rs = kin.state_slot(s, p.focal_hash, create=False)
        fresh = self._fresh(pos, p.d, rs, ctx.na)
        cand = []
        for a in kin.unary(s).tolist():
            col = int(kin.rk_A[s, 0, a])
            if col < 0 or np.any(kin.rk_A[s, :n, a] != col) or int(st[col]) == 0:
                continue
            cand.append((abs(int(st[col])), -int(st[col]), a))
        if not self._learn_live(s) and self._last_a >= 0 and self._last_moved:
            for _, _, a in cand:
                if a == self._last_a and fresh[a]:
                    return self._attempt(a, pos, p.d, rs)
        for _, _, a in sorted(cand):
            if fresh[a]:
                return self._attempt(a, pos, p.d, rs)
        return self._probe_action(p, s, ctx, nd, -1)

    # ------------------------------------------------------------------ value planning (GK_MAX_VAL)
    def _value_entry(self, s: int) -> int:
        """Canonical entry whose reward snapshot predicts this scope's payouts (-1: none)."""
        if self.kin.aligned(s):
            return int(self.kin.s_canon[s])
        return self._chem_entry(s)

    def _commit_cols(self, s: int, a: int) -> np.ndarray:
        kin = self.kin
        c = self._value_entry(s)
        if c < 0:
            return np.zeros(0, dtype=np.int64)
        if int(kin.s_ident[s]):
            return np.array([a], dtype=np.int64)
        cols = kin.candidates(c, 2)
        ok = cols[kin.cmt_ok[s, a, cols] > 0]
        return ok if ok.size else cols

    def _state_feats(self, s: int, nst: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(phi[S, NF], features available[S], raw slot[S], state hash[S]) of the planner states 0..S-1."""
        kin = self.kin
        raw = np.array([kin.raw_of(s, v) for v in range(nst)], dtype=np.int64)
        hashes = np.where(raw >= 0, kin.s_st[s, np.clip(raw, 0, M_MAX - 1)], 0)
        rn = np.zeros(nst)
        cv = np.zeros((nst, C_MAX))
        if int(kin.s_dv[s]) > 0:
            cv = kin.s_cv[s, np.clip(raw, 0, M_MAX - 1)]
            ok = raw >= 0
        else:
            rk, ms = kin.state_rank(s)
            ok = rk[:nst] >= 0 if ms > 0 else np.zeros(nst, dtype=bool)
            rn = np.where(ok, rk[:nst] / max(ms - 1, 1), 0.0)
        return VL.feats(rn, cv), ok, raw, hashes

    def _rank_payouts(self, s: int, W: np.ndarray, S: int) -> np.ndarray:
        """Two-sided rank-scope payout of one commit column at every planner position (spec §1.1): the exact value
        where the normalized rank is grounded (the same in every feasible (offset, length) cell), the minimum over
        cells inside the visited range, and the maximum over cells (optimistic frontier slack) outside it."""
        kin = self.kin
        lo = int(kin.rank_model(s)[0])
        A, R, F = kin._rk_rows(s)
        rn, ex = AL.rk_norm_cells(F, lo, S)
        vals = np.where(ex, (VL.feats(np.nan_to_num(rn).reshape(-1), np.zeros((rn.size, C_MAX))) @ W).reshape(rn.shape), np.nan)
        lo_c = np.nanmin(np.where(ex, rn, np.nan), axis=1)
        hi_c = np.nanmax(np.where(ex, rn, np.nan), axis=1)
        grounded = ex.any(axis=1) & (np.nan_to_num(hi_c - lo_c, nan=1.0) < 1e-6)
        vis = R[0][R[0] < AL.RK_UN]
        rel = lo + np.arange(S)
        inside = (rel >= int(vis.min())) & (rel <= int(vis.max())) if vis.size else np.zeros(S, dtype=bool)
        mx = np.nanmax(np.where(ex, vals, -np.inf), axis=1)
        mn = np.nanmin(np.where(ex, vals, np.inf), axis=1)
        out = np.where(inside, mn, mx)
        out = np.where(grounded, mx, out)
        return np.where(ex.any(axis=1), out, VL.NEG)

    def _commit_matrix(self, s: int, phi: np.ndarray, ok: np.ndarray, raw: np.ndarray, hashes: np.ndarray,
                       na: int) -> tuple[np.ndarray, float]:
        """Terminal payout predictions commit[na, S] (NEG for unary actions) and the unary step reward."""
        kin = self.kin
        S = phi.shape[0]
        out = np.full((na, S), VL.NEG)
        c = self._value_entry(s)
        has_c = c >= 0 and (int(kin.c_wset[c]) == 2 or (int(kin.c_wset[c]) == 1 and not int(kin.s_ident[s])))
        nobs = int(min(kin.rw_n[s], RW_CAP))
        obs_r = kin.rw_r[s, :nobs]
        U = max(0.0, float(obs_r.max()) if nobs else 0.0) + 1.0
        W, fit, Phi_o = (None, None, None)
        exists = np.ones(S, dtype=bool)
        rank = self._rank_scope(s)
        Sr = int(kin.rank_model(s)[1]) if rank else 0
        if rank:
            exists = np.ones(S, dtype=bool)
        if kin.rs_n[s] > 0:
            step = float(kin.rs_sum[s] / kin.rs_n[s])
        elif has_c:
            un = np.flatnonzero(kin.c_commit[c, : int(kin.c_meta[c, 0])] == 0)
            step = float(kin.c_w[c, int(un[0]), 0]) if un.size else 0.0
        else:
            step = 0.0
        for a in np.flatnonzero(kin.s_ar[s, :na] == 2).tolist():
            pred = np.full(S, np.nan)
            cols = self._commit_cols(s, a)
            mo = (kin.rw_a[s, :nobs] == a)
            if self.cfg.value_mode == 1:
                if has_c:
                    pred = np.where(ok, phi @ kin.c_lw[c], np.nan)
                elif kin.tr_n[s] > 0 and ok.any():
                    pred = np.where(ok, phi @ kin.fit_lstd(s), np.nan)
            elif not self.cfg.use_rew_regression:
                pred = self._tabular_pred(s, a, raw, c, has_c, cols, S)
            elif rank and has_c and cols.size:
                pred[:Sr] = self._rank_payouts(s, kin.c_w[c, cols].mean(axis=0), Sr)
            elif has_c and cols.size:
                pred = np.where(ok, (phi @ kin.c_w[c, cols].T).mean(axis=1), np.nan)
            elif ok.any() and mo.any():
                if W is None:
                    W, fit, Phi_o = kin.fit_scope(s)
                if fit[a]:
                    _, oko = kin.slot_feats(s, kin.rw_slot[s, :nobs])
                    ident = VL.identifiable(Phi_o[mo & oko], phi)
                    pred = np.where(ok & ident, phi @ W[a], np.nan)
            miss = np.isnan(pred)
            if miss.any() and mo.any():
                tp = self._tabular_pred(s, a, raw, -1, False, cols, S)
                pred = np.where(miss, tp, pred)
            pred = np.where(np.isnan(pred), U, pred)
            pred = np.where(exists, pred, VL.NEG)
            if self.cfg.use_override:
                op = int(cols[0]) if cols.size == 1 else -1
                for tab in (self.ovr, self.ovr_ep):
                    hs, ops, vf, w = tab.value_rows(s)
                    for h_, o_, f_, w_ in zip(hs.tolist(), ops.tolist(), vf.tolist(), w.tolist()):
                        if o_ != op:
                            continue
                        hit = np.flatnonzero(hashes == h_)
                        pred[hit] = w_ * pred[hit] + (1.0 - w_) * f_
            out[a] = pred
        return out, step

    def _tabular_pred(self, s: int, a: int, raw: np.ndarray, c: int, has_c: bool, cols: np.ndarray, S: int) -> np.ndarray:
        """Per-state mean payouts: the scope's own observations, else the canonical per-state means (same state for
        the source scope, same absolute rank for rank scopes); NaN where neither exists."""
        kin = self.kin
        nobs = int(min(kin.rw_n[s], RW_CAP))
        pred = np.full(S, np.nan)
        for v in range(S):
            u = int(raw[v])
            if u >= 0:
                m = (kin.rw_a[s, :nobs] == a) & (kin.rw_slot[s, :nobs] == u)
                if m.any():
                    pred[v] = float(kin.rw_r[s, :nobs][m].mean())
        if has_c and cols.size:
            rk, ms = kin.state_rank(s)
            ns = int(kin.c_meta[c, 1])
            inv = np.full(MP, -1, dtype=np.int64)
            if int(kin.c_lin[c]):
                inv[kin.c_rank[c, :ns]] = np.arange(ns)
            for v in range(S):
                if not np.isnan(pred[v]):
                    continue
                if int(kin.s_ident[s]):
                    cs = v if v < ns else -1
                elif ms > 0 and rk[v] >= 0:
                    cs = int(inv[rk[v]])
                else:
                    cs = -1
                if cs >= 0 and kin.c_tabn[c, cols, cs].max() > 0:
                    m = kin.c_tabn[c, cols, cs] > 0
                    pred[v] = float(kin.c_tab[c, cols, cs][m].mean())
        return pred

    def _succ_all(self, ctx: PL.Ctx) -> tuple[np.ndarray, np.ndarray]:
        """Successor table of every planner state (d = 0): nxt[na, S], valid[na, S] (terminal actions excluded)."""
        if self._succ_cache is not None and self._succ_cache[0] == self.ctx_ver:
            return self._succ_cache[1], self._succ_cache[2]
        nst, na = ctx.nst, ctx.na
        nd = (np.zeros((nst, D_MAX), dtype=np.int64), np.arange(nst), np.full(nst, -1, dtype=np.int64),
              np.zeros((nst, NE_ACT), dtype=np.int64), np.full((nst, NE_ACT, D_MAX), PL.POS_NONE, dtype=np.int64),
              np.zeros(nst, dtype=np.int64))
        nd2, _, valid, _, _, _ = PL.successors(ctx, nd, bool(self.cfg.use_override))
        nxt, val = nd2[1].reshape(nst, na).T.copy(), valid.reshape(nst, na).T.copy()
        self._succ_cache = (self.ctx_ver, nxt, val)
        return nxt, val

    def _value_action(self, p, s: int, ctx: PL.Ctx, nd: tuple, v: int) -> int:
        kin = self.kin
        B = int(p.budget) if p.budget > 0 else B_DEFAULT
        na = ctx.na
        cm = np.flatnonzero(ctx.commit)
        c_chem = self._chem_entry(s)
        if c_chem >= 0:
            return self._chem_action(p, s, c_chem, B)
        live = self._learn_live(s)
        if self._rank_scope(s):
            incomplete = not kin.identified(s)
        else:
            incomplete = not kin.complete(ctx.known_obs, ctx.act_c, na, ctx.nst)
        if v < 0 or self._unranked(s, v):
            if B >= 2:
                a = self._link_action(p, s, ctx, nd) if self._rank_scope(s) else self._probe_action(p, s, ctx, nd, v)
                if a >= 0:
                    self.stats[ST_PROBES] += 1
                    self.ep[EP_PROBES] += 1
                    return a
            if B >= 2 or cm.size == 0:
                return self._random_known(ctx, v)
            return int(cm[0])
        if live and self.cfg.curiosity and incomplete and B >= 2:
            a = self._probe_action(p, s, ctx, nd, v)
            if a >= 0:
                self.stats[ST_PROBES] += 1
                self.ep[EP_PROBES] += 1
                return a
            a = self._explore_kin(ctx, nd, v)
            if a >= 0:
                return a
        nxt, valid = self._succ_all(ctx)
        phi, ok, raw, hashes = self._state_feats(s, ctx.nst)
        commit, step = self._commit_matrix(s, phi, ok, raw, hashes, na)
        V, Q = VL.dp_plan(nxt, valid, np.full((na, ctx.nst), step), commit, B)
        self.stats[ST_DP] += 1
        self.stats[ST_INFER] += 1
        q = Q[:, v] + 1e-9 * ctx.commit
        return int(np.argmax(q))

    # ------------------------------------------------------------------ episodic chemistry belief (cube scopes)
    def _chem_entry(self, s: int) -> int:
        kin = self.kin
        if int(kin.s_dv[s]) == 0 or not int(kin.s_trial[s]) or int(kin.s_ident[s]) or kin.aligned(s):
            return -1
        nu, nc = kin.unary(s).size, kin.commits(s).size
        for c in range(int(kin.c_n[0])):
            if kin.kind(c) != K_CV or int(kin.c_meta[c, 5]) != int(kin.s_dv[s]):
                continue
            ncol = int(kin.c_meta[c, 0])
            cm = kin.c_commit[c, :ncol]
            if int((cm == 0).sum()) == nu and int((cm > 0).sum()) == nc:
                return c
        return -1

    def _chem_init(self, s: int) -> None:
        kin = self.kin
        c = self._chem_entry(s)
        na = int(kin.s_meta[s, 0])
        ok, nul = CH.fresh(kin.c_axis[c], int(kin.c_meta[c, 0]), kin.s_ar[s], na)
        self.chem_ok[...] = ok
        self.chem_null[...] = nul
        self.chem_c = c
        self.chem_ver += 1

    def _chem_update(self, s: int, a: int, z: np.ndarray, z2: np.ndarray) -> None:
        kin = self.kin
        c = self.chem_c
        if c < 0 or kin.s_ar[s, a] != 1:
            return
        dv = int(kin.s_dv[s])
        if CH.update(self.chem_ok, self.chem_null, a, z, z2, dv):
            cap, _ = CH.capacity(kin.c_axis[c], int(kin.c_meta[c, 0]))
            CH.propagate(self.chem_ok, self.chem_null, cap, int(kin.s_meta[s, 0]))
            self.chem_ver += 1

    def chem_model(self, s: int, c: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kin = self.kin
        dv = int(kin.s_dv[s])
        na = int(kin.s_meta[s, 0])
        nst = int(kin.c_meta[c, 1])
        Z = kin.c_cv[c, :nst]
        nxt = np.tile(np.arange(nst), (na, 1))
        valid = np.zeros((na, nst), dtype=bool)
        for a in kin.unary(s).tolist():
            kn, j, si = CH.known_effect(self.chem_ok, self.chem_null, a)
            if kn == 0:
                continue
            for k in range(nst):
                nxt[a, k] = CH.corner_index(kin.c_cv[c], nst, CH.apply(Z[k], j, si), dv)
                valid[a, k] = nxt[a, k] >= 0
        return Z, nxt, valid

    def _chem_action(self, p, s: int, c: int, B: int) -> int:
        kin = self.kin
        dv = int(kin.s_dv[s])
        na = int(kin.s_meta[s, 0])
        nst = int(kin.c_meta[c, 1])
        z = p.cv[p.f]
        zi = CH.corner_index(kin.c_cv[c], nst, z, dv)
        Z, nxt, valid = self.chem_model(s, c)
        phi = VL.feats(np.zeros(nst), Z)
        commit, step = self._commit_matrix(s, phi, np.ones(nst, dtype=bool), np.full(nst, -1, dtype=np.int64),
                                           np.zeros(nst, dtype=np.int64), na)
        V, Q = VL.dp_plan(nxt, valid, np.full((na, nst), step), commit, B)
        self.stats[ST_DP] += 1
        un = kin.unary(s)
        if zi < 0:
            return int(un[0]) if un.size else 0
        q = Q[:, zi] + 1e-9 * (kin.s_ar[s, :na] == 2)
        best_known = float(V[B, zi])
        ham = (np.abs(Z[:, :dv] - z[None, :dv]) > 1e-6).sum(axis=1)
        reach = ham <= B - 1
        cbest = commit.max(axis=0)
        ideal = float((cbest + step * ham)[reach].max()) if reach.any() else best_known
        if best_known >= ideal - 1e-9 or B <= 1:
            return int(np.argmax(q))
        score = np.array([CH.expected_elimination(self.chem_ok, self.chem_null, a, z, dv) for a in un.tolist()])
        if score.size == 0 or float(score.max()) <= 0.0:
            return int(np.argmax(q))
        self.stats[ST_CHEM_EXPLORE] += 1
        self.ep[EP_EXPLORE] += 1
        return int(un[int(np.argmax(score))])

    # ------------------------------------------------------------------ probing and exploration
    def _free_here(self, p, pos: np.ndarray) -> bool:
        step = int(self.stats[ST_STEPS]) * 2 + int(self.pre is not None and self.pre[3] is p)
        if self._free_cache[0] == step and self._free_cache[2] is p and np.array_equal(self._free_cache[3], pos):
            return self._free_cache[1]
        out = self._free_here_raw(p, pos)
        self._free_cache = (step, out, p, pos.copy())
        return out

    def _free_here_raw(self, p, pos: np.ndarray) -> bool:
        d = p.d
        if d == 0:
            return True
        occ = p.s_keys
        pk = pack_pos(pos[None, :], d)
        if occ.size and np.isin(pk, occ).any():
            return False
        if self.qm != PM_ASTAR and p.is_cont:
            step_h = 1.0 / max(float(p.pos_scale), 1e-6)
            fq = p.fpos[p.f, :d] if np.array_equal(pos, p.pos[p.f]) else (pos[:d].astype(np.float64) * step_h)
            m_oth = (p.haspos != 0) & (np.arange(p.n) != p.f)
            if bool(m_oth.any()):
                dist1 = np.abs(p.fpos[m_oth, :d] - fq[None, :]).sum(axis=1)
                return not bool((dist1 <= 1.25 * step_h).any())
            return True
        nb = np.repeat(pos[None, :], 2 * d, axis=0)
        for i in range(d):
            nb[2 * i, i] += 1
            nb[2 * i + 1, i] -= 1
        return not np.isin(pack_pos(nb, d), occ).any()

    def _probe_action(self, p, s: int, ctx: PL.Ctx, nd: tuple, v: int) -> int:
        # acting on uncertainty is allowed with frozen weights (an unknown transition may reach the goal);
        # only learning from the outcome is gated by _learn_live
        pos = nd[0][0]
        if not self.cfg.curiosity or not self.cfg.learn_transitions:
            return -1
        if self.kin.complete(ctx.known_obs, ctx.act_c, ctx.na, ctx.nst) and v >= 0:
            return -1
        if not self._locus_empty(p, pos):
            return -1
        na = ctx.na
        un = (self.kin.s_ar[s, :na] == 1) & ~ctx.forbid[:na]  # terminal actions are never probed
        rs = self.kin.state_slot(s, p.focal_hash, create=False)
        safe = np.array([self._outcome_clean(s, p, pos, a, rs) for a in range(na)], dtype=bool) & un
        fresh = self._fresh(pos, p.d, rs, na) & safe
        if (p.d == 0 and not self.kin.aligned(s) and not self.kin.inplace_closable(s)
                and self._verified_ix(s) and v >= 0):
            untried_k = np.flatnonzero((self.kin.emp_n[s, :na].sum(axis=1) == 0) & fresh)
            if untried_k.size:
                return self._attempt(int(untried_k[0]), pos, p.d, rs)
            k_unk = np.flatnonzero(~ctx.known_obs[:na, v] & ~ctx.ix_cand[:na] & fresh)
            if k_unk.size:
                return self._attempt(int(k_unk[int(np.argmax(ctx.nd[k_unk, v]))]), pos, p.d, rs)
            mv_a = self._move_to_unknown(p, s, ctx, pos, v, un & ~ctx.ix_cand[:na])
            if mv_a >= 0:
                return mv_a
        # an action that offers an untried (action, partner, carried) interaction combination here comes first: one
        # step answers both the kinematic and the interaction question
        ixn = self._ix_novel_here(ctx, nd) & un if p.d == 0 else np.zeros(na, dtype=bool)
        if not ixn.any() and p.d == 0 and int(nd[2][0]) >= 0:
            kc_d = int(nd[3][0, int(nd[2][0])]) if int(nd[2][0]) < ctx.ne else -1
            if 0 < kc_d < PL.PC:
                ixn = (ctx.ix_type[:na, kc_d] == CA.EF_DROP) & un & fresh
        if ixn.any() and v >= 0:
            pick = np.flatnonzero(ixn & fresh)
            pick = pick if pick.size else np.flatnonzero(ixn)
            self.stats[ST_IX_ATT] += 1
            return self._attempt(self._pick_ix_here(ctx, nd, pick), pos, p.d, rs)
        if p.d > 0 and self.kin.aligned(s) and v >= 0 and ctx.disp_rank < p.d:
            known_mv = np.any(self.kin.emp_disp[s, :na] != 0, axis=(1, 2))
            rot_mv = np.flatnonzero(known_mv & ~ctx.known_obs[:na, v] & fresh)
            if rot_mv.size:
                return self._attempt(int(rot_mv[0]), pos, p.d, rs)
        tried = self.kin.emp_n[s, :na].sum(axis=1) > 0
        k_un = ~ctx.known_obs[:na, v] if v >= 0 else np.ones(na, dtype=bool)
        untried = np.flatnonzero(~tried & k_un & fresh)
        if untried.size:
            return self._attempt(untried[0], pos, p.d, rs)
        if v < 0:
            f = np.flatnonzero(self._fresh(pos, p.d, rs, na) & un)
            return self._attempt(int(f[0]), pos, p.d, rs) if f.size else -1
        unk = np.flatnonzero(~ctx.known_obs[:, v] & fresh)
        if unk.size:
            return self._attempt(unk[int(np.argmax(ctx.nd[unk, v]))], pos, p.d, rs)
        if not self._free_here(p, pos):
            return -1
        return self._move_to_unknown(p, s, ctx, pos, v)

    def _ix_novel_here(self, ctx: PL.Ctx, nd: tuple) -> np.ndarray:
        """Per raw action: does it reach a partner with an untried (or retryable) interaction combination from here?"""
        out = np.zeros(ctx.na, dtype=bool)
        if ctx.ne == 0 or not ctx.ix_cand.any() or int(nd[1][0]) < 0:
            return out
        for a in np.flatnonzero(ctx.ix_cand[: ctx.na]).tolist():
            if not ctx.forbid[a]:
                out[a] = bool(PL.ix_untried(ctx, nd, only=a)[0])
        if not out.any() and ctx.d == 0 and int(nd[2][0]) >= 0:
            saved = ctx.ix_floor
            ctx.ix_floor = True
            for a in np.flatnonzero(ctx.ix_cand[: ctx.na]).tolist():
                if not ctx.forbid[a]:
                    out[a] = bool(PL.ix_untried(ctx, nd, only=a)[0])
            ctx.ix_floor = saved
        return out

    def _pick_ix_here(self, ctx: PL.Ctx, nd: tuple, cands: np.ndarray) -> int:
        """Prefer genuinely never-tried combinations in this episode ahead of retries enabled by ix_last_t."""
        if (ctx.d > 0 and not self._has_ix_prior(self.scope)) or cands.size <= 1 or self.ix_tried.size == 0:
            return int(cands[0])
        saved = ctx.ix_tried
        ctx.ix_tried = np.sort(np.concatenate([self.ix_tried, ctx.ix_haz_keys]))
        chosen = -1
        for a in cands.tolist():
            if PL.ix_untried(ctx, nd, only=int(a))[0]:
                chosen = int(a)
                break
        ctx.ix_tried = saved
        return chosen if chosen >= 0 else int(cands[0])

    def _move_to_unknown(self, p, s: int, ctx: PL.Ctx, pos: np.ndarray, v: int,
                         act_mask: np.ndarray | None = None) -> int:
        """First action of the shortest known in-place path to a state that still has unknown actions."""
        na = ctx.na
        am = act_mask if act_mask is not None else (self.kin.s_ar[s, :na] == 1) & ~ctx.forbid[:na]
        target = np.zeros(ctx.nst, dtype=bool)
        for u in range(ctx.nst):
            ru = self.kin.raw_of(s, u)
            target[u] = bool(np.any(~ctx.known_obs[:na, u] & am & (self._fresh(pos, p.d, ru, na) if ru >= 0 else True)))
        prev = np.full(ctx.nst, -1, dtype=np.int64)
        first = np.full(ctx.nst, -1, dtype=np.int64)
        prev[v] = v
        frontier = [v]
        while frontier:
            nxt = []
            for u in frontier:
                if target[u] and u != v:
                    return int(first[u])
                for a in range(na):
                    c = int(ctx.act_c[a])
                    if c < 0 or not ctx.known[a, u] or ctx.Dw[c, u].any() or ctx.forbid[a]:
                        continue
                    w = int(ctx.T[c, u])
                    if 0 <= w < ctx.nst and prev[w] < 0:
                        prev[w] = u
                        first[w] = a if u == v else first[u]
                        nxt.append(w)
            frontier = nxt
        return -1

    def _outcome_clean(self, s: int, p, pos: np.ndarray, a: int, rs: int) -> bool:
        """Would any outcome of action a here be a clean observation? True when every surviving hypothesis
        predicts no motion or a resolved move into an empty position (a blocked move is then impossible)."""
        if self._free_here(p, pos):
            return True
        if not self._locus_empty(p, pos):
            return False
        ok, dw, res = self.kin.hyp_disp(s, a, rs)
        if not ok or not res.all():
            return False
        mv = np.abs(dw).sum(axis=1) > 1e-9
        if not mv.any():
            return True
        tgt = pos[None, :] + np.rint(dw[mv]).astype(np.int64)
        return not np.isin(pack_pos(tgt, p.d), p.s_keys).any()

    def _att_keys(self, pos: np.ndarray, d: int, rs: int, acts: np.ndarray) -> np.ndarray:
        """Attempt keys of (pose, state, action); a state without a slot (frozen, unvisited) uses its own hash."""
        pk = pack_pos(pos[None, :], d)[0]
        st = rs if rs >= 0 else int(self._focal_hash)
        return PL.attempt_key(np.full(acts.size, pk), np.full(acts.size, st), acts)

    def _fresh(self, pos: np.ndarray, d: int, rs: int, na: int) -> np.ndarray:
        k = self._att_keys(pos, d, rs, np.arange(na))
        return ~np.isin(k, self.ep_att_k[: self.ep_att_n])

    def _attempt(self, a: int, pos: np.ndarray, d: int, rs: int) -> int:
        k = int(self._att_keys(pos, d, rs, np.array([int(a)]))[0])
        if self.ep_att_n < ATT_CAP and not np.isin(k, self.ep_att_k[: self.ep_att_n]):
            self.ep_att_k[self.ep_att_n] = k
            self.ep_att_n += 1
            self.ep_att_ver += 1
        return int(a)

    def _locus_empty(self, p, pos: np.ndarray) -> bool:
        if p.d == 0 or p.s_keys.size == 0:
            return True
        return not np.isin(pack_pos(pos[None, :], p.d), p.s_keys).any()

    def _nd_key(self, ctx: PL.Ctx, nd: tuple) -> int:
        return int(PL.node_key(*nd, ctx.d, ctx.ne)[0])

    def _following(self, ctx: PL.Ctx, nd: tuple) -> bool:
        if self.qm:
            return False  # path following is disabled in the replacement arms
        v = int(nd[1][0])
        if not (self.plan_goal and self.plan_i < self.plan_a.size and v >= 0):
            return False
        if self.plan_i > 0:
            if int(self.plan_k[self.plan_i - 1]) != self._nd_key(ctx, nd):
                return False
        if self.plan_ver != self.ctx_ver:
            a = int(self.plan_a[self.plan_i])
            nd2, _, valid, _, _, _ = PL.successors(ctx, nd, bool(self.cfg.use_override))
            row = tuple(x[a:a + 1] for x in nd2)
            if not valid[a] or (self.plan_i + 1 < self.plan_k.size and int(PL.node_key(*row, ctx.d, ctx.ne)[0]) != int(self.plan_k[self.plan_i])):
                self.plan_a = np.zeros(0, dtype=np.int64)
                return False
        return True

    def _goal_search(self, ctx: PL.Ctx, nd: tuple) -> tuple:
        """Goal-directed weighted A*, computed at most once per environment step."""
        if self._search_step == int(self.stats[ST_STEPS]):
            return self._search_res
        key = (self._nd_key(ctx, nd), self.ctx_ver, self.sweep.done)
        if self._fail_key == key:
            res = self._search_res
        else:
            uo, up = bool(self.cfg.use_override), bool(self.cfg.sweep and self.cfg.portal_term)
            if ctx.goal_kind < 0:
                res = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), PL.EX_NONE, 0, 0.0)
            else:
                res = PL.astar(ctx, self.sweep, nd, uo, up, PL.XT_GOAL, self._budget_left(), self._ws)
                self._count_plan(res[3])
            self._fail_key = key if not (res[0].size and res[2] == PL.EX_GOAL) else None
        self._search_step, self._search_res = int(self.stats[ST_STEPS]), res
        return res

    def _local_gen_probe(self, p, s: int, ctx: PL.Ctx, nd: tuple, v: int) -> int:
        """One-step clean probe at the current pose when a pure spatial scope still lacks an active canonical generator."""
        if not (self.cfg.curiosity and self.cfg.learn_transitions and p.d > 0 and p.goal_kind == GK_POS
                and not self._has_ix_prior(s) and self.kin.aligned(s) and not int(self.kin.s_ident[s]) and v >= 0):
            return -1
        c = int(self.kin.s_canon[s])
        if c < 0 or int(self.kin.s_mode[s]) != 0:
            return -1
        nac, nst_c = int(self.kin.c_meta[c, 0]), int(self.kin.c_meta[c, 1])
        st_seq = np.arange(nst_c)
        kn_cols = ctx.act_c[: ctx.na][ctx.known[: ctx.na, : ctx.nst].all(axis=1)]
        missing = False
        for col in range(nac):
            if self.kin.c_commit[c, col] > 0:
                continue
            if np.any(self.kin.c_T[c, col, :nst_c] != st_seq) or np.any(self.kin.c_D[c, col, :nst_c] != 0):
                if not np.any(kn_cols == col):
                    missing = True
                    break
        if not missing:
            return -1
        pos = nd[0][0]
        if not self._locus_empty(p, pos):
            return -1
        na = ctx.na
        un = (self.kin.s_ar[s, :na] == 1) & ~ctx.forbid[:na]
        rs = self.kin.state_slot(s, p.focal_hash, create=False)
        safe = np.array([self._outcome_clean(s, p, pos, a, rs) for a in range(na)], dtype=bool) & un
        fresh = self._fresh(pos, p.d, rs, na) & safe & ~ctx.known_obs[:na, v]
        if not fresh.any():
            return -1
        untried = np.flatnonzero((self.kin.emp_n[s, :na].sum(axis=1) == 0) & fresh)
        pick = int(untried[0]) if untried.size else int(np.flatnonzero(fresh)[int(np.argmax(ctx.nd[fresh, v]))])
        return self._attempt(pick, pos, p.d, rs)

    def _navigable(self, s: int, ctx: PL.Ctx, v: int) -> bool:
        """Aligned scope whose known translations span every coordinate: the planner can move anywhere."""
        return bool(self.kin.aligned(s) and v >= 0 and not self.cfg.planner_lrta and ctx.disp_rank == ctx.d)

    def _goal_progress(self, ctx: PL.Ctx, nd: tuple) -> bool:
        if self._pref_ix_proto(ctx, nd) != -1:
            return False
        acts, _, out, _, prog = self._goal_search(ctx, nd)
        return bool(ctx.d > 0 and acts.size and out != PL.EX_GOAL and prog > 1e-9)

    def _goal_plan(self, ctx: PL.Ctx, nd: tuple) -> bool:
        acts, keys, out, _, _ = self._goal_search(ctx, nd)
        if acts.size and out == PL.EX_GOAL:
            self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = acts, keys, 0, True, self.ctx_ver
            return True
        return False

    def _set_plan(self, acts: np.ndarray, keys: np.ndarray, k: int = -1) -> int:
        if k > 0:
            acts, keys = acts[:k], keys[:k]
        self.plan_a, self.plan_k, self.plan_i, self.plan_goal, self.plan_ver = acts, keys, 1, True, self.ctx_ver
        return int(acts[0])

    def _plan_action(self, ctx: PL.Ctx, nd: tuple, v: int) -> int:
        """Follow a full plan; else plan to the goal; else explore kinematics; else interactions; else progress /
        explore novel prototypes / random."""
        if self._following(ctx, nd):
            a = int(self.plan_a[self.plan_i])
            self.plan_i += 1
            self.ctl = CT_FOLLOW
            return a
        incomplete = not self.kin.complete(ctx.known_obs, ctx.act_c, ctx.na, ctx.nst)
        p_cur = self._memo[1]
        closing = (self._learn_live(self.scope) and self.cfg.canon_write and not self.kin.aligned(self.scope)
                   and not self._closure_ready(self.scope) and not self.weights_frozen
                   and (ctx.d > 0 or (self._verified_ix(self.scope) and (int(p_cur.budget) <= 0 or int(p_cur.budget) > 6)))
                   and ctx.goal_kind != PL.GK_EVENT)
        if closing and self.cfg.curiosity and self.cfg.learn_transitions and incomplete:
            a = self._explore_kin(ctx, nd, v)
            if a >= 0:
                return a
        acts = np.zeros(0, dtype=np.int64)
        keys = acts
        prog = 0.0
        uo, up = bool(self.cfg.use_override), bool(self.cfg.sweep and self.cfg.portal_term)
        need_ix = self._pref_ix_proto(ctx, nd) != -1
        if v >= 0 and self.qm:
            qa = self._dyna_consult(ctx, nd, PL.XT_GOAL)
            if qa >= 0 and (not (ctx.d == 0 and incomplete) or self.kin.aligned(self.scope)):
                self.ctl = CT_Q_GOAL
                return qa
        elif v >= 0 and not (need_ix and int(nd[2][0]) >= 0):
            acts, keys, out, exp, prog = self._goal_search(ctx, nd)
            self.ctl = CT_ASTAR_GOAL
            if acts.size and out == PL.EX_GOAL:
                return self._set_plan(acts, keys)
            if acts.size and prog > 1e-9 and self._navigable(self.scope, ctx, v) and not need_ix:
                return self._set_plan(acts, keys)
        has_scope_ix = (bool(np.any(self.cz.ix_col[self.scope, : ctx.na] >= 0))
                        or self.cz.scope_contexts(self.scope).size > 0
                        or ctx.goal_kind != PL.GK_FOCAL_POS)
        has_ix_scene = bool(ctx.ix_cand[: ctx.na].any()) and (has_scope_ix or (not self.weights_frozen and (bool(np.any(ctx.ix_type[: ctx.na] != 0)) or bool(need_ix))))
        skip_kin = (ctx.d > 0 and self._navigable(self.scope, ctx, v)
                    and (self._has_ix_prior(self.scope) if self.qm == PM_ASTAR
                         else (self._has_ix_prior(self.scope) and has_ix_scene)))
        if self.cfg.curiosity and self.cfg.learn_transitions and incomplete and not skip_kin:
            a = self._explore_kin(ctx, nd, v)
            if a >= 0:
                return a
        if acts.size and prog > 1e-9 and not need_ix:
            self.ctl = CT_ASTAR_GOAL
            return self._set_plan(acts, keys)
        if acts.size and self.cfg.sweep and self.sweep.active and not self.sweep.done and not need_ix:
            self.ctl = CT_ASTAR_GOAL
            return self._set_plan(acts, keys, 1)
        has_frozen_ix = (np.any(self.cz.ix_col[self.scope, : ctx.na] >= 0) if self.qm == PM_ASTAR
                         else has_scope_ix)
        allow_ix = (not self.weights_frozen or has_frozen_ix or (need_ix and (self.qm == PM_ASTAR or has_scope_ix)))
        if v >= 0 and self.cfg.curiosity and allow_ix:
            a = self._explore_ix(ctx, nd)
            if a >= 0:
                return a
        if self.cfg.curiosity and self.cfg.learn_transitions and incomplete and skip_kin:
            a = self._explore_kin(ctx, nd, v)
            if a >= 0:
                return a
        if v >= 0 and ctx.d > 0 and ctx.novel.any() and self._budget_left() > 0:
            self.stats[ST_EXPLORE] += 1
            self.ep[EP_EXPLORE] += 1
            a = self._xsearch(ctx, nd, PL.XT_NOVEL, self._budget_left())
            if a >= 0:
                return a
        return self._random_known(ctx, v)

    def _pref_ix_proto(self, ctx: PL.Ctx, nd: tuple) -> int:
        """Role-guided target prototype on an aligned coordinate scope before raw interaction columns are mapped."""
        if self.qm != PM_ASTAR:
            return self._dyna_pref_ix_proto(ctx, nd)
        s = self.scope
        ent = int(self.cz.ix_ent[s])
        if ctx.d == 0 or ent < 0 or int(self.kin.s_ident[s]):
            return -1
        rc = self.cz.canon_rows(ent)
        if rc.size == 0:
            return -1
        mapped = self.cz.ix_col[s, : ctx.na]
        effects = self.cz.ci[rc, CA.CI_EFF]
        columns = self.cz.ci[rc[np.isin(effects, (CA.EF_ACQUIRE, CA.EF_SET))], CA.CI_COL]
        if np.all(np.isin(columns, mapped)):
            return -1
        car = int(nd[2][0])
        es0, ep0 = nd[3][0, : ctx.ne], nd[4][0, : ctx.ne]
        _, pkey, _ = self._p_table(s)
        if car < 0:
            acq_r = rc[self.cz.ci[rc, CA.CI_EFF] == CA.EF_ACQUIRE]
            grd_r = rc[(self.cz.ci[rc, CA.CI_EFF] == CA.EF_SET) & (self.cz.ci[rc, CA.CI_GK] == CA.G_CARRY_EQ)]
            acq_un = acq_r.size > 0 and not np.any(np.isin(self.cz.ci[acq_r, CA.CI_COL], mapped))
            grd_un = grd_r.size > 0 and not np.any(np.isin(self.cz.ci[grd_r, CA.CI_COL], mapped))
            if acq_r.size and grd_r.size and (acq_un or grd_un):
                ph_bar = int(self.cz.ci[int(grd_r[0]), CA.CI_PH])
                gv = int(self.cz.ci[int(grd_r[0]), CA.CI_GV])
                pgv = self._pairs_of(s, gv)
                _, _, ppairs = self._p_table(s)
                best_k, best_p = -1, 0.35
                for j in range(ctx.ne):
                    kj = int(es0[j])
                    if kj <= 0 or kj >= PROTO_CAP or ep0[j, 0] == PL.POS_NONE:
                        continue
                    hj = int(pkey[kj])
                    if hj == 0:
                        continue
                    sm = max(self._sim(ppairs[kj], pgv, hj, gv), 0.0) if gv != 0 else 0.0
                    if self.cfg.backend != 2 and gv != 0 and pgv.any() and sm < 0.05:
                        continue
                    pr = 0.5 * self._v1p(s, hj, ph_bar) + 0.5 * sm if (self.cfg.backend != 2 and gv != 0 and pgv.any()) else self._v1p(s, hj, ph_bar)
                    if pr > best_p:
                        best_k, best_p = kj, pr
                if best_k > 0:
                    return best_k
        else:
            grd_r = rc[(self.cz.ci[rc, CA.CI_EFF] == CA.EF_SET) & (self.cz.ci[rc, CA.CI_GK] == CA.G_CARRY_EQ)]
            if grd_r.size:
                ph_bar = int(self.cz.ci[int(grd_r[0]), CA.CI_PH])
                gv = int(self.cz.ci[int(grd_r[0]), CA.CI_GV])
                pgv = self._pairs_of(s, gv)
                _, _, ppairs = self._p_table(s)
                k_car = int(es0[car]) if 0 <= car < ctx.ne else 0
                h_car = int(pkey[k_car]) if 0 < k_car < PROTO_CAP else 0
                sm_c = max(self._sim(ppairs[k_car], pgv, h_car, gv), 0.0) if (gv != 0 and 0 < k_car < PROTO_CAP) else 1.0
                if h_car != gv and (h_car == 0 or (self.cfg.backend != 2 and gv != 0 and pgv.any() and sm_c < 0.05) or self._v1p(s, h_car, ph_bar) < V1_ACCEPT):
                    return -2
            set_r = rc[(self.cz.ci[rc, CA.CI_EFF] == CA.EF_SET) & (self.cz.ci[rc, CA.CI_PBLOCK] == 1)
                       & (self.cz.ci[rc, CA.CI_RPASS] == 1)]
            if set_r.size and not np.any(np.isin(self.cz.ci[set_r, CA.CI_COL], mapped)):
                for qi in range(ctx.bar_j.size):
                    bj = int(ctx.bar_j[qi])
                    if int(es0[bj]) == int(ctx.bar_closed[qi]):
                        return int(es0[bj])
                cand_j = [j for j in range(ctx.ne) if 0 < int(es0[j]) < PROTO_CAP and ep0[j, 0] != PL.POS_NONE
                          and not (ctx.goal_kind == PL.GK_FOCAL_POS and np.array_equal(ep0[j], ctx.goal_pos))]
                if cand_j:
                    ckeys = {int(pack_pos(ep0[j:j + 1], ctx.d)[0]) for j in cand_j}
                    gk_ = int(pack_pos(ctx.goal_pos[None, :], ctx.d)[0]) if ctx.goal_kind == PL.GK_FOCAL_POS else -1
                    wkeys = (set(ctx.s_keys.tolist()) - ckeys) - ({gk_} if gk_ >= 0 else set())
                    blk = wkeys | ckeys
                    offsets = [sign * (1 << (POS_BITS * d)) for d in range(ctx.d) for sign in (1, -1)]
                    vis0 = self._reachable_cells(int(pack_pos(nd[0], ctx.d)[0]), blk, offsets)
                    vis1 = self._reachable_cells(gk_, blk, offsets) if gk_ >= 0 else set()
                    for j in cand_j:
                        cell = int(pack_pos(ep0[j:j + 1], ctx.d)[0])
                        neighbours = [cell + offset for offset in offsets]
                        hit0 = any(nk in vis0 for nk in neighbours)
                        hit1 = any(nk not in vis0 and (nk in vis1 or (not vis1 and nk not in blk))
                                   for nk in neighbours)
                        if hit0 and hit1:
                            return int(es0[j])
                    for j in cand_j:
                        if ctx.cls[int(es0[j]), 0] == PL.CL_BLOCK:
                            return int(es0[j])
        return -1

    @staticmethod
    def _reachable_cells(start: int, blocked: set, offsets: list) -> set:
        visited = {start}
        queue = [start]
        for cell in queue:
            if len(visited) >= 256:
                break
            for offset in offsets:
                neighbour = cell + offset
                if neighbour not in blocked and neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)
        return visited

    def _explore_ix(self, ctx: PL.Ctx, nd: tuple) -> int:
        """Interaction exploration: an untried (or retryable) (action, partner prototype, carried prototype)
        combination here, else a path to a node that offers one; releases onto empty floor (drop discovery) only in a
        second pass when no entity-directed combination is left."""
        if ctx.ne == 0 or not ctx.ix_cand.any():
            return -1
        uo, up = bool(self.cfg.use_override), bool(self.cfg.sweep and self.cfg.portal_term)
        pk = self._pref_ix_proto(ctx, nd)
        if pk == -2:
            k_car = int(nd[3][0, int(nd[2][0])]) if 0 <= int(nd[2][0]) < ctx.ne else 0
            dr = np.flatnonzero((ctx.ix_type[: ctx.na, k_car] == CA.EF_DROP) & ~ctx.forbid[: ctx.na]) if 0 < k_car < PL.PC else np.zeros(0, dtype=np.int64)
            if dr.size:
                da = int(dr[0])
                lc = int(ctx.locc[da]) if da < ctx.locc.size else -1
                if lc >= 0 and int(nd[1][0]) >= 0:
                    lpos = nd[0] + ctx.Dw[lc, min(int(nd[1][0]), ctx.nst - 1)]
                    _, hl = PL.act_at(nd[4], lpos, ctx.ne)
                    if not hl[0] and PL.proto_at(ctx, pack_pos(lpos, ctx.d))[0] == 0:
                        self.stats[ST_IX_ATT] += 1
                        self.ctl = CT_IX_PROBE
                        return da
            ctx.ix_floor = True
            if PL.ix_untried(ctx, nd)[0]:
                cands = np.asarray([a for a in np.flatnonzero(ctx.ix_cand[: ctx.na]).tolist()
                                    if not ctx.forbid[a] and PL.ix_untried(ctx, nd, only=a)[0]], dtype=np.int64)
                if cands.size:
                    chosen = self._pick_ix_here(ctx, nd, cands)
                    ctx.ix_floor = False
                    self.stats[ST_IX_ATT] += 1
                    self.ctl = CT_IX_PROBE
                    return chosen
            self.stats[ST_EXPLORE] += 1
            self.ep[EP_EXPLORE] += 1
            a_x = self._xsearch(ctx, nd, PL.XT_IX, self._budget_left(PL.BATCH))
            ctx.ix_floor = False
            if a_x >= 0:
                return a_x
            if self._exp_used >= PL.BUDGET:
                return -1
        if pk > 0:
            ctx.ix_pref_k = pk
            s_ = self.scope
            if self.qm == PM_ASTAR:
                mapped = self.cz.ix_col[s_, : ctx.na]
                unm = mapped < 0
                if int(nd[2][0]) < 0 and int(self.cz.ix_ent[s_]) >= 0:
                    rc = self.cz.canon_rows(int(self.cz.ix_ent[s_]))
                    acq_c = self.cz.ci[rc[self.cz.ci[rc, CA.CI_EFF] == CA.EF_ACQUIRE], CA.CI_COL]
                    if acq_c.size and np.any(np.isin(mapped, acq_c)):
                        unm = np.isin(mapped, acq_c)
            else:
                # In PM_DYNA2, prefer locally bound ACQUIRE/SET actions if known, else unmapped ix_cand actions
                local_acq = np.zeros(ctx.na, dtype=bool)
                local_set = np.zeros(ctx.na, dtype=bool)
                for c_idx in self.cz.scope_contexts(s_).tolist():
                    ca = int(self.cz.cx_meta[c_idx, 1])
                    if 0 <= ca < ctx.na and int(ctx.part[ca]) < 0 and self.cz.counts(c_idx)[0] > 0:
                        eff_c = self.cz.effect(c_idx)[0]
                        if eff_c == CA.EF_ACQUIRE:
                            local_acq[ca] = True
                        elif eff_c == CA.EF_SET:
                            local_set[ca] = True
                if int(nd[2][0]) < 0 and bool(local_acq.any()):
                    unm = local_acq
                elif int(nd[2][0]) >= 0 and bool(local_set.any()):
                    unm = local_set
                else:
                    unm = ctx.ix_cand[: ctx.na].copy()
            ctx.ix_unmapped = unm
            ctx.ix_floor = False
            if PL.ix_untried(ctx, nd)[0]:
                cands = np.asarray([a for a in np.flatnonzero(ctx.ix_cand[: ctx.na]).tolist()
                                    if not ctx.forbid[a] and PL.ix_untried(ctx, nd, only=a)[0]], dtype=np.int64)
                if cands.size:
                    chosen = self._pick_ix_here(ctx, nd, cands)
                    ctx.ix_pref_k = -1
                    ctx.ix_unmapped = np.zeros(0, dtype=bool)
                    self.stats[ST_IX_ATT] += 1
                    self.ctl = CT_IX_PROBE
                    return chosen
            self.stats[ST_EXPLORE] += 1
            self.ep[EP_EXPLORE] += 1
            a_x = self._xsearch(ctx, nd, PL.XT_IX, self._budget_left(PL.BUDGET))
            ctx.ix_pref_k = -1
            ctx.ix_unmapped = np.zeros(0, dtype=bool)
            if a_x >= 0:
                return a_x
            if self.qm == PM_ASTAR:
                return -1
        floors = (False, True) if (int(nd[2][0]) >= 0 or np.any(ctx.ix_type[: ctx.na] == CA.EF_ACQUIRE)) else (False,)
        for floor in floors:
            ctx.ix_floor = floor
            here = PL.ix_untried(ctx, nd)
            if here[0]:
                cands = np.asarray([a for a in np.flatnonzero(ctx.ix_cand[: ctx.na]).tolist()
                                    if not ctx.forbid[a] and PL.ix_untried(ctx, nd, only=a)[0]], dtype=np.int64)
                if cands.size:
                    chosen = self._pick_ix_here(ctx, nd, cands)
                    ctx.ix_floor = False
                    self.stats[ST_IX_ATT] += 1
                    self.ctl = CT_IX_PROBE
                    return chosen
            if self._exp_used >= PL.BUDGET and floor:
                ctx.ix_floor = False
                return -1
            self.stats[ST_EXPLORE] += 1
            self.ep[EP_EXPLORE] += 1
            a_x = self._xsearch(ctx, nd, PL.XT_IX, self._budget_left(PL.BATCH))
            ctx.ix_floor = False
            if a_x >= 0:
                return a_x
        return -1

    def _explore_kin(self, ctx: PL.Ctx, nd: tuple, v: int) -> int:
        """Kinematic exploration: a fresh unknown non-terminal action here, else a path to a pose with untried
        unknown actions (free pose first), else a random fresh action. -1 when nothing is left to explore."""
        self.stats[ST_EXPLORE] += 1
        self.ep[EP_EXPLORE] += 1
        pos = nd[0][0]
        rs = self.kin.state_slot(self.scope, self._focal_hash, create=False)
        uo, up = bool(self.cfg.use_override), bool(self.cfg.sweep and self.cfg.portal_term)
        un = ~ctx.commit if ctx.commit.size else np.ones(ctx.na, dtype=bool)
        un &= ~ctx.forbid[: ctx.na]
        unk = ~ctx.known_obs[:, max(v, 0)] if v >= 0 else np.ones(ctx.na, dtype=bool)
        fresh = unk & un & self._fresh(pos, ctx.d, rs, ctx.na) & ~self._avoid_moves(ctx)
        p = self._memo[1]
        safe = fresh & np.array([self._outcome_clean(self.scope, p, pos, a, rs) for a in range(ctx.na)], dtype=bool)
        if safe.any():
            self.ctl = CT_KIN_PROBE
            return self._attempt(int(np.flatnonzero(safe)[0]), pos, ctx.d, rs)
        ctx.att = np.sort(self.ep_att_k[: self.ep_att_n])
        ctx.raw_state = np.array([self.kin.raw_of(self.scope, u) for u in range(ctx.nst)], dtype=np.int64)
        for mode in (PL.XT_FREE, -1, PL.XT_ANY):
            if mode < 0:
                if fresh.any():
                    f = np.flatnonzero(fresh)
                    self.ctl = CT_KIN_PROBE
                    return self._attempt(int(f[self.rng.integers(f.size)]), pos, ctx.d, rs)
                continue
            if v < 0 or self._budget_left() <= 0:
                continue
            a_x = self._xsearch(ctx, nd, mode, min(self._budget_left(), 2 * PL.BATCH))
            if a_x >= 0:
                return a_x
        return -1

    def _budget_left(self, min_b: int = 0) -> int:
        """Expansions for the next A* call of this step: all A* calls in one step share BUDGET."""
        if self._exp_step != int(self.stats[ST_STEPS]):
            self._exp_step, self._exp_used = int(self.stats[ST_STEPS]), 0
        return max(min_b, PL.BUDGET - self._exp_used)

    def _count_plan(self, exp: int) -> None:
        if self._exp_step != int(self.stats[ST_STEPS]):
            self._exp_step, self._exp_used = int(self.stats[ST_STEPS]), 0
        self._exp_used += int(exp)
        self.stats[ST_PLANS] += 1
        self.stats[ST_INFER] += 1
        self.stats[ST_EXPANSIONS] += exp
        self.stats[ST_MAX_EXP] = max(int(self.stats[ST_MAX_EXP]), exp)
        self.ep[EP_PLANS] += 1

    def _avoid_moves(self, ctx: PL.Ctx) -> np.ndarray:
        """Raw actions whose translation would enter an entity the focal must not enter (prompt distractors)."""
        out = np.zeros(ctx.na, dtype=bool)
        nd = self.pre[1] if (self.pre is not None and self._nd_step == int(self.stats[ST_STEPS])) else self._nd_cur
        if nd is None or ctx.d == 0 or not ctx.avoid_j.any():
            return out
        v = int(nd[1][0])
        if v < 0 or v >= ctx.nst:
            return out
        for a in range(ctx.na):
            c = int(ctx.act_c[a])
            if c < 0:
                continue
            t = nd[0][0] + ctx.Dw[c, v]
            if not np.any(t != nd[0][0]):
                continue
            j, hit = PL.act_at(nd[4], t[None, :], ctx.ne)
            out[a] = bool(hit[0] and ctx.avoid_j[int(j[0])])
        return out

    def _random_known(self, ctx: PL.Ctx, v: int) -> int:
        self.stats[ST_RANDOM] += 1
        self.ep[EP_FALLBACK] += 1
        self.ctl = CT_RANDOM
        un = ~ctx.commit if ctx.commit.size else np.ones(ctx.na, dtype=bool)
        un &= ~ctx.forbid[: ctx.na] & ~self._avoid_moves(ctx)
        if self.qm:
            # replacement arms: a cold start samples uniformly from the legal actions
            cand = np.flatnonzero(un)
            return int(cand[self.rng.integers(cand.size)]) if cand.size else self.rng.integers(ctx.na)
        if v >= 0:
            kn = np.flatnonzero(ctx.known[:, v] & un)
            if kn.size:
                return int(kn[self.rng.integers(kn.size)])
        cand = np.flatnonzero(un)
        return int(cand[self.rng.integers(cand.size)]) if cand.size else self.rng.integers(ctx.na)

    def _lrta(self, ctx: PL.Ctx, nd: tuple, v: int) -> int:
        """Korf (1990) LRTA* over (position, state, carried, entity state) keys, optimistic for unknown actions."""
        self.stats[ST_LRTA] += 1
        self.stats[ST_INFER] += 1
        if v < 0:
            return self._random_known(ctx, v)
        nd2, cost, valid, _, _, _ = PL.successors(ctx, nd, bool(self.cfg.use_override))
        hs = self._lrta_get(nd, ctx)[0]
        hn = self._lrta_get(nd2, ctx)
        unknown = ~ctx.known[:, v] & (~ctx.commit if ctx.commit.size else True)
        Q = np.where(valid, cost + hn, np.where(unknown, hs, PL.INF))
        g = PL.is_goal(ctx, nd2)
        if g.any():
            Q = np.where(g & valid, 0.0, Q)
        m = float(Q.min())
        if m < PL.INF / 2 and m > hs:
            self._lrta_set(nd, m, ctx)
        ties = np.flatnonzero(Q <= m + 1e-9)
        return int(ties[self.rng.integers(ties.size)])

    def _lrta_get(self, nd: tuple, ctx: PL.Ctx) -> np.ndarray:
        k = PL.node_key(*nd, ctx.d, ctx.ne)
        out = PL.h_base(ctx, nd[0], False) + (ctx.goal_kind == PL.GK_ENT) * (~PL.is_goal(ctx, nd))
        if self.lrta_n:
            hit = np.isin(k, self.lrta_key[: self.lrta_n])
            if hit.any():
                o = np.argsort(self.lrta_key[: self.lrta_n])
                i = np.searchsorted(self.lrta_key[: self.lrta_n][o], k[hit])
                out[hit] = self.lrta_h[o[i]]
        return out

    def _lrta_set(self, nd: tuple, val: float, ctx: PL.Ctx) -> None:
        k = int(PL.node_key(*nd, ctx.d, ctx.ne)[0])
        hit = np.flatnonzero(self.lrta_key[: self.lrta_n] == k)
        if hit.size:
            self.lrta_h[int(hit[0])] = val
        elif self.lrta_n < LRTA_CAP:
            self.lrta_key[self.lrta_n] = k
            self.lrta_h[self.lrta_n] = val
            self.lrta_n += 1

    # ------------------------------------------------------------------ learning from the realized transition
    def observe(self, obs) -> None:
        t0 = time.perf_counter()
        if self.pre is None:
            return
        s, nd, a, p = self.pre
        sc_o = float(self.pos_scale[s]) if self.qm != PM_ASTAR else 1.0
        enc_o = IO.encode(obs)
        p2 = self._perceive(enc_o, pos_scale=sc_o)
        if self.qm != PM_ASTAR and p.is_cont and p.d > 0 and self.pre is not None and not bool(p2.trial_reset):
            df_l2 = float(np.sqrt(np.square(p2.fpos[p2.f, : p.d] - p.fpos[p.f, : p.d]).sum()))
            if df_l2 > 1e-6 and int(self.pos_scale_locked[s]) == 0:
                self.pos_scale_locked[s] = np.uint8(1)
                sc_emp = 1.0 / df_l2
                if abs(sc_emp - sc_o) > 1e-3 * max(sc_emp, 1.0):
                    self.pos_scale[s] = sc_emp
                    p.pos_scale = sc_emp
                    hp_p = p.haspos > 0
                    p.pos[hp_p, : p.d] = np.rint(p.fpos[hp_p, : p.d] * sc_emp).astype(np.int64)
                    p.pkey = np.where(hp_p, pack_pos(p.pos, p.d), -1)
                    sel_p = np.flatnonzero(hp_p & (np.arange(p.n) != p.f))
                    ks_p = p.pkey[sel_p]
                    op_p = np.argsort(ks_p, kind="stable")
                    p.s_keys, p.s_ent = ks_p[op_p], sel_p[op_p]
                    if p.goal_kind == GK_POS and 0 <= p.goal_ent < p.n:
                        p.goal_pos = p.pos[p.goal_ent].copy()
                    nd[0][0] = p.pos[p.f].copy()
                    ai_p = self._act_idx(p)
                    for j_p in range(min(ai_p.size, nd[4].shape[1])):
                        ej_p = int(ai_p[j_p])
                        if ej_p >= 0 and int(p.haspos[ej_p]) and ej_p != p.carry:
                            nd[4][0, j_p] = p.pos[ej_p]
                    self.pre = (s, nd, a, p)
                    self.ctx_ver = None
                    p2 = self._perceive(enc_o, pos_scale=sc_emp)
        self._protos(s, p2)
        pos = nd[0][0]
        v = int(nd[1][0])
        ctx = self.ctx
        kin = self.kin
        d = p.d
        live = self._learn_live(s)
        commit = int(kin.s_ar[s, a]) == 2
        self._last_a, self._last_moved = a, bool(p2.focal_hash != p.focal_hash)
        rs1 = kin.state_slot(s, p.focal_hash, create=False)
        self._learn_reward(s, p, v, a, rs1, float(p2.reward), commit, live)
        self.ep_solved = int(p2.solved)
        if (self.qm != PM_ASTAR and self.ana is not None and self.bank is not None
                and (p2.solved or p2.reward > 0.0) and p.goal_kind != GK_ATTR):
            ge = p.goal_ent if 0 <= p.goal_ent < self.ent_proto.size else -1
            if ge >= 0 and ge != p.f:
                gk_p = int(self.ent_proto[ge])
                if 0 < gk_p < PROTO_CAP:
                    self.ana.observe_behavior(gk_p, AN.B_TERM, 1, self.bank, strict_contra=False)
        if not p2.trial_reset:
            self._observe_prompt(p, p2)
        if commit or p2.trial_reset:
            if self.qm:
                self._dyna_observe(s, ctx, p, p2, nd, a, None, True)
            if p2.trial_reset and p.goal_kind == GK_PROMPT and self.pr_scene is not None:
                c_tr = int(ctx.act_c[a]) if (ctx is not None and a < ctx.act_c.size) else -1
                tpos = (pos + ctx.Dw[c_tr, v]) if (c_tr >= 0 and v >= 0 and v < ctx.nst) else pos
                for eid in self.pr_scene[1].tolist():
                    hit = np.flatnonzero(p.ids == eid)
                    if hit.size and np.array_equal(p.pos[int(hit[0])], tpos):
                        self.pr_entered = int(eid)
                        self.pr_reward = int(p2.reward > 0)
                        break
                if self.pr_entered < 0 and p2.reward > 0 and self.pr_choice >= 0:
                    self.pr_entered = self.pr_choice
                    self.pr_reward = 1
            if live and rs1 >= 0:
                kin.record_step(s, rs1, float(p2.reward), -1, int(self.ep[EP_STEPS] == 1 or self._trial_start))
            self.ep[EP_COMMITS] += int(commit)
            self.plan_a = np.zeros(0, dtype=np.int64)
            self._trial_start = True
            self.step_latencies_ms.append((self._t_select + time.perf_counter() - t0) * 1000.0)
            return
        rs2 = kin.state_slot(s, p2.focal_hash, create=live, cv=p2.cv[p2.f])
        if live and rs1 >= 0:
            kin.record_step(s, rs1, float(p2.reward), rs2, int(self._trial_start))
        self._trial_start = False
        if self.chem_c >= 0:
            self._chem_update(s, a, p.cv[p.f], p2.cv[p2.f])
        rpos = p2.pos[p2.f].copy()
        dl = rpos - pos
        rank = self._rank_scope(s)
        if v < 0 or not bool(ctx.known_obs[a, v]):
            self._attempt(a, pos, d, rs1)
        self._observe_ix(s, p, p2, nd, a, v, rpos)
        clean_obs = self._clean(p, pos, dl, rs1, rs2) or (rs2 == rs1 and not dl.any() and self._ix_sal)
        if (live and self.cfg.use_align and rs1 >= 0 and rs2 == rs1 and not dl.any() and kin.aligned(s) and not rank
                and self._locus_empty(p, pos) and not clean_obs):
            self._weak_identity(s, p, pos, a, rs1)
        contra = False
        if live and rs1 >= 0 and rs2 >= 0 and clean_obs:
            if kin.observe(s, a, rs1, rs2, dl, bool(self.cfg.use_align)):
                self.plan_a = np.zeros(0, dtype=np.int64)
            contra = kin.last_contra
            self._snap_pending = True  # canonical snapshot (and its Role C fit) at episode end, outside step latency
        v2 = kin.canon_state(s, rs2)
        if v >= 0:
            prior, eff = self._pred_pair(ctx, nd)
            pp, pv_, pvalid = prior[0][0][a], int(prior[0][1][a]), bool(prior[2][a])
            ep_, ev_, evalid = eff[0][0][a], int(eff[0][1][a]), bool(eff[2][a])
            ecar_, ees_ = int(eff[0][2][a]), eff[0][3][a]
            c = int(ctx.act_c[a])
            pdl = ctx.Dw[max(c, 0), v] if c >= 0 else np.zeros(D_MAX, dtype=np.int64)
            pknown = bool(ctx.known_obs[a, v])
        else:
            pp, pv_, pvalid, ep_, ev_, evalid, c, pdl, pknown = pos, -1, False, pos, -1, False, -1, np.zeros(D_MAX, dtype=np.int64), False
            ecar_, ees_ = -1, None
        nd_post = self._node(p2, s)
        if self.qm:
            self._dyna_observe(s, ctx, p, p2, nd, a, nd_post, False)
        ix_miss = ees_ is not None and (ecar_ != int(nd_post[2][0]) or not np.array_equal(ees_, nd_post[3][0]))
        if not (evalid and np.array_equal(ep_, rpos) and ev_ == v2 and not ix_miss) or p2.failed:
            self.plan_a = np.zeros(0, dtype=np.int64)
        if self.cfg.use_override and pknown and (not np.array_equal(pp, ep_) or pv_ != ev_ or pvalid != evalid):
            self.stats[ST_OVR_FIRED] += 1
            if not (np.array_equal(ep_, rpos) and ev_ == v2) and not (not evalid and p2.failed):
                self.stats[ST_OVR_MISS] += 1
        if pknown and pdl.any() and d > 0:
            self._mark_seen(s, p, pos, pdl)
            self._contact(s, p, p2, pos, pdl, rpos)
        if rank:
            surprise = contra
        else:
            surprise = pknown and pvalid and (not np.array_equal(pp, rpos) or pv_ != v2) or (pknown and bool(p2.failed))
        if surprise and not self._ix_explained:
            self.stats[ST_SURPRISE] += 1
            self.ep[EP_SURPRISE] += 1
            if rank:
                c = int(kin.rk_A[s, 0, a])
            if self.cfg.use_override:
                self._record_override(s, ctx, p, p2, pos, v, c, pdl, rpos, v2)
            elif self.cfg.destructive and not self.weights_frozen and v2 >= 0 and v >= 0:
                ca = kin.overwrite_canon(s, a, v, v2, rpos - pos)
                if ca >= 0:
                    self.stats[ST_DESTRUCT] += 1
                    e = int(kin.s_canon[s])
                    if 0 <= e < self.core.rc_meta.shape[0] and int(self.core.rc_meta[e, 0]) > 0:
                        vv, ww = (v, v2) if not rank else self._canon_states_of_ranks(s, v, v2)
                        if vv >= 0 and ww >= 0:
                            self.stats[ST_OPT] += self.core.overwrite_roleC(e, ca, vv, ww, s, self.rng)
        self.step_latencies_ms.append((self._t_select + time.perf_counter() - t0) * 1000.0)

    def _canon_states_of_ranks(self, s: int, r1: int, r2: int) -> tuple[int, int]:
        c = int(self.kin.s_canon[s])
        ns = int(self.kin.c_meta[c, 1])
        inv = np.full(MP, -1, dtype=np.int64)
        inv[self.kin.c_rank[c, :ns]] = np.arange(ns)
        return int(inv[r1]) if 0 <= r1 < MP else -1, int(inv[r2]) if 0 <= r2 < MP else -1

    def _pred_pair(self, ctx: PL.Ctx, nd: tuple) -> tuple:
        """Prior and effective one-node successor predictions, computed once per (node, model)."""
        key = (self._nd_key(ctx, nd), self.ctx_ver)
        if self._succ1 is not None and self._succ1[0] == key:
            return self._succ1[1], self._succ1[2]
        prior = PL.successors(ctx, nd, False)
        has_ovr = bool(self.cfg.use_override and (ctx.has_loc_ovr or ctx.has_surf_ovr or ctx.has_slide
                       or ctx.has_portal or ctx.has_hazard or ctx.ex_in.size or ctx.cp_a.size))
        eff = PL.successors(ctx, nd, True) if has_ovr else prior
        self._succ1 = (key, prior, eff)
        return prior, eff

    # ------------------------------------------------------------------ interactions
    def _causal_entities(self, p) -> np.ndarray:
        """Boolean mask [p.n] of entities whose prototype has a causal role under the current model (blocking,
        acquirable, mutable, V2 setter, movable), plus the goal and carried entities. Passive clutter is excluded from
        side-effect attribution without blacklisting any attribute key."""
        n = int(p.n)
        if self.ctx is None:
            return np.ones(n, dtype=bool)
        pf = DY.proto_causal_flags(self.ctx)
        out = np.zeros(n, dtype=bool)
        for e in range(n):
            k = int(self.ent_proto[e]) if e < self.ent_proto.size else -1
            out[e] = (0 <= k < PL.PC and bool(pf[k])) or e == int(p.carry) or e == int(p.goal_ent)
        return out

    def _partner_of(self, s: int, p, a: int, v: int, pos: np.ndarray) -> int:
        """Entity the action is applied to: the named partner, else the entity at the learned locus, else the carried
        entity (a drop). -1 when unknown."""
        if a < p.partner.size and int(p.partner[a]) >= 0:
            return int(p.partner[a])
        lb = int(self.cz.loc_col[s, a])
        lc = int(self.ctx.act_c[lb]) if (lb >= 0 and self.ctx is not None and lb < self.ctx.na) else -1
        if lc < 0 and self.ctx is not None and a < self.ctx.locc.size:
            lc = int(self.ctx.locc[a])
        if p.d > 0 and lc >= 0 and v >= 0 and self.ctx is not None and v < self.ctx.nst:
            lpos = pos + self.ctx.Dw[lc, v]
            hit = np.flatnonzero((p.haspos > 0) & (np.arange(p.n) != p.f) & np.all(p.pos == lpos[None, :], axis=1))
            if hit.size:
                return int(hit[0])
        return -1

    def _observe_ix(self, s: int, p, p2, nd: tuple, a: int, v: int, rpos: np.ndarray) -> None:
        """Interaction learning from one transition: effect of the action on its partner (acquire / drop / set
        state), mutable keys, locus column, canonical column map, COUPLED side effects, V2 trial outcomes and the
        trajectory row of the backward slice."""
        self._ix_explained = False
        self._ix_sal = False
        self._last_exec = (-1, -1)
        cz, kin = self.cz, self.kin
        pos = nd[0][0]
        live = self._learn_live(s) and self._persist_ok(s)
        t = int(self.ep[EP_STEPS]) - 1
        moved = bool(np.any(rpos != pos)) or p2.focal_hash != p.focal_hash
        c1 = int(p.ids[p.carry]) if p.carry >= 0 else -1
        c2 = int(p2.ids[p2.carry]) if p2.carry >= 0 else -1
        # Match by opaque ID, including when an entity disappears or rows are reordered.
        if np.array_equal(p.ids, p2.ids):
            post = np.arange(p.n)
        else:
            order = np.argsort(p2.ids, kind="stable")
            post = lookup(p2.ids[order], order, p.ids, -1)
        changed = np.flatnonzero((post >= 0) & (np.arange(p.n) != p.f)
                                 & (p.ehash != p2.ehash[np.maximum(post, 0)])).tolist()
        h_old = p.ehash[changed].tolist()
        h_new = p2.ehash[post[changed]].tolist()
        if live:
            # Every observed attribute change is a state (mutable) key of the scope in both planner modes; ambient
            # clutter is ignored downstream by causal-only selection, never by blacklisting attribute keys.
            for e in changed:
                keys = p.xk[e][(p.xd[e] != 0) & ~np.isin(p.xd[e], p2.xd[post[e]])]
                if kin.learn_mutable(s, keys):
                    self.ctx_ver = None
        partner = self._partner_of(s, p, a, v, pos)
        if partner < 0 and c1 >= 0 and c2 < 0:
            partner = int(np.flatnonzero(p.ids == c1)[0])
        causal_e = self._causal_entities(p) if self.qm != PM_ASTAR else None
        if partner < 0 and not moved:
            if causal_e is not None:
                cand_ch = [e for e in changed if bool(causal_e[e])]
            else:
                cand_ch = changed
            cand = cand_ch + ([int(np.flatnonzero(p.ids == c2)[0])] if c2 >= 0 and c2 != c1 else [])
            if len(cand) > 1 and p.d > 0 and self.ctx is not None:
                # Attribute a joint change when local displacements or O(d)-invariant step norm isolate one partner.
                delta = p.pos[cand] - pos
                local = np.any(np.all(delta[:, None, :] == self.ctx.disp_set[None, :, :], axis=2), axis=1)
                sub = [e for e, at_locus in zip(cand, local) if at_locus and p.haspos[e]]
                if len(sub) != 1:
                    d2 = np.sum((delta[:, : p.d]) ** 2, axis=1).astype(np.float64)
                    norms = np.sum((self.ctx.disp_set[:, : p.d]) ** 2, axis=1).astype(np.float64)
                    if kin.aligned(s) and int(kin.s_mode[s]) == 0:
                        cd = kin.c_D[int(kin.s_canon[s]), :, :, : p.d]
                        cn = np.sum(cd * cd, axis=-1).reshape(-1)
                        norms = np.concatenate([norms, cn[cn > 1e-9]])
                    if norms.size:
                        match = np.any(np.abs(d2[:, None] - norms[None, :]) < 1e-6, axis=1)
                        sub = [e for e, ok_n in zip(cand, match) if ok_n and p.haspos[e]]
                cand = sub
            if len(cand) == 1:
                partner = cand[0]
        eff, res = CA.EF_NONE, 0
        pid = int(p.ids[partner]) if partner >= 0 else -1
        if partner >= 0 and not moved:
            if c2 == pid and c1 != pid:
                eff = CA.EF_ACQUIRE
            elif c1 == pid and c2 != pid:
                eff = CA.EF_DROP
            elif partner in changed:
                eff = CA.EF_SET
                res = h_new[changed.index(partner)]
            if eff != CA.EF_NONE and p.d > 0 and int(p.partner[a]) < 0 and live:
                q = p2.pos[int(np.flatnonzero(p2.ids == pid)[0])] if eff == CA.EF_DROP else p.pos[partner]
                off = q - pos
                rs_loc = kin.state_slot(s, p.focal_hash, create=False)
                if rs_loc >= 0 and off.any():
                    cz.loc_rs[s, a] = rs_loc
                    cz.loc_off[s, a] = off
                    self.ctx_ver = None
                if int(cz.loc_col[s, a]) < 0 and v >= 0 and self.ctx is not None:
                    ctx_ = self.ctx
                    acts = [b for b in range(ctx_.na) if int(ctx_.act_c[b]) >= 0 and ctx_.known[b, v] and off.any()
                            and np.array_equal(ctx_.Dw[int(ctx_.act_c[b]), v], off)]
                    if acts:
                        cz.loc_col[s, a] = int(acts[0])
                        self.ctx_ver = None
                        if self.qm != PM_ASTAR and eff == CA.EF_ACQUIRE and self._ep_unattr_n > 0:
                            c_loc = int(ctx_.act_c[int(cz.loc_col[s, a])])
                            kp_cur = int(self.ent_proto[partner]) if partner < self.ent_proto.size else -1
                            for ui in range(self._ep_unattr_n):
                                a_p = int(self._ep_unattr_ix[ui, 0])
                                c_p = int(self._ep_unattr_ix[ui, 1])
                                kp_p = int(self._ep_unattr_ix[ui, 2])
                                kc_p = int(self._ep_unattr_ix[ui, 3])
                                t_p = int(self._ep_unattr_ix[ui, 4])
                                if a_p == a and c_p == c_loc and kc_p == 0:
                                    self._mark_tried(PL.ix_key(np.array([a]), np.array([kp_p]), np.array([0])), t_p)
                                    if (self.qm != PM_ASTAR and self.ana is not None and self.bank is not None
                                            and 0 < kp_p < self.ana.n_protos and kp_p != kp_cur):
                                        self.ana.observe_behavior(kp_p, AN.B_ACQ, 0, self.bank, strict_contra=True)
                                        self.dyna_cnt[DC_ANA_UPDATES] += 1
        sal = eff != CA.EF_NONE
        has_locc = self.ctx is not None and a < self.ctx.locc.size and int(self.ctx.locc[a]) >= 0
        if partner < 0 and not moved and p.d > 0 and not has_locc and int(cz.loc_col[s, a]) < 0 and v >= 0 and self.ctx is not None:
            # unattributed attempt (locus not learned yet): every candidate locus partner counts as tried
            ch0 = int(p.ehash[p.carry]) if p.carry >= 0 else 0
            kc0 = self._proto_index(s, ch0) if ch0 else -1
            for c in range(self.ctx.ncols):
                dlc = self.ctx.Dw[c, v] if v < self.ctx.nst else np.zeros(D_MAX, dtype=np.int64)
                if not self.ctx.known_col[c, min(v, self.ctx.nst - 1)] or not dlc.any():
                    continue
                q = pos + dlc
                hit = np.flatnonzero((p.haspos > 0) & (np.arange(p.n) != p.f) & np.all(p.pos == q[None, :], axis=1))
                cc = c
                if hit.size == 0 and p.carry >= 0:
                    self._mark_tried(PL.ix_key(np.array([a]), np.array([0]), np.array([max(kc0, -1) + 1]), cc), t)
                for e in hit.tolist():
                    kp_e = int(self.ent_proto[e])
                    kc_e = max(kc0, -1) + 1
                    if self.qm != PM_ASTAR and self._ep_unattr_n < self._ep_unattr_ix.shape[0]:
                        self._ep_unattr_ix[self._ep_unattr_n, 0] = int(a)
                        self._ep_unattr_ix[self._ep_unattr_n, 1] = int(cc)
                        self._ep_unattr_ix[self._ep_unattr_n, 2] = kp_e
                        self._ep_unattr_ix[self._ep_unattr_n, 3] = kc_e
                        self._ep_unattr_ix[self._ep_unattr_n, 4] = t
                        self._ep_unattr_n += 1
                    key = int(PL.ix_key(np.array([a]), np.array([kp_e]), np.array([kc_e]), cc)[0])
                    hk_ = np.flatnonzero(self.ix_tried == key)
                    if hk_.size:
                        self.ix_fail_t[int(hk_[0])] = t
                    else:
                        self.ix_tried = np.append(self.ix_tried, key)
                        self.ix_fail_t = np.append(self.ix_fail_t, t)
                        self.ix_tri = np.vstack([self.ix_tri, [-1, -1, -1]])  # unattributed: no planning veto
        if (partner < 0 and not moved and p.carry >= 0 and self.ctx is not None and v >= 0
                and ((p.d > 0 and (has_locc or int(cz.loc_col[s, a]) >= 0)) or (p.d == 0 and int(p.partner[a]) < 0))):
            # carrying, the learned locus empty, nothing happened: this release attempt (partner 0) failed
            ch0 = int(p.ehash[p.carry])
            kc0 = self._proto_index(s, ch0)
            fk0 = int(PL.ix_key(np.array([a]), np.array([0]), np.array([max(kc0, -1) + 1]))[0])
            self._mark_tried(np.array([fk0]), t)
            if self.qm != PM_ASTAR and 0 <= kc0 < PL.PC and self.ctx.ix_type[a, kc0] == CA.EF_DROP:
                hk_f = np.flatnonzero(self.ix_tried == fk0)
                if hk_f.size:
                    self.ix_tri[int(hk_f[0])] = [a, kc0, kc0 + 1]
        if causal_e is not None:
            side = [i for i, e in enumerate(changed) if e != partner and bool(causal_e[e])]
        else:
            side = [i for i, e in enumerate(changed) if e != partner]
        if partner >= 0 and not moved:
            adj_pre = self._adj_hash(s, p, nd)
            ph = int(p.ehash[partner])
            kp = int(self.ent_proto[partner]) if partner < self.ent_proto.size else 0
            ch = int(p.ehash[p.carry]) if p.carry >= 0 else 0
            kc = self._proto_index(s, ch) if ch else -1
            y = int(sal)
            self._last_exec = (int(a), int(kp))  # the executed (action, partner prototype) context
            key = int(PL.ix_key(np.array([a]), np.array([kp]), np.array([max(kc, -1) + 1]))[0])
            hit = np.flatnonzero(self.ix_tried == key)
            if hit.size:
                self.ix_fail_t[int(hit[0])] = -1 if y else t
            else:
                self.ix_tried = np.append(self.ix_tried, key)
                self.ix_fail_t = np.append(self.ix_fail_t, -1 if y else t)
                self.ix_tri = np.vstack([self.ix_tri, [a, kp, max(kc, -1) + 1]])
            self.ep[EP_IX] += 1
            self.ep[EP_PICKUPS] += int(eff == CA.EF_ACQUIRE)
            if eff == CA.EF_DROP:  # the release onto empty floor is no longer an untried combination
                for cfl in [-1] + list(range(self.ctx.ncols if self.ctx is not None else 0)):
                    fk = int(PL.ix_key(np.array([a]), np.array([0]), np.array([max(kc, -1) + 1]), cfl)[0])
                    hf = np.flatnonzero(self.ix_tried == fk)
                    if hf.size:
                        self.ix_fail_t[int(hf[0])] = -1
                    else:
                        self.ix_tried = np.append(self.ix_tried, fk)
                        self.ix_fail_t = np.append(self.ix_fail_t, -1)
                        self.ix_tri = np.vstack([self.ix_tri, [-1, -1, -1]])
            if eff == CA.EF_SET or side:
                self.ix_last_t = t  # an entity state changed: earlier failures may now succeed (a carry change cannot
                # alter an attempt keyed by its carried prototype)
            i = cz.ensure(s, a, ph) if self._persist_ok(s) else cz.find(s, a, ph)
            if not any(x == a and h == ph for x, h in zip(self.ep_exec_a, self.ep_exec_h)):
                no_ix_bank = (int(cz.ix_ent[s]) < 0) if self.qm == PM_ASTAR else (self.bank is None or self.bank.count() == 0)
                if (p.d > 0 and no_ix_bank) or (p.d == 0 and not sal and (i < 0 or cz.counts(i)[0] == 0)):
                    self.ix_last_t = t  # a context executed for the first time this episode may have set a latent bit
                self.ep_exec_a.append(a)
                self.ep_exec_k.append(kp)
                self.ep_exec_h.append(ph)
                self.ep_exec_t.append(t)
            if i >= 0:
                self._trial_outcome(s, i, y, t, ch)
                if self._persist_ok(s):
                    cz.overlay(i, y, eff, res)
                    states = self._other_states(p, partner)
                    self.ep_att.append((i, y, ch, t, int(nd[5][0]), states, eff, res, ph))
                    if self.qm == PM_ASTAR:
                        self._map_column(s, a, eff, ph)
                    if y and not self.weights_frozen and s != EPH:
                        cz.remember(res, p2.xd[int(np.flatnonzero(p2.ids == pid)[0])] if np.any(p2.ids == pid) else np.zeros(PAIR_CAP, dtype=np.int64))
            if side:
                self._side_effects(s, p, p2, a, ph, ch, kp, kc, [changed[i] for i in side],
                                   [h_old[i] for i in side], [h_new[i] for i in side])
                sal = True
            if self.qm != PM_ASTAR:
                self._observe_analogy_ix(s, a, kp, kc, eff, y, bool(side))
            self._ix_explained = True
        self._ix_sal = bool(sal)
        # trajectory row for the backward slice
        if self.traj_n < TRAJ_CAP:
            r = np.zeros(CA.TR_W, dtype=np.int64)
            r[CA.TR_SAL] = int(sal)
            r[CA.TR_DCARRY] = int(c1 != c2)
            r[CA.TR_CARRY_PRE] = int(p.ehash[p.carry]) if p.carry >= 0 else 0
            r[CA.TR_CARRY_POST] = int(p2.ehash[p2.carry]) if p2.carry >= 0 else 0
            r[CA.TR_V2_PRE] = int(nd[5][0])
            r[CA.TR_V2_POST] = int(nd[5][0]) | self._exec_bits()
            r[CA.TR_ADJ_PRE] = adj_pre if (partner >= 0 and not moved) else 0
            r[CA.TR_ADJ_POST] = self._adj_hash_p(s, p2)
            ai1, ai2 = self._act_idx(p), self._act_idx(p2)
            for j in range(min(self.act_e.size, NE_ACT)):
                r[CA.TR_ST_PRE + j] = int(p.ehash[ai1[j]]) if ai1[j] >= 0 else 0
                r[CA.TR_ST_POST + j] = int(p2.ehash[ai2[j]]) if ai2[j] >= 0 else 0
            self.traj[self.traj_n] = r
            self.traj_a[self.traj_n] = a
            self.traj_n += 1

    def _mark_tried(self, key: np.ndarray, t: int) -> None:
        """Record a failed, unattributed interaction attempt (no planning veto, only exploration bookkeeping)."""
        key = int(np.asarray(key).reshape(-1)[0])
        hk_ = np.flatnonzero(self.ix_tried == key)
        if hk_.size:
            self.ix_fail_t[int(hk_[0])] = t
        else:
            self.ix_tried = np.append(self.ix_tried, key)
            self.ix_fail_t = np.append(self.ix_fail_t, t)
            self.ix_tri = np.vstack([self.ix_tri, [-1, -1, -1]])

    def _retry_mask(self) -> np.ndarray:
        """Tried interaction keys that still count as tried: successes, and failures with no other interaction
        executed since (a failure becomes retryable once the world may have changed)."""
        f = self.ix_fail_t
        return ~((f >= 0) & (self.ix_last_t > f))

    def _exec_bits(self) -> int:
        ctx = self.ctx
        out = 0
        for a, k in zip(self.ep_exec_a, self.ep_exec_k):
            if ctx is not None and a < ctx.ix_set.shape[0] and 0 <= k < PL.PC:
                out |= int(ctx.ix_set[a, k])
        return out

    def _adj_hash(self, s: int, p, nd: tuple) -> int:
        return self._adj_hash_p(s, p)

    def _adj_hash_p(self, s: int, p) -> int:
        """Hash of the entity at the locus of the scope's interaction actions (0 if none / no locus learned)."""
        if p.d == 0 or self.ctx is None:
            return 0
        lbs = self.cz.loc_col[s][self.cz.loc_col[s] >= 0]
        if lbs.size == 0 or int(lbs[0]) >= self.ctx.na:
            return 0
        lcs = np.array([int(self.ctx.act_c[int(lbs[0])])])
        if lcs[0] < 0:
            return 0
        rs = self.kin.state_slot(s, p.focal_hash, create=False)
        v = self.kin.canon_state(s, rs)
        if v < 0 or v >= self.ctx.nst:
            return 0
        lpos = p.pos[p.f] + self.ctx.Dw[int(lcs[0]), v]
        hit = np.flatnonzero((p.haspos > 0) & (np.arange(p.n) != p.f) & np.all(p.pos == lpos[None, :], axis=1))
        return int(p.ehash[int(hit[0])]) if hit.size else 0

    def _other_states(self, p, partner: int) -> np.ndarray:
        ai = self._act_idx(p)
        out = [int(p.ehash[e]) for e in ai.tolist() if e >= 0 and e != partner and e != p.carry]
        return np.asarray(out[: CA.N_ST], dtype=np.int64)

    def _map_column(self, s: int, a: int, eff: int, ph: int) -> None:
        """Map a raw interaction action to the canonical column of the aligned entry with the same observed effect
        type and the most similar partner (aligned scopes that are not the entry's source)."""
        cz, kin = self.cz, self.kin
        if eff == CA.EF_NONE or int(cz.ix_col[s, a]) >= 0 or int(kin.s_ident[s]):
            return
        c = int(cz.ix_ent[s])
        if c < 0 and kin.aligned(s):
            c = int(kin.s_canon[s])
        if c < 0:
            return
        rows = cz.canon_rows(c)
        rows = rows[cz.ci[rows, CA.CI_EFF] == eff]
        best, bs = -1, -1.0
        pk = self._pairs_of(s, ph)
        for r in rows.tolist():
            sim = self._sim(pk, self._pairs_of(s, int(cz.ci[r, CA.CI_PH])), ph, int(cz.ci[r, CA.CI_PH]))
            if sim > bs:
                best, bs = r, sim
        if best >= 0:
            taken = cz.ix_col[s] == int(cz.ci[best, CA.CI_COL])
            if not taken.any():
                cz.ix_ent[s] = c
                cz.ix_col[s, a] = int(cz.ci[best, CA.CI_COL])
                cz.version[0] += 1

    def _canon_loc_col(self, c: int, lb: int) -> int:
        """Planner column (in entry c's coordinates) of a canonical row's locus action (the source scope's raw action,
        which is the entry's own column)."""
        return int(lb) if lb >= 0 else -1

    def _scene_matches_canon(self, s: int, p, c: int) -> bool:
        if int(self.kin.s_ident[s]):
            return True
        rc = self.cz.canon_rows(c)
        if rc.size == 0:
            return False
        hs = np.unique(np.concatenate([self.cz.ci[rc, CA.CI_PH], self.cz.ci[rc, CA.CI_GV], self.cz.ci[rc, CA.CI_RES]]))
        hs = hs[hs != 0]
        cnts = np.bincount(np.clip(p.ehash % 1021, 0, 1020), minlength=1021)
        for e in range(p.n):
            if e == p.f or int(cnts[int(p.ehash[e] % 1021)]) > RARE_PROTO:
                continue
            pa = p.xd[e]
            pa_nz = pa[pa != 0]
            eh = int(p.ehash[e])
            for h in hs.tolist():
                if eh == int(h):
                    return True
                if self.cfg.backend != 2 and pa_nz.size:
                    pb = self._pairs_of(s, int(h))
                    if np.intersect1d(pa_nz, pb[pb != 0]).size > 0:
                        return True
        return False

    def map_partner_roles(self, s: int, p) -> None:
        """Arity-2 raw actions of a scope with no own interaction knowledge: canonical column whose partner plays the
        same role (exact hash, or embedding similarity >= role threshold for backends 0 / 1). Candidates are the rows'
        (column, partner) pairs and the silent V2 setters they name (setter column, setter partner)."""
        cz, kin = self.cz, self.kin
        na = int(kin.s_meta[s, 0])

        best_e, best_n = -1, 0
        for c in range(int(kin.c_n[0])):
            if int(kin.c_meta[c, 2]) != int(p.d):
                continue
            cand = self._role_pairs(c)
            if not cand:
                continue
            hits = 0
            for a in range(na):
                e = int(p.partner[a]) if a < p.partner.size else -1
                if e >= 0:
                    pa = p.xd[e]
                    pa_nz = pa[pa != 0]
                    if any(self._sim(pa, self._pairs_of(s, ph), int(p.ehash[e]), ph)
                           >= self._role_thr(pa, self._pairs_of(s, ph))
                           or (self.cfg.backend != 2 and pa_nz.size > 0
                               and np.intersect1d(pa_nz, self._pairs_of(s, ph)[self._pairs_of(s, ph) != 0]).size > 0)
                           for _, ph in cand):
                        hits += 1
            if hits > best_n:
                best_e, best_n = c, hits
        if best_e < 0:
            return
        cand = self._role_pairs(best_e)
        cz.ix_ent[s] = best_e
        c_arities = [int((self._pairs_of(s, ph) != 0).sum()) for _, ph in cand]
        scored = []
        for a in range(na):
            e = int(p.partner[a]) if a < p.partner.size else -1
            if e < 0 or int(cz.ix_col[s, a]) >= 0:
                continue
            pa = p.xd[e]
            ar_e = int((pa != 0).sum())
            has_same_ar = any(ca == ar_e for ca in c_arities)
            for (col, ph), ca in zip(cand, c_arities):
                if has_same_ar and ca != ar_e:
                    continue
                pb = self._pairs_of(s, ph)
                sim = self._sim(pa, pb, int(p.ehash[e]), ph)
                shared = int(self.cfg.backend != 2 and np.intersect1d(pa[pa != 0], pb[pb != 0]).size)
                if sim >= self._role_thr(pa, pb) or shared > 0:
                    scored.append((shared, int(ca == ar_e), sim, a, col))
        scored.sort(reverse=True)
        for _, _, _, a, col in scored:
            if int(cz.ix_col[s, a]) < 0 and not np.any(cz.ix_col[s] == col):
                cz.ix_col[s, a] = col
        cz.version[0] += 1

    def _role_pairs(self, c: int) -> list:
        """(canonical column, partner hash) of entry c's interaction rows and of the V2 setters they name."""
        cz = self.cz
        out = []
        for r in cz.canon_rows(c).tolist():
            if int(cz.ci[r, CA.CI_EFF]) == CA.EF_DROP:
                continue
            out.append((int(cz.ci[r, CA.CI_COL]), int(cz.ci[r, CA.CI_PH])))
            if int(cz.ci[r, CA.CI_SCOL]) >= 0:
                out.append((int(cz.ci[r, CA.CI_SCOL]), int(cz.ci[r, CA.CI_SPH])))
        return out

    def _side_effects(self, s: int, p, p2, a: int, ph: int, ch: int, kp: int, kc: int, ents: list, hold: list,
                      hnew: list) -> None:
        """A side effect on a distinct entity the model did not predict: a COUPLED override (never the canonical
        effect model); with use_override = 0 nothing is stored."""
        ctx = self.ctx
        for e, ho, hn in zip(ents, hold, hnew):
            kt = self._proto_index(s, ho)
            predicted = False
            if ctx is not None and ctx.cp_a.size:
                m = (ctx.cp_a == a) & (ctx.cp_k == kp) & (ctx.cp_kc == kc + 1) & (ctx.cp_tgt == kt)
                predicted = bool(np.any(m & (ctx.cp_new == self._proto_index(s, hn))))
            if predicted:
                continue
            self.stats[ST_SURPRISE] += 1
            self.ep[EP_SURPRISE] += 1
            if not self.cfg.use_override:
                continue
            kn = self._proto_index(s, hn)
            hazard = kn <= 0 or not self.kin.p_seen[s, kn].any()
            tab = self.ovr_ep if (self.weights_frozen or s == EPH) else self.ovr
            if tab.record_coupled(s, ph, ch, a, ho, hn, hazard, True):
                self.stats[ST_OVR_W] += 1
                self.stats[ST_COUPLED] += 1
                self.plan_a = np.zeros(0, dtype=np.int64)
            hit = np.flatnonzero(p2.ids == p.ids[e])
            if hit.size and not self.weights_frozen and s != EPH:
                self.cz.remember(hn, p2.xd[int(hit[0])])

    def _trial_outcome(self, s: int, i: int, y: int, t: int, ch: int) -> None:
        """First attempt of a target context at t >= t_ref(c) with its observable condition held (the carried
        prototype of every recorded success): one outcome per setter candidate per episode."""
        cz = self.cz
        hstar = cz.success_carry(i)
        if hstar != 0 and ch != hstar:
            return
        for j in cz.setter_rows(i).tolist():
            if j in self.trial_seen or int(cz.st_meta[j, 4]) != CA.PROVISIONAL or t < cz.t_ref(j):
                continue
            a_c, h_c = int(cz.st_meta[j, 2]), int(cz.st_meta[j, 3])
            before = [(x, h) for x, h, tt in zip(self.ep_exec_a, self.ep_exec_h, self.ep_exec_t) if tt < t]
            did_c = (a_c, h_c) in before
            others = [jj for jj in cz.setter_rows(i).tolist() if jj != j and int(cz.st_meta[jj, 4]) == CA.PROVISIONAL
                      and (int(cz.st_meta[jj, 2]), int(cz.st_meta[jj, 3])) in before]
            ident = [jj for jj in cz.identified(i).tolist() if (int(cz.st_meta[jj, 2]), int(cz.st_meta[jj, 3])) in before]
            mode = -1
            if self.cfg.require_intervention:
                if did_c and not others:
                    mode = 1
                elif not did_c and not ident:
                    mode = 0
            elif did_c:
                mode = 1
            self.trial_seen.append(j)
            if mode >= 0 and self._persist_ok(s):
                cz.add_trial(j, bool(mode), int(y), bool(self.cfg.require_intervention))
        if i == self.trial_tgt and self.trial_mode != TRIAL_NONE and t >= cz.t_ref(self.trial_row):
            if not self.trial_done:
                self.ix_last_t = t + 1
            self.trial_done = True

    def _observe_prompt(self, p, p2) -> None:
        if p.goal_kind != GK_PROMPT or self.pr_scene is None:
            return
        fpos = p2.pos[p2.f]
        for eid in self.pr_scene[1].tolist():
            hit = np.flatnonzero(p.ids == eid)
            if hit.size and np.array_equal(p.pos[int(hit[0])], fpos):
                self.pr_entered = int(eid)
                self.pr_reward = int(p2.reward > 0 or p2.solved)

    # ------------------------------------------------------------------ end-of-episode causal and prompt learning
    def _end_causal(self, s: int) -> None:
        cz = self.cz
        self._ep_v1_rows = 0
        T = self.traj_n
        keep, link, visited = CA.backward_slice(self.traj, T, int(self.act_e.size))
        self.ep[EP_SLICE_VISITED] = visited
        self.stats[ST_SLICE_VISITS] += visited
        self.stats[ST_SLICE_MAX] = max(int(self.stats[ST_SLICE_MAX]), visited)
        if not self._persist_ok(s):
            cz.ov_eff[:] = 0
            return
        gate = bool(self.cfg.use_her_slice) or bool(self.ep_solved)
        if not gate:
            cz.ov_eff[:] = 0
        if gate:
            sal_ctx = set(int(x[0]) for x in self.ep_att if x[1])
            cz.commit_overlay(np.asarray(sorted(set(int(x[0]) for x in self.ep_att)), dtype=np.int64))
            for (i, y, ch, t, bits, states, eff, res, ph) in self.ep_att:
                cz.record(i, y, ch, t, bits, states, eff, res)
                self.stats[ST_IX_ROWS] += int(not self.weights_frozen)
                if (i in sal_ctx or int(cz.cx_eff[i, 2]) > 0) and ch and not self.weights_frozen:
                    pch = self._pairs_of(s, ch)
                    pph = self._pairs_of(s, ph)
                    self.core.add_v1(pch, pph, int(y), self.rng)
                    self._ep_v1_rows += 1
                    if y and eff == CA.EF_SET:
                        nz_c = pch[pch != 0]
                        for k_ in range(1, int(self.kin.p_n[s])):
                            hn = int(self.kin.p_key[s, k_])
                            if hn in (0, ch, res):
                                continue
                            pn = self.kin.p_pairs[s, k_]
                            nz_n = pn[pn != 0]
                            if nz_n.size and not np.isin(nz_n, nz_c).any():
                                self.core.add_v1(pn, pph, 0, self.rng)
                                self._ep_v1_rows += 1
            for t in range(T):
                if keep[t] and link[t] >= 0:
                    a1, a2 = int(self.traj_a[t]), int(self.traj_a[int(link[t])])
                    if 0 <= a1 < A_MAX and 0 <= a2 < A_MAX:
                        cz.j_en[s, a1, a2] += 1.0
                        cz.j_n[s, a1] += 1.0
            acq = [(x[0], x[8]) for x in self.ep_att if x[1] and x[6] == CA.EF_ACQUIRE]
            drp = [(x[0], x[8]) for x in self.ep_att if x[1] and x[6] == CA.EF_DROP]
            for i1, h1 in acq:
                for i2, h2 in drp:
                    if h1 == h2:
                        cz.j_ex[s, int(cz.cx_meta[i1, 1]), int(cz.cx_meta[i2, 1])] += 1.0
            byp = {}
            for x in self.ep_att:
                byp.setdefault(int(x[8]), set()).add(int(cz.cx_meta[x[0], 1]))
            for acts in byp.values():
                for a1 in acts:
                    for a2 in acts:
                        if a1 != a2:
                            cz.j_tt[s, a1, a2] += 1.0
        # V2 screening: a success of an unexplained context makes earlier silent contexts PROVISIONAL
        for (i, y, ch, t, bits, states, eff, res, ph) in self.ep_att:
            if not y or not cz.unexplained(i):
                continue
            for a_c, h_c, t_c in zip(self.ep_exec_a, self.ep_exec_h, self.ep_exec_t):
                if t_c >= t:
                    continue
                ic = cz.find(s, a_c, h_c)
                if ic < 0 or ic == i or cz.counts(ic)[0] > 0:
                    continue
                if int(cz.find_setter(i, s, a_c, h_c)) >= 0 and int(cz.st_meta[cz.find_setter(i, s, a_c, h_c), 4]) == CA.CONFOUNDED:
                    continue
                cz.add_candidate(i, s, a_c, h_c, t)
            break

    def _end_prompt(self, s: int) -> None:
        if self.pr_scene is None or self.pr_entered < 0 or self.weights_frozen or not self.cfg.use_prompt:
            return
        toks, ids, pairs, adj = self.pr_scene
        hit = np.flatnonzero(ids == self.pr_entered)
        if hit.size == 0:
            return
        ch = int(hit[0])
        rw = int(self.pr_reward)
        self.ps.update(toks, pairs, adj, ch, rw)
        self.stats[ST_PROMPT_W] += 1
        self.stats[ST_PERSIST_W] += 1
        if self.cfg.backend != 2:
            slots, w, rho = self.ps.spans(toks)
            self.core.add_prompt(slots, w, rho, pad_pairs(pairs, pairs.shape[0]), adj, ch, rw, self.rng)
            self._ep_prompt_rows += 1

    def _refresh_prompts(self) -> None:
        m = int(min(self.core.pr_n[0], self.core.pr_tok.shape[0]))
        for j in range(m):
            tk = self.core.pr_tok[j]
            tok = self.ps.tok_key[np.clip(tk[tk >= 0], 0, self.ps.tok_key.size - 1)]
            _, wj, rj = self.ps.spans(tok)
            self.core.refresh_prompt_weights(j, wj, rj)

    # ------------------------------------------------------------------ rewards
    def _feat_of(self, s: int, v: int, z: np.ndarray) -> tuple[np.ndarray, bool]:
        """Reward features of the current state; on a rank scope only where the normalized rank is grounded."""
        kin = self.kin
        if int(kin.s_dv[s]) > 0:
            return VL.feats(np.zeros(1), z[None, :])[0], True
        if self._rank_scope(s):
            lo, S = (int(x) for x in kin.rank_model(s)[:2])
            if not 0 <= v < S:
                return np.zeros(VL.NF), False
            A, R, F = kin._rk_rows(s)
            rel = lo + v
            if not AL.rk_grounded(F, rel):
                self.stats[ST_VALUE_OVR_UNGROUNDED] += 1
                return np.zeros(VL.NF), False
            off, ms = AL.rk_cells(F)
            ok = (off + rel >= 0) & (off + rel <= ms - 1)
            rn = float((off[ok] + rel)[0] / max(int(ms[ok][0]) - 1, 1))
            return VL.feats(np.array([rn]), np.zeros((1, C_MAX)))[0], True
        rk, ms = kin.state_rank(s)
        if ms > 0 and 0 <= v < MP and rk[v] >= 0:
            return VL.feats(np.array([rk[v] / max(ms - 1, 1)]), np.zeros((1, C_MAX)))[0], True
        return np.zeros(VL.NF), False

    def _learn_reward(self, s: int, p, v: int, a: int, rs1: int, r: float, commit: bool, live: bool) -> None:
        """Reward bookkeeping: scope buffers; for commits under a canonical reward snapshot, commit-column feedback,
        provisional refits of the source scope, and contradictions routed to VALUE overrides (only at grounded ranks
        on rank scopes) or, in the destructive control, into the shared canonical fit."""
        kin = self.kin
        if live and rs1 >= 0:
            kin.record_reward(s, rs1, a, r)
        if not commit:
            return
        c = self._value_entry(s)
        if c < 0 or int(kin.c_wset[c]) == 0:
            return
        if int(kin.s_ident[s]):
            if live:
                kin.snapshot_rewards(s, final=kin.design_identifiable(s), refresh=True)
            return
        phi, ok = self._feat_of(s, v, p.cv[p.f])
        if not ok:
            return
        cols = self._commit_cols(s, a)
        if cols.size == 0:
            return
        preds = kin.c_w[c, cols] @ phi
        if cols.size > 1 and live:
            kin.commit_feedback(s, a, cols, preds, r)
            cols = self._commit_cols(s, a)
            preds = kin.c_w[c, cols] @ phi
        if cols.size != 1:
            return
        surprise = abs(r - float(preds[0])) > 1.0
        op = int(cols[0])
        if self.cfg.use_override:
            tab = self.ovr_ep if (self.weights_frozen or s == EPH) else self.ovr
            if surprise or tab.find(tab.kfor(s, OV.R_VALUE, p.focal_hash, op)) >= 0:
                tab.record_value(s, p.focal_hash, op, r, surprise)
                self.stats[ST_VALUE_OVR] += int(surprise)
        elif surprise and self.cfg.destructive and not self.weights_frozen:
            kin.destructive_refit(c, op, phi, r)
            self.stats[ST_DESTRUCT] += 1

    def _weak_identity(self, s: int, p, pos: np.ndarray, a: int, rs: int) -> None:
        """A no-motion outcome that may be a blocked move still rules out every candidate that, under every
        hypothesis row, would have changed the focal state or moved it into an empty position."""
        ok, dw, res = self.kin.hyp_disp(s, a, rs)
        if not ok or dw.shape[0] == 0:
            return
        cols, turn = self.kin._last_cols, self.kin._last_turn
        mv = np.abs(dw).sum(axis=1) > 1e-9
        tgt = pos[None, :] + np.rint(dw).astype(np.int64)
        empty = ~np.isin(pack_pos(tgt, p.d), p.s_keys)
        rule_out_row = turn | (mv & res & empty)
        bad = []
        for c in np.unique(cols).tolist():
            if np.all(rule_out_row[cols == c]):
                bad.append(c)
        if self.kin.eliminate(s, a, np.asarray(bad, dtype=np.int64)):
            self.plan_a = np.zeros(0, dtype=np.int64)

    def _clean(self, p, pos: np.ndarray, dl: np.ndarray, u: int, w: int) -> bool:
        d = p.d
        if d == 0:
            return True
        occ = p.s_keys
        if occ.size and np.isin(pack_pos(pos[None, :], d), occ).any():
            return False
        n1 = int(np.abs(dl).sum())
        if n1 > 0:
            if self.qm != PM_ASTAR and p.is_cont:
                step_h = 1.0 / max(float(p.pos_scale), 1e-6)
                t_f = p.fpos[p.f, :d] + dl[:d].astype(np.float64) * step_h
                m_oth = (p.haspos != 0) & (np.arange(p.n) != p.f)
                occ_hit = bool((np.abs(p.fpos[m_oth, :d] - t_f[None, :]).sum(axis=1) < 0.25 * step_h).any()) if bool(m_oth.any()) else False
                return (not occ_hit) and n1 <= 1
            return not np.isin(pack_pos((pos + dl)[None, :], d), occ).any() and n1 <= 1
        if w != u:
            return True
        return self._outcome_clean(self.scope, p, pos, int(self.pre[2]), u)

    def _mark_seen(self, s: int, p, pos: np.ndarray, pdl: np.ndarray) -> None:
        """The focal tried to enter the entity at pos + pdl in context b = beyond_empty (seen per (prototype, b))."""
        t = pos + pdl
        hit = np.flatnonzero((p.pkey == pack_pos(t[None, :], p.d)[0]) & (np.arange(p.n) != p.f))
        if hit.size == 0:
            return
        k = int(self.ent_proto[int(hit[0])])
        bk = pack_pos((t + pdl)[None, :], p.d)[0]
        b = int(not np.any((p.pkey == bk) & (np.arange(p.n) != p.f)))
        if k > 0 and not self.ep_seen[k, b]:
            self.ep_seen[k, b] = True
            self.ep_eff_ver += 1
            if not (self.weights_frozen or s == EPH) and int(self.kin.p_seen[s, k, b]) == 0:
                self.kin.p_seen[s, k, b] = 1

    def _contact(self, s: int, p, p2, pos: np.ndarray, pdl: np.ndarray, rpos: np.ndarray) -> None:
        d = p.d
        t = pos + pdl
        tk = pack_pos(t[None, :], d)[0]
        hit = np.flatnonzero((p.pkey == tk) & (np.arange(p.n) != p.f))
        if hit.size == 0:
            return
        e = int(hit[0])
        k = int(self.ent_proto[e]) if e < self.ent_proto.size else 0
        if k <= 0:
            return
        dlr = rpos - pos
        if np.array_equal(dlr, pdl):
            kf = 1
        elif not dlr.any():
            kf = 0
        else:
            return
        j = np.flatnonzero(p2.ids == int(p.ids[e]))
        if j.size == 0:
            return
        pm = p2.pos[int(j[0])] - p.pos[e]
        if np.array_equal(pm, pdl):
            kpp = 1
        elif not pm.any():
            kpp = 0
        else:
            return
        if (self.qm != PM_ASTAR and self.ana is not None and self.bank is not None and 0 < k < PROTO_CAP
                and self._proto_count is not None and k < self._proto_count.size
                and 0 < int(self._proto_count[k]) <= RARE_PROTO and k not in self._result_protos(s)):
            self.ana.observe_behavior(k, AN.B_BLOCKS, 1 if kf == 0 else 0, self.bank, strict_contra=True)
            if kpp == 1:
                self.ana.observe_behavior(k, AN.B_MOVES, 1, self.bank, strict_contra=False)
            elif kf == 0:
                self.ana.observe_behavior(k, AN.B_MOVES, 0, self.bank, strict_contra=False)
            self.dyna_cnt[DC_ANA_UPDATES] += 1
        bk = pack_pos((t + pdl)[None, :], d)[0]
        b = int(not np.any((p.pkey == bk) & (np.arange(p.n) != p.f)))
        frozen = self.weights_frozen or s == EPH
        sl = self.kin.slot_of(kf, kpp, create=not frozen)
        if sl < 0:
            return
        if int(self.ep_eff[k, b]) != sl:
            self.ep_eff[k, b] = sl
            self.ep_eff_ver += 1
        if not frozen:
            self.kin.p_seen[s, k, b] = sl + 2
            self.rows_pu.append(self.kin.focal_invariant(s, p.xd[p.f], False))
            self.rows_pv.append(p.xd[e].copy())
            self.rows_g.append(np.array([1.0, float(b)]))
            self.rows_y.append(sl)
            self.stats[ST_ROWS] += 1

    def _record_override(self, s: int, ctx: PL.Ctx, p, p2, pos: np.ndarray, v: int, c: int, pdl: np.ndarray,
                         rpos: np.ndarray, v2: int) -> None:
        tab = self.ovr_ep if (self.weights_frozen or s == EPH) else self.ovr
        d = p.d
        changed = False
        dlr = rpos - pos
        if d == 0:
            if c >= 0:
                changed |= tab.record(s, OV.R_STATE, int(p.focal_hash), c, OV.M_DISC, int(p2.focal_hash), 0, True)
            if changed:
                self.stats[ST_OVR_W] += 1
                self.plan_a = np.zeros(0, dtype=np.int64)
            return
        if p2.failed and d > 0:
            lk = pack_pos(rpos[None, :], d)[0]
            hit = np.flatnonzero((p.pkey == lk) & (np.arange(p.n) != p.f))
            if hit.size:
                changed |= tab.record(s, OV.R_HAZARD, int(p.ehash[int(hit[0])]), 0, OV.M_HAZARD, 0, 0, True)
        lp_e = np.flatnonzero((p.pkey == pack_pos(pos[None, :], d)[0]) & (np.arange(p.n) != p.f)) if d > 0 else np.zeros(0, dtype=np.int64)
        locus = False
        if lp_e.size and c >= 0:
            lh = int(p.ehash[int(lp_e[0])])
            cols = [c2 for c2 in range(ctx.ncols) if c2 != c and ctx.known_col[c2, v] and int(ctx.T[c2, v]) == v2
                    and np.array_equal(ctx.Dw[c2, v], dlr)]
            locus = True
            if cols:
                changed |= tab.record(s, OV.R_LOCUS, lh, c, OV.M_OPSUB, int(cols[0]), 0, True)
            elif pdl.any() and np.array_equal(dlr, -pdl) and v2 == int(ctx.T[c, v]):
                changed |= tab.record(s, OV.R_LOCUS, lh, c, OV.M_LINEAR, -1, 0, True)
            elif v2 >= 0 and v2 != int(ctx.T[c, v]) and not dlr.any():
                changed |= tab.record(s, OV.R_LOCUS, lh, c + 64 * (v + 1), OV.M_DISC, v2, 0, True)
            else:
                locus = False
        if not locus and pdl.any() and c >= 0:
            t = pos + pdl
            hit = np.flatnonzero((p.pkey == pack_pos(t[None, :], d)[0]) & (np.arange(p.n) != p.f))
            if hit.size:
                e = int(hit[0])
                sh = int(p.ehash[e])
                k = int(self.ent_proto[e])
                n1 = int(np.abs(pdl).sum())
                along = int(np.dot(dlr, pdl)) // max(n1 * n1, 1)
                collinear = np.array_equal(dlr, along * pdl)
                bk = pack_pos((t + pdl)[None, :], d)[0]
                bb = int(not np.any((p.pkey == bk) & (np.arange(p.n) != p.f)))
                if not dlr.any() and not ctx.novel[k, bb]:
                    changed |= tab.record(s, OV.R_SURFACE, sh, c, OV.M_BLOCK, 0, 0, True)
                    changed |= tab.record(s, OV.R_SURFACE, sh, OV.ANY_OP, OV.M_BLOCK, 0, 0, True)
                elif collinear and along >= 2 and self._slide_fits(ctx, pos, pdl, k, rpos):
                    changed |= tab.record(s, OV.R_SURFACE, sh, c, OV.M_SLIDE, 0, 0, True)
                    changed |= tab.record(s, OV.R_SURFACE, sh, OV.ANY_OP, OV.M_SLIDE, 0, 0, True)
                elif dlr.any() and not np.array_equal(dlr, pdl):
                    lk = pack_pos(rpos[None, :], d)[0]
                    land = np.flatnonzero((p.pkey == lk) & (np.arange(p.n) != p.f))
                    if land.size and not p2.failed:
                        changed |= tab.record(s, OV.R_PORTAL, sh, 0, OV.M_PORTAL, int(p.ehash[int(land[0])]), 0, True)
                    elif not p2.failed:
                        changed |= self.ovr_ep.record(s, OV.R_EXACT, int(pack_pos(t[None, :], d)[0]), 0, OV.M_EXACT,
                                                      int(lk), 0, True)
        if changed:
            self.stats[ST_OVR_W] += 1
            self.plan_a = np.zeros(0, dtype=np.int64)

    def _slide_fits(self, ctx: PL.Ctx, pos: np.ndarray, pdl: np.ndarray, k: int, rpos: np.ndarray) -> bool:
        surf = ctx.surf
        ctx.surf = surf.copy()
        ctx.surf[k, ctx.ncols] = OV.M_SLIDE
        haz = ctx.hazard
        ctx.hazard = np.zeros_like(haz)
        out = PL.Sweep.simulate(ctx, pos[None, :], pdl)
        ctx.surf, ctx.hazard = surf, haz
        return out is not None and np.array_equal(out, rpos)

    # ------------------------------------------------------------------ Dyna-2 & Entity Analogy
    def _xsearch(self, ctx: PL.Ctx, nd: tuple, mode: int, budget: int) -> int:
        """One exploration request (XT_FREE / XT_ANY / XT_NOVEL / XT_IX): A* path (first action) or Dyna-2."""
        if self.qm != PM_ASTAR:
            a = self._dyna_consult(ctx, nd, mode)
            if a >= 0:
                self.ctl = CT_Q0 + mode
            return a
        uo, up = bool(self.cfg.use_override), bool(self.cfg.sweep and self.cfg.portal_term)
        eacts, ekeys, _, exp, _ = PL.astar(ctx, self.sweep, nd, uo, up, mode, budget, self._ws)
        self._count_plan(exp)
        if eacts.size:
            self.ctl = CT_ASTAR_EXPLORE
            return self._set_plan(eacts, ekeys)
        return -1

    def _sync_analogy(self, s: int, p, pass_any: np.ndarray | None = None) -> None:
        """Sync temporary entity analogy posterior Phi_tilde_E[p, r] with current scope prototypes."""
        pn, _, ppairs = self._p_table(s)
        n_p = int(pn)
        if n_p <= 0:
            return
        scene_aff = np.zeros((n_p, 3), dtype=np.float64)
        cnts = np.zeros(n_p, dtype=np.int64)
        for e in range(p.n):
            if e == p.f:
                continue
            k = int(self.ent_proto[e]) if e < self.ent_proto.size else -1
            if 0 <= k < n_p:
                cnts[k] += 1
        for k in range(n_p):
            if 0 < int(cnts[k]) <= RARE_PROTO:
                scene_aff[k, 0] = 1.0
        pa_cur = pass_any if pass_any is not None else (self.ctx.pass_any if self.ctx is not None else ~self._blk)
        if p.d > 0 and pa_cur is not None:
            for k in range(min(n_p, PL.PC)):
                if scene_aff[k, 0] > 0.5 and not bool(pa_cur[k]):
                    scene_aff[k, 1] = 1.0
        for a in range(p.partner.size):
            pe = int(p.partner[a])
            if 0 <= pe < self.ent_proto.size:
                k = int(self.ent_proto[pe])
                if 0 <= k < n_p:
                    scene_aff[k, 2] = 1.0
        self._sync_ana_noise(s)
        cur_sig = (int(s), n_p, self.bank.count(), int(self.core.steps[0]))
        if (cur_sig == self._ana_sync_sig
                and self.ana.scope == s and self.ana.n_protos == n_p
                and np.array_equal(self.ana.scene_aff[:n_p], np.maximum(self.ana.scene_aff[:n_p], scene_aff))):
            return
        self._ana_sync_sig = cur_sig
        was_fresh = (self.ana.scope != s)
        prev_n = self.ana.n_protos
        prev_phi = self.ana.phi_post[:n_p].copy() if n_p > 0 else None
        self.ana.sync_protos(s, self.bank, self.core, ppairs, n_p, scene_aff, self.cfg.use_entity_analogy)
        if was_fresh and 0 <= s < SCOPE_CAP and self.bank.count() > 0:
            # Reconstruct persisted contact observations strictly from self.kin.p_seen (PI06 resume exact)
            if p.d > 0 and int(self.kin.sl_n[0]) > 0:
                res_ps = self._result_protos(s)
                for k_p in range(1, min(n_p, PROTO_CAP)):
                    if scene_aff[k_p, 0] <= 0.5 or k_p in res_ps:
                        continue
                    ps1 = int(self.kin.p_seen[s, k_p, 1])
                    ps0 = int(self.kin.p_seen[s, k_p, 0])
                    sl_p = (ps1 - 2) if ps1 >= 2 else ((ps0 - 2) if ps0 >= 2 else -1)
                    if 0 <= sl_p < int(self.kin.sl_n[0]):
                        kf_p = int(self.kin.sl[sl_p, 0])
                        kpp_p = int(self.kin.sl[sl_p, 1])
                        self.ana.observe_behavior(k_p, AN.B_BLOCKS, 1 if kf_p == 0 else 0, self.bank, strict_contra=True)
                        if kpp_p == 1:
                            self.ana.observe_behavior(k_p, AN.B_MOVES, 1, self.bank, strict_contra=False)
                        elif kf_p == 0:
                            self.ana.observe_behavior(k_p, AN.B_MOVES, 0, self.bank, strict_contra=False)
            if self.cfg.use_override:
                # Reconstruct coupled-hazard contradictions strictly from persisted self.ovr (guarantees PI06 resume exactness)
                ph, _, _, _, hz = self.ovr.coupled_rows(s)
                if ph.size > 0:
                    _, pkey_s, _ = self._p_table(s)
                    for q in range(ph.size):
                        if not bool(hz[q]):
                            continue
                        pq = int(ph[q])
                        for k_c in range(1, n_p):
                            hk_c = int(pkey_s[k_c])
                            if hk_c == 0:
                                continue
                            for kc_c in range(1, n_p):
                                hkc = int(pkey_s[kc_c])
                                if hkc != 0 and OV.OverrideTable.pair_hash(hk_c, hkc) == pq:
                                    self.ana.observe_pair_contradiction(kc_c, k_c)
                                    self.ana.observe_contradiction(kc_c, self.bank, AN.B_V1)
        if prev_n != self.ana.n_protos or (prev_phi is not None and not np.array_equal(prev_phi, self.ana.phi_post[:n_p])):
            self.dyna_cnt[DC_ANA_UPDATES] += 1

    def _analogy_ix_rules(self, s: int, p, ctx: PL.Ctx, protos: list[int], carry_opts: list[int],
                          hk: np.ndarray, goal_k: int, bit_next: list[int]) -> None:
        """Predict unseen-entity interaction rules strictly from TempEntityAnalogy + EntityConceptBank.C_star.

        Marginalizes predicted entity affordances over arity-compatible unmapped raw action slots until real
        entity-state deltas bind each raw action locally.
        """
        cz = self.cz
        na = ctx.na
        # Determine which raw actions are already locally bound to EF_ACQUIRE / EF_DROP / EF_SET in scope s
        a_eff = np.zeros(na, dtype=np.int64)
        for ci in cz.scope_contexts(s).tolist():
            ca = int(cz.cx_meta[ci, 1])
            if 0 <= ca < na and cz.counts(ci)[0] > 0:
                a_eff[ca] = int(cz.effect(ci)[0])
        is_ar2 = np.array([(a < p.arity.size and int(p.arity[a]) == 2) or int(ctx.part[a]) >= 0 for a in range(na)], dtype=bool)
        part_proto = np.full(na, -1, dtype=np.int64)
        for a in range(na):
            if is_ar2[a]:
                pe = int(p.partner[a]) if a < p.partner.size else -1
                if 0 <= pe < self.ent_proto.size:
                    part_proto[a] = int(self.ent_proto[pe])
        unary_m = ~is_ar2
        # A bound unary acquire verb is a prerequisite for predicting a drop; binding one verb never excludes other
        # unbound verbs from carrying the same or another interaction (several unary verbs may share one domain)
        has_acq_u = bool(np.any((a_eff == CA.EF_ACQUIRE) & unary_m))
        # Precompute expected_beta for active prototypes (fixed-rank numeric arrays)
        eb_arr = np.zeros((PROTO_CAP, AN.F_BETA), dtype=np.float64)
        eb_valid = np.zeros(PROTO_CAP, dtype=bool)
        for k in protos:
            if 0 < k < self.ana.n_protos:
                eb_arr[k] = self.ana.expected_beta(k, self.bank)
                eb_valid[k] = True
        for a in range(na):
            if not ctx.ix_cand[a]:
                continue
            ae = int(a_eff[a])
            ar2 = bool(is_ar2[a])
            pk_a = int(part_proto[a])
            for k in protos:
                if ar2 and pk_a >= 0 and k != pk_a:
                    continue
                h = int(hk[k])
                if h == 0:
                    continue
                i = cz.find(s, a, h)
                local_rows = cz.rows(i) if (i >= 0 and sum(cz.counts(i)) > 0) else np.zeros((0, CA.RC_W), dtype=np.int64)
                if ctx.ix_type[a, k] != CA.EF_NONE:
                    if ctx.ix_type[a, k] == CA.EF_SET:
                        tried_h = local_rows[:, CA.RC_CARRY]
                        for kc in carry_opts:
                            if bool(np.any(tried_h == int(hk[kc]))):
                                continue
                            if (self.ana.coupling_score(kc, k, AN.C_COUPLED_SIDE, self.bank) <= 0.25
                                    and self.ana.coupling_score(kc, k, AN.C_CARRY_UNLOCK, self.bank) >= 0.20):
                                ctx.ix_ok[a, k, kc + 1] = True
                    continue
                if not bool(eb_valid[k]):
                    continue
                eb = eb_arr[k]
                # 0. EF_DROP prediction: an action bound to EF_DROP, or an unbound unary verb once another unary verb is
                # already bound to EF_ACQUIRE (ix_type holds one effect per (action, prototype), so this hypothesis must
                # be placed before the acquire prediction or it is never reachable)
                need_drop_k = (float(eb[AN.B_V1]) < 0.35
                               or float(self.ana.S_pair_contra[k].sum()) > 0.0
                               or (float(self.ana.n_obs[k, AN.B_V1]) > 0.0 and float(self.ana.k_obs[k, AN.B_V1]) == 0.0))
                allow_drop = (ae == CA.EF_DROP) or (ae == CA.EF_NONE and not ar2 and has_acq_u and need_drop_k)
                if (float(eb[AN.B_DROP]) >= 0.45 or float(eb[AN.B_ACQ]) >= 0.45) and allow_drop:
                    fk_drop = int(PL.ix_key(np.array([a]), np.array([0]), np.array([k + 1]))[0])
                    if not bool(np.any(self.ix_tried == fk_drop)):
                        ctx.ix_type[a, k] = CA.EF_DROP
                        ctx.ix_ok[a, k, :] = True
                        continue
                if ae == CA.EF_DROP:
                    continue
                # 1. EF_ACQUIRE prediction from expected_beta[B_ACQ] (prefer EF_SET when blocking entity has higher B_MUT)
                is_blk_k = (k < PL.PC and not bool(ctx.pass_any[k]))
                allow_acq = (ctx.d > 0 or ar2) and ae in (CA.EF_ACQUIRE, CA.EF_NONE)
                if (float(eb[AN.B_ACQ]) >= 0.40 and not (is_blk_k and float(eb[AN.B_MUT]) >= float(eb[AN.B_ACQ]))
                        and allow_acq):
                    failed_empty = any(int(row[CA.RC_CARRY]) == 0 and not int(row[CA.RC_Y]) for row in local_rows)
                    if not failed_empty:
                        ctx.ix_type[a, k] = CA.EF_ACQUIRE
                        ctx.ix_ok[a, k, :] = False
                        ctx.ix_ok[a, k, 0] = True
                        continue
                # 2. EF_SET prediction from expected_beta[B_MUT] + C_star carry/V2 coupling
                allow_set = (ctx.d > 0 or ar2) and ae in (CA.EF_SET, CA.EF_NONE)
                mut_ok = float(eb[AN.B_MUT]) >= 0.45
                if mut_ok and allow_set:
                    if k == goal_k:
                        ctx.ix_new[a, k] = PL.VIRT_GOAL
                    else:
                        # Barriers and passable intermediate entities alike: an unseen mutated (passable) state
                        ctx.ix_new[a, k] = PL.VIRT_PASS
                    ctx.ix_type[a, k] = CA.EF_SET
                    okv = np.ones(PL.PC + 1, dtype=bool)
                    nc_unlock = self.ana.needs_channel(k, AN.C_CARRY_UNLOCK, self.bank)
                    if nc_unlock > 0.50:
                        okv[:] = False
                    if nc_unlock > 0.15:
                        for kc in carry_opts:
                            c_sc = self.ana.coupling_score(kc, k, AN.C_CARRY_UNLOCK, self.bank, cond_mut=True)
                            if c_sc > 0.20 or (bool(eb_valid[kc]) and float(eb_arr[kc, AN.B_V1]) >= 0.45):
                                okv[kc + 1] = True
                    if self.ana.needs_channel(k, AN.C_SET_ENABLE, self.bank) > 0.15 and bit_next[0] < CA.V2_BITS:
                        b = bit_next[0]
                        placed = False
                        for ks in protos:
                            if (ks != k and bool(eb_valid[ks])
                                    and float(eb_arr[ks, AN.B_V2]) >= 0.35
                                    and float(eb_arr[ks, AN.B_V2]) > float(eb_arr[ks, AN.B_ACQ])
                                    and self.ana.coupling_score(ks, k, AN.C_SET_ENABLE, self.bank, cond_mut=True) > 0.25):
                                for a2 in range(na):
                                    if ctx.ix_cand[a2] and (ctx.d > 0 or is_ar2[a2]) and (int(a_eff[a2]) in (CA.EF_NONE, CA.EF_SET)):
                                        if is_ar2[a2] and int(part_proto[a2]) >= 0 and int(part_proto[a2]) != ks:
                                            continue
                                        ctx.ix_set[a2, ks] |= 1 << b
                                        placed = True
                        if placed:
                            bit_next[0] += 1
                            ctx.ix_need[a, k] |= 1 << b
                    need_ak = int(ctx.ix_need[a, k])
                    for row in local_rows:
                        if not int(row[CA.RC_Y]) and (int(row[CA.RC_BITS]) & need_ak) == need_ak:
                            kc_r = self._proto_index(s, int(row[CA.RC_CARRY])) if int(row[CA.RC_CARRY]) else 0
                            if kc_r >= 0:
                                okv[kc_r + 1 if kc_r > 0 else 0] = False
                    ctx.ix_ok[a, k] = okv
                    continue

    def _sync_ana_noise(self, s: int) -> None:
        """Sync empirical scope transition noise eps_s grouping strictly by guard context (carry, v2_bits)."""
        if self.ana is None:
            return
        n_inc = 0.0
        n_tri = float(self.stats[ST_STEPS])
        if 0 <= s < SCOPE_CAP:
            for ci in self.cz.scope_contexts(s).tolist():
                rows = self.cz.rows(ci)
                nr = rows.shape[0]
                if nr == 0:
                    continue
                n_tri += float(nr)
                if nr < 2:
                    continue
                gkeys = rows[:, CA.RC_CARRY] ^ (rows[:, CA.RC_BITS] * 0x9E3779B9)
                ys = rows[:, CA.RC_Y]
                uniq_g = np.unique(gkeys)
                for gk_u in uniq_g.tolist():
                    m_g = (gkeys == gk_u)
                    y1 = int(np.sum(ys[m_g] != 0))
                    y0 = int(np.sum(ys[m_g] == 0))
                    if y1 > 0 and y0 > 0:
                        n_inc += float(min(y1, y0))
        self.ana.set_scope_noise(n_inc, n_tri)

    def _dyna_pref_ix_proto(self, ctx: PL.Ctx, nd: tuple) -> int:
        """Value-of-Information (VOI) + posterior-entropy probing: prioritize uncertain causally relevant prototypes."""
        if not self.cfg.use_entity_analogy or self.ana is None or self.bank is None or self.bank.count() == 0:
            return -1
        if ctx.ne == 0:
            return -1
        car = int(nd[2][0])
        es0, ep0 = nd[3][0, : ctx.ne], nd[4][0, : ctx.ne]
        sep = self.dyna.sep_for(ctx, nd[0][0], nd[3][0], nd[4][0], self._dyna_model_ver(ctx)) > 0.5
        comp_s = self.dyna.start_comp_cached(ctx, nd[0][0], nd[3][0], nd[4][0])
        d_goal = max(float(PL.h_base(ctx, nd[0], use_portal=True, v=nd[1])[0]), 2.0)
        gain_scale = 16.0 if sep else d_goal
        if car < 0:
            res_ps = (np.asarray(self._result_protos(self.scope), dtype=np.int64) if 0 <= self.scope < SCOPE_CAP
                      else np.zeros(0, dtype=np.int64))
            best_k, best_voi = -1, 0.0
            for j in range(ctx.ne):
                kj = int(es0[j])
                if kj <= 0 or kj >= self.ana.n_protos or ep0[j, 0] == PL.POS_NONE or not self.dyna.ent_reachable(ctx, ep0[j], comp_s) or bool(np.any(res_ps == kj)):
                    continue
                if self.ana.gamma[kj] <= 0.0 or float(self.ana.n_obs[kj, AN.B_ACQ]) >= 1.0 or float(self.ana.S_pair_contra[kj].sum()) > 0.0:
                    continue
                eb = self.ana.expected_beta(kj, self.bank)
                p_use = max(float(eb[AN.B_ACQ]), float(eb[AN.B_V1]), float(eb[AN.B_V2]))
                if p_use <= 0.05:
                    continue
                unc = self.ana.uncertainty(kj, self.bank)
                d_j = float(np.abs(nd[0][0, : ctx.d] - ep0[j, : ctx.d]).sum()) if ctx.d > 0 else 0.0
                voi = p_use * (1.0 + 0.5 * unc) * gain_scale - d_j
                if voi > best_voi:
                    best_voi, best_k = voi, kj
            if best_k < 0 and sep:
                best_d = 1e9
                for j in range(ctx.ne):
                    kj = int(es0[j])
                    if kj <= 0 or kj >= self.ana.n_protos or ep0[j, 0] == PL.POS_NONE or not self.dyna.ent_reachable(ctx, ep0[j], comp_s):
                        continue
                    if self.ana.gamma[kj] <= 0.0 or float(self.ana.n_obs[kj, AN.B_ACQ]) >= 1.0 or float(self.ana.S_pair_contra[kj].sum()) > 0.0:
                        continue
                    if float(self.ana.scene_aff[kj, 0]) <= 0.5:
                        continue
                    d_j = float(np.abs(nd[0][0, : ctx.d] - ep0[j, : ctx.d]).sum()) if ctx.d > 0 else 0.0
                    if d_j < best_d:
                        best_d, best_k = d_j, kj
            return best_k
        k_car = int(es0[car]) if 0 <= car < ctx.ne else 0
        if k_car > 0 and k_car < self.ana.n_protos:
            dver = self._dyna_model_ver(ctx)
            cut_b = self.dyna.cut_barriers(ctx, nd[0][0], nd[3][0], nd[4][0], dver) if sep else None
            any_contra_cut = False
            best_k, best_voi = -1, (-1e9 if sep else 0.0)
            for j in range(ctx.ne):
                kj = int(es0[j])
                if kj <= 0 or kj >= self.ana.n_protos or ep0[j, 0] == PL.POS_NONE or not self.dyna.ent_reachable(ctx, ep0[j], comp_s):
                    continue
                if cut_b is not None and not bool(cut_b[j]):
                    continue
                if float(self.ana.S_pair_contra[k_car, kj]) > 0.0:
                    any_contra_cut = True
                    continue
                if self.ana.gamma[kj] <= 0.0 or float(self.ana.k_obs[kj, AN.B_MUT]) >= 1.0:
                    continue
                if sep and kj < PL.PC and (bool(ctx.pass_any[kj]) or bool(ctx.acq_ok[kj])):
                    continue
                eb = self.ana.expected_beta(kj, self.bank)
                c_sc = self.ana.coupling_score(k_car, kj, AN.C_CARRY_UNLOCK, self.bank)
                p_unlock = max(float(eb[AN.B_MUT]), c_sc)
                if sep and kj < PL.PC and not bool(ctx.pass_any[kj]) and not bool(ctx.acq_ok[kj]):
                    p_unlock = max(p_unlock, 0.15)
                if p_unlock <= 0.05:
                    continue
                unc = self.ana.uncertainty(kj, self.bank)
                d_j = float(np.abs(nd[0][0, : ctx.d] - ep0[j, : ctx.d]).sum()) if ctx.d > 0 else 0.0
                voi = p_unlock * (1.0 + 0.5 * unc) * gain_scale - d_j
                if voi > best_voi:
                    best_voi, best_k = voi, kj
            if best_k < 0 and any_contra_cut:
                return -2
            return best_k
        return -1

    def _observe_analogy_ix(self, s: int, a: int, kp: int, kc: int, eff: int, y: int, has_side: bool) -> None:
        """Update temporary entity analogy counts and contradictions from a real interaction outcome."""
        if self.ana is None or self.bank is None:
            return
        self._sync_ana_noise(s)
        self.dyna_cnt[DC_ANA_UPDATES] += 1
        if eff == CA.EF_ACQUIRE and kp >= 0:
            r_n = self.bank.count()
            if r_n > 0:
                acq_m = self.bank.beta_hat()[:, AN.B_ACQ] > 0.5
                self.ana.S_contra[kp, :r_n] = np.where(acq_m, 0.0, self.ana.S_contra[kp, :r_n])
            self.ana.observe_behavior(kp, AN.B_ACQ, 1, self.bank, strict_contra=False)
            # Retroactively suppress any prototype on which this newly-bound EF_ACQUIRE action already failed empty-handed
            for ci in self.cz.scope_contexts(s).tolist():
                if int(self.cz.cx_meta[ci, 1]) == a and self.cz.counts(ci)[0] == 0 and self.cz.counts(ci)[1] > 0:
                    hp_fail = int(self.cz.cx_meta[ci, 2])
                    kf = self._proto_index(s, hp_fail) if hp_fail else -1
                    if 0 < kf < self.ana.n_protos and kf != kp and float(self.ana.n_obs[kf, AN.B_ACQ]) < 1.0:
                        if any(int(row[CA.RC_CARRY]) == 0 and not int(row[CA.RC_Y]) for row in self.cz.rows(ci)):
                            self.ana.observe_behavior(kf, AN.B_ACQ, 0, self.bank, strict_contra=True)
        elif eff == CA.EF_DROP and kp >= 0:
            self.ana.observe_behavior(kp, AN.B_DROP, 1, self.bank, strict_contra=False)
        elif eff == CA.EF_SET and kp >= 0:
            # Only the observed outcome is recorded (no synthesized negatives on other roles: an entity may be both
            # carryable and mutable, e.g. a fillable vessel or chargeable tool)
            self.ana.observe_behavior(kp, AN.B_MUT, 1, self.bank, strict_contra=False)
            if kc >= 0:
                if has_side:
                    if self._dyna_couplings_n < self._dyna_couplings.shape[0]:
                        self._dyna_couplings[self._dyna_couplings_n] = (kc, kp, AN.C_COUPLED_SIDE)
                        self._dyna_couplings_n += 1
                    self.ana.observe_pair_contradiction(kc, kp, penalize_scope=False)
                else:
                    self.ana.observe_behavior(kc, AN.B_V1, 1, self.bank, strict_contra=False)
                    if self._dyna_couplings_n < self._dyna_couplings.shape[0]:
                        self._dyna_couplings[self._dyna_couplings_n] = (kc, kp, AN.C_CARRY_UNLOCK)
                        self._dyna_couplings_n += 1
                    _, pkey_s, _ = self._p_table(s)
                    hp_s = int(pkey_s[kp]) if 0 < kp < PROTO_CAP else 0
                    ci_s = self.cz.find(s, a, hp_s) if hp_s else -1
                    if ci_s >= 0:
                        for row in self.cz.rows(ci_s):
                            hc_f = int(row[CA.RC_CARRY])
                            if hc_f != 0 and not int(row[CA.RC_Y]):
                                kf_c = self._proto_index(s, hc_f)
                                if 0 < kf_c < self.ana.n_protos and kf_c != kc and float(self.ana.n_obs[kf_c, AN.B_V1]) < 1.0:
                                    self.ana.observe_behavior(kf_c, AN.B_V1, 0, self.bank, strict_contra=True)
        elif not y and kp >= 0 and self.ctx is not None:
            # Check if `a` is locally known to be ACQUIRE or SET, or if all candidate actions have failed on kp
            a_known = np.zeros(self.ctx.na, dtype=np.int64)
            for ci in self.cz.scope_contexts(s).tolist():
                ca_i = int(self.cz.cx_meta[ci, 1])
                if 0 <= ca_i < self.ctx.na and self.cz.counts(ci)[0] > 0:
                    a_known[ca_i] = int(self.cz.effect(ci)[0])
            local_acq = (0 <= a < self.ctx.na and int(a_known[a]) == CA.EF_ACQUIRE)
            local_set = (0 <= a < self.ctx.na and int(a_known[a]) == CA.EF_SET)
            is_ar2_a = (0 <= a < self.ctx.part.size and int(self.ctx.part[a]) >= 0)
            _, pkey, _ = self._p_table(s)
            hp = int(pkey[kp]) if 0 < kp < PROTO_CAP else 0
            hc = int(pkey[kc]) if 0 < kc < PROTO_CAP else 0
            all_ix_failed = False
            if kc < 0 and hp != 0:
                ix_as = [ax for ax in np.flatnonzero(self.ctx.ix_cand[: self.ctx.na]).tolist()
                         if int(a_known[ax]) in (CA.EF_NONE, CA.EF_ACQUIRE)
                         and (ax >= self.ctx.part.size or int(self.ctx.part[ax]) < 0 or int(self.ctx.ix_type[ax, kp]) != 0)]
                if ix_as:
                    n_fail = 0
                    for ax in ix_as:
                        ci_x = self.cz.find(s, ax, hp)
                        if ci_x >= 0 and self.cz.counts(ci_x)[1] > 0 and self.cz.counts(ci_x)[0] == 0:
                            n_fail += 1
                    all_ix_failed = (n_fail >= len(ix_as))
            all_set_failed = False
            if kc >= 0 and hp != 0 and hc != 0:
                set_as = [ax for ax in np.flatnonzero(self.ctx.ix_cand[: self.ctx.na]).tolist()
                          if int(a_known[ax]) in (CA.EF_NONE, CA.EF_SET)
                          and (ax >= self.ctx.part.size or int(self.ctx.part[ax]) < 0 or int(self.ctx.ix_type[ax, kp]) != 0)]
                if set_as:
                    n_sfail = 0
                    for ax in set_as:
                        ci_x = self.cz.find(s, ax, hp)
                        if ci_x >= 0:
                            rows_x = self.cz.rows(ci_x)
                            had_fail = (any(int(r_x[CA.RC_CARRY]) == hc and not int(r_x[CA.RC_Y]) for r_x in rows_x)
                                        or any(att[0] == ci_x and att[2] == hc and not att[1] for att in self.ep_att))
                            had_succ = (any(int(r_x[CA.RC_CARRY]) == hc and int(r_x[CA.RC_Y]) for r_x in rows_x)
                                        or any(att[0] == ci_x and att[2] == hc and att[1] for att in self.ep_att))
                            if had_fail and not had_succ:
                                n_sfail += 1
                    all_set_failed = (n_sfail >= len(set_as))
            pred_acq = (0 <= a < self.ctx.na and kp < PL.PC and int(self.ctx.ix_type[a, kp]) == CA.EF_ACQUIRE)
            pred_set = (0 <= a < self.ctx.na and kp < PL.PC and int(self.ctx.ix_type[a, kp]) == CA.EF_SET)
            if kc < 0 and (local_acq or (is_ar2_a and pred_acq) or all_ix_failed):
                self.ana.observe_behavior(kp, AN.B_ACQ, 0, self.bank, strict_contra=True)
            elif kc >= 0 and (local_set or (is_ar2_a and pred_set) or all_set_failed):
                self.ana.observe_pair_contradiction(kc, kp, penalize_scope=False)
                self.ana.observe_behavior(kc, AN.B_V1, 0, self.bank, strict_contra=True)
        self._sync_identified_v2_analogy(s)
        if has_side:
            self.dyna_cnt[DC_ANA_CONTRA] += 1
            if kc >= 0 and kp >= 0:
                self.ana.observe_pair_contradiction(kc, kp)
            if kc >= 0:
                self.ana.observe_contradiction(kc, self.bank, AN.B_V1)

    def _sync_identified_v2_analogy(self, s: int) -> None:
        """Record B_V2 and C_SET_ENABLE couplings for any newly identified V2 setters in scope s."""
        if self.ana is None or self.bank is None:
            return
        n_st = int(self.cz.st_n[0])
        for j_st in range(n_st):
            if int(self.cz.st_meta[j_st, 1]) == s and int(self.cz.st_meta[j_st, 4]) == CA.IDENTIFIED:
                sh_set = int(self.cz.st_meta[j_st, 3])
                ks = self._proto_index(s, sh_set) if sh_set else -1
                if ks > 0 and float(self.ana.n_obs[ks, AN.B_V2]) < 1.0:
                    self.ana.observe_behavior(ks, AN.B_V2, 1, self.bank, strict_contra=False)
                    if float(self.ana.n_obs[ks, AN.B_BLOCKS]) < 1.0 and float(self.ana.scene_aff[ks, 1]) < 0.5:
                        self.ana.observe_behavior(ks, AN.B_BLOCKS, 0, self.bank, strict_contra=False)
                    tgt_i = int(self.cz.st_meta[j_st, 0])
                    if 0 <= tgt_i < int(self.cz.cx_n[0]):
                        th = int(self.cz.cx_meta[tgt_i, 2])
                        kt = self._proto_index(s, th) if th else -1
                        if kt > 0 and self._dyna_couplings_n < self._dyna_couplings.shape[0]:
                            self._dyna_couplings[self._dyna_couplings_n] = (ks, kt, AN.C_SET_ENABLE)
                            self._dyna_couplings_n += 1
                        eff_t, rh_t = self.cz.effect(tgt_i)
                        res_h = int(rh_t) if eff_t == CA.EF_SET else 0
                        k_res = self._proto_index(s, res_h) if res_h else -1
                        if k_res > 0 and k_res != kt and self._dyna_couplings_n < self._dyna_couplings.shape[0]:
                            self._dyna_couplings[self._dyna_couplings_n] = (ks, k_res, AN.C_SET_ENABLE)
                            self._dyna_couplings_n += 1

    def _dyna_epistemic_open(self, ctx: PL.Ctx, nd: tuple) -> bool:
        """True iff an untried interaction on a causally relevant, unresolved live prototype could open the goal.

        Model-based and B-free (never reads whether a simulated rollout reached the goal). Goal value competes with
        epistemic value: when the current model already has an open passable path from the focal position to the goal
        (or the goal is not a spatial focal position: rank ladders, entity and event goals), no interaction is needed
        and XT_GOAL is never vetoed. Otherwise a probe is warranted only for a live prototype (never the goal marker)
          * that is not confirmed in this scope,
          * that has unresolved uncertainty: positive analogy entropy with unfrozen weights, or, when some candidate
            action has no causal-model observations in this scope, positive entropy or no concept hypothesis, and
          * on which some candidate interaction (action, prototype, carried prototype) is still untried.
        """
        na = int(ctx.na)
        if na == 0 or ctx.ne == 0 or int(ctx.d) <= 0 or ctx.goal_kind != PL.GK_FOCAL_POS:
            return False
        cand_m = ctx.ix_cand[:na] & ~ctx.forbid[:na]
        cand = np.flatnonzero(cand_m)
        if cand.size == 0:
            return False
        es0, ep0 = nd[3][0], nd[4][0]
        car0 = int(nd[2][0])
        ne = min(int(ctx.ne), NE_ACT)
        live = (es0[:ne] > 0) & (np.arange(ne) != car0) & (ep0[:ne, 0] != PL.POS_NONE)
        if 0 <= int(ctx.goal_j) < ne:
            live[int(ctx.goal_j)] = False
        kps = np.unique(es0[:ne][live])
        if kps.size == 0:
            return False
        s = int(self.scope)
        seen = np.zeros(na, dtype=bool)
        for i in self.cz.scope_contexts(s).tolist():
            n_s, n_f = self.cz.counts(i)
            a_i = int(self.cz.cx_meta[i, 1])
            if n_s + n_f > 0 and 0 <= a_i < na:
                seen[a_i] = True
        unmapped = bool((cand_m & ~seen).any())
        frozen = bool(self.weights_frozen)
        if not unmapped and frozen:
            return False
        if self.dyna.sep_for(ctx, nd[0][0], es0, ep0, self._dyna_model_ver(ctx)) < 0.5:
            return False
        kc = (int(es0[car0]) if 0 <= car0 < ctx.ne else -1) + 1
        bank, ana = self.bank, self.ana
        in_scope = bank is not None and 0 <= s < bank.proto_conf.shape[0]
        for k in kps.tolist():
            if in_scope and 0 <= k < bank.proto_conf.shape[1] and int(bank.proto_conf[s, k]) == 1:
                continue
            if 0 <= k < PL.PC and bool(ctx.goal_protos[k]):
                continue
            unc = ana.uncertainty(int(k), bank) if (ana is not None and bank is not None) else 0.0
            uncertain = unc > 0.0 and not frozen
            if unmapped and not uncertain:
                no_hyp = (ana is None or float(ana.gamma[k]) <= 0.0) and not (
                    in_scope and 0 <= k < bank.proto_concept.shape[1] and int(bank.proto_concept[s, k]) >= 0)
                uncertain = unc > 0.0 or no_hyp
            if not uncertain:
                continue
            keys = PL.ix_key(cand, np.full(cand.size, int(k), dtype=np.int64), np.full(cand.size, kc, dtype=np.int64))
            if not bool(PL._in_sorted(keys, ctx.ix_tried).all()):
                return True
        return False

    def _dyna_begin_step(self, p) -> None:
        self._dyna_cons = np.full(5, -2, dtype=np.int64)
        self._dyna_p = p
        self.dyna._last_root_vec = ()
        self._dyna_set_cont(p)

    def _dyna_set_cont(self, p) -> None:
        """Pass continuous coordinates fpos * pos_scale (as sub-cell residuals over the integer model grid) of the
        focal, the active entities and the goal into Dyna2Planner's tile_indices / d0 / d_ent."""
        if self.dyna is None:
            return
        if p is None or not bool(p.is_cont) or int(p.d) <= 0:
            self.dyna.set_cont_offsets(None, None, None)
            return
        d = int(p.d)
        sc = float(p.pos_scale)
        foff = np.zeros(D_MAX, dtype=np.float64)
        foff[:d] = p.fpos[p.f, :d] * sc - p.pos[p.f, :d]
        ai = self._act_idx(p)
        eoff = np.zeros((NE_ACT, D_MAX), dtype=np.float64)
        for j in range(min(ai.size, NE_ACT)):
            e = int(ai[j])
            if e >= 0 and int(p.haspos[e]):
                eoff[j, :d] = p.fpos[e, :d] * sc - p.pos[e, :d]
        goff = np.zeros(D_MAX, dtype=np.float64)
        if 0 <= int(p.goal_ent) < p.n and int(p.haspos[int(p.goal_ent)]):
            goff[:d] = p.goal_fpos[:d] * sc - p.goal_pos[:d]
        self.dyna.set_cont_offsets(foff, eoff, goff)

    def _dyna_legal(self, ctx: PL.Ctx, nd: tuple) -> np.ndarray:
        """Executable-action mask: non-terminal, not forbidden by causal controller, not entering avoid entities."""
        na = ctx.na
        un = ~ctx.commit[:na] if ctx.commit.size else np.ones(na, dtype=bool)
        un = un & ~ctx.forbid[:na]
        v = int(nd[1][0])
        if ctx.d == 0 or not ctx.avoid_j.any() or v < 0 or v >= ctx.nst:
            return un
        for a in range(na):
            c = int(ctx.act_c[a])
            if c < 0:
                continue
            t = nd[0][0] + ctx.Dw[c, v]
            if not np.any(t != nd[0][0]):
                continue
            j, hit = PL.act_at(nd[4], t[None, :], ctx.ne)
            if hit[0] and ctx.avoid_j[int(j[0])]:
                un[a] = False
        return un

    def _dyna_v_e_eff(self) -> np.ndarray:
        """Episode-frozen entity-embedding snapshot for stationary V_theta(s, g) baseline (appends only newly seen protos)."""
        src = self.ana.e_eff
        n_src = src.shape[0]
        n_cur = self._dyna_e_eff.shape[0]
        if n_cur < n_src:
            if n_cur == 0:
                self._dyna_e_eff = src.copy()
            else:
                self._dyna_e_eff = np.vstack([self._dyna_e_eff, src[n_cur:n_src]])
        return self._dyna_e_eff

    def _dyna_goal_vecs(self, ctx: PL.Ctx, p) -> tuple[np.ndarray, np.ndarray, int]:
        """Compute (focal_e, q_g, goal_key) for permanent V_theta(s, g) and delta-coded w_fast tiles."""
        if ctx.d > 0:
            focal_e = self.core.e_null
        else:
            focal_e = self.core.embed_pairs(p.xd[p.f : p.f + 1])[0]
        q_g = focal_e
        e_eff_v = self._dyna_v_e_eff()
        if ctx.goal_kind == PL.GK_FOCAL_POS:
            q_g = self.core.e_null
            gk = mix64(int(self.scope) * 131 + int(PL.pack_pos(ctx.goal_pos[None, :], max(ctx.d, 1))[0]))
        elif ctx.goal_kind == PL.GK_ENT:
            if 0 <= ctx.goal_j < ctx.ne:
                gp_arr = np.flatnonzero(ctx.goal_protos)
                if gp_arr.size and int(gp_arr[0]) < e_eff_v.shape[0]:
                    q_g = e_eff_v[int(gp_arr[0])]
            gk = mix64(int(self.scope) * 131 + int(ctx.goal_j) * 17 + 7)
        elif ctx.goal_kind == PL.GK_EVENT:
            if 0 <= ctx.ev_k < e_eff_v.shape[0]:
                q_g = e_eff_v[int(ctx.ev_k)]
            gk = mix64(int(self.scope) * 131 + int(ctx.ev_a) * 257 + int(ctx.ev_k) * 19 + 13)
        else:
            gs = np.flatnonzero(ctx.goal_states)
            gk = mix64(int(self.scope) * 131 + (int(gs[0]) if gs.size else 0) * 31 + 29)
        return focal_e, q_g, gk

    def _dyna_explore_action(self, ctx: PL.Ctx, nd: tuple, mode: int, legal: np.ndarray) -> int:
        """Table-free exploration for XT_FREE / XT_ANY / XT_NOVEL / XT_IX without calling A* or Sweep."""
        l_before = self.dyna.lookahead_expansions
        a = self.dyna.plan_explore(ctx, nd, mode, legal, max_exp=min(max(int(self.cfg.dyna_b), 0), 112))
        self.dyna_cnt[DC_LOOKAHEAD] += self.dyna.lookahead_expansions - l_before
        if a >= 0:
            return a
        return -1

    def _dyna_model_ver(self, ctx: PL.Ctx) -> int:
        """Deterministic 64-bit transition-model signature: changes only when active blockers/rules/overrides change."""
        if self._dver_key is not None and self._dver_key == self.ctx_ver:
            return self._dver_val
        na = int(ctx.na)
        s = self.scope
        n_p = min(int(self.kin.p_n[s]) if 0 <= s < SCOPE_CAP else PL.PC, PL.PC)
        blk_idx = np.flatnonzero(~ctx.pass_any[:n_p]).astype(np.int64)
        h = 0x243F6A8885A308D3
        for arr in (blk_idx, ctx.acq_ok, ctx.ix_type[:na], ctx.ix_ok[:na], ctx.ix_set[:na], ctx.ix_need[:na],
                    ctx.commit[:na], ctx.forbid[:na], ctx.goal_states):
            b = np.frombuffer(np.ascontiguousarray(arr).view(np.uint8), dtype=np.uint8)
            h = mix64(h ^ int(b.size) ^ int(np.dot(b.astype(np.uint64), np.arange(1, b.size + 1, dtype=np.uint64))))
        for v_i in (int(self.kin.c_version[0]), int(self.ovr.version[0]), int(self.ovr_ep.version[0]),
                    int(self.trial_mode), int(self.trial_done),
                    int(self._event[0]), int(self._event[1]), int(self.pr_choice)):
            h = mix64(h ^ (v_i + 0x9E37))
        val = h if h != 0 else 1
        self._dver_key = self.ctx_ver
        self._dver_val = val
        return val

    def _dyna_consult(self, ctx: PL.Ctx, nd: tuple, mode: int) -> int:
        """Table-free Neural-Relational Dyna-2 action selection for XT_GOAL and exploration modes."""
        use_cache = (0 <= mode < 5) and (mode != PL.XT_IX or (int(ctx.ix_pref_k) < 0 and not bool(ctx.ix_floor)))
        if use_cache and int(self._dyna_cons[mode]) != -2:
            return int(self._dyna_cons[mode])
        self.ep_qmode[0, mode] += 1
        self.ep_q[EQ_REQUESTS] += 1
        legal = self._dyna_legal(ctx, nd)
        if not bool(legal.any()):
            if use_cache:
                self._dyna_cons[mode] = -1
            return -1
        if mode != PL.XT_GOAL:
            a = self._dyna_explore_action(ctx, nd, mode, legal)
            if a >= 0:
                self.ep_qmode[1, mode] += 1
                self.ep_q[EQ_SUPPLY] += 1
            if use_cache:
                self._dyna_cons[mode] = a
            return a
        p = self._dyna_p
        focal_e, q_g, goal_key = self._dyna_goal_vecs(ctx, p)
        b_before = self.dyna.backups_total
        l_before = self.dyna.lookahead_expansions
        dyna_ver = self._dyna_model_ver(ctx)
        e_eff_v = self._dyna_v_e_eff()
        a, best_q = self.dyna.plan_and_select(self.core, ctx, nd, e_eff_v, focal_e, q_g, legal,
                                              goal_key, budget=int(self.cfg.dyna_b), ctx_ver=dyna_ver)
        self.dyna_cnt[DC_SIM_BACKUPS] += self.dyna.backups_total - b_before
        self.dyna_cnt[DC_LOOKAHEAD] += self.dyna.lookahead_expansions - l_before
        # Model-based arbitration, identical for every B (never gated on simulated goal hits): yield to epistemic
        # probing only when a live prototype has unresolved model / analogy uncertainty. When every 1-step successor
        # is a self-loop or blocked, plan_and_select already returns -1.
        if a >= 0 and self._dyna_epistemic_open(ctx, nd):
            a = -1
        if a >= 0:
            self.ep_qmode[1, mode] += 1
            self.ep_q[EQ_SUPPLY] += 1
            self.stats[ST_PLANS] += 1
            self.ep[EP_PLANS] += 1
        self._dyna_cons[mode] = a
        return a

    def _dyna_end_select(self, s: int, p, ctx: PL.Ctx, nd: tuple, a: int) -> None:
        """Cache pre-action state descriptors (reusing plan_and_select's root vector when available)."""
        if self.dyna._last_root_vec:
            self._dyna_step_vec = self.dyna._last_root_vec
            self.dyna._last_root_vec = ()
            return
        focal_e, q_g, goal_key = self._dyna_goal_vecs(ctx, p)
        e_eff_v = self._dyna_v_e_eff()
        d0, z_self, q_b, e_rel, rel_mask, d_ent, e_blk, blk_mask, d_blk, gmask = self.dyna._state_vectors(
            ctx, nd, e_eff_v, focal_e, q_g)
        vth0 = float(self.core.v_potential(d0, z_self, q_b, e_rel, rel_mask, e_blk, blk_mask, gmask,
                                           d_ent=d_ent, d_blk=d_blk)[0])
        idx0, key0 = self.dyna.node_tiles(ctx, nd, 0, goal_key)
        self._dyna_step_vec = (idx0, key0, vth0, float(d0[0]), z_self[0].copy(), q_g.copy(),
                               e_rel[0].copy(), rel_mask[0].copy(), d_ent[0].copy(),
                               e_blk[0].copy(), blk_mask[0].copy(), d_blk[0].copy(),
                               goal_key, focal_e.copy())

    def _dyna_observe(self, s: int, ctx: PL.Ctx, p, p2, nd: tuple, a: int, nd_post, boundary: bool) -> None:
        """Real 1-step TD update on w_fast + trajectory logging for episode-end V_theta distillation."""
        if not self._dyna_step_vec:
            return
        idx0, key0, vth0, d0, z0, q_g, er0, rm0, de0, eb0, bm0, db0, goal_key, focal_e = self._dyna_step_vec
        self._dyna_step_vec = ()
        hit = bool(p2.solved)
        if not hit and p2.is_cont and p2.goal_kind == GK_POS and p2.d > 0:
            step_h = 1.0 / max(float(p2.pos_scale), 1e-6)
            hit = bool(np.abs(p2.fpos[p2.f, : p2.d] - p2.goal_fpos[: p2.d]).sum() < 0.25 * step_h)
        if not hit and nd_post is not None and ctx is not None:
            hit = bool(PL.is_goal(ctx, nd_post)[0])
        if hit:
            self.ep_q[EQ_ATTAIN] += 1
        if boundary or nd_post is None or bool(p2.failed):
            sp_idx, sp_key, vth_sp, self_loop = idx0, key0, 0.0, False
        else:
            e_eff_v = self._dyna_v_e_eff()
            self._dyna_set_cont(p2)
            vth_sp = float(self.dyna.eval_v_theta(self.core, ctx, nd_post, e_eff_v, focal_e, q_g)[0])
            sp_idx, sp_key = self.dyna.node_tiles(ctx, nd_post, 0, goal_key)
            self_loop = (sp_key == key0) and not hit
        self.dyna.real_update(idx0, key0, a, -1.0, sp_idx, sp_key, hit, self_loop, vth0, vth_sp, budget=0)
        self.dyna_cnt[DC_REAL_UPDATES] += 1
        self.dyna.record_traj(d0, z0, q_g, er0, rm0, de0, eb0, bm0, db0, hit, skey=key0)

    def _dyna_end_episode(self, s: int) -> None:
        """Permanent consolidation of confirmed entity analogies (replay-anchored W_e + bank) and V_theta distillation."""
        if self.bank is None or self.ana is None or self.dyna is None:
            return
        # Novel source concepts and their couplings are registered whenever entity analogy is on; consolidation of
        # target-scope analogies (W_e alignment, analogy-operator training, proto_conf, gamma retirement) is gated on
        # consolidate_analogy, so dyna2_temp_only_no_consolidate keeps a bank to draw temporary analogies from.
        if self.cfg.use_entity_analogy:
            cons = bool(self.cfg.consolidate_analogy)
            self._sync_ana_noise(s)
            self._sync_identified_v2_analogy(s)
            # Accumulate behavioral counts on already-confirmed prototypes in this scope (e.g. B_BLOCKS observed post-Ep 0)
            if cons and 0 <= s < SCOPE_CAP:
                for p_c in range(min(self.ana.n_protos, PROTO_CAP)):
                    if int(self.bank.proto_conf[s, p_c]) == 1 and float(self.ana.n_obs[p_c].sum()) > 0.0:
                        r_c = int(self.bank.proto_concept[s, p_c])
                        if 0 <= r_c < self.bank.count():
                            self.bank.update_concept(r_c, self.ana.e_raw[p_c], self.ana.k_obs[p_c],
                                                     self.ana.n_obs[p_c], update_e=False)
            confirm, novel = self.ana.consolidation_candidates(s, self.bank)
            _, _, ppairs = self._p_table(s)
            if confirm and cons:
                # Only the behaviorally confirmed prototype itself is aligned to its concept (pre-mutation states of an
                # EF_SET result are distinct prototypes and are never collapsed onto the post-mutation concept code)
                p_new = np.stack([ppairs[p] for p, _ in confirm])
                t_new = np.stack([self.bank.e_star[r].astype(np.float64) for _, r in confirm])
                p_parts = [p_new]
                t_parts = [t_new]
                w_parts = [np.ones(p_new.shape[0], dtype=np.float64)]
                p_anc, t_anc = self.bank.anchor_pairs()
                anc_r = np.flatnonzero(self.bank.has_pairs[: self.bank.count()] > 0).astype(np.int64)
                if p_anc.shape[0] > 0:
                    p_parts.append(p_anc)
                    t_parts.append(t_anc)
                    # Total anchor weight fixed at 0.50 (as for prompt replay) so it does not grow with the bank
                    w_parts.append(np.full(p_anc.shape[0], 0.50 / float(p_anc.shape[0]), dtype=np.float64))
                if self.cfg.backend != 2 and int(self.core.pr_n[0]) > 0:
                    n_pr = min(int(self.core.pr_n[0]), self.core.pr_pairs.shape[0])
                    pr_p = self.core.pr_pairs[:n_pr].reshape(-1, PAIR_CAP)
                    pr_p = pr_p[pr_p.any(axis=1)]
                    if pr_p.shape[0] > 0:
                        pr_u = np.unique(pr_p, axis=0)[:16]
                        p_parts.append(pr_u)
                        t_parts.append(self.core.embed_pairs(pr_u))
                        w_parts.append(np.full(pr_u.shape[0], 0.50 / float(pr_u.shape[0]), dtype=np.float64))
                p_rows = np.concatenate(p_parts, axis=0)
                t_codes = np.concatenate(t_parts, axis=0)
                w_rows = np.concatenate(w_parts, axis=0)
                self.stats[ST_OPT] += self.core.train_align_we(p_rows, t_codes, steps=25, lr=0.02, weights=w_rows)
                # Train the analogy operator (c_ana / Wa_mlp, ba_mlp) to recognize confirmed raw codes as their concepts
                r_cnt = self.bank.count()
                if r_cnt >= 2:
                    e_cf = np.stack([self.ana.e_raw[p] for p, _ in confirm]).astype(np.float64)
                    r_cf = np.array([int(r) for _, r in confirm], dtype=np.int64)
                    if p_anc.shape[0] > 0:
                        # Anchor competing concepts in the same batch so a one-class batch cannot drift the biases
                        e_cf = np.concatenate([e_cf, self.core.embed_pairs(p_anc).astype(np.float64)], axis=0)
                        r_cf = np.concatenate([r_cf, anc_r], axis=0)
                    self.stats[ST_OPT] += self.core.train_analogy(
                        e_cf, self.bank.e_star[:r_cnt].astype(np.float64), r_cf, steps=12, lr=0.02)
                for p, r in confirm:
                    self.bank.update_concept(r, self.ana.e_raw[p], self.ana.k_obs[p], self.ana.n_obs[p], update_e=False)
                    self.bank.proto_conf[s, p] = np.uint8(1)
                    self.bank.proto_concept[s, p] = np.int32(r)
                    self.ana.gamma[p] = 0.0
                    self.dyna_cnt[DC_CONSOLIDATED] += 1
            for p in novel:
                r_new = self.bank.register_concept(self.ana.e_raw[p], self.ana.k_obs[p], self.ana.n_obs[p],
                                                   pairs=ppairs[p])
                if r_new >= 0:
                    self.bank.proto_conf[s, p] = np.uint8(1)
                    self.bank.proto_concept[s, p] = np.int32(r_new)
                    self.ana.gamma[p] = 0.0
                    self.dyna_cnt[DC_REGISTERED] += 1
            for ci_p in range(self._dyna_couplings_n):
                k1 = int(self._dyna_couplings[ci_p, 0])
                k2 = int(self._dyna_couplings[ci_p, 1])
                ch = int(self._dyna_couplings[ci_p, 2])
                r1 = int(self.bank.proto_concept[s, k1]) if 0 <= k1 < PROTO_CAP else -1
                r2 = int(self.bank.proto_concept[s, k2]) if 0 <= k2 < PROTO_CAP else -1
                if r1 >= 0 and r2 >= 0:
                    self.bank.record_coupling(r1, r2, ch, 1.0)
        # Episode-end permanent distillation of V_theta(s, g) on grounded returns-to-go of solved episodes.
        # Loop erasure runs over the full exact state key (position in every coordinate, orientation, carried
        # prototype, causal mutation hash, V2 bits), so detours that change entity state are never erased.
        tn = self.dyna.traj_n
        if tn > 0 and self.ep_solved:
            skeys = self.dyna.traj_skey[:tn]
            v_le = np.empty(tn, dtype=np.float64)
            sk_arr = np.zeros(tn, dtype=np.int64)
            sd_arr = np.zeros(tn, dtype=np.int64)
            sk_n = 0
            dist = 0
            for ti in range(tn - 1, -1, -1):
                sk = int(skeys[ti])
                hit_i = -1
                for si_k in range(sk_n):
                    if int(sk_arr[si_k]) == sk:
                        hit_i = si_k
                        break
                if hit_i >= 0:
                    dist = min(int(sd_arr[hit_i]), dist + 1)
                    sd_arr[hit_i] = dist
                else:
                    dist += 1
                    sk_arr[sk_n] = sk
                    sd_arr[sk_n] = dist
                    sk_n += 1
                v_le[ti] = -float(dist)
            self.stats[ST_OPT] += self.core.train_v_theta(
                self.dyna.traj_d0[:tn].astype(np.float64),
                self.dyna.traj_z[:tn].astype(np.float64),
                self.dyna.traj_q[:tn].astype(np.float64),
                self.dyna.traj_er[:tn].astype(np.float64),
                self.dyna.traj_rm[:tn],
                self.dyna.traj_eb[:tn].astype(np.float64),
                self.dyna.traj_bm[:tn],
                self.dyna.traj_goal[:tn],
                v_le,
                steps=12, lr=0.015,
                d_ent=self.dyna.traj_dent[:tn].astype(np.float64),
                d_blk=self.dyna.traj_dblk[:tn].astype(np.float64),
            )

    # ------------------------------------------------------------------ persistence (PI06)
    def _arrays(self) -> list[np.ndarray]:
        base = ([self.cfg.vector(), self.stats, self.last_scope, self.rng.state] + self.kin.arrays()
                + self.core.arrays() + self.ovr.arrays() + self.cz.arrays() + self.ps.arrays())
        if self.qm != PM_ASTAR:
            return base + self.bank.arrays() + [self.pos_scale, self.pos_scale_locked, self.dyna.rng.state]
        return base

    def learned_state_sha256(self) -> str:
        """SHA-256 of permanent learned state only (excluding transient STM, stats, and RNG)."""
        arrs = self.core.arrays() + self.ovr.arrays() + self.cz.arrays() + self.ps.arrays()
        if self.bank is not None:
            arrs = arrs + self.bank.arrays() + [self.pos_scale, self.pos_scale_locked]
        return PZ.sha256(PZ.pack(arrs))

    def export_persistent_state(self) -> bytes:
        return PZ.pack(self._arrays())

    def import_persistent_state(self, blob: bytes) -> None:
        arrs = PZ.unpack(blob)
        dst = self._arrays()
        if len(arrs) != len(dst):
            raise ValueError("PI06 layout mismatch")
        # Preserve caller's runtime/ablation overrides (dyna_b, freeze_weights, analogy/consolidation flags)
        keep_b = int(self.cfg.dyna_b)
        keep_fr = int(self.cfg.freeze_weights)
        keep_ana = int(self.cfg.use_entity_analogy)
        keep_cons = int(self.cfg.consolidate_analogy)
        self.cfg.load(arrs[0])
        self.cfg.dyna_b = keep_b
        self.cfg.freeze_weights = keep_fr
        self.cfg.use_entity_analogy = keep_ana
        self.cfg.consolidate_analogy = keep_cons
        self.weights_frozen = bool(keep_fr)
        for x, y in zip(dst[1:], arrs[1:]):
            x[...] = y
        self.ovr.version[0] += 1
        self.cz.version[0] += 1
        self.eph_eff, self.eph_seen = None, None
        self._ep_reset()
        if self.dyna is not None:
            self.dyna.reset_episode()
        if self.ana is not None:
            self.ana.reset(-1)
        if self.ana is not None:
            self.ana.reset(-1)

    def persistent_state_sha256(self) -> str:
        return PZ.sha256(self.export_persistent_state())


def scope_count() -> int:
    return SCOPE_CAP


def state_cap() -> int:
    return M_MAX


def goal_kind_pos() -> int:
    return GK_POS
