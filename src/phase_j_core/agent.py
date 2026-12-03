"""Numeric Phase J agent: perception -> Role B effect learning -> Role A scoring -> planning/exploration.

Learned knowledge lives only in integer/float tables: scopes (symbol tables, kinematics), the effect bank
(interaction contexts kappa, slots, value maps, edge ops), descriptor tables (V1 predicates), slot parent
matrices, latent-setter tables (V2), skill microcode (V3) and the core parameters.
"""

from __future__ import annotations

import math
import time

import numpy as np

from . import causal as CZ
from . import skills as SK
from .composition import RelationalModule
from .effects import (
    eval_row, D_HIST, D_HIST_P, DESC_MAX, H_MAX, N_ROLES, DescriptorTable, EffectBank, PState, ego_slot, extract_delta,
    possession_rels, primary_support, pstate_from_obs, roles_for,
)
from .planner import P_EXEC, Planner, goal_entities, goal_satisfied
from .relcore import F_IN, G_MAX, RelCore, S_CAP, entity_features
from .state import A_MAX, ACT_MAX, EGO_MAX, R_MAX, Obs, Scope, build_scope_signature, hash_ints, make_obs

RW_F = 10  # reward-model features: patient continuous values (8), has-position, bias
MEM_CAP = 3072
MEM_PER_K = 64
NOV_CAP = 8192

# statistic counter indices (numeric; names live in the perimeter)
ST_INFER, ST_EXPAND, ST_STEPS, ST_PLANS, ST_FRONTIER, ST_RANDOM, ST_SLOTS, ST_INVENT, ST_LATENT, ST_TRAIN = range(10)
ST_OPT_STEPS, ST_SURPRISE, ST_EPISODES, ST_PLANFAIL, ST_SKILL_USES, ST_PROBES = range(10, 16)
N_STATS = 16


class Config:
    """Numeric configuration (every field is a number; explicit keywords, no reflection)."""

    def __init__(self, *, seed: int = 0, backend: int = 0, freeze_weights: int = 0, enable_v1: int = 1, enable_v2: int = 1,
                 enable_skills: int = 1, enable_confirm: int = 1, enable_transport: int = 1, enable_history_k: int = 0,
                 center_lse: int = 1, calibrate: int = 1, ewc_lambda: float = 1.0, plan_budget: int = 30,
                 train_steps: int = 40, lr: float = 0.03, probe_cap: int = 4, pose_leak: int = 0, legacy_norm: int = 0,
                 skill_gate: int = 1, skill_compose: int = 1, transport_revoke: int = 1) -> None:
        self.seed = seed
        self.backend = backend  # 0 relmatrix, 1 MLP
        self.freeze_weights = freeze_weights
        self.enable_v1 = enable_v1
        self.enable_v2 = enable_v2
        self.enable_skills = enable_skills
        self.enable_confirm = enable_confirm
        self.enable_transport = enable_transport
        self.enable_history_k = enable_history_k
        self.center_lse = center_lse
        self.calibrate = calibrate
        self.ewc_lambda = ewc_lambda
        self.plan_budget = plan_budget
        self.train_steps = train_steps
        self.lr = lr
        self.probe_cap = probe_cap
        self.pose_leak = pose_leak  # ablation: absolute coordinates leak into entity features
        self.legacy_norm = legacy_norm  # control: triple hard normalisation (eps 1e-8) with zero partner vectors
        self.skill_gate = skill_gate  # skill initiation slot gates transport
        self.skill_compose = skill_compose  # union (call) of library skills vs single flat skill
        self.transport_revoke = transport_revoke  # revoke transported skills after repeated failure


class PhaseJCore:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.rng_ctr = np.zeros(1, dtype=np.int64)  # counter-derived generators: state is one integer
        self.core = RelCore(backend=int(cfg.backend), seed=int(cfg.seed), ewc_lambda=float(cfg.ewc_lambda),
                            frozen=bool(cfg.freeze_weights), center=bool(cfg.center_lse), calibrate=bool(cfg.calibrate),
                            legacy=bool(cfg.legacy_norm))
        self.bank = EffectBank()
        self.scopes: list[Scope] = []
        self.dtabs: list[DescriptorTable] = []
        self.htabs = []  # per-scope IntTable of silent interaction codes
        self.hcode_k = []  # per-scope code -> kappa
        self.hcode_ng = []  # per-scope code -> 1 if its patient was not goal-related
        self._smask_key = None
        self.ego_rows = []  # per-scope int64[EGO_MAX, A_MAX]
        self.scope: Scope | None = None
        self.dtab: DescriptorTable | None = None
        self.parents = np.full((S_CAP, G_MAX), -1, dtype=np.int64)
        # 1 when the slot's parent literals separate all retained outcomes (Markov-blanket masking)
        self.explained = np.ones(S_CAP, dtype=np.uint8)
        # sample memory (descriptor bits + entity features + label slot)
        self.m_k = np.full(MEM_CAP, -1, dtype=np.int64)
        self.m_fired = np.full(MEM_CAP, -1, dtype=np.int64)
        self.m_t = np.zeros(MEM_CAP, dtype=np.int64)
        self.m_bits = np.zeros((MEM_CAP, DESC_MAX), dtype=np.uint8)
        self.m_pu = np.zeros((MEM_CAP, F_IN), dtype=np.float32)
        self.m_pv = np.zeros((MEM_CAP, F_IN), dtype=np.float32)
        self.m_nu = np.zeros(MEM_CAP, dtype=np.uint8)
        self.m_nv = np.zeros(MEM_CAP, dtype=np.uint8)
        self.m_hv = np.zeros(MEM_CAP, dtype=np.int64)  # hash(patient attrs, inventory attrs)
        self.m_cens = np.zeros(MEM_CAP, dtype=np.uint8)  # episode history censored (undefined-locus interaction)
        self.m_n = 0
        self.m_clock = 0
        # novelty table: context hash -> count
        self.nov_key = np.zeros(NOV_CAP, dtype=np.int64)
        self.nov_cnt = np.zeros(NOV_CAP, dtype=np.int64)
        self.nov_n = 0
        # reward models per interaction context: ridge sufficient statistics over patient features
        self.rw_X = np.zeros((512, RW_F, RW_F), dtype=np.float64)
        self.rw_y = np.zeros((512, RW_F), dtype=np.float64)
        self.rw_n = np.zeros(512, dtype=np.int64)
        self.latents = CZ.LatentTable()
        self.library = SK.SkillLibrary()
        self._active_skills = np.zeros(SK.LIB_CAP, dtype=bool)
        self.sk_rows = np.zeros((0, 2 + 8), dtype=np.int64)  # skill slot, label, initiation bits
        self.stats = np.zeros(N_STATS, dtype=np.int64)
        self.calib = np.zeros((0, 2), dtype=np.float64)  # online pre-update (p, y)
        self.lat_ms: list[float] = []
        self.time_train = 0.0
        self.time_invent = 0.0
        self.planner = Planner(self)
        self.rel = RelationalModule(self.core, int(cfg.seed))
        self.frozen = bool(cfg.freeze_weights)
        self.learning_frozen = False
        self.unary = np.zeros(ACT_MAX, dtype=bool)
        self._loco_key = None
        self.poss = np.zeros(R_MAX, dtype=bool)
        self._goal_ents = []
        self._ptc_key = None
        self._ep_start = True
        self.reset_episode()

    def draw(self) -> np.random.Generator:
        self.rng_ctr[0] += 1
        return np.random.default_rng([int(self.cfg.seed), int(self.rng_ctr[0])])

    # ================================================================== episode / scope
    def reset_episode(self) -> None:
        self.hist = np.zeros(H_MAX, dtype=np.uint8)
        self.histp_ids = np.zeros((0, 2), dtype=np.int64)  # (code, entity id)
        self.plan: list[np.ndarray] = []
        self.plan_kind = 0
        self.plan_info = None
        self.ep_rows = np.zeros((0, 3), dtype=np.int64)  # (act, arg0 id, arg1 id) seen this episode
        self.ep_attempts = []  # (kappa, fired slot, hist before, step, intervened, descriptor bits)
        self.ep_steps = 0
        self.ep_trace = []  # (k, fired, patient_id, inv_id, set_code, gdelta, bits, step, inv_changed)
        self.ep_solved = 0
        self.ep_inv_changed = 0
        self.ep_template = 0
        self.ep_init_bits = None
        self.template_ops = np.zeros(8, dtype=bool)
        self.kin_tried_ep = set()
        self.failed_ctx_ep = set()
        self.hist_censored = 0
        self._ep_start = True
        self.last_pred = None
        self.probe_mode = 0
        self.probe_latent = -1
        self.probe_code = -1
        self.probe_pending = 1

    def end_episode(self) -> None:
        if self.scope is not None and not self.learning_frozen:
            self.latents.end_episode(self)
            self.consolidate()
            self._skills_end_episode()
        self.stats[ST_EPISODES] += 1

    # ================================================================== V3 skills
    def _skills_end_episode(self) -> None:
        if not self.cfg.enable_skills or self.ep_init_bits is None:
            return
        lib = self.library
        if self.ep_solved:
            rows = SK.backward_slice(self, self.ep_trace)
            i = lib.add(self.scope.index, rows)
            if i >= 0:
                self.sk_rows = np.vstack([self.sk_rows, np.concatenate([[lib.slot_of(i, S_CAP), 1], self.ep_init_bits])[None, :]])
        if self.ep_template:
            for i in np.flatnonzero(self._active_skills).tolist():
                lib.meta[i, 2] += 1
                lib.meta[i, 3] += int(self.ep_solved)
                self.sk_rows = np.vstack([self.sk_rows, np.concatenate([[lib.slot_of(i, S_CAP), int(self.ep_solved)], self.ep_init_bits])[None, :]])
        if self.sk_rows.shape[0] and not self.frozen:
            self.sk_rows = self.sk_rows[-256:]
            n = self.sk_rows.shape[0]
            z = np.zeros((n, F_IN), dtype=np.float32)
            g = self.sk_rows[:, 2 : 2 + G_MAX].astype(np.float32)
            rows = (self.sk_rows[:, 0].copy(), z, np.ones(n, dtype=np.uint8), z, np.ones(n, dtype=np.uint8), g,
                    self.sk_rows[:, 1].astype(np.float32))
            n_steps, _ = self.core.train(rows, np.unique(self.sk_rows[:, 0]), steps=15, lr=float(self.cfg.lr), rng=self.draw(),
                                         class_balance=False)
            self.stats[ST_OPT_STEPS] += n_steps

    def update_template(self, ps, goals) -> None:
        """Union of transported skill opcodes whose initiation slot accepts this context (LCB revocation)."""
        lib = self.library
        self.template_ops = np.zeros(8, dtype=bool)
        self._active_skills = np.zeros(SK.LIB_CAP, dtype=bool)
        if not self.cfg.enable_skills:
            return
        bits = SK.initiation_bits(ps, goals)
        if self.ep_init_bits is None:
            self.ep_init_bits = bits.astype(np.int64)
        if bits[0] == 0 or lib.n == 0:
            return
        best, best_sup = -1, -1
        for i in range(lib.n):
            p, u, l = self.core.predict(lib.slot_of(i, S_CAP), None, None, bits)
            gate_ok = p >= 0.5 or not self.cfg.skill_gate
            revoked = bool(self.cfg.transport_revoke) and lib.meta[i, 2] >= 6 and lib.meta[i, 3] == 0
            if gate_ok and not revoked:
                if self.cfg.skill_compose:
                    self._active_skills[i] = True
                elif int(lib.meta[i, 1]) > best_sup:
                    best, best_sup = i, int(lib.meta[i, 1])
        if best >= 0:
            self._active_skills[best] = True
        for i in np.flatnonzero(self._active_skills).tolist():
            for r in range(int(lib.nrows[i])):
                self.template_ops[int(lib.code[i, r, 0])] = True

    def _enter_scope(self, raw) -> None:
        sig = build_scope_signature(raw)
        for sc in self.scopes:
            if sc.sig == sig:
                self._set_scope(sc.index)
                return
        if self.scope is not None and not self.learning_frozen:
            self.core.snapshot_anchor()
        sc = Scope(sig, len(self.scopes))
        self.scopes.append(sc)
        self.dtabs.append(DescriptorTable())
        from .state import IntTable

        self.htabs.append(IntTable())
        self.hcode_k.append(np.full(H_MAX, -1, dtype=np.int64))
        self.hcode_ng.append(np.zeros(H_MAX, dtype=np.uint8))
        self.ego_rows.append(np.full((EGO_MAX, A_MAX), -1, dtype=np.int64))
        self._set_scope(sc.index)

    def _set_scope(self, i: int) -> None:
        self.scope = self.scopes[i]
        self.dtab = self.dtabs[i]
        self.htab = self.htabs[i]
        self.egorow = self.ego_rows[i]

    # ================================================================== perception helpers
    def obs_from_raw(self, raw) -> Obs:
        if self._ep_start:
            self._enter_scope(raw)
            self.scope.n_episodes += 1
            self._ep_start = False
        o = make_obs(raw, self.scope, register=True)
        self._register_obs(o)
        return o

    def _register_obs(self, o: Obs) -> None:
        sc = self.scope
        if o.E.shape[0] and o.focal >= 0:
            for r in np.unique(o.E[o.E[:, 0] != o.focal, 1]).tolist():
                sc.rel_multi[r] += 1
        if o.dims > 0 and np.any(o.haspos == 1):
            pp = o.pos[o.haspos == 1, : o.dims]
            gv = o.goals[(o.goals[:, 0] == 1) & (o.goals[:, 4] == o.dims)][:, 5 : 5 + o.dims].astype(np.int64)
            if gv.size:
                pp = np.vstack([pp, gv])
            lo, hi = pp.min(axis=0), pp.max(axis=0)
            if sc.bbox_set == 0:
                sc.bbox[0, : o.dims], sc.bbox[1, : o.dims] = lo, hi
                sc.bbox_set = 1
            else:
                sc.bbox[0, : o.dims] = np.minimum(sc.bbox[0, : o.dims], lo)
                sc.bbox[1, : o.dims] = np.maximum(sc.bbox[1, : o.dims], hi)
        if o.focal >= 0:
            e = sc.egos.add(hash_ints(o.xd[o.focal]))
            if 0 <= e < EGO_MAX:
                self.egorow[e] = o.xd[o.focal]
        self.poss = possession_rels(sc)
        self.dtab.refresh(sc, self.htab.n)
        # episode action memory (handles state-dependent action lists)
        for row in o.acts:
            key = np.array([[row[0], o.ids[row[1]] if row[1] >= 0 else -1, o.ids[row[2]] if row[2] >= 0 else -1]], dtype=np.int64)
            if not np.any(np.all(self.ep_rows == key, axis=1)):
                self.ep_rows = np.vstack([self.ep_rows, key])

    def rows_for(self, o: Obs) -> np.ndarray:
        rows = []
        for a, i0, i1 in self.ep_rows.tolist():
            j0 = -1 if i0 < 0 else int(np.searchsorted(o.ids, i0))
            j1 = -1 if i1 < 0 else int(np.searchsorted(o.ids, i1))
            if (i0 >= 0 and (j0 >= o.n or o.ids[j0] != i0)) or (i1 >= 0 and (j1 >= o.n or o.ids[j1] != i1)):
                continue
            rows.append((a, j0, j1))
        return np.asarray(rows, dtype=np.int64).reshape(-1, 3)

    def pstate(self, o: Obs) -> PState:
        histp = np.zeros((H_MAX, o.n), dtype=np.uint8)
        for c, eid in self.histp_ids.tolist():
            j = int(np.searchsorted(o.ids, eid))
            if j < o.n and o.ids[j] == eid and c < H_MAX:
                histp[c, j] = 1
        return pstate_from_obs(o, self.hist, histp)

    def proto(self, ps, i: int) -> int:
        if i < 0:
            return -1
        bits = np.flatnonzero(ps.xd[i] >= 0)
        m = int(np.sum(np.left_shift(np.int64(1), bits))) if bits.size else 0
        return int(m * 2 + int(ps.haspos[i]))

    def kappa_of(self, ps, row, rr, *, create: bool) -> int:
        return self.bank.kappa(self.scope.index, int(row[0]), int(rr[4]), self.proto(ps, int(rr[1])), self.proto(ps, int(rr[2])),
                               create=create)

    def feats(self, ps, i: int) -> np.ndarray | None:
        if i < 0:
            return None if not self.cfg.legacy_norm else np.zeros(F_IN, dtype=np.float32)
        pos = ps.pos[i] if (self.cfg.pose_leak and ps.dims > 0 and ps.haspos[i]) else None
        return entity_features(ps.xd[i], int(ps.haspos[i]), ps.cv[i], pos)

    def uv(self, ps, rr):
        u = int(rr[0]) if rr[0] >= 0 else int(rr[2])
        return self.feats(ps, u), self.feats(ps, int(rr[1]))

    def gbits(self, s: int, ps, rr) -> np.ndarray:
        g = np.zeros(G_MAX, dtype=np.uint8)
        par = self.parents[s]
        if par.max() < 0:
            return g
        for j, d in enumerate(par.tolist()):
            if d >= 0:
                v = self.dtab_eval_one(d % DESC_MAX, ps, rr)
                g[j] = v if d < DESC_MAX else 1 - v
        return g

    def dtab_eval_one(self, d: int, ps, rr) -> int:
        return eval_row(self.dtab.rows[d], ps, self.scope, rr)

    def score_slot(self, s: int, ps, rr) -> tuple[float, float, float]:
        pu, pv = (None, None) if self.explained[s] else self.uv(ps, rr)
        g = self.gbits(s, ps, rr)
        self.stats[ST_INFER] += 1
        if self.probe_mode == 2 and s == int(self.latents.rows[self.probe_latent, 1]):
            # matched-delay control: after the treatment arm's attempt time, attempt without the setter
            if self.ep_steps >= int(self.latents.rows[self.probe_latent, 11]):
                for j, d in enumerate(self.parents[s].tolist()):
                    if 0 <= d < DESC_MAX and int(self.dtab.rows[d, 0]) in (D_HIST, D_HIST_P) and int(self.dtab.rows[d, 1]) == self.probe_code:
                        g[j] = 1
        return self.core.predict(s, pu, pv, g)

    def goal_related(self, ps, e: int) -> bool:
        """Goal entity, or an entity sharing an attribute value with a goal entity (witness candidate)."""
        if e < 0:
            return False
        for g in self._goal_ents:
            if g == e:
                return True
            if 0 <= g < ps.n and np.any((ps.xd[e] >= 0) & (ps.xd[e] == ps.xd[g])):
                return True
        return False

    def hist_key(self, ps, rr, k: int) -> int:
        """Silent-interaction code key: goal/witness patients are identified by role (context only), other
        patients by context + attribute values (separates e.g. a unique switch from identical walls)."""
        e = int(rr[1])
        contact = self.contact(ps, rr)
        if e < 0 or self.goal_related(ps, e):
            return hash_ints(np.array([k, -1, contact]))
        return hash_ints(np.concatenate([[k, contact], ps.xd[e]]))

    def contact(self, ps, rr) -> int:
        """Focal-patient contact: spatial locus, a direct edge, or a shared relation neighbour."""
        f, e = int(rr[0]), int(rr[1])
        if f < 0 or e < 0:
            return 0
        if rr[6] == 1:
            return 1
        E = ps.E
        if E.shape[0] == 0:
            return 0
        if np.any((E[:, 0] == f) & (E[:, 2] == e)) or np.any((E[:, 0] == e) & (E[:, 2] == f)):
            return 1
        nf = E[E[:, 0] == f][:, 1:]
        ne = E[E[:, 0] == e][:, 1:]
        for r, x in nf.tolist():
            if np.any((ne[:, 0] == r) & (ne[:, 1] == x)):
                return 1
        return 0

    def vetoed(self, ps, row, rr, k) -> bool:
        """A context whose predicted effect already failed this episode is not planned again."""
        if not self.failed_ctx_ep:
            return False
        return self.ctx_hash(ps, row, rr, k) in self.failed_ctx_ep

    def blocked(self, ps, row, rr, k) -> bool:
        """In a control episode the probed setter interaction is withheld."""
        if self.probe_mode != 2 or k < 0:
            return False
        return self.htab.find(self.hist_key(ps, rr, k)) == self.probe_code

    # ================================================================== locomotion helpers
    def is_locomotion_slot(self, s: int) -> bool:
        """Focal-only intrinsic change (translation or ego change), optionally with a vanishing occupant."""
        b = self.bank
        if b.mv[s, 0] == 0 and not b.amask[s, 0].any():
            return False
        if b.amask[s, 1:].any() or b.cvmask[s].any():
            return False
        if np.any(b.mv[s, 2:] != 0) or b.mv[s, 1] not in (0, 6):
            return False
        return bool(np.all(b.eops[:, 0] != s))

    def loco_acts(self) -> np.ndarray:
        """Cached boolean vector over scope action slots: has at least one locomotion slot."""
        key = (self.scope.index, self.bank.ns)
        if self._loco_key != key:
            v = np.zeros(ACT_MAX, dtype=bool)
            ls = np.zeros(S_CAP, dtype=bool)
            pure = np.zeros(ACT_MAX, dtype=np.int64)  # slots that only change the focal ego code
            other = np.zeros(ACT_MAX, dtype=np.int64)
            for s in range(self.bank.ns):
                k = int(self.bank.slot[s, 0])
                if self.bank.kap[k, 0] != self.scope.index:
                    continue
                a = int(self.bank.kap[k, 1])
                if not (0 <= a < ACT_MAX):
                    continue
                if self.is_locomotion_slot(s):
                    v[a] = True
                    ls[s] = True
                    if self.bank.mv[s, 0] == 0 and self.bank.mv[s, 1] == 0:
                        pure[a] += 1
                    else:
                        other[a] += 1
                else:
                    other[a] += 1
            self._loco_key, self._loco_v, self._loco_s = key, v, ls
            self.unary = (pure > 0) & (other == 0)
        return self._loco_v

    def is_locomotion_act(self, a: int) -> bool:
        return bool(0 <= a < ACT_MAX and self.loco_acts()[a])

    def is_loco_slot_cached(self, s: int) -> bool:
        self.loco_acts()
        return bool(self._loco_s[s])

    def locomotion_rows(self) -> np.ndarray:
        rows = [r for r in self._cur_rows if r[1] < 0 and r[2] < 0 and self.is_locomotion_act(int(r[0]))]
        return np.asarray(rows, dtype=np.int64).reshape(-1, 3)

    # ================================================================== planner callbacks
    def after_simulated(self, nq, q, row, rr, s) -> None:
        return None

    def silent_successor(self, q, row, rr, k, s, p):
        """Simulated execution of a silent interaction that is a parent (setter candidate) of some slot."""
        if k < 0 or not self.cfg.enable_v2:
            return None
        c = self.htab.find(self.hist_key(q, rr, k))
        if c < 0 or c >= H_MAX or not self.latents.is_relevant(self.scope.index, c, self):
            return None
        if self.probe_mode == 2 and c == self.probe_code:
            return None
        e = int(rr[1])
        if q.hist[c] and (e < 0 or q.histp[c, e]):
            return None
        nq = q.copy()
        nq.hist[c] = 1
        if e >= 0:
            nq.histp[c, e] = 1
        return nq

    def ctx_hash(self, q, row, rr, k) -> int:
        e, h = int(rr[1]), int(rr[3])
        parts = [self.scope.index, int(row[0]), int(rr[4]), k if k >= 0 else -1]
        parts += q.xd[e].tolist() if e >= 0 else [-5]
        parts += q.xd[h].tolist() if h >= 0 else [-6]
        parts += q.xd[int(rr[2])].tolist() if rr[2] >= 0 else [-8]
        parts += [int(rr[5]), self.contact(q, rr)]
        if rr[4] == 2 and q.focal >= 0:
            parts += [ego_slot(q, self.scope)]  # undefined locus: orientation distinguishes contexts
        if self.cfg.enable_v2 or self.cfg.enable_history_k:
            goal_patient = e >= 0 and e in self._goal_ents
            mask = self.setter_mask(q) if goal_patient else self.latents.code_mask(self.scope.index, H_MAX)
            parts += (q.hist * mask).tolist()
            parts += q.histp[:, e].tolist() if e >= 0 else [-7]  # the patient's own history always counts
        return hash_ints(np.asarray(parts, dtype=np.int64))

    def nov_count(self, hsh: int) -> int:
        hit = np.flatnonzero(self.nov_key[: self.nov_n] == hsh)
        return int(self.nov_cnt[hit[0]]) if hit.size else 0

    def nov_add(self, hsh: int) -> None:
        hit = np.flatnonzero(self.nov_key[: self.nov_n] == hsh)
        if hit.size:
            self.nov_cnt[hit[0]] += 1
        elif self.nov_n < NOV_CAP:
            self.nov_key[self.nov_n] = hsh
            self.nov_cnt[self.nov_n] = 1
            self.nov_n += 1

    def frontier_value(self, q, row, rr, k, s, p, u, gents) -> float:
        if self.blocked(q, row, rr, k):
            return 0.0
        e = int(rr[1])
        arity = int(row[1] >= 0) + int(row[2] >= 0)
        if arity == 0 and e < 0 and q.dims > 0 and self.is_locomotion_act(int(row[0])):
            return 0.0
        hsh = self.ctx_hash(q, row, rr, k)
        if self.nov_count(hsh) > 0:
            return 0.0
        b = self.bank
        if k >= 0:
            sl = b.slots_of(k)
            if sl.size and bool(np.all(self.explained[sl] == 1)) and p < P_EXEC and not (e >= 0 and e in gents.tolist()):
                return 0.0  # the model already explains why this context fails (goal patients stay explorable)
        if k < 0:
            base = 1.0
        else:
            n_fail, n_succ = int(b.kap[k, 6]), int(b.slot[b.slots_of(k), 2].sum())
            if n_succ == 0:
                base = 1.0 / (1.0 + n_fail / 3.0)
            else:
                base = 0.5 if p < P_EXEC else 0.15
            if b.kap[k, 7] > 0:
                base *= 0.5
        rel = 1.0 + (1.0 if k < 0 else 0.0)
        if e >= 0 and e in gents.tolist():
            rel += 2.0
        if e >= 0 and gents.size:
            for gidx in gents.tolist():
                xa, xb = q.xd[e], q.xd[gidx]
                if gidx != e and np.any((xa >= 0) & (xa == xb) & (xb >= 0)):
                    rel += 0.5
                    break
        h = int(rr[3])
        if h >= 0 and e >= 0 and np.any((q.xd[h] >= 0) & (q.xd[h] == q.xd[e])):
            rel += 0.5
        return base * rel * self.template_weight(q, e, h) * self.prior_weight(q, rr)

    def parent_type_counts(self) -> np.ndarray:
        """How many slots (all scopes) use each scope-free predicate type as a parent:
        [contact(focal, patient), witness(patient, inventory), inventory exists]."""
        key = (self.bank.ns, int(self.stats[ST_INVENT]))
        if self._ptc_key == key:
            return self._ptc
        cnt = np.zeros(3, dtype=np.int64)
        for s_ in range(self.bank.ns):
            sc_i = int(self.bank.kap[int(self.bank.slot[s_, 0]), 0])
            if sc_i >= len(self.dtabs):
                continue
            rows = self.dtabs[sc_i].rows
            seen = np.zeros(3, dtype=bool)
            for d in self.parents[s_].tolist():
                if d < 0 or d >= DESC_MAX:
                    continue
                t, a, b_, _ = (int(x) for x in rows[d])
                if t in (1, 2) and {a, b_} == {0, 1}:
                    seen[0] = True
                elif t in (0, 5) and {a, b_} == {1, 3}:
                    seen[1] = True
                elif t == 4 and a == 3:
                    seen[2] = True
            cnt += seen
        self._ptc_key, self._ptc = key, cnt
        return cnt

    def prior_weight(self, q, rr) -> float:
        cnt = self.parent_type_counts()
        w = 1.0
        if cnt[0] >= 2 and rr[6] != 1:  # graph-world contact prior (spatial loci are contact by construction)
            w *= 2.0 if self.contact(q, rr) else 0.4
        e, h = int(rr[1]), int(rr[3])
        if cnt[1] >= 2 and e >= 0:
            sh = h >= 0 and bool(np.any((q.xd[h] >= 0) & (q.xd[h] == q.xd[e])))
            w *= 1.5 if sh else 1.0
        return w

    @staticmethod
    def shares(q, a: int, b: int) -> bool:
        """a and b share some (not all) attribute values: witness relation."""
        if a < 0 or b < 0 or a == b:
            return False
        xa, xb = q.xd[a], q.xd[b]
        m = (xa >= 0) & (xa == xb)
        return bool(m.any()) and int(m.sum()) < int(((xa >= 0) & (xb >= 0)).sum())

    def setter_mask(self, q) -> np.ndarray:
        """History codes that can act as setters for goal entities: silent interactions with non-goal-related
        patients (cached per scope / code count)."""
        key = (self.scope.index, self.htab.n)
        if self._smask_key != key:
            m = np.zeros(H_MAX, dtype=np.uint8)
            for c in range(min(self.htab.n, H_MAX)):
                m[c] = self.hcode_ng[self.scope.index][c]
            self._smask_key, self._smask = key, m
        return self._smask

    def setter_done(self, q, G) -> bool:
        """Some silent interaction with a non-goal entity has been performed this episode."""
        return bool(np.any(q.hist * self.setter_mask(q)))

    def template_weight(self, q, e: int, h: int) -> float:
        T = self.template_ops
        if not T.any() or e < 0:
            return 1.0
        G = [g for g in self._goal_ents]
        if not G:
            return 1.0

        witness_ok = any(self.shares(q, h, g) for g in G)
        if e in G:
            ok = True
            if T[SK.OP_ACQUIRE]:
                ok &= witness_ok
            if T[SK.OP_TRANSFORM]:
                ok &= bool(self.ep_inv_changed)
            if T[SK.OP_SET]:
                ok &= self.setter_done(q, G)
            return 4.0 if ok else 0.25
        if T[SK.OP_ACQUIRE] and not witness_ok and any(self.shares(q, e, g) for g in G):
            return 3.0
        if T[SK.OP_TRANSFORM] and witness_ok and not self.ep_inv_changed:
            return 2.5
        if T[SK.OP_SET] and not any(self.shares(q, e, g) for g in G):
            return 2.0
        return 1.0

    # ================================================================== reward-seeking mode (maximize_reward goals)
    @staticmethod
    def rw_feat(ps, e: int) -> np.ndarray:
        x = np.zeros(RW_F, dtype=np.float64)
        if e >= 0:
            x[:8] = ps.cv[e, :8]
            x[8] = float(ps.haspos[e])
        x[9] = 1.0
        return x

    def rw_predict(self, k: int, x: np.ndarray) -> float | None:
        if k < 0 or k >= self.rw_n.size or self.rw_n[k] == 0:
            return None
        w = np.linalg.solve(self.rw_X[k] + np.eye(RW_F), self.rw_y[k])
        return float(w @ x)

    def reward_select(self, ps, rows: np.ndarray):
        """One-step lookahead: act for predicted reward, transform-then-act, explore unknown transforms."""
        best, best_v = None, -1e9
        sc = self.scope
        for row in rows:
            rr = roles_for(ps, sc, row, self.poss, self.unary)
            k = self.kappa_of(ps, row, rr, create=False)
            e = int(rr[1])
            v = self.rw_predict(k, self.rw_feat(ps, e))
            val = 0.0 if v is None else v
            if k < 0 or self.nov_count(self.ctx_hash(ps, row, rr, k)) == 0:
                val = max(val, 0.5 if k >= 0 else 1.0)  # information value of an untried context
            if k >= 0 and e >= 0:
                s_, p_, u_, l_, rr_, k_, hz = self.planner.predict(ps, row, rr)
                if s_ >= 0 and p_ >= P_EXEC and self.bank.cvmask[s_, 1]:
                    nq, unc = self.bank.apply(ps, s_, rr)
                    if not unc:
                        gain = self._best_patient_reward(nq, rows, e) - max(0.0, self._best_patient_reward(ps, rows, e))
                        val = max(val, gain - 0.05)
            if row[1] < 0 and row[2] < 0:
                val = max(val, 0.0) + 1e-3  # trial/turn-ending action when nothing else has value
            if val > best_v:
                best, best_v = row, val
        return best

    def _best_patient_reward(self, ps, rows: np.ndarray, e: int) -> float:
        best = -1e9
        for row in rows:
            if int(row[1]) != e or row[2] >= 0:
                continue
            rr = roles_for(ps, self.scope, row, self.poss, self.unary)
            k = self.kappa_of(ps, row, rr, create=False)
            v = self.rw_predict(k, self.rw_feat(ps, e))
            if v is not None:
                best = max(best, v)
        return best if best > -1e9 else 0.0

    def kinematic_frontier(self, cur, poses: dict, rows: np.ndarray):
        """Nearest pose where a known translating action has unknown displacement for that ego code."""
        sc = self.scope
        trans = [r for r in rows if r[1] < 0 and r[2] < 0 and sc.kin[int(r[0]), :, 0].any() and not self.unary[int(r[0])]]
        if not trans:
            return None
        best = None
        for (cell, eg), path in poses.items():
            if not (0 <= eg < EGO_MAX):
                continue
            for row in trans:
                a = int(row[0])
                if sc.act_disp(a, eg, cur.dims) is None:
                    if (cell, a, eg) in self.kin_tried_ep:
                        continue
                    v = 0.9 / (1.0 + 0.1 * float(sc.kin_try[a, eg]))
                    if best is None or v - 0.04 * len(path) > best[0] - 0.04 * len(best[1]):
                        best = (v, path + [row])
            if best is not None and len(path) > len(best[1]) + 2:
                break
        return best

    # ================================================================== acting
    def select(self, raw, remaining_steps: int = 50) -> int:
        t0 = time.perf_counter()
        o = self.obs_from_raw(raw)
        self._cur_obs = o
        self.loco_acts()
        rows = self.rows_for(o)
        self._cur_rows = rows
        ps = self.pstate(o)
        goals = o.goals
        open_goals = np.asarray([g for g in goals if not goal_satisfied(ps, g[None, :])]).reshape(-1, goals.shape[1]) if goals.size else goals
        self._goal_ents = goal_entities(open_goals).tolist()
        self.update_template(ps, goals)
        if self.probe_pending:
            self.probe_pending = 0
            if self.cfg.enable_v2 and not self.learning_frozen and self.cfg.probe_cap > 0:
                i, arm = self.latents.pick_probe(self.scope.index, int(self.cfg.probe_cap))
                if i >= 0:
                    self.probe_latent, self.probe_mode = i, arm
                    self.probe_code = int(self.latents.rows[i, 2])
                    self.stats[ST_PROBES] += 1
        row = None
        if goals.shape[0] and np.any(goals[:, 0] == 3):
            row = self.reward_select(ps, rows)
            self.plan = []
        if row is None and self.plan and self.plan_valid:
            cand = self.plan[0]
            m = np.flatnonzero(np.all(rows == cand, axis=1))
            if m.size:
                row = self.plan.pop(0)
        if row is None:
            self.stats[ST_PLANS] += 1
            if goals.shape[0] and np.any(goals[:, 0] == 3):
                row = self._fallback(ps, rows)
        if row is None:
            kind, plan, info = self.planner.search(ps, goals, rows, budget=int(self.cfg.plan_budget))
            if kind != 1 and self.template_ops.any():
                self.ep_template = 1
            self.stats[ST_EXPAND] = self.planner.expansions
            self.plan_kind = kind
            if kind in (1, 2) and plan:
                if kind == 2:
                    self.stats[ST_FRONTIER] += 1
                row = plan[0]
                self.plan = list(plan[1:])
            else:
                self.stats[ST_PLANFAIL] += 1
                row = self._fallback(ps, rows)
                self.plan = []
        self.plan_valid = True
        rr = roles_for(ps, self.scope, row, self.poss, self.unary)
        k = self.kappa_of(ps, row, rr, create=False)
        if self.blocked(ps, row, rr, k):
            self.plan = []
            row = self._fallback(ps, rows)
            rr = roles_for(ps, self.scope, row, self.poss, self.unary)
            k = self.kappa_of(ps, row, rr, create=False)
        pred_s, pred_p = -1, 0.0
        if k >= 0:
            for s in self.bank.slots_of(k).tolist():
                pp, _, _ = self.score_slot(s, ps, rr)
                if pp > pred_p:
                    pred_s, pred_p = s, pp
        self.last_pred = (pred_s, pred_p)
        self.nov_add(self.ctx_hash(ps, row, rr, k))
        self.stats[ST_STEPS] += 1
        idx = int(np.flatnonzero(np.all(o.acts == row, axis=1))[0]) if np.any(np.all(o.acts == row, axis=1)) else 0
        self.lat_ms.append((time.perf_counter() - t0) * 1000.0)
        return idx

    def _fallback(self, ps, rows) -> np.ndarray:
        """Least-tried action instance (novelty count), ties broken by the seeded generator."""
        self.stats[ST_RANDOM] += 1
        best, bc = [], None
        for row in rows:
            rr = roles_for(ps, self.scope, row, self.poss, self.unary)
            k = self.kappa_of(ps, row, rr, create=False)
            if self.blocked(ps, row, rr, k):
                continue
            c = self.nov_count(self.ctx_hash(ps, row, rr, k))
            if bc is None or c < bc:
                best, bc = [row], c
            elif c == bc:
                best.append(row)
        if not best:
            return rows[0]
        return best[int(self.draw().integers(len(best)))]

    # ================================================================== learning from a transition
    def learn(self, raw0, act_idx: int, raw1, reward: float, done: bool, remaining_steps: int) -> None:
        if self.learning_frozen:
            return
        o = self._cur_obs
        sc = self.scope
        o2 = make_obs(raw1, sc, register=True)
        self._register_obs(o2)
        row = o.acts[act_idx]
        ps = self.pstate(o)
        self.loco_acts()
        # kinematics first, so the locus (and hence the signature) is defined on the first translation
        f = o.focal
        if f >= 0 and o.dims > 0 and o.haspos[f] == 1:
            j = int(np.searchsorted(o2.ids, o.ids[f]))
            if j < o2.n and o2.ids[j] == o.ids[f] and o2.haspos[j] == 1:
                d = o2.pos[j, : o.dims] - o.pos[f, : o.dims]
                if np.any(d != 0) and row[1] < 0:
                    sc.record_translation(int(row[0]), ego_slot(ps, sc, register=True), d)
        rr = roles_for(ps, sc, row, self.poss, self.unary)
        if row[1] < 0 and f >= 0:
            eg = ego_slot(ps, sc, register=True)
            if 0 <= int(row[0]) < ACT_MAX and 0 <= eg < EGO_MAX:
                sc.kin_try[int(row[0]), eg] += 1
                if o.dims > 0:
                    self.kin_tried_ep.add((tuple(o.pos[f, : o.dims].tolist()), int(row[0]), eg))
        k = self.kappa_of(ps, row, rr, create=True)
        if k < 0:
            return
        hist_before = self.hist.copy()
        dl = extract_delta(o, o2, rr, reward)
        if rr[4] == 2 and row[1] < 0 and f >= 0 and o.dims > 0 and not dl.empty:
            self._infer_facing(o, o2, ps)
        b = self.bank
        b.kap[k, 5] += 1
        solved = bool(o2.solved == 1 or goal_satisfied(self.pstate(o2), o2.goals))
        fired = -1
        if dl.empty:
            b.kap[k, 6] += 1
            if done and not solved and reward <= 0 and remaining_steps > 1:
                b.kap[k, 7] += 1
                for s in b.slots_of(k).tolist():
                    b.slot[s, 4] += 1
            arity = int(row[1] >= 0) + int(row[2] >= 0)
            sl_k = b.slots_of(k)
            predicted_null = bool(sl_k.size and np.all(self.explained[sl_k] == 1)
                                  and (self.last_pred is None or self.last_pred[1] < P_EXEC))
            if (arity > 0 or rr[4] == 1) and not (arity == 0 and self.is_locomotion_act(int(row[0]))):
                c = self.htab.add(self.hist_key(ps, rr, k))
                if c < H_MAX:
                    self.hcode_k[sc.index][c] = k
                    self.hcode_ng[sc.index][c] = int(rr[1] >= 0 and not self.goal_related(ps, int(rr[1])))
                    self._smask_key = None
                    self.hist[c] = 1
                    if rr[1] >= 0:
                        self.histp_ids = np.vstack([self.histp_ids, np.array([[c, o.ids[int(rr[1])]]], dtype=np.int64)])
        else:
            fired = b.match_slot(k, dl.sig)
            if fired < 0:
                fired = b.new_slot(k, dl)
                self.stats[ST_SLOTS] += 1
                if fired >= 0:
                    self._init_slot(fired)
            if fired >= 0:
                b.record_positive(fired, dl, reward)
        # online pre-update calibration record (prediction made before this update)
        if self.last_pred is not None:
            ps_, pp_ = self.last_pred
            y = 1.0 if (fired >= 0 and fired == ps_) else 0.0
            if ps_ >= 0:
                self.calib = np.vstack([self.calib, np.array([[pp_, y]])])
        # sample memory
        self.dtab.add_consts(ps, rr)
        bits = self.dtab.evaluate(ps, sc, rr) if self.cfg.enable_v1 or self.cfg.enable_v2 else np.zeros(DESC_MAX, dtype=np.uint8)
        pu, pv = self.uv(ps, rr)
        hv = hash_ints(np.concatenate([o.xd[rr[1]] if rr[1] >= 0 else [-1], o.xd[rr[3]] if rr[3] >= 0 else [-1]]))
        self._mem_add(k, fired, bits, pu, pv, hv)
        if 0 <= k < self.rw_n.size:
            x = self.rw_feat(ps, int(rr[1]))
            self.rw_X[k] += np.outer(x, x)
            self.rw_y[k] += x * float(reward)
            self.rw_n[k] += 1
        if row[1] < 0 and rr[4] == 2 and not self.unary[int(row[0])] and not self.is_locomotion_act(int(row[0])):
            self.hist_censored = 1
        self.ep_attempts.append((k, fired, hist_before, self.ep_steps, int(self.probe_mode), bits))
        ps2 = self.pstate(o2)
        gd = sum(int(goal_satisfied(ps2, g[None, :])) - int(goal_satisfied(ps, g[None, :])) for g in o.goals)
        invch = int(fired >= 0 and (b.amask[fired, 3].any() or b.cvmask[fired, 3] > 0))
        self.ep_inv_changed |= invch
        setc = -1
        if dl.empty and np.any(self.hist != hist_before):
            setc = int(np.flatnonzero(self.hist != hist_before)[0])
        self.ep_trace.append((k, fired, int(o.ids[rr[1]]) if rr[1] >= 0 else -1, int(o.ids[rr[3]]) if rr[3] >= 0 else -1,
                              setc, gd, bits, self.ep_steps, invch))
        if solved:
            self.ep_solved = 1
        if self.probe_mode == 2 and k == int(self.bank.slot[int(self.latents.rows[self.probe_latent, 1]), 0]):
            self.probe_mode = 3  # control attempt made; behave normally for the rest of the episode
        self.ep_steps += 1
        # surprise -> invention + quick retrain of this kappa's slots
        pred_s, pred_p = self.last_pred if self.last_pred is not None else (-1, 0.0)
        wrong = (fired >= 0 and (pred_s != fired or pred_p < P_EXEC)) or (fired < 0 and pred_s >= 0 and pred_p >= P_EXEC)
        if fired < 0 and pred_s >= 0 and pred_p >= P_EXEC:
            self.failed_ctx_ep.add(self.ctx_hash(ps, row, rr, k))
        if wrong and not self.frozen:
            self.stats[ST_SURPRISE] += 1
            self.plan_valid = False
            self.plan = []
            self.invent(k)
            self.train_kappa(k, steps=20)
        elif fired < 0 and pred_s < 0:
            self.plan_valid = False if self.plan_kind == 2 else self.plan_valid
        if self.plan_kind == 2 and not self.plan:
            self.plan_valid = False

    def _infer_facing(self, o, o2, ps) -> None:
        """The locus of an interaction is where its single intrinsic change happened (adjacent cell)."""
        j2 = np.searchsorted(o2.ids, o.ids)
        j2 = np.clip(j2, 0, max(0, o2.n - 1))
        changed = []
        for i in range(o.n):
            if i == o.focal or o.haspos[i] == 0:
                continue
            j = int(j2[i])
            if j >= o2.n or o2.ids[j] != o.ids[i]:
                changed.append(i)
            elif np.any(o.xd[i] != o2.xd[j]) or o2.haspos[j] == 0 or np.any(o.pos[i] != o2.pos[j]):
                changed.append(i)
        if len(changed) != 1:
            return
        d = o.pos[changed[0], : o.dims] - o.pos[o.focal, : o.dims]
        if int(np.abs(d).sum()) != 1:
            return
        eg = ego_slot(ps, self.scope, register=True)
        if 0 <= eg < EGO_MAX and self.scope.face_hint[eg, 0] == 0:
            self.scope.face_hint[eg, 0] = 1
            self.scope.face_hint[eg, 1 : 1 + o.dims] = d

    def _init_slot(self, s: int) -> None:
        return None

    def _mem_add(self, k, fired, bits, pu, pv, hv) -> None:
        same = np.flatnonzero(self.m_k[: self.m_n] == k)
        if same.size >= MEM_PER_K:
            i = int(same[np.argmin(self.m_t[same])])
        elif self.m_n < MEM_CAP:
            i = self.m_n
            self.m_n += 1
        else:
            i = int(np.argmin(self.m_t[: self.m_n]))
        self.m_clock += 1
        self.m_k[i], self.m_fired[i], self.m_t[i] = k, fired, self.m_clock
        self.m_bits[i] = bits
        self.m_pu[i] = pu if pu is not None else 0.0
        self.m_nu[i] = 1 if pu is None else 0
        self.m_pv[i] = pv if pv is not None else 0.0
        self.m_nv[i] = 1 if pv is None else 0
        self.m_hv[i] = hv
        self.m_cens[i] = self.hist_censored

    # ================================================================== V1 / V2 invention
    def invent(self, k: int) -> None:
        if not (self.cfg.enable_v1 or self.cfg.enable_v2):
            return
        t0 = time.perf_counter()
        idx = np.flatnonzero(self.m_k[: self.m_n] == k)
        if idx.size < 2:
            return
        for s in self.bank.slots_of(k).tolist():
            y = (self.m_fired[idx] == s).astype(np.int64)
            if y.sum() == 0 or y.sum() == y.size:
                self.explained[s] = 1
                continue
            bits = self.m_bits[idx]
            chosen = [d for d in self.parents[s].tolist() if d >= 0]
            # V1: greedy cover over observable predicates (recomputed from scratch: literals can be retracted)
            par = self._conjunction(bits, y, [], k, v1_only=not self.cfg.enable_history_k)
            # V2: if outcomes remain unexplained, the setter group = history codes present before every success
            if self.cfg.enable_v2 and not self._separates(bits, y, par):
                clean = self.m_cens[idx] == 0
                par = par + self._setter_group(bits[clean], y[clean], k)[: max(0, G_MAX - len(par))]
            self.explained[s] = int(self._separates(bits, y, par))
            if par != chosen:
                self.parents[s] = -1
                for j, d in enumerate(par[:G_MAX]):
                    self.parents[s, j] = d
                self.stats[ST_INVENT] += 1
                if not self.frozen:
                    self.core.and_gate_init(s, len(par[:G_MAX]))
                self.core.invalidate()
                for d in par:
                    if d >= DESC_MAX or not self.cfg.enable_v2:
                        continue
                    t = int(self.dtab.rows[d, 0])
                    if t in (D_HIST, D_HIST_P):
                        self.latents.register(self.scope.index, s, int(self.dtab.rows[d, 1]), t == D_HIST_P, bits, y, self.dtab)
                        self.stats[ST_LATENT] = self.latents.n
        self.time_invent += time.perf_counter() - t0

    def _separates(self, bits: np.ndarray, y: np.ndarray, par: list[int]) -> bool:
        """True if the conjunction of parent literals holds on every positive and fails on every negative."""
        if not par:
            return bool(y.min() == y.max())
        lit = np.ones(y.size, dtype=bool)
        for d in par:
            b = bits[:, d % DESC_MAX] == 1
            lit &= b if d < DESC_MAX else ~b
        return bool(np.all(lit[y == 1]) and not np.any(lit[y == 0]))

    def _setter_group(self, bits: np.ndarray, y: np.ndarray, k: int) -> list[int]:
        """Intersection screening: setter-eligible history literals true before every observed success.
        Global codes must come from non-goal-related patients; per-patient codes may be any; a context's
        own codes are excluded. Only kept if the group excludes at least one negative."""
        nd = self.dtab.n
        types = self.dtab.rows[:nd, 0]
        codes = self.dtab.rows[:nd, 1]
        sm = self.setter_mask(None)
        hk = self.hcode_k[self.scope.index]
        elig = np.zeros(nd, dtype=bool)
        for j in range(nd):
            c = int(codes[j])
            if types[j] == D_HIST and c < H_MAX and sm[c] and hk[c] != k:
                elig[j] = True
            elif types[j] == D_HIST_P and c < H_MAX and hk[c] != k and hk[c] >= 0:
                elig[j] = True
        pos, neg = bits[y == 1, :nd], bits[y == 0, :nd]
        if pos.shape[0] == 0:
            return []
        cand = np.flatnonzero(elig & np.all(pos == 1, axis=0))
        if cand.size:
            excl = np.any(neg[:, cand] == 0, axis=1) if neg.shape[0] else np.zeros(0, dtype=bool)
            if excl.any():
                return cand.tolist()  # necessary group (deterministic latent)
        # stochastic latent: a sufficient setter -- every attempt after it succeeded, every failure lacked it
        if neg.shape[0] == 0:
            return []
        suff = elig & np.all(neg == 0, axis=0) & (pos.sum(axis=0) >= 1)
        if not suff.any():
            return []
        best = int(np.argmax(np.where(suff, pos.sum(axis=0).astype(np.int64), -1)))
        return [best]

    def _conjunction(self, bits: np.ndarray, y: np.ndarray, chosen: list[int], k: int = -1, v1_only: bool = False) -> list[int]:
        """Greedy conjunctive cover: keep descriptors true on (nearly) all positives that exclude negatives."""
        nd = self.dtab.n
        allowed = np.ones(nd, dtype=bool)
        types = self.dtab.rows[:nd, 0]
        if v1_only:
            allowed &= (types != D_HIST) & (types != D_HIST_P)
        if k >= 0:  # a context's own earlier (failed) attempts are never its setter
            own = [c for c in range(min(self.htab.n, H_MAX)) if self.hcode_k[self.scope.index][c] == k]
            if own:
                allowed &= ~(np.isin(types, (D_HIST, D_HIST_P)) & np.isin(self.dtab.rows[:nd, 1], own))
        if not self.cfg.enable_v2 and not self.cfg.enable_history_k:
            allowed &= (types != D_HIST) & (types != D_HIST_P)
        if not self.cfg.enable_v1:
            allowed &= (types == D_HIST) | (types == D_HIST_P)
        pos, neg = bits[y == 1, :nd], bits[y == 0, :nd]
        # literal table over both polarities: column j (< nd) = bit, column nd + j = 1 - bit
        posl = np.concatenate([pos, 1 - pos], axis=1)
        negl = np.concatenate([neg, 1 - neg], axis=1)
        allowed2 = np.concatenate([allowed, allowed.copy()])
        # description-length preference: relational predicates < history bits < attribute constants
        bonus = np.where(types == 5, 0.5, np.where(np.isin(types, (0, 1, 2, 3, 4, 6, 12)), 0.25, 0.0))
        bonus = np.where(np.isin(types, (D_HIST, D_HIST_P)), 0.1, bonus)
        bonus = np.where(types == 7, -2.0, bonus)
        bonus2 = np.concatenate([bonus, bonus - 0.1])
        par = [d for d in chosen if (d % DESC_MAX) < nd]
        lit = [d if d < DESC_MAX else nd + d - DESC_MAX for d in par]
        alive = np.ones(neg.shape[0], dtype=bool)
        for c in lit:
            alive &= negl[:, c] == 1
        # minimum evidence per literal type: generic 1, history 2, constants 3; negations need >= 2 positives
        min_ex = np.where(np.isin(types, (D_HIST, D_HIST_P)), 2.0, np.where(types == 7, 3.0, 1.0))
        min_ex2 = np.concatenate([min_ex, np.maximum(min_ex, 2.0)])
        if pos.shape[0] < 2:
            allowed2[nd:] = False
        while alive.any() and len(par) < G_MAX:
            cover = posl.mean(axis=0) if posl.shape[0] else np.ones(2 * nd)
            excl = ((negl[alive] == 0).sum(axis=0)).astype(np.float64)
            ok = allowed2 & (cover >= 0.999) & (excl >= min_ex2)
            ok[lit] = False
            if not ok.any():
                break
            score = np.where(ok, excl + bonus2, -1.0)
            best = int(np.argmax(score))
            if score[best] < 1.0:
                break
            lit.append(best)
            par.append(best if best < nd else DESC_MAX + best - nd)
            alive &= negl[:, best] == 1
            if best < nd and int(types[best]) in (D_HIST, D_HIST_P):
                # co-extensive history literals form one UNRESOLVED candidate group: keep them all
                same = np.flatnonzero(np.all(posl[:, :nd] == posl[:, best : best + 1], axis=0)
                                      & np.all(negl[:, :nd] == negl[:, best : best + 1], axis=0)
                                      & allowed & np.isin(types, (D_HIST, D_HIST_P)))
                for j in same.tolist():
                    if j not in lit and len(par) < G_MAX:
                        lit.append(j)
                        par.append(j)
        return par

    # ================================================================== Role A training
    def _rows_for_slots(self, slots: np.ndarray) -> dict:
        S, PU, NU, PV, NV, G, Y = [], [], [], [], [], [], []
        for s in slots.tolist():
            k = int(self.bank.slot[s, 0])
            idx = np.flatnonzero(self.m_k[: self.m_n] == k)
            if idx.size == 0:
                continue
            par = self.parents[s]
            g = np.zeros((idx.size, G_MAX), dtype=np.float32)
            for j, d in enumerate(par.tolist()):
                if d >= 0:
                    b = self.m_bits[idx, d % DESC_MAX]
                    g[:, j] = b if d < DESC_MAX else 1 - b
            S.append(np.full(idx.size, s, dtype=np.int64))
            ex = int(self.explained[s])
            PU.append(self.m_pu[idx] * (1 - ex))
            NU.append(np.maximum(self.m_nu[idx], ex))
            PV.append(self.m_pv[idx] * (1 - ex))
            NV.append(np.maximum(self.m_nv[idx], ex))
            G.append(g)
            Y.append((self.m_fired[idx] == s).astype(np.float32))
        if not S:
            z = np.zeros(0)
            return (z, z, z, z, z, z, z)
        return (np.concatenate(S), np.concatenate(PU), np.concatenate(NU), np.concatenate(PV), np.concatenate(NV),
                np.concatenate(G), np.concatenate(Y))

    def train_kappa(self, k: int, steps: int) -> None:
        slots = self.bank.slots_of(k)
        if slots.size == 0 or self.frozen:
            return
        t0 = time.perf_counter()
        rows = self._rows_for_slots(slots)
        n_steps, _ = self.core.train(rows, slots, steps=steps, lr=float(self.cfg.lr), rng=self.draw(),
                                     class_balance=bool(self.cfg.calibrate))
        self.stats[ST_OPT_STEPS] += n_steps
        self.time_train += time.perf_counter() - t0

    def consolidate(self) -> None:
        if self.frozen or self.scope is None:
            return
        t0 = time.perf_counter()
        ks = np.flatnonzero(self.bank.kap[: self.bank.nk, 0] == self.scope.index)
        for k in ks.tolist():
            self.invent(k)
        slots = np.flatnonzero(np.isin(self.bank.slot[: self.bank.ns, 0], ks))
        if slots.size:
            rows = self._rows_for_slots(slots)
            n_steps, _ = self.core.train(rows, slots, steps=int(self.cfg.train_steps), lr=float(self.cfg.lr), rng=self.draw(),
                                         class_balance=bool(self.cfg.calibrate))
            self.stats[ST_OPT_STEPS] += n_steps
            self.stats[ST_TRAIN] += 1
        self.time_train += time.perf_counter() - t0

    # ================================================================== Role C (relational stories)
    def observe_relational(self, story: np.ndarray, src: int, dst: int, target: int) -> None:
        if not self.learning_frozen:
            self.rel.observe(story, int(src), int(dst), int(target))

    def consolidate_relational(self, steps: int, lr: float) -> int:
        if self.frozen:
            return 0
        n, _ = self.rel.train(steps=int(steps), lr=float(lr), rng=self.draw())
        self.stats[ST_OPT_STEPS] += n
        return n

    def predict_relational(self, story: np.ndarray, src: int, dst: int, cands: np.ndarray) -> int:
        self.stats[ST_INFER] += int(cands.size)
        return self.rel.predict(story, int(src), int(dst), cands)
