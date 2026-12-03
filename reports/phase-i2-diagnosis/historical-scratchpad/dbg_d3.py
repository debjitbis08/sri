import sys, math
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
import src.phase_i2_core.scm as scm

STAGE = {"name": None}
orig_audit = scm.ConceptInventor.audit_mode
orig_enum = scm.ConceptInventor._enumerate_candidates
orig_nll = scm._bernoulli_group_nll
seen = set()

def audit(self, mode, scope, substrate, *, transport=None):
    ws = mode.witnesses
    npos = sum(w["y"] == 1 for w in ws); nneg = len(ws) - npos
    r = orig_audit(self, mode, scope, substrate, transport=transport)
    if STAGE["name"] == "D3_CompositeSanctum":
        key = (mode.slot_id, npos, nneg // 8)
        if key not in seen:
            seen.add(key)
            print(f"[audit] slot={mode.slot_id} act={mode.local_act} role={mode.target_role} eff={mode.effect_kind} npos={npos} nneg={nneg} req_pred={mode.required_pred_slots} req_lat={mode.required_lat_slots} -> {None if r[0] is None else r[0].name} dmdl={r[1]:.2f} bce={r[2]:.3f}", flush=True)
            # recompute candidate table
            cands = orig_enum(self, scope, substrate.role_aligner, ws)
            ks = [c["name"] for c in cands if c["kind"] == "ExistsAttachedWithTag"]
            print("   EAWT cands:", ks, "specs:", [(ps, s.kind, scope.scope_id in s.scope_bindings) for ps, s in self.specs.items()], flush=True)
            pos = [w for w in ws if w["y"] == 1]
            for w in pos[:2]:
                print("   pos u,v", w["u"], w["v"], "edges_from_u", [e for e in w["base_edges"] if e[0] == w["u"]][:6], flush=True)
    return r

scm.ConceptInventor.audit_mode = audit
seed = int(sys.argv[1])
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
sources, target = build_c3_stages()
for st in sources:
    STAGE["name"] = st.name
    r = run_stage(ag, st, seed)
    print(st.name, r["late_solve_rate"], r["ep_solved"], flush=True)
    if st.name == "D3_CompositeSanctum":
        break
print("specs:", [(ps, s.name) for ps, s in ag.__dict__.get("inventor", None).specs.items()] if hasattr(ag, "inventor") else "")
