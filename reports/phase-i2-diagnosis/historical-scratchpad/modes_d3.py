import sys
import experiments.phase_i2_curricula as cur
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
import src.phase_i2_core.agent as agm
W = cur.D3CompositeSanctumWorld
seed = int(sys.argv[1])
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
st = {"on": False, "cons": 0}
orig_cons = agm.PhaseI2CoreAgent._run_sleep_consolidation
def cons(self, scope, *, solved):
    if st["on"]: st["cons"] += 1
    return orig_cons(self, scope, solved=solved)
agm.PhaseI2CoreAgent._run_sleep_consolidation = cons
orig_reset = W.reset
def reset(self, ep_seed=None):
    if st["on"]:
        sc_ids = None
        print(f"=== reset; consolidations so far {st['cons']}", flush=True)
        for sl in ag.substrate.slots.values():
            if sl.kind == "operator" and sl.effect_kind != "noop" and sl.scope_id == max(s.scope_id for s in ag.substrate.slots.values()):
                npos = sum(w['y']==1 for w in sl.witnesses)
                print(f"  slot={sl.slot_id} la={sl.local_act} role={sl.target_role} eff={sl.effect_kind} n_pos={getattr(sl,'n_pos',None)} n_neg={sl.n_neg} ncneg={sl.n_noncontact_neg} wit+={npos} wit-={len(sl.witnesses)-npos} req_pred={sl.required_pred_slots} req_lat={sl.required_lat_slots} pts={getattr(sl,'pos_target_sigs',None)}", flush=True)
    return orig_reset(self, ep_seed)
W.reset = reset
sources, target = build_c3_stages()
for s in sources:
    if s.name.startswith("D3"): st["on"] = True
    r = run_stage(ag, s, seed); print(s.name, r["ep_solved"], flush=True)
    if s.name.startswith("D3"): break
