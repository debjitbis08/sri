import sys
import sys as _s
import experiments.phase_i2_curricula as cur
from experiments.phase_i2_curricula import build_c3_stages, run_stage
from src.phase_i2_core import PhaseI2CoreAgent, PhaseI2CoreConfig
W = cur.AlchemicalVaultWorld
seed = int(sys.argv[1]); EP = int(sys.argv[2])
ag = PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed))
st = {"ep": -1, "on": False, "world": None}
o_reset, o_step = W.reset, W.step
def reset(self, ep_seed=None):
    if st["on"]: st["ep"] += 1
    st["world"] = self
    return o_reset(self, ep_seed)
W.reset = reset
ex = ag.explorer
o_sel = ex.select_exploration_action
def sel(slot, scope, **k):
    before = dict(ex.stats); pending = list(ex._active_experiment)
    ret = {}
    def tr(frame, event, arg):
        if frame.f_code.co_name in ("select_exploration_action", "_select_l2_trial_action"):
            if event == "return": ret[frame.f_code.co_name] = frame.f_lineno
            return tr
        return None
    _s.settrace(tr)
    try:
        a = o_sel(slot, scope, **k)
    finally:
        _s.settrace(None)
    st["ret"] = ret
    if st["on"] and st["ep"] == EP:
        w = st["world"]
        diff = {kk: ex.stats[kk]-before.get(kk,0) for kk in ex.stats if ex.stats[kk]!=before.get(kk,0)}
        mw = ag.planner._find_matching_witness(slot, ag.planner._make_sim_state(), scope, [g.src for g in slot.raw_state.goal][0])
        hn = ag.planner._sim_held_entities(slot, ag.planner._make_sim_state(), scope, slot.focal_entities[0]); hs = ex._current_held_sig_any(slot, scope)
        print(f" ret={st.get('ret')} held_ents={hn} hsig={hs} held={w.held} pending={len(pending)} act_id={a.act_id} stats+={diff} match_w={mw} disc_mw={slot.disc.get(mw)} preds={sorted(slot.active_predicates)[:6]}", flush=True)
    return a
ex.select_exploration_action = sel
import sys as _s
o_prep = ex._plan_prep_to_entity
def prep(slot, scope, ent, act, *a, **k):
    r = o_prep(slot, scope, ent, act, *a, **k)
    if st["on"] and st["ep"] == EP:
        fr = _s._getframe(1)
        print(f"   prep from line {fr.f_lineno} ent={ent} act={act.act_id} -> len={None if r is None else len(r)}", flush=True)
    return r
ex._plan_prep_to_entity = prep
sources, target = build_c3_stages()
for s in sources: run_stage(ag, s, seed)
for ps, sp in ag.concepts.specs.items(): print(ps, sp.name, sp.scope_bindings, flush=True)
st["on"] = True
spec = target
import dataclasses
spec = dataclasses.replace(target, episodes=EP+1)
r = run_stage(ag, spec, seed); print(r["ep_solved"])
sc = max(ag.substrate.scope_detector.scopes.values(), key=lambda s: s.last_active_step)
for ps, sp in ag.concepts.specs.items(): print(ps, sp.name, sp.scope_bindings.get(sc.scope_id))
print("attr_to_local", sc.attr_to_local, "val_to_local", sc.val_to_local)
