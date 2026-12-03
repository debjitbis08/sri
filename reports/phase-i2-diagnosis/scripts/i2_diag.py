import os,sys,time,json,resource
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,os.getcwd())
import torch
torch.set_num_threads(1)
from src.phase_i2_core import PhaseI2CoreAgent,PhaseI2CoreConfig
from experiments.phase_i2_curricula import build_c1_stages,build_c2_stages,build_c3_stages,run_stage
kind=sys.argv[1]; seed=int(sys.argv[2]); variant=sys.argv[3] if len(sys.argv)>3 else 'base'
kw={}
if variant=='no_contact': kw['use_contact_gating']=False
if variant=='no_l2': kw['use_l2_setter_confirm']=False
if variant=='sim_contact':
 from src.phase_i2_core.planner import UnifiedBeliefPlanner
 import numpy as np
 old_contact=UnifiedBeliefPlanner.sim_has_contact
 def contact(self,root,sim,scope,u,v):
  if v is None or u<0 or u==v: return True
  if root.coord_fibers:
   cf=root.coord_fibers[0]
   if self._get_pres(root,sim,v,cf)<0.5: return True
   up=self._get_coord(root,sim,u,cf); vp=self._get_coord(root,sim,v,cf)
   return up is not None and vp is not None and len(up)==len(vp) and float(np.sum(np.abs(np.asarray(up)-np.asarray(vp))))<=1.35
  return old_contact(self,root,sim,scope,u,v)
 UnifiedBeliefPlanner.sim_has_contact=contact
ag=PhaseI2CoreAgent(PhaseI2CoreConfig(seed=seed,**kw))
if variant=='expire_provisional':
 old_reset=ag.episode_reset
 ages={}
 def reset():
  for ls,sp in list(ag.latents.specs.items()):
   if sp.kind!='setter' or not sp.provisional: continue
   ages[ls]=ages.get(ls,0)+1
   if ages[ls]>=2:
    ag.latents.specs.pop(ls)
    for m in ag.substrate.slots.values():
     if ls in m.required_lat_slots:m.required_lat_slots.remove(ls)
    for k in list(ag.latents.beliefs):
     if k[0]==ls:ag.latents.beliefs.pop(k)
  return old_reset()
 ag.episode_reset=reset
if variant=='diag_target':
 old_diag=ag.latents.maybe_activate_motif_on_diag_zero
 def diag(prev,action,scope,substrate,**kw):
  u,v=substrate.resolve_uv_for_action(prev,scope,action)
  if v is None and prev.coord_fibers and not action.args: v=substrate.resolve_front_entity(prev,scope)
  if v not in {g.src for g in prev.raw_state.goal}: return None
  return old_diag(prev,action,scope,substrate,**kw)
 ag.latents.maybe_activate_motif_on_diag_zero=diag
if variant=='invalidate_lat':
 old_observe=ag.observe
 def observe(*a,**kw):
  before=dict(ag.latents.beliefs)
  r=old_observe(*a,**kw)
  if any(v < before.get(k,v)-1e-6 for k,v in ag.latents.beliefs.items()): ag._cached_plan.clear()
  return r
 ag.observe=observe
if variant=='prep_loco':
 old_prep=ag.explorer._run_prep_plan
 old_apply=ag.planner._apply_primitive_action
 ag.planner.diag_prep=False
 def prep(*a,**kw):
  ag.planner.diag_prep=True
  try: return old_prep(*a,**kw)
  finally: ag.planner.diag_prep=False
 def apply(root,sim,scope,action,*a,**kw):
  if ag.planner.diag_prep and ag.substrate.role_aligner.get_op_role_name(scope,action.act_id) not in ('EGO_TURN','TRANS_SINGLE','GRAPH_MOVE'): return []
  return old_apply(root,sim,scope,action,*a,**kw)
 ag.explorer._run_prep_plan=prep
 ag.planner._apply_primitive_action=apply

t=time.perf_counter(); c=time.process_time(); out=[]
if kind!='b5b':
 src,tgt={'c1':build_c1_stages,'c2':build_c2_stages,'c3':build_c3_stages}[kind]()
 for sp in src+[tgt]:
  r=run_stage(ag,sp,seed); out.append(r); print(json.dumps(r),flush=True)
  print('LATENTS',json.dumps(ag.latents.dump_readable()),flush=True)
else:
 from experiments.phase_i1_contract import _tier_b_babyai
 r,_=_tier_b_babyai(ag,seed,level_name='MiniGrid-DoorKey-5x5-v0',mode='structural',hidden_lock=True,seed_offset=200)
 out.append(r); print(json.dumps(r),flush=True); print('LATENTS',json.dumps(ag.latents.dump_readable()),flush=True)
print('COST',json.dumps({'wall_s':time.perf_counter()-t,'cpu_s':time.process_time()-c,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
import pickle
with open('/tmp/i2_'+kind+'_'+str(seed)+'_'+variant+'.pkl','wb') as f: pickle.dump(ag,f)
