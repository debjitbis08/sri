exec(open(__import__('pathlib').Path(__file__).with_name('i2_diag.py')).read().split("t=time.perf_counter()")[0])
import dataclasses,pickle
from collections import Counter
rows=[]; context={}; calls=[]
orig_sel=ag.select_action; orig_obs=ag.observe

def sel(state,**kw):
 context.clear(); context['before_lat']=str(ag.latents.beliefs)
 context['cached']=len(ag._cached_plan)
 context['exp0']=ag.planner.stats['total_expansions']
 def profile(frame,event,arg):
  if event=='return' and frame.f_code.co_name=='select_exploration_action': context['explorer_line']=frame.f_lineno
  if event=='return' and frame.f_code.co_name=='_plan_prep_to_entity': context['prep']={'target':frame.f_locals['target_ent'],'probe':str(frame.f_locals['probe_act']),'seq':str(arg)}
 sys.setprofile(profile)
 try: a=orig_sel(state,**kw)
 finally: sys.setprofile(None)
 context['action']=str(a); context['exp']=ag.planner.stats['total_expansions']-context.pop('exp0')
 context['pos']=str(state.cont_attrs.get(state.focal_entities[0],{}))
 context['goals']=str(state.goal)
 return a

def obs(*args,**kw):
 r=orig_obs(*args,**kw)
 context['after_lat']=str(ag.latents.beliefs); context['reward']=kw.get('reward'); context['done']=kw.get('done')
 if ag.latents.active_trial: context['trial']=dataclasses.asdict(ag.latents.active_trial)
 rows.append(dict(context)); return r
ag.select_action=sel; ag.observe=obs
if kind=='b5b':
 import experiments.phase_i1_contract as c
 c._make_agent=lambda arm,seed:ag
 c.PhaseICoreAgent=PhaseI2CoreAgent; c.PhaseICoreConfig=PhaseI2CoreConfig
 orig_b=c._tier_b_babyai
 def b(*a,**kw):
  rows.clear(); r=orig_b(*a,**kw)
  tag=kw['level_name']+str(kw.get('hidden_lock',False))
  with open('/tmp/trace_b_'+tag+'_'+variant+'.json','w') as f: json.dump(rows,f)
  print(tag,json.dumps(r[0]),flush=True)
  if kw.get('hidden_lock'): print('LATENTS',ag.latents.dump_readable(),flush=True)
  return r
 c._tier_b_babyai=b
 start=time.perf_counter(); cpu=time.process_time()
 r=c._run_tier_b_continual_stream('continual_full',seed)
 print('COST',time.perf_counter()-start,time.process_time()-cpu,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
else:
 src,tgt={'c2':build_c2_stages,'c3':build_c3_stages}[kind]()
 for sp in src: print(run_stage(ag,sp,seed),flush=True)
 rows.clear()
 W=tgt.world_cls; old_step=W.step
 def step(w,a):
  context['raw_action']=a.act_id
  context['world_before']={k:v for k,v in w.__dict__.items() if isinstance(v,(int,bool,str,tuple,dict))}
  r=old_step(w,a)
  context['world_after']={k:v for k,v in w.__dict__.items() if isinstance(v,(int,bool,str,tuple,dict))}
  return r
 W.step=step
 start=time.perf_counter(); cpu=time.process_time()
 print(run_stage(ag,tgt,seed),flush=True)
 print('COST',time.perf_counter()-start,time.process_time()-cpu,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
 with open('/tmp/trace_'+kind+'_'+str(seed)+'_'+variant+'.json','w') as f: json.dump(rows,f,default=str)
 print('LATENTS',ag.latents.dump_readable(),flush=True)
 print('PROGRAMS',ag.constructor.dump_readable(),flush=True)
