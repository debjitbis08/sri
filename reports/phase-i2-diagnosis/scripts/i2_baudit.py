exec(open(__import__('pathlib').Path(__file__).with_name('i2_diag.py')).read().split('t=time.perf_counter()')[0])
import experiments.phase_i1_contract as c
import pickle
c._make_agent=lambda arm,seed: ag
c.PhaseICoreAgent=PhaseI2CoreAgent;c.PhaseICoreConfig=PhaseI2CoreConfig
old=c._tier_b_babyai
start=time.perf_counter(); cpu=time.process_time(); audits=[]
def baby(*a,**kw):
 if not kw.get('hidden_lock'): return old(*a,**kw)
 with open('/tmp/b37_before.pkl','wb') as f:pickle.dump(ag,f)
 def prof(fr,event,arg):
  if event=='return' and fr.f_code.co_name=='audit_aliased_mode':
   d=fr.f_locals; m=d['mode']
   audits.append({'line':fr.f_lineno,'mode':m.slot_id,'act':m.local_act,'effect':m.effect_kind,'npos':m.n_pos,'nneg':m.n_neg,**{k:str(d[k]) for k in ['v1_max_delta_mdl','current_bce','n_pos','n_neg','gated_cls','scored_cands','cand_setters'] if k in d}})
 sys.setprofile(prof)
 try:r=old(*a,**kw)
 finally:sys.setprofile(None)
 print(json.dumps(r[0]),flush=True)
 print('LATENTS',json.dumps(ag.latents.dump_readable()),flush=True)
 with open('/tmp/b37_after.pkl','wb') as f:pickle.dump(ag,f)
 with open('/tmp/b37_audits.json','w') as f:json.dump(audits,f)
 print('COST',json.dumps({'wall_s':time.perf_counter()-start,'cpu_s':time.process_time()-cpu,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
 raise SystemExit
c._tier_b_babyai=baby
c._run_tier_b_continual_stream('continual_full',seed)
