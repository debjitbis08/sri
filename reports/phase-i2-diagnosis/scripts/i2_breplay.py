import os,sys,time,json,pickle,resource
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';sys.path.insert(0,os.getcwd())
import torch
torch.set_num_threads(1)
from experiments.phase_i1_contract import _tier_b_babyai
ag=pickle.load(open('/tmp/b37_before.pkl','rb'))
old=ag.concepts.audit_mode
def audit(mode,*a,**kw):
 sp,d,b=old(mode,*a,**kw)
 if mode.effect_kind=='disc_overwrite' and mode.target_role not in ('focal','held') and mode.n_pos>=2 and mode.n_neg>=3 and d<1: b=max(b,.351)
 return sp,d,b
ag.concepts.audit_mode=audit
t=time.perf_counter();c=time.process_time()
r,_=_tier_b_babyai(ag,37,level_name='MiniGrid-DoorKey-5x5-v0',mode='structural',hidden_lock=True,seed_offset=200)
print(json.dumps(r));print(json.dumps(ag.latents.dump_readable()));print('COST',json.dumps({'wall_s':time.perf_counter()-t,'cpu_s':time.process_time()-c,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
