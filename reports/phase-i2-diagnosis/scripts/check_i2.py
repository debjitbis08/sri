import sys,os,pickle,json,time,resource
sys.path.insert(0,os.getcwd())
from pathlib import Path
start=time.perf_counter();cpu=time.process_time()
r={}
ag=pickle.load(open('/tmp/i2_c2_31_base.pkl','rb'))
r['c2']={'refuted_repairs':{str(k):sorted(v) for k,v in ag.latents._refuted_repairs.items()},'target_latents_remaining':sum(sp.scope_id==2 for sp in ag.latents.specs.values())}
ag=pickle.load(open('/tmp/b37_after.pkl','rb'));sc=ag.substrate.scope_detector.get_active_scope();m=ag.substrate.slots[63]
r['b5b']={'door_slot':63,'positive_witnesses':sum(w['y'] for w in m.witnesses),'total_witnesses':len(m.witnesses),'v1_audit_result':ag.concepts.audit_mode(m,sc,ag.substrate),'before':ag.latents.dump_readable()}
ag.latents.audit_aliased_mode(m,sc,ag.substrate,v1_max_delta_mdl=0,current_bce=.7,witness_attr_locals=ag.concepts.get_witness_attr_locals(sc.scope_id))
r['b5b']['after_forced_audit']=ag.latents.dump_readable()
ag=pickle.load(open('/tmp/i2_c3_35_base.pkl','rb'));sc=ag.substrate.scope_detector.scopes[3];sp=ag.latents.specs[2];attrs=ag.concepts.get_witness_attr_locals(3);rec=ag.latents._ep_trajectories[3][2][35]
r['c3']={'wrong_spec':str(sp),'witness_attrs':sorted(attrs),'mutable_attrs':ag.substrate.role_aligner.get_mutable_attrs(sc),'stored_gate_class':ag.latents._class_sig(sp.gated_target_sig,sc,ag.substrate,attrs),'episode3_failed_probe_class':ag.latents._class_sig(rec.target_sig,sc,ag.substrate,attrs),'probe_predicates':sorted(rec.active_preds_on_pair),'probe_contact':rec.contact_ok,'probe_latent_beliefs':str(rec.prev_slot_ref.latent_beliefs)}
p=Path('reports/phase-i2-diagnosis');(p/'mechanistic-checks.json').write_text(json.dumps(r,indent=2)+'\n');(p/'mechanistic-checks-runtime.json').write_text(json.dumps({'wall_s':time.perf_counter()-start,'cpu_s':time.process_time()-cpu,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'checkpoint loading and analytical queries; no training; import overhead excluded'},indent=2)+'\n')
