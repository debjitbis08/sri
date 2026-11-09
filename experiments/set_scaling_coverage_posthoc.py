"""Set operator scaling v1, post hoc: empty-answer singleton chain failures by tree level relative to the
grown-family training windows (levels above the window root never appear in a training input).
Run: PYTHONPATH=. .venv/bin/python experiments/set_scaling_coverage_posthoc.py"""
import sys, numpy as np, torch, collections, json
import experiments.set_scaling as S
def level(fx, p):
    q = (p - fx.start['people']) % fx.tree_n
    return int(np.floor(np.log2(q+1)))
out = {}
for fix, d, T in [('grown2',128,16000),('grown2',128,64000),('grown2',256,16000),('grown4',192,16000),('grown4',256,16000),('grown8',256,16000),('grown8',384,16000),('grown8',256,128000)]:
    fx = S.get_fixture(fix); agg = collections.Counter()
    for seed in (450,451,452,453):
        key = f'{fix}-bank-std-d{d}-T{T}-seed{seed}'
        m = S.Model('bank', d, seed, fx); m.load_state_dict(torch.load(f'runs/set-operators-scaling-v1/{key}.pt'))
        with torch.no_grad():
            M = m.ops()
            for k in (1,2,3,4):
                for t in fx.types[k]:
                    if 'likes' in t or S.DOM[t[0]] != 'people': continue
                    st, y = fx.oracle[t]
                    emp = np.flatnonzero(~y.any(1))
                    if not len(emp): continue
                    sc,_,_ = S.run_chain(m, M, fx, t, fx.onehot(st[emp]))
                    for i, row in zip(emp, sc):
                        lv = level(fx, st[i]); g = 'outside' if lv < fx.L-3 else 'window_root' if lv == fx.L-3 else 'below'
                        agg[g,'n']+=1; agg[g,'f']+=bool((row>0).any())
    r = {g: f"{agg[g,'f']}/{agg[g,'n']} = {agg[g,'f']/agg[g,'n']:.3f}" for g in ('outside','window_root','below') if agg[g,'n']}
    out[f'{fix} d{d} T{T}'] = r; print(fix, d, T, r, flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "reports/set-operators-scaling-v1-coverage.json", "w"), indent=1)
