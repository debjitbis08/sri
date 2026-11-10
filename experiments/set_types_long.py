"""Learned relation types, longer budget (contract: docs/set-types-long-v1.md).

Runs experiments/set_types.py unchanged except for the budget (20,000 updates), output names and cap.

  EV_WORKERS=5 .venv/bin/python -m experiments.set_types_long          (rerun to resume)
"""
import json
import time

from experiments import set_types as ST

ST.T = 20000
ST.NAME = 'set-types-long-v1'
ST.CONTRACT = ST.ROOT / 'docs/set-types-long-v1.md'
ST.RUNS, ST.REPORT = ST.ROOT / 'runs' / ST.NAME, ST.ROOT / 'reports' / ST.NAME
ST.CAP_SECONDS = 3 * 3600
ST.DEADLINE = time.time() + ST.CAP_SECONDS


def convergence(results):
    """Relative loss change over the last 20% of training (updates 16,000 -> 20,000) per fit."""
    out = {}
    for k, r in results.items():
        log = r.get('log')
        if log:
            by = {s: l for s, l, _ in log}
            a, b = by.get(16000), by.get(20000)
            out[k] = {'loss_16000': a, 'loss_20000': b, 'relative_change': (b - a) / a if a else None,
                      'converged': bool(a and abs(b - a) / a < .05)}
    return out


def main():
    ST.main()
    rep = ST.ROOT / 'reports' / f'{ST.NAME}-summary.json'
    import gzip
    results = json.load(gzip.open(str(ST.REPORT) + '.json.gz', 'rt'))['results']
    s = json.loads(rep.read_text())
    s['convergence'] = convergence(results)
    rep.write_text(json.dumps(s, indent=2, sort_keys=True) + '\n')
    rtp = ST.ROOT / 'reports' / f'{ST.NAME}-runtime.json'
    rt = json.loads(rtp.read_text())
    rt['command'] = '.venv/bin/python -m experiments.set_types_long'
    rt['extension_of'] = {'script': 'experiments/set_types.py', 'script_sha256': rt.pop('script_sha256')}
    rt['script_sha256'] = ST.nc.sha256(__file__)
    rtp.write_text(json.dumps(rt, indent=2, sort_keys=True, default=float) + '\n')
    c = s['convergence']
    print('converged fits:', sum(v['converged'] for v in c.values()), 'of', len(c))


if __name__ == '__main__':
    main()
