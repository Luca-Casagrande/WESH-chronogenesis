"""Sequential verification outside the primary fixed rate interval."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from .smc_zero_lambda import anneal,seed_for,Bridge
from .coupled_zero_lambda import Grid
from .zero_summary import jack

SCHEDULE={10:[.01,.04,.10,.21,.36,.52,.67,.81,.92,1.],
          30:[.0005,.0015,.004,.012,.030,.07,.14,.23,.34,.47,.59,.71,.82,.92,1.]}
REPS=8
N=768


def run(arg):
    rate,j,out=arg
    path=out/f'{rate}-{j}.json'
    seed=seed_for(f'WESH-Z0 anneal {rate} {j}')
    g=Grid()
    b=Bridge(g,rate*1.e-21).train()
    logl,rows=anneal(b,seed,SCHEDULE[rate],N)
    path.write_text(json.dumps(dict(rate=rate,repeat=j,N=N,seed=seed,logL=logl,stages=rows))+'\n')
    return rate,j,logl,min(row[1] for row in rows),rows[-1][2]


def report(out):
    for rate,sched in SCHEDULE.items():
        data=[json.loads((out/f'{rate}-{j}.json').read_text()) for j in range(REPS)]
        raw=[d['logL'] for d in data]
        print('kappa',rate*1.e-21,'N per group',N,'independent groups',len(raw))
        print('log of arithmetic mean, jackknife bias addition, log SE',jack(raw))
        print('group log estimates',raw)
        print('beta min_ESS mean_ESS mean_surviving_lineages mean_acceptance_before_next_level')
        for k,beta in enumerate(sched):
            stages=[d['stages'][k] for d in data]
            ess=[r[1] for r in stages]
            assert all(r[0]==beta for r in stages)
            print(beta,min(ess),np.mean(ess),np.mean([r[2] for r in stages]),
                  np.mean([r[3] for r in stages]) if k<len(sched)-1 else 'end')


def main():
    import sys
    out=Path(sys.argv[1])/'anneal'
    out.mkdir(exist_ok=True,parents=True)
    jobs=[(rate,j,out) for j in range(REPS) for rate in SCHEDULE]
    if '--report' not in sys.argv:
        with ProcessPoolExecutor(4) as pool:
            for runstat in pool.map(run,jobs):
                print(*runstat,flush=True)
    report(out)


if __name__=='__main__':
    main()
