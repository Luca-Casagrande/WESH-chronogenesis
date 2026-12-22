"""Fixed design. Rates in units 10^(-21)/s. Run from repository root."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.special import roots_hermitenorm
from . import cmb_prior as cp
from .smc_zero_lambda import evaluate_point,rerun_best
from .coupled_zero_lambda import Grid
from .zero_observations import Observations

RATES=[.01,.03,.10,.20,.30,.45,.60,.80,1.,1.30,1.70,2.20,3.]


def densities(order):
    x,w=roots_hermitenorm(order)
    L=np.linalg.cholesky(cp.COV[1:,1:])
    for i,j in product(range(order),repeat=2):
        wb,wcb=cp.MEAN[1:]+L@np.array([x[i],x[j]])
        yield i,j,wb,wcb,w[i]*w[j]/(2.*np.pi)


def design(which):
    if which=='main':
        # Central density first. Other nodes integrate the two physical
        # densities with the normalized CMB marginal as quadrature weight.
        for i,j,wb,wcb,_ in sorted(densities(3),key=lambda p:-p[-1]):
            for rate in RATES:
                n=768 if rate<=.8 else (1280 if rate<=1.3 else (2048 if rate<=2.2 else 4096))
                if i==j==1:
                    n*=2
                yield f'{rate:.3f}_{i}{j}',(wb,wcb,rate*1.e-21,1,n,'base')
    elif which=='mesh':
        for rate in [.30,.60,1.,1.70]:
            yield f'{rate:.3f}_11',(*cp.MEAN[1:],rate*1.e-21,2,2048,'mesh')
    elif which=='order':
        for i,j,wb,wcb,_ in densities(5):
            yield f'0.600_{i}{j}',(wb,wcb,.6e-21,1,768,'order')
    elif which=='stress':
        for rate in [10.,30.]:
            yield f'{rate:.3f}_11',(*cp.MEAN[1:],rate*1.e-21,1,24576,'stress')
    else:
        raise ValueError(which)


def work(task):
    name,job,out=task
    row,best=evaluate_point(job)
    row['best']=rerun_best(row,best)
    row['innovations']=best.tolist()
    (out/(name+'.json')).write_text(json.dumps(row,allow_nan=False)+'\n')
    return name,row


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('design',choices=['main','mesh','order','stress'])
    parser.add_argument('root',type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    out=args.root/args.design
    out.mkdir(exist_ok=True,parents=True)
    g=Grid()
    Observations(g.late,g.wb,g.wcb)
    g.run(np.zeros(g.dim),0.)
    jobs=[(nm,task,out) for nm,task in design(args.design)]
    print(args.design,'nodes',len(jobs),'rate_1e-21_densityID N logL ESS JK_SE max_conditional logL')
    with ProcessPoolExecutor(args.jobs) as pool:
        for name,r in pool.map(work,jobs):
            print(name,r['N'],*(f"{r[k]:.7g}" for k in ('logL','ess','se_jack','max_cond_logL')),flush=True)


if __name__=='__main__':
    main()
