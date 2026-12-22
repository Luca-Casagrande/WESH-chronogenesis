"""Prior experiment on exactly the physical nodes of the joint analysis."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .coupled_zero_lambda import Grid,GYR
from .smc_zero_lambda import seed_for
from .zero_scan import design


def one(item):
    key,(b,w,k,refine,_,_)=item
    grid=Grid(b,w,refine=refine)
    n=16384 if key.endswith('_11') else 2048
    seed=seed_for('unweighted/'+key)
    rng=np.random.default_rng(seed)
    j=abs(grid.late+np.log1p(.510)).argmin()
    counts=np.zeros(4,dtype=np.int64)
    stats=[]
    for i in range(0,n,256):
        p=grid.run(rng.normal(size=(256,grid.dim)),k)
        acc=p.alive&(p.q0<0)
        late=acc&(p.h0>100./(1.51*p.invE[:,j]))
        window=late&(p.h0>60)&(p.h0<80)
        counts+=[sum(p.alive),sum(acc),sum(late),sum(window)]
        stats.append(np.c_[p.h0[p.alive],p.age[p.alive]/GYR])
    assert n>=counts[0]>=counts[1]>=counts[2]>=counts[3]
    med=np.median(np.vstack(stats),axis=0)
    return [key,b,w,k,seed,n,*counts,*list(counts/n),*med]


def main(out):
    import csv
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    with (out/'prior.csv').open('w',newline='') as f,ProcessPoolExecutor(max_workers=2) as pool:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('node wb wcb kappa seed N survived accelerated late window f_viable f_acc f_late f_window H0med ageGyr_med'.split())
        for row in pool.map(one,design('main')):
            w.writerow(row)
            if row[0].endswith('_11'):
                print(*row,flush=True)
    print('PASS prior frequencies on every main node')


if __name__=='__main__':
    import sys
    main(sys.argv[1])
