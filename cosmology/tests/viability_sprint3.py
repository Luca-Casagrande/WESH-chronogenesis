"""Unweighted dynamic frequencies, with independent refined-grid controls.

All frequencies use the number started. Selection on survival applies only
to the H0 and age quantiles. The late diagnostic measures a net increase
of da/dtau between z=0.510 and now, not continuous acceleration throughout.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
from scipy.special import ndtri

from cosmology.coupled_zero_lambda import Grid, GYR

WB, WCB = .02223, .14208
CENTRAL = (0.,1.e-23,1.e-22,3.e-22,1.e-21,3.e-21,1.e-20,3.e-20,1.e-19)
REFINED = (1.e-21,1.e-20,1.e-19)
PIVOT = .510
NAMES = ('viable','acc','late','late_H')


def wilson(p, n, z=ndtri(.975)):
    g = z*z/n
    center = (p+.5*g)/(1.+g)
    half = z*np.sqrt((p*(1.-p)+.25*g)/n)/(1.+g)
    return max(0.,center-half),min(1.,center+half)


def experiment(task):
    kappa,refine,count = task
    grid = Grid(wb=WB,wcb=WCB,vac=0.,refine=refine)
    j = np.argmin(abs(grid.late+np.log1p(PIVOT)))
    assert abs(grid.late[j]+np.log1p(PIVOT)) < 1.e-12
    label = f'WESH-Z0/viability/{WB}/{WCB}/{kappa:.6e}/grid{refine}'
    seed = int.from_bytes(sha256(label.encode()).digest()[:8],'big')
    rng = np.random.default_rng(seed)
    hits = np.zeros(4,dtype=np.int64)
    vals = []
    for i in range(0,count,256):
        z = rng.standard_normal((min(count-i,256),grid.dim))
        p = grid.run(z,kappa)
        a = p.alive
        h,age,q,rate = p.h0[a],p.age[a]/GYR,p.q0[a],100./p.invE[a,j]
        if not np.isfinite([h,age,q,rate]).all() or np.any((h<=0)|(age<=0)|(rate<=0)):
            raise ArithmeticError('Invalid surviving path')
        acc = q<0.
        late = acc & (h>rate/(1.+PIVOT))
        hits += [len(h),acc.sum(),late.sum(),(late & (h>60.) & (h<80.)).sum()]
        vals.append(np.column_stack([h,age]))
    assert count>=hits[0]>=hits[1]>=hits[2]>=hits[3]
    if kappa==0.:
        np.testing.assert_array_equal(hits,[count,0,0,0])
    x = np.vstack(vals)
    quant = np.quantile(x,[.16,.5,.84],axis=0).T if len(x) else np.full((2,3),np.nan)
    return kappa,refine,count,seed,hits,quant


def main():
    print('WESH-Z0 prior Monte Carlo, omega_b',WB,'omega_cb',WCB,'vac=0')
    print('All rates per started history. acc: viable and q0<0. late: acc and H0>H(.510)/1.510.')
    print('late_H: late and 60<H0<80 (illustrative window, km/s/Mpc). No data likelihood.')
    print('Each event column is count probability Wilson95_lower Wilson95_upper.')
    print('Survivors only: q16 q50 q84 of H0 and age (Gyr).')
    print('kappa_s^-1 grid N seed',*NAMES,'H0_quantiles age_quantiles')
    jobs = [(k,1,16384) for k in CENTRAL]+[(k,2,8192) for k in REFINED]
    rows = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for k,r,n,seed,hits,q in pool.map(experiment,jobs):
            rows[k,r] = hits/n,n
            line = [f'{k:.3e}',str(r),str(n),str(seed)]
            for s in hits:
                line += [str(s),*(f'{a:.8f}' for a in (s/n,*wilson(s/n,n)))]
            print(*line,*(f'{a:.6f}' for a in q.ravel()),flush=True)
    print('Independent mesh check. Each column gives p2-p1 and Newcombe 95% score interval.')
    print('kappa_s^-1',*NAMES)
    for k in REFINED:
        a,n = rows[k,1]
        b,m = rows[k,2]
        line = []
        for x,y in zip(a,b):
            xl,xh = wilson(x,n)
            yl,yh = wilson(y,m)
            d = y-x
            lo = d-np.hypot(y-yl,xh-x)
            hi = d+np.hypot(yh-y,x-xl)
            line += [f'{v:.8f}' for v in (d,lo,hi)]
        print(f'{k:.3e}',*line)


def paired_survival(kappa=1.e-20,count=8192):
    """Follow up the largest independent-grid shift using shared noise.

    Each step has two kicks of equal Brownian variance. Identify them
    with increments over the two half intervals. The union of edges lets
    all meshes sample the same Brownian path, even next to BAO knots.
    Each mesh retains its exact iid standard-normal marginal.
    """
    grids = [Grid(wb=WB,wcb=WCB,vac=0.,refine=r) for r in (1,2,4)]
    edges = [np.sort(np.r_[g.n,.5*(g.n[1:]+g.n[:-1])]) for g in grids]
    union = np.unique(np.concatenate(edges))
    sd = np.sqrt(np.diff(union))
    indices = [np.searchsorted(union,e) for e in edges]
    label = f'WESH-Z0/paired-survival/{WB}/{WCB}/{kappa:.6e}'
    seed = int.from_bytes(sha256(label.encode()).digest()[:8],'big')
    rng = np.random.default_rng(seed)
    draws = []
    for i in range(0,count,128):
        b = min(count-i,128)
        tail = rng.standard_normal((b,3))
        dB = rng.standard_normal((b,len(sd)))*sd
        batch = []
        for g,e,idx in zip(grids,edges,indices):
            z = np.add.reduceat(dB,idx[:-1],axis=1)/np.sqrt(np.diff(e))
            batch.append(g.run(np.column_stack([tail,z]),kappa).alive)
        draws.append(np.column_stack(batch))
    survived = np.vstack(draws).astype(int)
    print('Follow-up of largest independent mesh difference. Paired survival, kappa, N, seed',
          kappa,count,seed)
    print('survivors at 1x, 2x, 4x',*survived.sum(0))
    for j in (0,1):
        diff = survived[:,j+1]-survived[:,j]
        print('refinement',2**j,'to',2**(j+1),'lost gained delta paired_SE',
              (diff<0).sum(),(diff>0).sum(),diff.mean(),diff.std(ddof=1)/np.sqrt(count))


if __name__=='__main__':
    main()
    paired_survival()
