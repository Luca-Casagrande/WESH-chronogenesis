"""Common late response priors and a second integral over geometry at fixed sigma."""
import json
from pathlib import Path
import numpy as np
from scipy.special import roots_hermitenorm,logsumexp
from .history import Material,solve
from .mcmc_fit import priors,peak
from .likelihood_joint import Joint, MODELS, LIMITS


def fixed(task):
    """No chain weights enter this independent product Gauss-Hermite integration.

    Translate and scale the rule at each amplitude using a local quadratic
    approximation. Integrate the actual likelihood with its Jacobian and
    box cuts, without invoking the Laplace approximation for the integral.
    """
    model,amp,grid=task
    ll=Joint(model,grid)
    lo,hi,c,sd=priors('LCDM')
    def target(x):
        return ll(np.column_stack([x,np.full(len(x),amp)])) if model in LIMITS else ll(x)
    best,opt=peak(target,'LCDM',[c])
    d=np.diag(sd*.015)
    r=np.r_[d,-d]
    v=target((opt+r[:,None,:]+r[None,:,:]).reshape(-1,3)).reshape(6,6)
    H=-(v[:3,:3]-v[:3,3:]-v[3:,:3]+v[3:,3:])/4/np.outer(d.diagonal(),d.diagonal())
    l=np.linalg.cholesky(np.linalg.inv(H))
    vals=[]
    for n in (10,16):
        t,w=roots_hermitenorm(n)
        def tensor(x):
            return np.array(np.meshgrid(x,x,x)).reshape(3,-1).T
        nodes=tensor(t)
        x=opt+nodes@l.T
        ok=((x>lo)&(x<hi)).all(axis=1)
        logw=tensor(np.log(w)+.5*t*t).sum(1)+np.log(l.diagonal()/(hi-lo)).sum()
        z=np.concatenate([target(a) for a in np.array_split(x[ok],10) if len(a)])
        vals.append(logsumexp(z+logw[ok]))
    return model,amp,best,*vals


def resample(task):
    """Refit on common support. No tail reweighting from a broader box."""
    from hashlib import sha256
    from .sampling import sample
    m,grid,top,with_bbn=task
    lo,hi,c,sd=priors(m)
    if m in LIMITS:
        hi[3]=top
        c[3]=.25*top
        sd[3]=.2*top
    ll=Joint(m,grid)
    seed=int.from_bytes(sha256(('sensitivity '+m+str(with_bbn)).encode()).digest()[:8],'big')
    fit=sample(lambda p:ll(p,include_bbn=with_bbn),lo,hi,m,start=c,scales=sd,
               seed=seed,power=12,reps=8,steps=2048)
    assert fit['converged']
    val=fit['logz']
    if m in LIMITS:
        w=fit['weights']
        a=fit['points'][:,3]/top
        z=val+np.log([1.,2*w[a<.5].sum(),2*w@a])
    else:
        z=np.full(3,val)
    return m,with_bbn,z,fit['logz_se'],fit['ess'],max(*fit['rhat'],fit['rhat_loglike'])


def compare(grid,out):
    from concurrent.futures import ProcessPoolExecutor
    info={m:json.loads((out/(m+'.json')).read_text()) for m in MODELS}
    base=info['LCDM']['logz']
    bg=Material(.676,.1415)
    gain={}
    for m in LIMITS:
        j=int(m!='EPL-M1')
        gain[m]=np.sqrt(solve(bg,m,np.array([-np.log1p(.934)])).covariance[0,j,j])
    cap=min(gain[m]*LIMITS[m][0] for m in gain)
    print('Reference h=.676 wcb=.1415. Common rms fractional H^2 cap at z=.934',cap)
    tops={m:min(cap/gain[m],LIMITS[m][0]) for m in gain}
    for m in tops:
        print(m,'gain',gain[m],'matched sigma cap',tops[m])
    print('model with_BBN, logB vs LCDM (matched, half matched, flat in matched variance), SE logZ, ESS, max Rhat')
    todo=[(m,grid,tops.get(m),bbn) for bbn in (True,False) for m in ['LCDM',*gain]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for m,bbn,z,se,ess,rhat in pool.map(resample,todo):
            if m=='LCDM':
                zero=z
                print('LCDM reference logZ',z[0])
            print(m,bbn,z-zero,se,ess,rhat,flush=True)
    print('model, sigma, fixed-sigma maximum logL, logB(10), logB(16) vs LCDM')
    tasks=[('LCDM',0.,grid)]
    for m in LIMITS:
        vals=[.5*cap/gain[m],cap/gain[m]]
        if m=='WESH-Z':
            vals+=[.00012,.0005,.001,.0015,.002,.0025,.003,.0035,.004]
        tasks.extend((m,min(s,LIMITS[m][0]),grid) for s in sorted(vals))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for m,s,mx,q,r in pool.map(fixed,tasks):
            print(m,s,mx,q-base,r-base,flush=True)
            assert abs(q-r)<.02
            if m=='LCDM':
                assert abs(r-base)<.002


if __name__=='__main__':
    import sys
    compare(sys.argv[1],Path(sys.argv[2]))
