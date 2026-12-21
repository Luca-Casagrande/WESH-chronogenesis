"""Joint posterior and evidence runs. Use python -B -m cosmology.mcmc_fit --help."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from . import sampling
from .likelihood_joint import Joint, MODELS
from .sprint2_grid import H0,H1,B0,B1,W0,W1,LIMITS
from .cmb_prior import OMEGA_NU
from .history import ZPATH,Material


def priors(model):
    lo,hi=[H0,B0,W0],[H1,B1,W1]
    center=[.678,.0223,.142]
    scale=[.012,.00018,.0015]
    if model=='w0waCDM':
        lo+=[-1.6,-2.5]
        hi+=[-.3,1.3]
        center+=[-.85,-.6]
        scale+=[.095,.4]
    if model in LIMITS:
        cap=LIMITS[model][0]
        lo.append(0.)
        hi.append(cap)
        center.append(.08*cap)
        scale.append(.18*cap)
    return list(map(np.array,(lo,hi,center,scale)))


def peak(func,model,starts):
    lo,hi,_,_=priors(model)
    best=(-np.inf,None)
    def cost(u):
        p=lo+(hi-lo)*u
        if model=='w0waCDM' and p[3]+p[4]>=-.5:
            return 1.e5+1.e5*(p[3]+p[4]+.5)
        return -func(p[None,:])[0]

    for p in starts:
        x=(p-lo)/(hi-lo)
        r=minimize(cost,x,method='Nelder-Mead',bounds=[(0.,1.)]*len(x),
                   options={'xatol':3e-7,'fatol':5e-9,'maxiter':1600})
        if not r.success:
            raise ArithmeticError(r.message)
        if -r.fun>best[0]:
            best=(-r.fun,lo+(hi-lo)*r.x)
    return best


def quantile(x,w):
    idx=np.argsort(x)
    return np.interp([.025,.16,.50,.84,.95,.975],np.cumsum(w[idx])-.5*w[idx],x[idx])


def summary(x,w):
    avg=w@x
    return dict(mean=avg,sd=np.sqrt(w@(x-avg)**2),quantiles=quantile(x,w).tolist())


def fit(task):
    model,grid,out=task
    ll=Joint(model,grid)
    low,high,center,scale=priors(model)
    seed=int.from_bytes(sha256(('WESH Joint / '+model).encode()).digest()[:8],'big')
    result=sampling.sample(ll,low,high,model,start=center,scales=scale,seed=seed,
                           steps=4096,burn=1024,power=13,reps=8)
    np.savez_compressed(Path(out)/(model+'.npz'),**result)
    w=result['weights']
    x=result['points']
    best=x[np.argmax(result['loglike'])]
    starts=[best,center]
    if model in LIMITS:
        starts.append(np.array([.679,.0223,.142,0.]))
    lp,opt=peak(ll,model,starts)
    # No stochastic model can fit worse than its zero-amplitude submodel.
    if model in LIMITS:
        base,arg=peak(Joint('LCDM'),'LCDM',[center[:3]])
        if base>lp:
            lp,opt=base,np.r_[arg,0.]
    keys=['h','wb','wcb']+(['sigma'] if model in LIMITS else ['w0','wa'] if model=='w0waCDM' else [])
    rec=dict(model=model,columns=keys,lower=low.tolist(),upper=high.tolist(),optimum=opt.tolist(),
             logmax=float(lp),quantile_levels=[.025,.16,.50,.84,.95,.975],seed=seed,
             posterior={k:summary(v,w) for k,v in zip(keys,x.T)})
    rec['posterior']['Omega_m']=summary((x[:,2]+OMEGA_NU)/x[:,0]**2,w)
    if model in LIMITS:
        a=x[:,3]
        cap=high[3]
        rec['amplitude_prior_logZ']={}
        for name,factor in [('half_range',2.*(a<cap/2)),('flat_variance',2*a/cap)]:
            rec['amplitude_prior_logZ'][name]=float(result['logz']+np.log(w@factor))
        if model=='WESH-Z':
            rec['prob_sigma_ge_0.002']=float(w@(a>=.002))
    for k in ['logz','logz_se','logz_reps','ess','rhat','rhat_loglike','acceptance',
              'bulk_ess','converged','evaluations','pilot_ess','prior_fraction']:
        rec[k]=np.asarray(result[k]).tolist()
    rec['chain_shape']=list(result['chains'].shape)
    (Path(out)/(model+'.json')).write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(model,'converged',result['converged'],'Rhat',result['rhat'],result['rhat_loglike'],
          'logZ',rec['logz'],'SE',rec['logz_se'],'ESS',rec['ess'],'peak',lp,opt,flush=True)
    return rec


def compare(out):
    rows=[json.loads((Path(out)/(m+'.json')).read_text()) for m in MODELS]
    print('model  k  logLmax  delta_chi2_eff  delta_AIC  logZ  logB_LCDM  SE_logZ   max_Rhat')
    for r in rows:
        k=len(r['columns'])
        delta=-2*(r['logmax']-rows[0]['logmax'])
        print(r['model'],k,*(f'{v:.7g}' for v in [r['logmax'],delta,delta+2*(k-3),r['logz'],
                 r['logz']-rows[0]['logz'],r['logz_se'],max(r['rhat']+[r['rhat_loglike']])]))
    if not all(r['converged'] for r in rows):
        raise ArithmeticError('Unconverged chains')


def main():
    from concurrent.futures import ProcessPoolExecutor
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid')
    parser.add_argument('out')
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    Path(args.out).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(fit,[(m,args.grid,args.out) for m in args.models]))
    if all((Path(args.out)/(m+'.json')).is_file() for m in MODELS):
        compare(args.out)


if __name__=='__main__':
    main()
