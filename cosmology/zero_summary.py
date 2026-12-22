"""Combine independent finite-mesh likelihoods, with all weights in log space."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, roots_legendre
from scipy.stats import multivariate_normal
from scipy.interpolate import PchipInterpolator
from . import cmb_prior as cp
from .zero_scan import densities,design,RATES
from .smc_zero_lambda import rerun_best
from .likelihood_joint import Joint
from .sprint2_grid import H0,H1,B0,B1,W0,W1

DENS=multivariate_normal(cp.MEAN[1:],cp.COV[1:,1:])
LOGVOL=np.log((B1-B0)*(W1-W0))
REF=Path(__file__).parent/'results/sprint2'


def read(root,which):
    rows={}
    for nm,(b,w,k,f,n,tag) in design(which):
        v=json.loads((root/which/(nm+'.json')).read_text())
        assert (v['wb'],v['wcb'],v['kappa'],v['refine'],v['N'])==(b,w,k,f,n)
        rows[nm]=v
    return rows


def table(rows,target):
    with target.open('w',newline='') as f:
        csvout=csv.writer(f,lineterminator='\n')
        keys=[k for k in next(iter(rows.values())) if k not in ('best','innovations','group_logL')]
        head=['H0','age_Gyr','q0','dN','rs_Mpc','rd_Mpc','theta100']
        csvout.writerow(['node',*keys,*['best_'+k for k in head],*['logL_batch'+str(k) for k in range(16)]])
        for name,d in rows.items():
            csvout.writerow([name,*[d[k] for k in keys],*[d['best'][k] for k in head],*d['group_logL']])


def weighted(order):
    # gh/phi removes the marginal density already in the CMB likelihood.
    for i,j,b,w,q in densities(order):
        assert B0<b<B1 and W0<w<W1
        yield i,j,b,w,np.log(q)-DENS.logpdf([b,w])-LOGVOL


def density_integral(rows,r,order):
    logs=[]; means=[]; groups=[]
    for i,j,b,w,logwt in weighted(order):
        d=rows[f'{r:.3f}_{i}{j}']
        logs.append(d['logL']+logwt)
        groups.append(np.array(d['group_logL'])+logwt)
        means.append([d[k] for k in ['mean_h0','mean_age_Gyr','p_acc_data','p_late_data']])
    norm=logsumexp(logs)
    blocks=logsumexp(groups,axis=0)
    np.testing.assert_allclose(logsumexp(blocks)-np.log(16),norm,rtol=0.,atol=2.e-10)
    wt=np.exp(logs-norm)
    return norm,blocks,wt@np.array(means)


def reference(order):
    u,v=roots_legendre(256)
    ll=Joint('LCDM')
    result=[]
    for _,_,b,w,logwt in weighted(order):
        x=np.column_stack([H0+(H1-H0)*(u+1)/2,np.full(len(u),b),np.full(len(u),w)])
        result.append(logwt+logsumexp(ll(x)+np.log(v/2.)))
    return logsumexp(result)


def jack(logs):
    logs=np.asarray(logs)
    m=max(logs)
    p=np.exp(logs-m)
    t=np.log(p.mean())
    b=len(p)
    loo=np.log((p.sum()-p)/(b-1))
    return m+t,(b-1)*(t-loo.mean()),np.std(loo)*np.sqrt(b-1)


def combine(source,out):
    out.mkdir(exist_ok=True,parents=True)
    ref={m:json.loads((REF/(m+'.json')).read_text()) for m in ['LCDM','WESH-Z','w0waCDM']}
    print('Reference logZ values', {m:v['logz'] for m,v in ref.items()})
    for k in (3,5,9):
        print('LCDM density control order',k,'logZ',reference(k))
    allsets={}
    for which in ['main','order','mesh','stress']:
        rows=read(source,which)
        allsets[which]=rows
        table(rows,out/(which+'.csv'))
        low=min(r['ess'] for r in rows.values())
        print(which,'points',len(rows),'N',sum(r['N'] for r in rows.values()),
              'min ESS',low,'max Jensen addition',max(r['jensen_jk'] for r in rows.values()),
              'max weight',max(r['max_weight'] for r in rows.values()))
        for nm,d in rows.items():
            if d['ess']<200.:
                print('FLAG ESS below 200',which,nm,d['ess'])
        if which in ('stress','mesh'):
            for nm,d in rows.items():
                print(which,nm,d['logL'],d['se_jack'],d['ess'])
    main=allsets['main']
    print('Order test at 6e-22, log density-integrated likelihood and jackknife diagnostic')
    for rows,order in [(main,3),(allsets['order'],5)]:
        print(order,jack(density_integral(rows,.6,order)[1]))
    print('Mesh check at central densities, fine minus coarse logL, combined se')
    for name,r in allsets['mesh'].items():
        print(name,r['logL']-main[name]['logL'],np.hypot(r['se_jack'],main[name]['se_jack']))
    print('Main order 3. kappa/1e-21 logL_marg Jensen_add SE H0 age_Gyr P_acc P_late')
    b=[];means=[]
    for rate in RATES:
        norm,blocks,val=density_integral(main,rate,3)
        b.append(blocks)
        means.append(val)
        print(rate,*[float(x) for x in (*jack(blocks),*val)])
    with (out/'rate.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['kappa','logL_density_marg','Jensen_add','se','H0','age_Gyr','P_acc','P_late'])
        for rate,g,v in zip(RATES,b,means):
            writer.writerow([rate*1.e-21,*jack(g),*v])
    rates=np.array(RATES)
    b=np.array(b)
    for name,x in [('log_rate',np.log(rates)),('rate',rates),('sqrt_rate',np.sqrt(rates))]:
        a=np.diff(x)/(x[-1]-x[0])
        weights=(np.r_[0.,a]+np.r_[a,0.])*.5
        blocks=logsumexp(b+np.log(weights[:,None]),axis=0)
        z,bias,se=jack(blocks)
        norm=logsumexp(b,axis=1)-np.log(16)
        p=np.exp(np.log(weights)+norm-z)
        alternate=np.log(PchipInterpolator(x,np.exp(norm-z)).integrate(x[0],x[-1])/(x[-1]-x[0]))
        print(name,'logZ',z,'Jensen add',bias,'MC SE',se,'PCHIP change',alternate,
              'logB vs LCDM',z-ref['LCDM']['logz'],'vs WESH-Z',z-ref['WESH-Z']['logz'],
              'posterior means H0 age P_acc P_late',p@means)
    # This winner is chosen by conditional likelihood only, after integration.
    name=max(main,key=lambda k: main[k]['max_cond_logL'])
    d=main[name]
    best=rerun_best(d,np.array(d['innovations']))
    print('Diagnostic best of all main draws',name,d['max_cond_logL'],best)
    (out/'illustrative.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    # At the grid maximum of the marginalized curve keep a second
    # illustration at the central physical densities, chosen by log L.
    peak=RATES[np.argmax(logsumexp(b,axis=1))]
    chosen=main[f'{peak:.3f}_11']
    out.joinpath('central_example.json').write_text(json.dumps(chosen,indent=2,allow_nan=False)+'\n')
    print('Central-node example, maximum conditional logL',peak,chosen['max_cond_logL'],chosen['best'])
    for key,v in [('overall',d),('central',chosen)]:
        from .coupled_zero_lambda import Grid,H100,GYR
        g=Grid(v['wb'],v['wcb'])
        p=g.run(np.array(v['innovations']),v['kappa'],all_knots=True)
        a=p.raw[0]
        X,Y=a[:,9]/a[:,4],a[:,10]
        q=-(1.+g.ell+2.*X-Y)/(1.+Y)
        np.savetxt(out/(key+'_history.csv'),np.c_[g.n,100*g.G*np.sqrt(1.+Y),
            a[:,0]/g.G/H100/GYR,X,Y,q],delimiter=',',fmt='%.12g',
            header='log_a,H_km_s_Mpc,age_Gyr,X,Y,q',comments='')
    print('Main nominal ESS gate',min(r['ess'] for r in main.values())>=200.)


if __name__=='__main__':
    import sys
    combine(Path(sys.argv[1]),Path(sys.argv[2]))
