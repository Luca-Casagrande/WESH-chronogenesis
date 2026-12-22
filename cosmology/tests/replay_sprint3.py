"""Reproduce the two stored paths and all main quadratures without a new scan."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.special import logsumexp,log_ndtr
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import solve_triangular
from cosmology.coupled_zero_lambda import Grid
from cosmology.zero_summary import jack,density_integral,RATES
from cosmology.zero_observations import Observations
from cosmology.smc_zero_lambda import rerun_best,anneal,seed_for,evaluate_point
from cosmology.zero_temper import SCHEDULE
from cosmology.zero_scan import design

ROOT=Path(__file__).resolve().parents[1]/'results/sprint3'


class CutNormal:
    """Unit-normal prior, unit observational noise, x0<0.7."""
    mode=np.zeros(2)
    k=1.e-21
    def draw(self,rng,count):
        y=rng.x[:,0]
        return (np.where(y<.7,-.5*(y-.8)**2,-np.inf),)


def test_absorbed_smc():
    exact=-.5*np.log(2)-.8**2/4+log_ndtr((.7-.4)*np.sqrt(2))
    for k,sched in SCHEDULE.items():
        logs=[anneal(CutNormal(),seed_for(f'analytic {k} {j}'),sched,N=1024)[0]
              for j in range(32)]
        raw,add,se=jack(logs)
        print('SMC schedule',k,'absorbed log mean, exact, SE, correction',raw,exact,se,add)
        assert abs(raw-exact)<5*se


def test_examples():
    for name in ['central_example','illustrative']:
        d=json.loads((ROOT/(name+'.json')).read_text())
        z=np.array(d['innovations'])
        best=rerun_best(d,z)
        g=Grid(d['wb'],d['wcb'])
        p=g.run(z,d['kappa'])
        obs=Observations(g.late,g.wb,g.wcb)
        r=p.residual(obs,direct=True)[0]
        # Independent check on the SN magnitude spline using both chi
        # and dchi/dn at every knot instead of the regularized cubic.
        chi=CubicHermiteSpline(g.late,p.chi[0],-np.exp(-g.late)*p.invE[0])
        from cosmology.sprint2_grid import inputs
        t=np.log1p(inputs()[1].z)
        v=obs.ob-5*np.log10(chi(-t)/t)
        alt=solve_triangular(obs.L,v,lower=True)
        change=.5*(r[18:]@r[18:]-alt@alt)
        print(name,'H0',best['H0'],'age',best['age_Gyr'],'q0',best['q0'],
              'logL',d['max_cond_logL'],'Hermite minus cubic logL',change)
        assert abs(change)<.25
        np.testing.assert_allclose(best['H0'],d['best']['H0'],rtol=1.e-8)


def test_tables():
    def read(name):
        with (ROOT/name).open() as f:
            return list(csv.DictReader(f))
    prior=read('prior.csv')
    rows=read('main.csv')
    assert len(prior)==len(rows)==len(RATES)*9
    table={}
    for v,p in zip(rows,prior):
        assert p['node']==v['node']
        assert float(v['ess'])>=200.
        logs=np.array([float(v[f'logL_batch{i}']) for i in range(16)])
        raw,add,se=jack(logs)
        np.testing.assert_allclose([raw,raw+add,se],
            [float(v[x]) for x in ('logL','logL_jack','se_jack')],rtol=0.,atol=2.e-10)
        table[v['node']]={k:float(v[k]) for k in ('logL','mean_h0','mean_age_Gyr','p_acc_data','p_late_data')}
        table[v['node']]['group_logL']=logs
        assert int(p['N'])>=int(p['survived'])>=int(p['accelerated'])>=int(p['late'])>=int(p['window'])
    allL=np.array([density_integral(table,r,3)[0] for r in RATES])
    np.testing.assert_allclose(allL,[float(v['logL_density_marg']) for v in read('rate.csv')],rtol=0.,atol=1.e-9)
    for x in [np.log(RATES),np.array(RATES),np.sqrt(RATES)]:
        print('integrated logZ',allL.max()+np.log(np.trapezoid(np.exp(allL-allL.max()),x)/(x[-1]-x[0])))


def replay_node():
    name,job=next(t for t in design('main') if t[0]=='0.600_11')
    old=json.loads((ROOT/'central_example.json').read_text())
    new,_=evaluate_point(job)
    print('Independent restart at',name,'logL, ESS, difference',new['logL'],new['ess'],new['logL']-old['logL'])
    # SVD subspaces / signs and BLAS may change individual draws.
    assert abs(new['logL']-old['logL'])<max(.04,6*new['se_jack'])


if __name__=='__main__':
    test_absorbed_smc()
    test_tables()
    test_examples()
    replay_node()
    print('PASS Sprint 3 replay')
