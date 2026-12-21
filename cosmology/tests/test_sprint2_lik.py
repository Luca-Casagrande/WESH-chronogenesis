"""Run from the root with python -B -m cosmology.tests.test_sprint2_lik GRID OUTPUT."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.linalg import cholesky,solve_triangular
from scipy.special import roots_legendre, ndtr, logsumexp
from scipy.optimize import minimize_scalar
from cosmology import bbn,history,state_space
from cosmology.activity import Activity
from cosmology.likelihood_joint import (Joint,MODELS,_observations,direct_joint,
                                         geometry,quadratic)
from cosmology.mcmc_fit import peak,priors
from cosmology.sprint2_grid import inputs,LIMITS,MB_SD
from cosmology.sampling import _diagnostics


def test_transfer():
    bg=history.Material(.676,.1415)
    epochs=np.array([bg.radiation_epoch(),-10.,-7.,-4.,-1.,-.01,0.])
    for m,law in [('WESH-Z',Activity.ZENO),('WESH-C',Activity.CONSTANT)]:
        a=history.solve(bg,m,epochs).joint()
        b=state_space.solve(bg,law,epochs,16).joint()
        err=np.linalg.norm(a-b)/np.linalg.norm(b)
        print(m,'transfer relative error vs Sprint 0',err)
        assert err<1.e-10
    assert len(inputs()[1].z)==1590


def test_bbn():
    # Adaptive integration in the original N variable including its prior mass.
    for mu,sd,s0 in [(.02,.005,.01),(-.32,.19,.4),(.05,1.,1.4),(.1,2.4,4.)]:
        b=.02228
        def g(n):
            return np.exp(bbn._abundance_log(b,n)-.5*((n-3-mu)/sd)**2)/(
                 np.sqrt(2*np.pi)*sd*ndtr(3/s0))
        exact=np.log(quad(g,0.,12.,epsabs=1.e-10,epsrel=1.e-11,
                     points=[2.6,2.95,3.+mu,3.15,3.6])[0])
        delta=bbn.loglike(b,mu,sd,s0)-exact
        print('BBN sd, prior sd, log difference',sd,s0,delta)
        assert abs(delta)<1.e-8


def test_zero():
    pt=[.682,.02235,.14]
    ref=Joint('LCDM')(pt)[0]
    np.testing.assert_allclose(ref,Joint('w0waCDM')(pt+[-1.,0.])[0],rtol=0,atol=1.e-10)
    for m in LIMITS:
        v=Joint(m)(pt+[0.],direct=True)[0]
        print('zero',m,'difference from LCDM',v-ref)
        assert abs(v-ref)<1.e-7


def test_standard():
    obs,noise=_observations()
    for which,reference in [('DC',-8.),('DS',-4.9)]:
        def calc(p):
            pred,ls=geometry().predict(p)
            n=16 if 'C' in which else 13
            return quadratic(obs[:n]-pred[:,:n],noise[:n,:n])[0]+(ls if 'S' in which else 0)
        for mod in MODELS[:2]:
            starts=[priors(mod)[2]]
            if mod!='LCDM':
                starts.append(np.array([.63,.02223,.142,-.42,-1.7]))
            ll,pt=peak(calc,mod,starts)
            if mod=='LCDM':
                zero=ll
            print(which,mod,'logL, peak, delta chi2',ll,pt,-2*(ll-zero))
        print('DESI Table comparison',which,reference)
        assert abs(-2*(ll-zero)-reference)<.2
    s=inputs()[1]
    L=cholesky(s.cov,lower=True)
    o=solve_triangular(L,np.ones(len(L)),lower=True)
    u,v=roots_legendre(64)
    def sn_test(x):
        chi=(s.z[:,None]/2/np.sqrt(1+x*((1+(u+1)*s.z[:,None]/2)**3-1)))@v
        y=solve_triangular(L,s.mag-5*np.log10(chi*(1+s.zhel)),lower=True)
        return y@y-(o@y)**2/(o@o)
    r=minimize_scalar(sn_test,bounds=(.2,.5),method='bounded')
    sd=np.sqrt(2.e-6/(sn_test(r.x-.001)+sn_test(r.x+.001)-2*r.fun))
    print('SN only flat offset Om optimum and curvature sd',r.x,sd)
    assert abs(r.x-.334)<.005 and abs(sd-.018)<.002


def check_run(task):
    m,grid,out=task
    ll=Joint(m,grid)
    rec=json.loads((out/(m+'.json')).read_text())
    with np.load(out/(m+'.npz')) as file:
        w,x,chains,lp=(file[k] for k in ('weights','points','chains','chain_loglike'))
        rhat,ess=_diagnostics(np.concatenate([chains,lp[:,:,None]],axis=-1))
        assert np.all(rhat<1.01) and np.all(ess>400)
        assert abs(w.sum()-1.)<1.e-10
        np.testing.assert_allclose(ll(chains[0,::137]),lp[0,::137],rtol=0,atol=1.e-7)
        diff=(chains.mean(axis=(0,1))-w@x)/np.sqrt(w@(x-w@x)**2)
        assert abs(diff).max()<.12
    opt=np.array(rec['optimum'])
    check=direct_joint(opt,m)-rec['logmax']
    assert abs(check)<1.e-5,(m,check)
    msg=[m,'max Rhat %.7g min ESS %.7g max standardized difference of MH vs IS means %.7g'%(
         max(rhat),min(ess),abs(diff).max()),'peak dense minus interpolated logL %.9g'%check]
    if m in LIMITS:
        q=w@x
        exact=direct_joint(q,m)
        schur=ll(q,direct=True)[0]
        cross=direct_joint(q,m,check_cross=True)
        msg.append('posterior mean point dense logL %.12g minus Schur %.9g cross deletion effect %.8g'%(
                   exact,exact-schur,cross-exact))
        assert abs(exact-schur)<2.e-5 and abs(cross-exact)>1.e-7
        idx=np.searchsorted(np.cumsum(w),(np.arange(48)+.5)/48)
        sel=x[idx]
        exact,M,V,*_=ll(sel,direct=True,history=True)
        interp,A,B,*_=ll(sel,history=True)
        e=exact-interp
        msg.append('48 points direct minus interpolated logL max %.8g median abs %.8g log mean exp %.8g'%(
                   abs(e).max(),np.median(abs(e)),logsumexp(e)-np.log(len(e))))
        msg.append('max abs path error mean %.8g sd %.8g'%(abs(A-M).max(),abs(np.sqrt(B)-np.sqrt(V)).max()))
        assert abs(e).max()<.02 and abs(A-M).max()<.0003
    return '\n'.join(msg)


def save_covariance(out,model,s):
    """Reproducible complete benchmark in order SN, BAO, 100theta, wb, wcb, DeltaN."""
    from scipy.linalg import block_diag
    from cosmology.sprint2_grid import MB
    from cosmology.cmb_prior import C100
    h,b,w=.676,.02227,.1415
    d,sn=inputs()
    k,chi=history.project(history.Material(h,w),model,d,sn,[b],path=[],order=48,density=24)
    pred,_=geometry().predict(np.array([[h,b,w,s]]))
    n=len(chi)
    v=np.r_[np.ones(n),pred[0,:14],1.]
    signal=np.zeros((n+17,n+17))
    i=np.r_[np.arange(n+14),n+16]
    signal[np.ix_(i,i)]=k*s*s*v[:,None]*v
    obs,noise=_observations()
    total=block_diag(sn.cov+MB_SD**2,noise,np.zeros((1,1)))+signal
    L=cholesky(total,lower=True)
    residual=np.r_[sn.mag-MB-25.-5*np.log10((1+sn.zhel)*chi*C100/h),obs-pred[0]]
    np.savez_compressed(out/(model+'_covariance.npz'),p=[h,b,w,s],residual=residual,
                        upper=total[np.triu_indices(len(total))],dimension=len(total))
    assert np.linalg.norm(signal[:n,n:n+13])>0.
    # The last row is a latent variable. Its conditional variance is
    # the square of the final diagonal element of the full Cholesky.
    r=solve_triangular(L[:-1,:-1],residual,lower=True)
    lo=-.5*(r@r+len(r)*np.log(2*np.pi))-np.log(L.diagonal()[:-1]).sum()
    lp=lo+bbn.loglike(b,L[-1,:-1]@r,L[-1,-1],np.sqrt(total[-1,-1]))
    ref=Joint(model)([h,b,w,s],direct=True)[0]
    print('full matrix logL',lp,'difference vs direct Schur',lp-ref)
    assert abs(lp-ref)<2.e-5
    print(model,'benchmark full matrix SPD',len(total),'BAO-SN cross Frobenius',
          np.linalg.norm(signal[:n,n:n+13]),'BBN sd',np.sqrt(total[-1,-1]))


def main(grid,out):
    from concurrent.futures import ProcessPoolExecutor
    test_transfer()
    test_bbn()
    test_zero()
    test_standard()
    for model, (cap,_) in LIMITS.items():
        save_covariance(out,model,cap/2)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for report in pool.map(check_run,[(m,grid,out) for m in MODELS]):
            print(report)
    print('PASS Sprint 2 numerical checks')


if __name__=='__main__':
    import sys
    main(sys.argv[1],Path(sys.argv[2]))
