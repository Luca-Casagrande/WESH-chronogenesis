"""Local calibration of covariance shape on unbinned SN + BAO + acoustic data.

A separate experiment from the five-model inference. Fix the two transfer
shapes, project the tangent of the mean, and integrate the amplitude.
This compares shapes without applying a Gaussian approximation to abundances.
The simulated tail area is not a p-value for the nonlinear joint Bayes factor.
"""
import numpy as np
from scipy.linalg import block_diag, cholesky, solve_triangular, qr
from scipy.special import roots_legendre,logsumexp
from .history import Material, project, solve
from .likelihood_joint import _observations, geometry, components, f, cp
from .sprint2_grid import inputs,MB,MB_SD,LIMITS

P=np.array([.676,.02227,.1415,-1.,0.])
NA=48


def mean(p):
    d,s=inputs()
    a0,w=roots_legendre(64)
    a=1./(1.+s.z[:,None]*(1+a0)/2)
    chi=s.z/2*((a*a/np.sqrt(f(a,cp.rad(a),components(p[None,:]))))@w)
    return np.r_[MB+25.+5*np.log10(chi*(1+s.zhel)*cp.C100),geometry().predict(p[None,:])[0][0]]


def prepare():
    d,s=inputs()
    obs,noise=_observations()
    fixed=mean(P)
    L=cholesky(block_diag(s.cov+MB_SD**2,noise),lower=True)
    derivatives=np.array([mean(P+v)-mean(P-v) for v in np.diag([1.e-5,1.e-7,1.e-6,1.e-5,1.e-5])]).T
    D=solve_triangular(L,derivatives,lower=True)
    Q=qr(D,mode='full')[0]
    assert np.linalg.norm(Q[:,5:].T@D)<1.e-11
    white=solve_triangular(L.T,Q,lower=False).T
    r=white@(np.r_[s.mag,obs]-fixed)
    bg=Material(P[0],P[2])
    gain={}
    cov={}
    for m in ['WESH-Z','WESH-C']:
        k,_=project(bg,m,d,s,[P[1]],path=[],order=48,density=24)
        v=np.r_[np.ones(len(s.z)),fixed[len(s.z):-2]]
        J=white[:,:-2]*v
        b=J@k[:-1,:-1]@J.T
        cov[m]=.5*(b+b.T)
        gain[m]=np.sqrt(solve(bg,m,np.array([-np.log1p(.934)])).covariance[0,1,1])
    return r,cov,gain


def score(x,e,cap,n=NA):
    t,w=roots_legendre(n)
    v=(cap*(1+t[:,None])/2)**2*e
    return logsumexp(.5*(x*x)@(v/(1+v)).T-.5*np.log1p(v).sum(1)+np.log(w*.5),axis=-1)


def tail(t,x):
    n=len(t)
    p=(1.+np.count_nonzero(t>=x))/(1.+n)
    return [float(x),float(p),float(np.sqrt(p*(1.-p)/n))]


def run(reps=16384):
    r,C,gain=prepare()
    z,c='WESH-Z','WESH-C'
    cap_c=LIMITS[c][0]
    cap_z=cap_c*gain[c]/gain[z]
    print('Local tangent, Gaussian probes only. Conditional null draws',reps)
    print('matched sigma caps Z,C',cap_z,cap_c)
    for k in (3,5):
        ez,uz=np.linalg.eigh(C[z][k:,k:])
        ec,uc=np.linalg.eigh(C[c][k:,k:])
        for e in [ez,ec]:
            assert e[0] > -1.e-11*e[-1]
            np.maximum(e,0.,out=e)
        def statistic(zobs,cobs,n=NA):
            return (score(zobs,ez,LIMITS[z][0],n),
                    score(zobs,ez,cap_z,n)-score(cobs,ec,cap_c,n))
        y=r[k:]
        v=statistic(y@uz,y@uc)
        np.testing.assert_allclose(v,statistic(y@uz,y@uc,2*NA),atol=1.e-7,rtol=0.)
        rg=np.random.default_rng(95143+k)
        null,shape=[],[]
        rotate=uc.T@uz
        for start in range(0,reps,256):
            u=rg.normal(size=(min(reps-start,256),len(y)))
            null.append(score(u,ez,LIMITS[z][0]))
            # Uniform amplitude under the *constant-law* composite null.
            obs=u*np.sqrt(1.+ec*(cap_c*rg.random((len(u),1)))**2)
            shape.append(score(obs@rotate,ez,cap_z)-score(obs,ec,cap_c))
        print('projected mean directions',k,'retained',len(y))
        print('logB(Z vs LCDM), upper tail under LCDM, MC se',tail(np.concatenate(null),v[0]))
        print('logB(Z vs C), upper tail under matched mixture C, MC se',tail(np.concatenate(shape),v[1]))


if __name__=='__main__':
    run()
