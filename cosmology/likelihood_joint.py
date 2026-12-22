"""Dense Gaussian WESH likelihood in two blocks, with a final scalar BBN integral.

Every joint evaluation uses 1590 light curves, 13 distances, the DESI
three-coordinate acoustic compression and two primordial abundances.
Responses are evaluated on a flat prescribed background. A proper common
normal prior for M_B is integrated as a rank-one covariance update.
"""
from functools import lru_cache

import numpy as np
from scipy.linalg import block_diag, cholesky, solve_triangular
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander
from . import bbn, cmb_prior as cp
from .history import Material, project, ZPATH
from .sprint2_grid import inputs, Table, MB, MB_SD, LIMITS, solve_node

LOG2PI=np.log(2*np.pi)
MODELS=('LCDM','w0waCDM','EPL-M1','WESH-C','WESH-Z')


def _integral(x,y):
    # Evaluate integrals from 0 to y of the cardinal Lagrange basis at
    # shifted Gauss nodes x in [0,1] via exact Legendre antiderivatives.
    k=len(x)
    w=legvander(2*y-1,k)
    z=np.empty((len(y),k))
    z[:,0]=y
    z[:,1:]=(w[:,2:]-w[:,:-2])/(2*(2*np.arange(1,k)+1))
    return z @ np.linalg.inv(legvander(2*x-1,k-1))


def components(p):
    h,b,w=p[:,:3].T
    if p.shape[1]==5:
        w0,wa=p[:,3:].T
    else:
        w0=-np.ones_like(h)
        wa=np.zeros_like(h)
    return h,b,w,h*h-w-cp.rad(1.),1-3*(w0+wa),3*wa


def f(a,r,par):
    h,b,w,v,p,q=par
    return r+w[:,None]*a+v[:,None]*a**p[:,None]*np.exp(q[:,None]*(a-1))


@lru_cache(maxsize=1)
def _observations():
    d,s=inputs()
    return np.r_[d.mean,cp.MEAN],block_diag(d.cov,cp.COV)


class Background:
    """Vectorized distances in ln(1+z). All 1590 transformed residuals retained."""
    def __init__(self,k=32):
        d,s=inputs()
        x,_=roots_legendre(k)
        u=(x+1)/2
        t=np.log1p(max(max(d.z),max(s.z)))
        self.x=t*u
        self.a=np.exp(-self.x)
        self.r=cp.rad(self.a)
        self.ao=1/(1+d.z)
        self.ro=cp.rad(self.ao)
        self.z=d.z
        self.dm=d.kind=='DM_over_rs'
        self.dh=d.kind=='DH_over_rs'
        self.low=t*_integral(u,np.r_[np.log1p(d.z)/t,u]).T
        x,w=roots_legendre(64)
        self.hi=(x+1)/2,w/2
        # The magnitude as a function of redshift contains a log z
        # singularity. Interpolate only the regular part log(D_M/u).
        y=np.log1p(s.z)/t
        basis=legvander(2*y-1,k-1) @ np.linalg.inv(legvander(2*u-1,k-1))
        ob=s.mag-MB-25.-5*np.log10((1+s.zhel)*np.log1p(s.z)*cp.C100)
        L=cholesky(s.cov+MB_SD**2,lower=True)
        self.lnorm=-.5*len(s.z)*LOG2PI-np.log(L.diagonal()).sum()
        # QR is an exact norm identity for ALL the whitened residuals.
        self.R=np.linalg.qr(solve_triangular(L,np.column_stack([ob,basis]),lower=True),mode='r')

    def predict(self,p):
        par=components(p)
        h,b,w=par[:3]
        rs,rd,zs,zd=cp.rulers(b,w)
        low=self.a/np.sqrt(f(self.a,self.r,par)) @ self.low
        q=np.column_stack([np.ones(len(h)),-5*np.log10(low[:,13:]/self.x)])
        sn_ll=self.lnorm-.5*((q @ self.R.T)**2).sum(1)
        dm=low[:,:13]*cp.C100
        dh=self.ao**2*cp.C100/np.sqrt(f(self.ao,self.ro,par))
        distances=np.where(self.dm,dm,np.where(self.dh,dh,np.cbrt(self.z*dm**2*dh)))/rd[:,None]
        t=np.log1p(zs)
        u,v=self.hi
        a=np.exp(-t[:,None]*u)
        star=cp.C100*t*((a/np.sqrt(f(a,cp.rad(a),par))) @ v)
        return np.column_stack([distances,100*rs/star,b,w]),sn_ll


@lru_cache(maxsize=1)
def geometry():
    return Background()


def quadratic(resid,cov):
    L=np.linalg.cholesky(cov)
    y=np.linalg.solve(L,resid[...,None])[...,0]
    ll=-.5*((y*y).sum(-1)+resid.shape[-1]*LOG2PI)-np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)
    return ll,L,y


def unpack(v):
    tri=np.triu_indices(15)
    c=np.empty((len(v),15,15))
    c[:,tri[0],tri[1]]=v[:,16:136]
    c[:,tri[1],tri[0]]=v[:,16:136]
    return v[:,1:16],c,v[:,136]


class Joint:
    def __init__(self,model,root=None,table=None):
        if model not in MODELS:
            raise ValueError(model)
        self.model=model
        self.stochastic=model in LIMITS
        self.table=table if table is not None else (Table(root,model) if self.stochastic and root else None)
        self.obs,self.noise=_observations()
        if self.table:
            # Anchor SN log likelihood at the exact zero-amplitude result.
            # Amend only an in-memory copy of the precomputed table.
            if not getattr(self.table,'anchored',False):
                a=self.table.table.reshape(self.table.shape)
                a[...,0]-=a[:,:,0:1,:,0].copy()
                self.table.fast[:,0]=self.table.table[:,0]
                self.table.anchored=True

    def __call__(self,p,history=False,direct=False,include_bbn=True,uniform=None):
        p=np.atleast_2d(p)
        pred,ls=geometry().predict(p)
        r=self.obs-pred
        if not self.stochastic:
            ll=quadratic(r,self.noise)[0]+ls
            return ll+bbn.loglike(p[:,1],0.,0.,0.) if include_bbn else ll
        if direct:
            v=np.stack([solve_node(h,w,self.model,[s],[b],history=history)[0,0]
                        for h,b,w,s in p])
            ls=v[:,0]
        else:
            v=self.table(p,history)
            ls+=v[:,0]
        mu,K,base=unpack(v)
        s=p[:,3]
        a=s*s
        # Absolute BAO residuals, 100 theta and densities. Use the same
        # history, including the moving r_d and r_s, in every cross term.
        mult=pred[:,:14]
        trans=a[:,None]*mult
        r[:,:14]-=trans*mu[:,:14]
        cov=np.broadcast_to(self.noise,(len(s),16,16)).copy()
        cov[:,:14,:14]+=K[:,:14,:14]*trans[:,:,None]*mult[:,None,:]
        lo,L,q=quadratic(r,cov)
        # Standardize by sigma before subtracting near-dependent modes.
        beta=np.linalg.solve(L[:,:14,:14],(K[:,14,:14]*mult)[...,None])[...,0]
        # Correlated CMB densities make the last two regression entries nonzero.
        rest=np.linalg.solve(L[:,14:,14:],-(L[:,14:,:14]@beta[...,None]))[...,0]
        beta=np.column_stack([beta,rest])
        u=mu[:,14]+(beta*q).sum(1)
        k=K[:,14,14]-a*(beta**2).sum(1)
        if np.any(k<=0) or np.any(k>base*(1+1.e-5)):
            raise ArithmeticError('Conditional BBN variance out of range')
        k=np.minimum(base,k)
        if include_bbn:
            lb,mn,vn=bbn.evaluate(p[:,1],a*u,s*np.sqrt(k),s*np.sqrt(base))
        else:
            from scipy.special import log_ndtr
            if history:
                raise ValueError("Posterior paths use all probes")
            inv=np.divide(1.,s,where=s>0,out=np.full_like(s,np.inf))
            lb=log_ndtr((3+a*u)*inv/np.sqrt(k))-log_ndtr(3*inv/np.sqrt(base))
        ll=ls+lo+lb
        if not history:
            return ll
        n=len(s)
        m=2*len(ZPATH)
        raw=v[:,137:137+m]
        cross=v[:,137+m:137+16*m].reshape(n,m,15)
        diag=v[:,137+16*m:137+17*m]
        xy=v[:,137+17*m:]
        rhs=np.zeros((n,16,m))
        rhs[:,:14,:]=mult[:,:,None]*cross[:,:,:14].transpose(0,2,1)
        G=np.linalg.solve(L,rhs)
        raw=a[:,None]*(raw+(q[:,None,:]@G)[:,0,:])
        nk=cross[:,:,14]-a[:,None]*(beta[:,None,:]@G)[:,0,:]
        coef=nk/k[:,None]
        if uniform is not None:
            # One conditional draw of the common inherited variable. What
            # remains is Gaussian, permitting pointwise draws for w_DE.
            if np.any(s<=0):
                raise ValueError('Paths require strictly positive amplitude')
            mn=bbn._quadrature(p[:,1],a*u,s*np.sqrt(k),s*np.sqrt(base),uniform)
            vn=np.zeros_like(mn)
        mean=raw+coef*(mn-a*u)[:,None]
        var=a[:,None]*(diag-a[:,None]*(G*G).sum(1))+(vn-a*k)[:,None]*coef**2
        mid=m//2
        yx=a[:,None]*(xy-a[:,None]*(G[:,:,:mid]*G[:,:,mid:]).sum(1))
        yx+=(vn-a*k)[:,None]*coef[:,:mid]*coef[:,mid:]
        return ll,mean,var,yx,mn,vn


def direct_joint(p,model,order=48,check_cross=False):
    """Independent, single dense Cholesky on 1590+13+3 observed entries.

    The last latent scalar has a nonlinear observation likelihood, integrated
    after conditioning. The optional block diagnostic removes SN cross terms.
    """
    h,b,w=p[:3]
    bg=Material(h,w)
    data,sn=inputs()
    pred,ls=geometry().predict(np.array([p]))
    values,noise=_observations()
    if model in LIMITS and p[-1]>0:
        k,chi=project(bg,model,data,sn,[b],path=[],order=order,density=24)
        k*=p[-1]**2
    else:
        from scipy.integrate import quad
        par=components(np.array([p]))
        if model=='w0waCDM':
            def kernel(t):
                x=np.exp(-t)
                return x/np.sqrt(f(x,cp.rad(x),par)[0,0])
            z,inv=np.unique(sn.z,return_inverse=True)
            tt=np.log1p(np.r_[0.,z])
            chi=np.cumsum([quad(kernel,l,r)[0] for l,r in zip(tt[:-1],tt[1:])])[inv]*h
        else:
            from .history import distance
            chi=distance(bg,sn.z)
        k=np.zeros((len(sn.z)+15,)*2)
    n=len(sn.z)
    mult=np.r_[np.ones(n),pred[0,:14],1.]
    k*=mult[:,None]
    k*=mult[None,:]
    cov=block_diag(sn.cov+MB_SD**2,noise)
    cov[:-2,:-2]+=k[:-1,:-1]
    if check_cross:
        cov[:n,n:]=0.
        cov[n:,:n]=0.
        k[-1,:n]=0.
    m=MB+25+5*np.log10((1+sn.zhel)*chi*cp.C100/h)
    r=np.r_[sn.mag-m,values-pred[0]]
    L=cholesky(cov,lower=True,check_finite=False)
    y=solve_triangular(L,r,lower=True)
    lo=-.5*(y@y+len(y)*LOG2PI)-np.log(L.diagonal()).sum()
    c=solve_triangular(L,np.r_[k[-1,:-1],0.,0.],lower=True)
    return lo+bbn.loglike(b,c@y,np.sqrt(k[-1,-1]-c@c),np.sqrt(k[-1,-1]))
