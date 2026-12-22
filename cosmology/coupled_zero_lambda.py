"""Adapted shell matching on the expanding branch in n = ln a.

Units H100=c=1, G^2=(rad(a)+wcb*a+vac*a^4)/a^4 is a deterministic
scale only. The physical clock is d(H100 tau)/dn = s/G, s=(1+Y)^(-1/2).
P=i3*X=2*G^2*Z, X=zeta/(3G^2), Y=U/(3G^2).
T=G*H100*tau, i_k=a^(k-3) G^(k+1) I_k,
j_k=a^(k-3) G^(k+2) J_k/(kappa/H100) (continuous limit for kappa=0).
This form has no I3 division in the diffusion. J3 evolves as a check.
A deterministic RK4 flow alternates with two independent Gaussian kicks
at the Gauss abscissae of each interval. The kick affects P only, with
quadratic variation evaluated on the *incoming* state. No Itô drift is
introduced by this splitting. First contact with H^2 <= 0 is absorbing.
"""
from dataclasses import dataclass
from math import sqrt,pi
import numpy as np
from numba import njit
from scipy.special import roots_legendre
from . import cmb_prior as cp
from .observables import MPC_KM
from .datasets import load_desi
from .state_space import _initial

H100=100./MPC_KM
GYR=31557600e9


@njit(inline='always')
def _drift(y,v,coef):
    T,a,b,c,d,e,f,g,h,P,Y=y[:11]
    s=1./sqrt(1.+Y)
    m=coef[0]
    v[0]=s+m*T
    v[1]=s+(m-3.)*a
    v[2]=s*a+(2.*m-2.)*b
    v[3]=2.*s*b+(3.*m-1.)*c
    v[4]=3.*s*c+4.*m*d
    v[5]=s*T+(2.*m-3.)*e
    v[6]=s*e+(3.*m-2.)*f
    v[7]=2.*s*f+(4.*m-1.)*g
    v[8]=3.*s*g+5.*m*h
    v[9]=2.*m*P
    v[10]=4.*P/d-(4.+2.*m)*Y
    # Excess conformal and sound distances; evaluate s-1 stably.
    v[11]=-coef[1]*Y*s*s/(1.+s)
    v[12]=coef[2]*v[11]
    v[13]=coef[1]*Y


@njit(inline='always')
def _det(y,a,tmp,k,acc):
    dn=a[0,3]
    for j in range(4):
        if j==0:
            _drift(y,k,a[0])
        else:
            _drift(tmp,k,a[(j+1)//2])
        for r in range(14):
            if j==0:
                acc[r]=k[r]
            elif j==3:
                y[r]+=dn*(acc[r]+k[r])/6.
            else:
                acc[r]+=2.*k[r]
            if j<3:
                tmp[r]=y[r]+(.5*dn if j<2 else dn)*k[r]
        if (j<3 and tmp[10]<=-1.) or (j==3 and y[10]<=-1.):
            return False
    return True


@njit(cache=True)
def _forward(z,coupling,coeff,initial,tail,save,nout):
    count=len(z)
    states=np.zeros((count,nout,14))
    stop=np.full(count,len(save),np.int64)
    tmp=np.empty(14)
    v=np.empty(14)
    acc=np.empty(14)
    y=np.empty(14)
    for i in range(count):
        y[:]=initial
        for j in range(3):
            y[9]+=tail[0,j]*coupling*z[i,j]
            y[10]+=tail[1,j]*coupling*z[i,j]
            y[13]+=tail[2,j]*coupling*z[i,j]
        y[11]=-.5*y[13]
        y[12]=y[11]/sqrt(3.)
        if save[0]>=0:
            states[i,save[0]]=y
        for t in range(len(save)-1):
            fail=False
            for b in range(3):
                a=coeff[t,b]
                if not _det(y,a,tmp,v,acc):
                    fail=True
                    break
                if b<2:
                    # Quadrature weight dn/2 absorbed in coeff[...,4].
                    y[9]+=coupling*z[i,3+2*t+b]*sqrt(a[2,4]*y[7]/sqrt(1.+y[10]))
            if fail:
                stop[i]=t+1
                break
            if save[t+1]>=0:
                states[i,save[t+1]]=y
        if not fail:
            for j in range(14):
                if not np.isfinite(y[j]):
                    raise ArithmeticError('Nonfinite endpoint')
    return states,stop


@dataclass
class Paths:
    alive: np.ndarray
    stop: np.ndarray
    h0: np.ndarray
    age: np.ndarray
    q0: np.ndarray
    dn: np.ndarray
    state: np.ndarray
    chi: np.ndarray
    invE: np.ndarray
    chi_star: np.ndarray
    rs: np.ndarray
    rd: np.ndarray
    raw: np.ndarray

    def residual(self,obs,direct=False):
        a=self.alive
        return obs.residual(self.chi[a],self.invE[a],self.chi_star[a],
                            self.rs[a],self.rd[a],self.dn[a],direct=direct)


class Grid:
    def __init__(self,wb=.02223,wcb=.14208,vac=0.,refine=1,start=-30.,extra=()):
        if not (0.<wb<wcb and vac>=0 and refine>=1 and int(refine)==refine and start<-24):
            raise ValueError('Check geometry and mesh')
        self.wb,self.wcb,self.vac=wb,wcb,vac
        rs,rd,zs,zd=cp.rulers(wb,wcb)
        self.star,self.drag=-np.log1p([zs,zd])
        self.bbn=.5*np.log(2*sqrt(cp.rad(0.))*H100)
        self.late=np.unique(np.r_[-np.log1p(load_desi().z),np.linspace(-1.25,0.,60*int(refine)+1)])
        fixed=np.r_[self.bbn,self.star,self.drag,self.late]
        self.n=np.unique(np.r_[np.linspace(start,-9.,int(np.ceil((-9.-start)*8*refine))+1),
                               np.linspace(-9.,-1.25,93*int(refine)+1),fixed,extra])
        if self.n[0]!=start or self.n[-1]!=0. or not np.isfinite(self.n).all():
            raise ValueError('Invalid epoch')
        self.dim=3+2*(len(self.n)-1)
        self.fixed=fixed
        # The reference redshifts and recombination physics match Sprint 2.
        # Apply the ratio of perturbed to unperturbed sound integrals.
        R=.75*wb/cp.OMEGA_GAMMA
        def F(a):
            return cp.rad(a)+wcb*a+vac*a**4
        def fields(n):
            a=np.exp(n)
            r=F(a)
            m=.5*a*(cp.rad_prime(a)+wcb+4*vac*a**3)/r-2.
            return m,a/np.sqrt(r),1./np.sqrt(3*(1.+R*a))
        u,w=roots_legendre(64)
        end=np.exp([self.star,self.drag])
        a=end[:,None]*(1+u)/2
        sound=end/2*((1/np.sqrt(3*(1+R*a)*F(a)))@w)
        self.sound=sound
        self.rulers=np.array([rs,rd])/cp.C100
        time=np.r_[self.star,self.late]
        self.chi=-time/2*(fields(time[:,None]*(1+u)/2)[1]@w)
        A=np.exp(self.n)
        self.G=np.sqrt(F(A))/A**2
        self.ell=fields(self.n)[0]
        self.ref_age0=0.5/self.G[0]
        step=np.diff(self.n)[:,None,None]
        nodes=np.array([0.,.5-.5/sqrt(3.),.5+.5/sqrt(3.),1.])
        ti=self.n[:-1,None,None]+step*(nodes[:-1,None]+np.diff(nodes)[:,None]*np.array([0.,.5,1.]))
        # Avoid +ulp at the z=0 endpoint of the radiation spline.
        ti=np.minimum(ti,0.)
        self.coeff=np.empty(ti.shape+(5,))
        self.coeff[...,0],self.coeff[...,1],self.coeff[...,2]=fields(ti)
        self.coeff[...,3]=step*np.diff(nodes)[:,None]
        self.coeff[...,4]=8*pi*step*np.exp(ti)*self.coeff[...,1]
        ini=_initial(2.,1)
        cov=np.zeros((3,3))
        cov[np.triu_indices(3)]=ini[9:15]
        cov+=np.triu(cov,1).T
        self.initial=np.r_[ini[:5],ini[5:9]*ini[0],np.zeros(5)]
        self.tail=(np.array([ini[4],1.,1./(A[0]*self.G[0])])[:,None]
                   *np.linalg.cholesky(cov)*sqrt(self.ref_age0))
        self.perp=cov[0,1]/cov[0,0]

    def run(self,innov,kappa,track=(),all_knots=False):
        z=np.ascontiguousarray(np.atleast_2d(innov),dtype=float)
        if z.ndim!=2 or z.shape[1]!=self.dim or kappa<0 or not np.isfinite(kappa) or not np.isfinite(z).all():
            raise ValueError('Check innovation shape or rate')
        track=np.asarray(track,float)
        ix=np.searchsorted(self.n,track)
        if np.any(ix>=len(self.n)) or not np.array_equal(self.n[ix],track):
            raise ValueError('Include all tracking knots in the mesh')
        idx=np.arange(len(self.n)) if all_knots else np.unique(np.r_[ix,np.searchsorted(self.n,self.fixed)])
        save=np.full(len(self.n),-1,dtype=np.int64)
        save[idx]=np.arange(len(idx))
        raw,stop=_forward(z,sqrt(kappa/H100),self.coeff,self.initial,self.tail,save,len(idx))
        alive=stop==len(self.n)
        raw[~alive]=np.nan
        bi,si,di,*li=save[np.searchsorted(self.n,self.fixed)]
        last=raw[:,-1,:]
        X=last[:,9]/last[:,4]
        Y=last[:,10]
        age=last[:,0]/self.G[-1]/H100
        h0=100*self.G[-1]*np.sqrt(1.+Y)
        q0=-(1.+self.ell[-1]+2*X-Y)/(1.+Y)
        dn=(43./7)*(raw[:,bi,10]-self.perp*raw[:,bi,9]/raw[:,bi,4])
        chi=self.chi[1:]+(last[:,11,None]-raw[:,li,11])
        invE=1./(self.G[np.searchsorted(self.n,self.late)]*np.sqrt(1.+raw[:,li,10]))
        dm=self.chi[0]+last[:,11]-raw[:,si,11]
        rs,rd=(self.rulers*(1.+raw[:,[si,di],12]/self.sound)).T
        rows=raw[:,save[ix],:]
        state=np.stack([rows[:,:,9]/rows[:,:,4],rows[:,:,10],rows[:,:,13]],axis=2)
        return Paths(alive,stop,h0,age,q0,dn,state,chi,invE,dm,rs,rd,raw)
