"""Prescribed-cone transfer for joint inference; coordinates n=ln a, H_*=1.

Same scaled moments, covariance and DOP853 as state_space.solve. The optional
instantaneous ablation uses X directly in H² and in L instead of the conserved Y.
"""
from functools import cached_property
from math import log, sqrt
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.integrate import DOP853, quad
from scipy.special import roots_legendre
from scipy.sparse import csr_matrix

from . import cmb_prior as cp
from .state_space import _initial, Solution
from .observables import MPC_KM

ZPATH = np.r_[np.arange(0,1.01,.05), np.arange(1.1,2.01,.1), np.arange(2.2,4.01,.2)]


@dataclass
class Material:
    h: float
    wcb: float

    @cached_property
    def vac(self):
        return self.h**2-self.wcb-float(cp.rad(1.))

    def F(self,a):
        return (cp.rad(a)+self.wcb*a+self.vac*a**4)/self.h**2

    def E2(self,a):
        return self.F(a)/a**4

    def log_slope(self,a):
        return (a*(cp.rad_prime(a)+self.wcb+4*self.vac*a**3)
                /(2*self.h**2*self.F(a))-2.)

    @cached_property
    def age(self):
        return quad(lambda a:a/sqrt(self.F(a)),0.,1.,epsabs=1.e-11)[0]

    @cached_property
    def radiation(self):
        return float(cp.rad(0.))/self.h**2

    def radiation_epoch(self):
        return .5*log(2*sqrt(self.radiation)*100*self.h/MPC_KM)


@njit(cache=False)
def _advance(y, ends, save, slopes, kernels, coeff, weights, power, instant):
    raw = np.empty((save.sum(),20))
    stages = np.empty((len(weights),20))
    v = np.empty_like(y)
    j=0
    for k in range(len(ends)-1):
        dn = ends[k+1]-ends[k]
        for i in range(len(weights)):
            for u in range(len(y)):
                v[u]=y[u]
            for l in range(i):
                w=dn*coeff[i,l]
                for u in range(len(y)):
                    v[u]+=w*stages[l,u]
            e=slopes[k,i]
            m=power/v[0]
            r=stages[i]
            r[0]=1+e*v[0]
            for a in range(4):
                rate=e*(a+1)+a-3
                r[1+a]=rate*v[1+a]+(1. if a==0 else a*v[a])
                r[5+a]=(rate-m)*v[5+a]+(1. if a==0 else a*v[a+4])
            g=3*v[3]/v[4]+2*e
            h=4+2*e
            b2=16*np.pi*v[7]/v[4]**2
            xx,xy,xl,yy,yl,ll=v[9:15]
            r[9]=b2-(2*g+m)*xx
            r[10]=4*xx-(g+h+m)*xy
            r[11]=(xx if instant else xy)+(1+e-g-m)*xl
            r[12]=8*xy-(2*h+m)*yy
            r[13]=4*xl+(xy if instant else yy)+(1+e-h-m)*yl
            r[14]=2*(xl if instant else yl)+(2*(1+e)-m)*ll
            r[15]=-g*v[15]
            r[16]=4*v[15]-h*v[16]
            r[17]=-h*v[17]
            r[18]=kernels[k,i]*(v[15] if instant else v[16])
            r[19]=0. if instant else kernels[k,i]*v[17]
        for i in range(len(weights)):
            for u in range(len(y)):
                y[u]+=dn*weights[i]*stages[i,u]
        if save[k]:
            raw[j]=y
            y[15:20]=np.array([1.,0.,1.,0.,0.])
            j+=1
    return raw


def solve(bg,model,epochs,density=16):
    power=int(model=='WESH-Z')
    start=min(-40.,log(bg.radiation*bg.h**2/bg.wcb)-30.) if power else bg.radiation_epoch()-50.
    if epochs[0]<=start or np.any(np.diff(epochs)<=0) or epochs[-1]>0:
        raise ValueError('Check epochs')
    grid=np.arange(np.floor(start*density)+1,1)/density
    ends=np.union1d(np.r_[start,grid],epochs)
    save=np.isin(ends[1:],epochs)
    a=np.exp(ends[:-1,None]+np.diff(ends)[:,None]*DOP853.C)
    t=_advance(_initial(2.,power),ends,save,bg.log_slope(a),a/np.sqrt(bg.F(a)),
               DOP853.A,DOP853.B,power,model=='EPL-M1')
    a=np.exp(epochs)
    e2=bg.E2(a)
    age=t[:,0]/np.sqrt(e2)
    cov=np.zeros((len(a),3,3))
    cov[:,np.triu_indices(3)[0],np.triu_indices(3)[1]]=t[:,9:15]
    cov[:,1,0]=cov[:,0,1]
    cov[:,2,:2]=cov[:,:2,2]
    c=1/(a*np.sqrt(e2))
    cov[:,2,:]*=c[:,None]
    cov[:,:,2]*=c[:,None]
    if power:
        cov*=(age/bg.age)[:,None,None]
    phi=np.zeros_like(cov)
    phi[:,[0,1,1,2,2],[0,0,1,0,1]]=t[:,15:]
    phi[:,2,2]=1.
    vol=4*np.pi/3*t[:,4]/e2**2
    weighted=4*np.pi/3*t[:,8]/e2**2*(age/bg.age)**power
    return Solution(epochs,e2,age,vol,weighted,cov,phi)


def distance(bg,z):
    x,w=roots_legendre(32)
    return z/2*((1/np.sqrt(bg.E2(1/(1+z[:,None]*((1+x)/2)))))@w)


def project(bg,model,desi,sn,baryons,path=ZPATH,order=32,density=16):
    """Joint unit-sigma transfer; SN rows, 15 rows per wb then Y and X.

    Return dense projected covariance without allocating a dense Jacobian
    per SN. BAO and theta rows are logarithmic. Last of each 15 is Delta N.
    """
    if model not in ('WESH-C','WESH-Z','EPL-M1'):
        raise ValueError(model)
    baryons=np.atleast_1d(baryons)
    rs,rd,zs,zd=cp.rulers(baryons,bg.wcb)
    peaks=1/(1+np.stack([zs,zd],axis=1))
    u,w=roots_legendre(order)
    a=peaks[...,None]*(1+u)/2
    t_sn=-np.log1p(sn.z)
    t_d=-np.log1p(desi.z)
    t_l=-np.log1p(path)
    epochs=np.unique(np.r_[bg.radiation_epoch(),np.log(a.ravel()),np.log(peaks.ravel()),
                            t_sn,t_d,t_l,0.])
    ti=lambda x:3*np.searchsorted(epochs,x)
    sol=solve(bg,model,epochs,density)
    st=sol.joint()
    chi=distance(bg,sn.z)
    q=distance(bg,desi.z)
    # Magnitude residuals, keeping all repeated light curves.
    k=len(chi)
    dx=2.5/np.log(10)/chi
    snJ=csr_matrix((np.r_[dx,-dx],(np.tile(np.arange(k),2),
                    np.r_[ti(t_sn)+2,np.full(k,len(st)-1)])),shape=(k,len(st)))
    i=np.arange(13)
    mix=np.where(desi.kind=='DV_over_rs',1/3,(desi.kind=='DH_over_rs').astype(float))
    inst=model=='EPL-M1'
    j=0 if inst else 1
    bao=np.zeros((13,len(st)))
    bao[i,ti(t_d)+j]=-.5*mix
    bao[i,ti(t_d)+2]=.5*(1-mix)/q
    bao[:,-1]=-.5*(1-mix)/q
    b=ti(bg.radiation_epoch())
    rows=np.zeros((len(baryons),15,len(st)))
    for l,wb in enumerate(baryons):
        R=.75*wb/cp.OMEGA_GAMMA
        sound=np.zeros((2,len(st)))
        for s in range(2):
            end=peaks[l,s]
            aa=a[l,s]
            cs=1/np.sqrt(3*(1+R*aa))
            norm=(cs/np.sqrt(bg.F(aa)))@w*end/2
            sound[s,ti(np.log(end))+2]=1/np.sqrt(3*(1+R*end))
            sound[s,ti(np.log(aa))+2]=end/2*w*(.5*R*cs/(1+R*aa))
            sound[s]/=-2*norm
        dm=quad(lambda x:1/sqrt(bg.F(x)),peaks[l,0],1.,epsabs=2.e-10)[0]
        rows[l,:13]=bao-sound[1]
        rows[l,13]=sound[0]
        rows[l,13,-1]+=.5/dm
        rows[l,13,ti(np.log(peaks[l,0]))+2]-=.5/dm
        # The instantaneous ablation uses X at a one-second pivot. It has
        # no independent conserved radiation mode or BBN-network history.
        if inst:
            rows[l,14,b]=43/7
        else:
            rows[l,14,b:b+2]=43/7*np.array([-st[b+1,b]/st[b,b],1.])
    add=csr_matrix(rows.reshape(-1,len(st)))
    path_idx=np.r_[ti(t_l)+j,ti(t_l)]
    track=csr_matrix((np.ones(len(path_idx)),(np.arange(len(path_idx)),path_idx)),
                     shape=(len(path_idx),len(st)))
    from scipy.sparse import vstack
    op=vstack((snJ,add,track),format='csr')
    middle=op@st
    del st
    K=op@middle.T
    return .5*(K+K.T),chi
