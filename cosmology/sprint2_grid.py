"""Dense SN block elimination for the prescribed-cone likelihood.

All 1590 rows and their stat+sys covariance enter every node. The exact
Schur complement contains the response of the other probes and the Wiener
targets conditional on the light curves. No covariance eigenmodes are dropped.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.interpolate import CubicSpline,BarycentricInterpolator
from .history import Material,project,ZPATH
from .cmb_prior import C100
from .pantheon import load_pantheon
from .datasets import load_desi

MB=-19.3
MB_SD=.50
H0=.56
H1=.80
W0=.126
W1=.158
B0=.020
B1=.0245
LIMITS={'WESH-Z':(.004,.00025),'WESH-C':(.00012,.00007),'EPL-M1':(.002,.00010)}


def grid(a,b,n):
    x=a+(b-a)*(.5-.5*np.cos(np.linspace(0,np.pi,n)))
    x[0],x[-1]=a,b
    return x


H=grid(H0,H1,8)
W=grid(W0,W1,4)
B=grid(B0,B1,3)


def amplitudes(model,count=23):
    cap,scale=LIMITS[model]
    return scale*np.sinh(np.linspace(0,np.arcsinh(cap/scale),count))


@lru_cache(maxsize=1)
def inputs():
    return load_desi(),load_pantheon()


def solve_node(h,wm,model,sigmas,baryons=B,history=False,path=ZPATH,order=32):
    data,sn=inputs()
    bg=Material(h,wm)
    k=len(sn.z)
    S,chi=project(bg,model,data,sn,baryons,path,order=order)
    obs=sn.cov+MB_SD**2
    resid=sn.mag-MB-25.-5*np.log10(chi*(1+sn.zhel)*C100/h)
    # Solve all RHS together, including the correlated BBN mode.
    rhs=np.column_stack([resid,S[:k,k:]])
    output=[]
    for s in sigmas:
        L=cholesky(obs+s*s*S[:k,:k],lower=True,check_finite=False)
        z=solve_triangular(L,rhs,lower=True,check_finite=False)
        ll=-.5*(z[:,0]@z[:,0]+k*np.log(2*np.pi))-np.log(L.diagonal()).sum()
        # Mean and covariance per s^2 to keep the zero-amplitude limit regular.
        mean=z[:,0]@z[:,1:]
        cv=S[k:,k:]-s*s*(z[:,1:].T@z[:,1:])
        block=[]
        for i in range(len(baryons)):
            ix=np.arange(i*15,i*15+15)
            if history:
                ix=np.r_[ix,np.arange(len(baryons)*15,len(cv))]
            c=cv[np.ix_(ix,ix)]
            # Keep full 15x15 covariance and cross block for each path
            # target. Only pointwise moments of Wiener paths are needed.
            vals=np.r_[ll,mean[ix[:15]],c[:15,:15][np.triu_indices(15)],S[k+ix[14],k+ix[14]]]
            if history:
                vals=np.r_[vals,mean[ix[15:]],c[15:,:15].ravel(),c.diagonal()[15:],
                           c[15:15+len(path),15+len(path):].diagonal()]
            block.append(vals)
        output.append(block)
    return np.array(output)


def work(task):
    model,h,w=task
    return solve_node(h,w,model,amplitudes(model),history=True)


def build(out,models=tuple(LIMITS),jobs=4):
    import multiprocessing as mp
    from time import perf_counter
    from threadpoolctl import threadpool_limits
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    inputs()
    with threadpool_limits(1):
        # Warm the transfer kernel before worker fork on Linux.
        solve_node(.675,.142,'WESH-Z',[0.])
        with mp.get_context('fork' if 'fork' in mp.get_all_start_methods() else 'spawn').Pool(jobs) as pool:
            for model in models:
                start=perf_counter()
                tasks=[(model,h,w) for h in H for w in W]
                results=[]
                for i,x in enumerate(pool.imap(work,tasks)):
                    results.append(x)
                    if i%4==3:
                        print(model,i+1,'of',len(tasks),round(perf_counter()-start,1),'s',flush=True)
                table=np.array(results).reshape(len(H),len(W),len(amplitudes(model)),len(B),-1)
                if not np.isfinite(table).all():
                    raise ArithmeticError('Nonfinite conditional table')
                np.savez(out/(model+'.npz'),table=table,H=H,W=W,B=B,amp=amplitudes(model))


class Table:
    def __init__(self,root,model):
        with np.load(Path(root)/(model+'.npz')) as file:
            table=file['table']
            for key,expected in [('H',H),('W',W),('B',B),('amp',amplitudes(model))]:
                np.testing.assert_array_equal(file[key],expected)
        self.cap,self.scale=LIMITS[model]
        self.shape=table.shape
        self.fast=table[...,:137].copy().reshape(-1,137)
        self.table=table.reshape(-1,table.shape[-1])
        self.weights=[BarycentricInterpolator(x,np.eye(len(x)),rng=1234) for x in [H,W,B]]
        x=np.arcsinh(amplitudes(model)/self.scale)
        self.spline=CubicSpline(x,np.eye(len(x)),axis=0)

    def __call__(self,p,history=False):
        h,b,w,s=p.T
        if np.any((h<H[0])|(h>H[-1])|(w<W[0])|(w>W[-1])|(b<B[0])|(b>B[-1])|(s<0)|(s>self.cap)):
            raise ValueError('Grid bounds')
        a,c,d=(f(x) for f,x in zip(self.weights,[h,w,b]))
        r=self.spline(np.arcsinh(s/self.scale))
        geom=(a[:,:,None]*c[:,None,:]).reshape(len(h),-1)
        var=(r[:,:,None]*d[:,None,:]).reshape(len(h),-1)
        weight=(geom[:,:,None]*var[:,None,:]).reshape(len(h),-1)
        return weight @ (self.table if history else self.fast)


if __name__=='__main__':
    import sys
    build(sys.argv[1],sys.argv[2:] or tuple(LIMITS))
