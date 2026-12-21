"""Independent first-contact control on a clock regular at H=0.

G(n) = H_ref/H100. Set dv=G H100 d tau, r=H/(G H100), n=log a.
Then dn/dv=r, dr/dv=2X-(2+ell)(r^2-1), ell=d log G/dn. The Gaussian
martingale for P=i3 X has quadratic variation 16 pi (kappa/H100) j2/G
per dv. At r=0 all forward coefficients stay finite. Stop the expanding
solution there, without counting hypothetical later re-expansion.

Run from repository root with
python -B -W error -m cosmology.tests.regular_clock_sprint3
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import sqrt,pi,log1p

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.special import ndtri

from cosmology import cmb_prior as cp
from cosmology.observables import MPC_KM

H100=100./MPC_KM
WCB=.14208
PIVOT=.510
START=-30.
DENSITY=256
RATES=(1.e-21,3.e-21,1.e-20,1.e-19)
COUNT=12288


def background():
    # The short extension above n=0 only serves the RK trial beyond a
    # crossing. All recorded events are inside the physical domain.
    n=np.arange(START-1.,.5,1./DENSITY)
    a=np.exp(n)
    rad=cp._spline()
    F=rad(a,extrapolate=True)+WCB*a
    ell=.5*a*(rad(a,nu=1,extrapolate=True)+WCB)/F-2.
    return np.ascontiguousarray(CubicSpline(n,np.c_[ell,a*a/np.sqrt(F)]).c.transpose(1,2,0))


@njit(inline='always')
def field(n,tab,j):
    i=int((n-START+1.)*DENSITY)
    if i<0 or i>=len(tab):
        raise ArithmeticError('Regular clock left table')
    d=n-(START-1.+i/DENSITY)
    return ((tab[i,j,0]*d+tab[i,j,1])*d+tab[i,j,2])*d+tab[i,j,3]


@njit(inline='always')
def drift(y,k,tab):
    n,r,T,a,b,c,d,e,f,g,h,P=y
    m=field(n,tab,0)
    k[0]=r
    k[1]=2.*P/d-(2.+m)*(r*r-1.)
    k[2]=1.+m*r*T
    k[3]=1.+(m-3.)*r*a
    k[4]=a+(2.*m-2.)*r*b
    k[5]=2.*b+(3.*m-1.)*r*c
    k[6]=3.*c+4.*m*r*d
    k[7]=T+(2.*m-3.)*r*e
    k[8]=e+(3.*m-2.)*r*f
    k[9]=2.*f+(4.*m-1.)*r*g
    k[10]=3.*g+5.*m*r*h
    k[11]=2.*m*r*P


@njit
def advance(y,t,h,k,s,tab):
    for j in range(4):
        if j==0:
            drift(y,k,tab)
        else:
            drift(t,k,tab)
        for l in range(12):
            if j==0:
                s[l]=k[l]
            elif j<3:
                s[l]+=2.*k[l]
            if j<3:
                t[l]=y[l]+(.5*h if j<2 else h)*k[l]
            else:
                t[l]=y[l]+(h/6.)*(s[l]+k[l])


@njit
def simulate(tab,rate,seed,count,refine):
    np.random.seed(seed)
    y=np.empty(12)
    t=np.empty(12)
    k=np.empty(12)
    s=np.empty(12)
    out=np.zeros((count,4))
    end=-log1p(PIVOT)
    pref=rate/H100
    # Stationary radiation moments and exact two-coordinate Gaussian tail.
    scale=sqrt(pref*.5*field(START,tab,1)*64.*pi*210./27.)
    step=.5-.5/sqrt(3.)
    for i in range(count):
        x=scale*np.random.normal()
        Y=(2./3.)*x+sqrt(20./9.)*scale*np.random.normal()
        y[0]=START
        y[1]=sqrt(1.+Y)
        y[2]=.5
        for j in range(4):
            y[j+3]=(1. if j==0 else j*y[j+2])/(5.+j)
            y[j+7]=(.5 if j==0 else j*y[j+6])/(7.+j)
        y[11]=x*y[6]
        target=end
        adot=0.
        for it in range(50000):
            density=8 if y[0]<-9. else (12 if y[0]<-1.25 else 48)
            # Step is measurable from the incoming state, before both kicks.
            dv=min(1./(density*refine*max(y[1],1.)),(target-y[0])/y[1])
            for j in range(3):
                h=dv*(1.-2.*step if j==1 else step)
                advance(y,t,h,k,s,tab)
                if t[0]>=target or t[1]<=0.:
                    # Locate the first event within this drift segment.
                    lo,hi=0.,h
                    for _ in range(28):
                        if hi-lo<1.e-13:
                            break
                        mid=.5*(lo+hi)
                        advance(y,t,mid,k,s,tab)
                        if t[0]>=target or t[1]<=0.:
                            hi=mid
                        else:
                            lo=mid
                    advance(y,t,hi,k,s,tab)
                    y,t=t,y
                    break
                y,t=t,y
                if j<2:
                    var=8.*pi*dv*pref*y[9]*field(y[0],tab,1)
                    if var<0.:
                        raise ArithmeticError('Lost positive cone moment')
                    y[11]+=sqrt(var)*np.random.normal()
            if not np.isfinite(y[0]+y[1]+y[11]):
                raise ArithmeticError('Nonfinite regular path')
            if y[1]<=0.:
                break
            if target-y[0]<1.e-12:
                y[0]=target
                h0=100.*y[1]/field(target,tab,1)
                if target==end:
                    adot=h0/(1.+PIVOT)
                    target=0.
                else:
                    q=-(1.+field(0.,tab,0)+2.*y[11]/y[6]-(y[1]*y[1]-1.))/(y[1]*y[1])
                    out[i,0]=1.
                    out[i,1]=q<0.
                    out[i,2]=q<0. and h0>adot
                    out[i,3]=q<0. and h0>adot and 60.<h0<80.
                    break
        else:
            raise ArithmeticError('Unresolved endpoint')
    return out


def run(task):
    rate,refine=task
    label=f'WESH-Z0/regular-clock/{WCB}/{rate:.6e}/grid{refine}'
    seed=int.from_bytes(sha256(label.encode()).digest()[:4],'big')
    counts=simulate(background(),rate,seed,COUNT,refine).sum(0).astype(int)
    return rate,refine,seed,counts


def main():
    np.testing.assert_array_equal(simulate(background(),0.,1,10,1).sum(0),[10,0,0,0])
    print('Independent regular-clock Monte Carlo. vac=0, omega_cb',WCB,'draws each',COUNT)
    print('Unconditional rates per path started. acc: q0<0, late: acc and H0>H(.510)/1.510, late_H: late and 60<H0<80.')
    print('kappa_s^-1 refine seed then count, probability, Wilson95 interval per viable, acc, late, late_H')
    rows={}
    z=ndtri(.975)
    g=z*z/COUNT
    with ProcessPoolExecutor(max_workers=2) as pool:
        for rate,r,seed,count in pool.map(run,[(k,r) for k in RATES for r in (1,2)]):
            p=count/COUNT
            rows[rate,r]=p
            center=(p+g/2)/(1.+g)
            half=z*np.sqrt((p*(1.-p)+.25*g)/COUNT)/(1.+g)
            line=[]
            for c,f,l,h in zip(count,p,center-half,center+half):
                line.extend([c,f'{f:.8f}',f'{max(0.,l):.8f}',f'{min(1.,h):.8f}'])
            print(f'{rate:.3e}',r,seed,*line,flush=True)
    print('Independent grids. kappa_s^-1 and p2-p1, SE per viable, acc, late, late_H')
    for rate in RATES:
        a,b=rows[rate,1],rows[rate,2]
        se=np.sqrt((a*(1.-a)+b*(1.-b))/COUNT)
        print(f'{rate:.3e}',*(f'{v:.8f}' for v in np.c_[b-a,se].ravel()))


if __name__=='__main__':
    main()
