"""From the rate law to the conserved homogeneous response and radial BAO.

All times are in H_*^{-1}. H_* is the expansion rate today of the prescribed
flat reference, not the realized local H. A=K*t where K=kappa/H_*. This
module integrates the covariance on that reference, not stochastic feedback.
Run 'python transfer.py' next to desi_dr2_radial.csv (DESI DR2, Table IV).
"""
from pathlib import Path
import math
import csv
import json
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import beta, ndtri
from scipy.optimize import minimize_scalar
from scipy.linalg import cholesky
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parent
OR = 8.97e-5
OM = 0.30
T0S = 4.35e17
SIG = 0.020
R, W = 1.5, 1.
RAD = 4480*np.pi/3
TP = 5.391247e-44
MPC_KM = 3.0856775814913673e19
C_KMS = 299792.458
RD = 147.0  # chosen scale in Mpc, only used for the noisy illustration
Z,DH,SD = np.loadtxt(ROOT/'desi_dr2_radial.csv',delimiter=',',skiprows=1,usecols=(1,2,3)).T
A = 1/(1+Z)

def age(om=OM,orad=OR):
    return quad(lambda a:a/math.sqrt(orad+om*a+(1-om-orad)*a**4),
                0.,1.,epsabs=1e-14,epsrel=5e-14)[0]

def S(a,om=OM,orad=OR):
    return orad+om*a+(1-om-orad)*a**4

class Transfer:
    """F_j=E^(j+1) a^(j-3) integral a_e^3 (eta-eta_e)^j dt_e.
    G_j inserts A_e/M, M=K*t (or sigma^2 in stationary mode).
    c=Cov(X,Y)/M, v=Var(Y)/M, X=zeta/(3H_ref^2), Y=U/(3H_ref^2).
    Fixed n=ln a. Geometry is initialized by asymptotic radiation values.
    """
    def __init__(self,om=OM,orad=OR,profile='linear',n0=-40.,rtol=3e-12):
        assert profile in ('linear','constant','reduced')
        self.om,self.orad,self.profile,self.n0,self.rtol=om,orad,profile,n0,rtol
        self.t0=age(om,orad)
        self.growing=profile!='constant'
        self.K=SIG**2/self.t0
        y=[.5]+[beta(5,i+1) for i in range(4)]
        y+=[beta(7 if self.growing else 5,i+1) for i in range(4)]
        y+=[2*RAD/9,8*RAD/9] if self.growing else [0.,0.]
        sol=solve_ivp(self.rhs,(n0,0.),y,method='DOP853',dense_output=True,
                      rtol=rtol,atol=rtol*1e-5,max_step=.16)
        assert sol.success,sol.message
        self.sol=sol.sol
        assert abs(self.at(0)['t']-self.t0)<5e-11

    def fields(self,n,y):
        a=math.exp(n)
        e2a4=S(a,self.om,self.orad)
        ell=-(4*self.orad+3*self.om*a)/(2*e2a4)
        t=y[0]*a*a/math.sqrt(e2a4)
        m=1/y[0] if self.growing else 0.
        p=(16*math.pi/3)*y[8]/y[4]**2
        g=3*y[3]/y[4]+2*ell
        h=4+2*ell
        return t,ell,m,p,g,h

    def rhs(self,n,y):
        t,l,m,p,g,h=self.fields(n,y)
        d=np.empty(11)
        d[0]=1+l*y[0]
        factor=1.
        if self.profile=='reduced':
            # Reduced Zeno equation only, as a cross-check at fixed kappa.
            T=self.K*t*(2+R)/(R*W**2)
            assert T<.05
            b=1+R/2
            de=T/b
            for _ in range(4):
                de-=(-math.log1p(-de)+R*de/2-T)/(1/(1-de)+R/2)
            factor=b*de*(1-de)/T
        for j in range(4):
            rate=j-3+(j+1)*l
            d[1+j]=(j*y[j] if j else 1.)+rate*y[1+j]
            d[5+j]=(j*y[j+4] if j else factor)+(rate-m)*y[5+j]
        d[9]=4*p-(h+g+m)*y[9]
        d[10]=8*y[9]-(2*h+m)*y[10]
        return d

    def at(self,n):
        assert self.n0 <= n <= 0
        y=self.sol(n)
        t,_,_,p,g,h=self.fields(n,y)
        M=self.K*t if self.growing else SIG**2
        a=math.exp(n)
        E2=S(a,self.om,self.orad)/a**4
        V=4*math.pi*y[4]/(3*E2**2)
        return dict(n=n,z=math.expm1(-n),t=t,V=V,g=g,h=h,P=M*p,c=M*y[9],v=M*y[10],
                    rmsX=math.sqrt(M*p),rmsY=math.sqrt(M*y[10]),meanA=M*y[8]/y[4])
    def at_z(self,z):
        return self.at(-math.log1p(z))

    def covY(self,ns):
        """Ordered two-time covariance. Future shells are orthogonal to the past."""
        ns=np.asarray(ns)
        assert np.all(np.diff(ns)>0)
        K=np.zeros((len(ns),len(ns)))
        def cross(n,x):
            g,h=self.fields(n,self.sol(n))[-2:]
            return [-g*x[0],4*x[0]-h*x[1]]
        for i,n in enumerate(ns):
            u=self.at(n)
            K[i,i]=u['v']
            if i+1<len(ns):
                sol=solve_ivp(cross,(n,ns[-1]),[u['c'],u['v']],t_eval=ns[i+1:],
                              method='DOP853',rtol=self.rtol,atol=u['v']*1e-15,max_step=.04)
                assert sol.success
                K[i,i+1:]=K[i+1:,i]=sol.y[1]
        assert np.linalg.eigvalsh(K).min()>0
        return K

    def intervals(self):
        D=np.zeros((3,6))
        means=[]
        ivols=[]
        for i in range(3):
            a,b=A[2*i:2*i+2]
            D[i,2*i:2*i+2]=np.array([-1.,1.])/(b**4-a**4)
            avg=lambda f: quad(lambda x:4*x**3*f(self.at(math.log(x))),a,b,
                        epsabs=1e-15,epsrel=1e-10)[0]/(b**4-a**4)
            means.append(avg(lambda p:p['meanA']))
            ivols.append(avg(lambda p:1/p['V']))
        k=self.covY(np.log(A))
        m=S(A,self.om,self.orad)
        # Signal in units of (H_* r_d / c)^2
        covYscaled=k*np.outer(m,m)
        cov=D@covYscaled@D.T
        for i,j in [(0,1),(0,2),(1,2)]:
            direct=(8*math.pi/3)**2*means[i]*ivols[j]
            assert abs(cov[i,j]/direct-1)<2e-7
        return dict(pair_meanA=means,ratio=means[0]/means[1],
                    ratio_from_response=cov[0,2]/cov[1,2],cov_slopes_scaled=cov,
                    cov_Y=k,signal_scaled=covYscaled)

def independent(om,nodes=128):
    """No moment ODE. Direct Gaussian quadrature, with analytic distance
    variable b=sqrt(Or+Om*a) resolving the radiation/matter transition.
    Use b_e as integration variable; nested quadratures yield t_e and radii.
    """
    x,w=leggauss(nodes)
    b0=math.sqrt(OR)
    def rule(lo,hi):
        half=np.asarray(hi-lo)[...,None]/2
        return np.asarray(lo)[...,None]+(1+x)*half,w*half
    def a(b):
        return (b*b-OR)/om
    def eta_jac(b):
        return (2/om)*b/np.sqrt(S(a(b),om))
    def mean(aobs):
        top=np.sqrt(OR+om*aobs)
        b,m=rule(b0,top)
        b1,w1=rule(b0,b)
        age_e=(a(b1)*eta_jac(b1)*w1).sum(axis=-1)
        b2,w2=rule(b,top)
        radius=(eta_jac(b2)*w2).sum(axis=-1)
        volume=m*eta_jac(b)*a(b)**4*radius**3
        return np.dot(volume,age_e)/volume.sum()
    result=[]
    for lo,hi in A.reshape(3,2):
        u,v=rule(lo,hi)
        result.append(np.dot(v*4*u**3,[mean(aobs) for aobs in u])/(hi**4-lo**4))
    return dict(cone_age=result,ratio=result[0]/result[1])

def radial_test(model,steady,observables):
    """Fixed-reference Gaussian example, all six radial measurements.
    Conditional on a fixed ruler and background. No bin pair is used twice.
    No search over backgrounds, random seeds, or amplitude.
    The large-amplitude stress example is excluded from this linear test.
    """
    s=.002
    hstar=MPC_KM*model.t0/T0S
    scale=(hstar*RD/C_KMS)**2
    ref=A**2/np.sqrt(S(A)*scale)
    noise=np.diag(SD**2)
    raw=observables['cov_Y']*(s/SIG)**2
    cov=raw*np.outer(ref,ref)/4
    sig=np.sqrt(np.diag(cov))
    rel=sig/ref
    res=DH-ref
    def score(V):
        L=cholesky(V,lower=True)
        Q=float(np.sum(np.linalg.solve(L,res)**2))
        return Q,2*np.log(L.diagonal()/SD).sum()
    q0,_=score(noise)
    q1,dlogdet=score(noise+cov)
    target=3 # most precise fractional radial uncertainty in the six-bin table
    assert np.argmin(SD/DH)==target
    stat_gain=steady.at_z(Z[target])['rmsY']/SIG
    stationary_sigma=2*rel[target]/stat_gain
    stat_limit=.000111695
    total=math.sqrt(8*RAD/9)
    inherited=(43/7)*math.sqrt(20*RAD/27)
    peak=minimize_scalar(lambda n:-model.at(n)['rmsY']*s/SIG,
                    bounds=(-np.log1p(2.33),0.),method='bounded')
    # Exact micro envelope propagated through positive kernels for the
    # amplitude-free interval ratio. For t_e in the cone:
    # A(t_e)/K >= (1-L) * (t_e - H_* tP/(2B)).
    # Use the common upper age t0, a conservative loss for both I and J.
    def bracket(norm):
        B=1+R/2
        T=norm**2*(2+R)/(R*W**2)
        eps2=T*TP/(16*T0S)
        low=(1-T/B)*(1-T/B-4*eps2/B)
        mu=np.array(observables['pair_meanA'])/model.K
        loss=low*(1-(model.t0/T0S)*TP/(2*B*mu))
        return [observables['ratio']*loss[0],observables['ratio']/loss[1]]
    return dict(Hstar_km_s_Mpc=hstar,rd_Mpc=RD,sigma_worked=s,
                DH_ref=ref,sd_signal=sig,sd_signal_over_sd_observation=sig/SD,
                fractional_radial_rms=rel,noise_cov=noise,signal_cov=cov,
                score_null=q0,score_worked=q1,logdet_increment=dlogdet,
                twice_logL_relative_to_null=q0-q1-dlogdet,
                z_anchor=Z[target],target_Y=2*rel[target],
                stationary_gain=stat_gain,stationary_sigma_same_Y=stationary_sigma,
                stationary_over_endpoint=stationary_sigma/stat_limit,
                stationary_N_same_Y=43/7*math.sqrt(RAD*397)*stationary_sigma,
                stationary_Y_at_endpoint=stat_gain*stat_limit,
                linear_inherited_N=inherited*s/math.sqrt(T0S),
                linear_total_N=43/7*total*s/math.sqrt(T0S),
                linear_kappa_per_s=s**2/T0S,
                max_Y_below_z2p33=-peak.fun,
                exact_micro_ratio_bracket=bracket(s),
                exact_micro_ratio_bracket_larger=bracket(SIG),
                raw_rms_Y_at_bins=2*rel)

def main():
    m=Transfer()
    u=m.intervals()
    direct=independent(OM)
    assert abs(direct['ratio']-u['ratio'])<2e-9
    zlist=[1090.,*Z,0.]
    tau=[m.at_z(z) for z in zlist]
    # Ideal radiation age match. Matter effects at t_B=1s are tiny in the
    # smooth reference; thermal history across thresholds is not modeled.
    kappa=SIG**2/T0S
    P1=RAD*kappa/3
    kB95=((.059/ndtri(.525))**2-.092**2)/((43/7)**2*20*RAD/27)
    nB=.5*math.log(2*math.sqrt(OR)*m.t0/T0S)
    bbn=dict(kappa_per_s=kappa,ideal_rad_n_at_1s=nB,
        inherited_N=(43/7)*math.sqrt(20*P1/9),total_N=(43/7)*math.sqrt(8*P1/3),
        compressed_endpoint_linear_kappa_tauB=kB95,reference_1s=m.at(nB))
    steady=Transfer(profile='constant',n0=nB-50)
    sc=steady.intervals()
    assert abs(sc['ratio_from_response']-1)<1e-7
    comparison=dict(ratio=sc['ratio'],constant_N_perp_50=43/7*SIG*math.sqrt(RAD*397),
        constant_Y_today=steady.at(0)['rmsY'],
        constant_Y_at_v20_endpoint=steady.at(0)['rmsY']*1.11695e-4/SIG)
    finer=Transfer(n0=-48.,rtol=3e-13)
    dev=max(abs(p['rmsY']/finer.at(p['n'])['rmsY']-1) for p in tau)
    assert dev<1e-9
    red=Transfer(profile='reduced')
    assert abs(red.at(0)['rmsY']/m.at(0)['rmsY']-1)<.001
    rad=Transfer(om=0,orad=1.)
    for n in [-20.,-6.,0.]:
        t=rad.at(n)
        assert abs(t['v']/(8*RAD*t['t']*rad.K/9)-1)<1e-10
    check=rad.covY([-1,0])
    assert abs(check[0,1]/np.sqrt(check[0,0]*check[1,1])-
               (5*np.exp(-1)-np.exp(-5))/4)<1e-10
    scan={str(o):independent(o,72)['ratio'] for o in [.25,.30,.35,1-OR]}
    # Independent dust normalization from the power-law cone and drift.
    dust_P=64*math.pi**2/(9*(2/3)**4*36*math.pi*3*beta(9,4))*beta(12,4)/beta(9,4)
    dust_R=dust_P*(4/(1.5+3+1))*8/(1.5+2)
    assert abs(dust_R/(253440*math.pi/637)-1)<1e-13
    matter=Transfer(om=1-OR)
    dust=dict(rmsY_today_pure=SIG*math.sqrt(dust_R),
              rmsY_with_radiation={str(z):matter.at_z(z)['rmsY'] for z in [1090.,2.,1.,.5,0.]})
    assert abs(dust['rmsY_today_pure']-matter.at(0)['rmsY'])<1e-5
    result=dict(dust=dust,reference=dict(Om=OM,Or=OR,OL=1-OM-OR,t0_Hstar=m.t0,
         t0_s=T0S,sigma_linear=SIG),bbn=bbn,epochs=tau,
         stationary=comparison,radial=u,independent=direct,robustness=scan,
         reduced_slow=dict(today=red.at(0),ratio=red.intervals()['ratio']),
         dr2_radial=radial_test(m,steady,u),convergence=dev)
    with (ROOT/'transfer.json').open('w') as f:
        json.dump(result,f,indent=2,default=lambda x:x.tolist(),allow_nan=False)
    with (ROOT/'epochs.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['z','age_s','rms_X','rms_Y','rms_Y_per_sigma_lin','mean_cone_age_s'])
        for p in tau:
            wr.writerow([round(p['z'],6),p['t']*T0S/m.t0,p['rmsX'],p['rmsY'],p['rmsY']/SIG,p['meanA']/kappa])
    print('BBN',bbn,'constant',comparison)
    print('DR2',direct,scan,'reduced',result['reduced_slow'])
    print('Radial example',result['dr2_radial']['twice_logL_relative_to_null'],'step check',dev)

if __name__=='__main__':
    main()

