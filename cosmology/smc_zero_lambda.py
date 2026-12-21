"""Nonlinear importance sampling of WESH-Z0 histories on the finite mesh.

Only the proposal uses a tangent. All likelihoods and all p/q ratios are
evaluated for the actual innovations, including a zero weight for paths
which fail to reach the observer. No likelihood is assigned to a fit mode.
"""
from hashlib import sha256
import numpy as np
from scipy.special import logsumexp
from .coupled_zero_lambda import Grid,GYR
from .zero_observations import Observations


def seed_for(label):
    return int.from_bytes(sha256(label.encode()).digest()[:8],'big')


def grouped(grid):
    # Coarsen only the deterministic pilot. Every innovation is restored
    # before the stochastic integral. Normalized groups are orthonormal.
    n=grid.n[:-1]
    g=np.where(n<-9.,0,np.where(n<-1.25,1+np.floor((n+9.)*4),
                32+np.floor((n+1.25)*32))).astype(int)
    ix=np.repeat(g,2)
    B=np.eye(ix.max()+1)[ix].T[1:]
    B=B[np.sum(B,axis=1)>0.]
    return np.pad(B/np.linalg.norm(B,axis=1)[:,None],((0,0),(3,0)))


class Bridge:
    def __init__(self,grid,kappa):
        self.grid=grid
        self.k=kappa
        self.obs=Observations(grid.late,grid.wb,grid.wcb)

    def evaluate(self,z):
        p=self.grid.run(z,self.k)
        return p.residual(self.obs),p.alive

    def linearize(self,z,B):
        r=self.evaluate(z)[0][0]
        eps=1.e-5*np.sqrt(1.e-21/self.k)
        y,ok=self.evaluate(z+eps*B)
        if not ok.all():
            raise ArithmeticError('Unstable expansion point')
        return r,(y-r).T/eps

    def pilot(self,steps=14):
        B=grouped(self.grid)
        x=np.zeros(len(B))
        for it in range(steps):
            z=x@B
            r,J=self.linearize(z,B)
            # Relax the angle only during the deterministic optimization.
            fac=min(1.,.02*2**it)
            r[0]*=fac
            J[0]*=fac
            step=np.linalg.solve(np.eye(len(B))+J.T@J,-x-J.T@r)
            tries=x+(.5**np.arange(9))[:,None]*step
            rr,ok=self.evaluate(tries@B)
            rr[:,0]*=fac
            vals=(rr*rr).sum(1)+(tries[ok]**2).sum(1)
            if len(vals) and vals.min()<x@x+r@r:
                x=tries[ok][vals.argmin()]
            elif fac==1.:
                break
        return x@B

    def train(self,initial=None):
        z=self.pilot() if initial is None else initial.copy()
        eye=np.eye(len(z))
        for it in range(4):
            r,J=self.linearize(z,eye)
            if it==3:
                break
            v=J.T@np.linalg.solve(np.eye(len(J))+J@J.T,J@z-r)
            tries=z+(.5**np.arange(8))[:,None]*(v-z)
            rr,ok=self.evaluate(tries)
            val=(rr*rr).sum(1)+(tries[ok]**2).sum(1)
            if not len(val) or val.min()>=r@r+z@z-1.e-6:
                break
            z=tries[ok][val.argmin()]
        self.mode=z
        self.r=r
        self.J=J
        self.prepare()
        return self

    def prepare(self):
        # A = I + J_rest.T J_rest. Conditional on the linear angle,
        # u lies in ker(g) and e is an A-unit independent direction.
        g=self.J[0]
        _,s,V=np.linalg.svd(self.J[1:],full_matrices=False)
        self.V=V
        self.logdet=.5*np.log1p(s*s).sum()
        self.shrink=(1+s*s)**(-.5)-1.
        w=g-((g@V.T)*s**2/(1.+s**2))@V
        self.slope=np.sqrt(w@g)
        self.e=w/self.slope
        self.g=g
        # A-orthonormal directions in the tangent hyperplane. Condition
        # the informative ones on each draw of the unresolved innovations.
        Ve=V@self.e
        K=(s/np.sqrt(1+s*s))[:,None]*V-(s*Ve)[:,None]*(self.e+((self.e@V.T)*(np.sqrt(1+s*s)-1))@V)
        _,score,O=np.linalg.svd(K,full_matrices=False)
        O=O[score>.32]
        D=O+((O@V.T)*self.shrink)@V
        self.D=np.vstack([D,self.e])
        self.O=O
        self.JD=self.D@self.J.T
        self.invh=np.ones(len(self.D))
        self.invh[-1]=1./(1.+self.slope**2)
        assert np.max(abs(D@g))<1.e-6

    def angle(self,z):
        p=self.grid.run(z,self.k)
        return (self.obs.angle_mean-100.*p.rs/p.chi_star)/self.obs.angle_sd

    def center(self,z,iters=4):
        # Secant search builds a proposal only. Unsuccessful searches
        # keep a full support proposal, so there is no success conditioning.
        x=np.zeros(len(z))
        m=np.full(len(z),self.slope)
        r=self.angle(z)
        for i in range(iters):
            valid=np.isfinite(r)
            step=np.where(valid,-r/m,-.5*(i+1))
            step=np.clip(step,-5.,5.)
            active=(abs(step)*m>.03)
            if not active.any():
                break
            b=x[active]+step[active]
            new=self.angle(z[active]+b[:,None]*self.e)
            old=r[active]
            der=(new-old)/step[active]
            m[active]=np.where(np.isfinite(der)&(der>0),
                               np.clip(der,.08*self.slope,12*self.slope),m[active])
            bad=~np.isfinite(new)&np.isfinite(old)
            x[active]=np.where(bad,x[active],b)
            r[active]=np.where(bad,old,new)
            m[active]*=np.where(bad,2.,1.)
        width=1.15/np.sqrt(1.+m*m)
        width=np.where(np.isfinite(r),width*(1+np.minimum(8.,abs(r))),1.)
        return x,width

    def propose(self,rng,count):
        xi=rng.normal(size=(count,len(self.mode)))
        y=xi+((xi@self.V.T)*self.shrink)@self.V
        t=(y@self.g)/self.slope
        u=y-t[:,None]*self.e
        sq=(xi*xi).sum(1)-t*t
        high=xi@self.O.T
        base=self.mode+u-high@self.D[:-1]
        a=np.zeros((len(base),len(self.D)))
        nit=3 if self.k<1.6e-21 else (5 if self.k<5.e-21 else 9)
        for it in range(nit):
            loc=base+a@self.D
            rr,ok=self.evaluate(loc)
            grad=loc[ok]@self.D.T+rr@self.JD.T
            a[ok]-=(1. if nit==3 else .85)*np.clip(grad*self.invh,-10.,10.)
            a[~ok]*=.5
        z=base+(high+a[:,:-1])@self.D[:-1]
        x,width=self.center(z+a[:,-1,None]*self.e)
        x+=a[:,-1]
        norm=rng.normal(size=count)
        z+=(x+width*norm)[:,None]*self.e
        # det(A)^(-1/2) is the volume element of the full
        # A-orthonormal basis [ker g, e].
        ratio=.5*(sq+norm*norm-(z*z).sum(1))-self.logdet+np.log(width)
        return z,ratio

    def draw(self,rng,count):
        z,lq=self.propose(rng,count)
        p=self.grid.run(z,self.k)
        r=p.residual(self.obs)
        lp=np.full(count,-np.inf)
        lp[p.alive]=self.obs.log_norm-.5*(r*r).sum(1)
        return lp+lq,lp,z,p


def diagnostic(logw,blocks=16):
    """Fixed sample sizes. Bias correction acts on log L only."""
    a=np.asarray(logw)
    if a.ndim!=1 or len(a)%blocks or not np.isfinite(a.max()):
        raise ValueError('Need equally sized groups with some positive weight')
    m=a.max()
    wt=np.exp(a-m)
    t=wt.sum()
    w=wt/t
    b=wt.reshape(blocks,-1).mean(1)
    leave=(b.sum()-b)/(blocks-1)
    if np.min(leave)<=0.:
        raise ArithmeticError('Single populated block')
    l=np.log(wt.mean())
    jk=(blocks-1)*(l-np.log(leave).mean())
    se=np.std(np.log(leave))*np.sqrt(blocks-1)
    ess=1./(w@w)
    return dict(logL=m+l,ess=ess,max_weight=w.max(),finite=int((a>-np.inf).sum()),
                logL_jack=m+l+jk,jensen_jk=jk,jensen_delta=.5*(1/ess-1/len(a))*len(a)/(len(a)-1),
                se_jack=se,group_logL=(m+np.log(b)).tolist())


def evaluate_point(job):
    wb,wcb,kappa,refine,count,tag=job
    grid=Grid(wb,wcb,refine=refine)
    bridge=Bridge(grid,kappa).train()
    seed=seed_for(f'{tag} {wb:.14g} {wcb:.14g} {kappa:.14g} {refine}')
    rng=np.random.default_rng(seed)
    top=-np.inf
    output=[]
    j=np.argmin(abs(grid.late+np.log1p(.510)))
    for i in range(0,count,256):
        a,b,z,p=bridge.draw(rng,min(256,count-i))
        late=(p.q0<0.) & (p.h0>100./(p.invE[:,j]*1.51))
        if b.max()>top:
            ib=np.argmax(b)
            best=z[ib].copy()
            top=b[ib]
        output.append(np.column_stack([a,p.h0,p.age/GYR,p.q0,p.q0<0.,late,p.dn]))
    rows=np.vstack(output)
    a=rows[:,0]
    stats=diagnostic(a)
    w=np.exp(a-logsumexp(a))
    ok=np.isfinite(a)
    means=w[ok]@rows[ok,1:]
    stats.update(wb=float(wb),wcb=float(wcb),kappa=float(kappa),refine=refine,N=count,seed=seed,
                 max_cond_logL=top,mean_h0=means[0],mean_age_Gyr=means[1],
                 mean_q0=means[2],p_acc_data=means[3],p_late_data=means[4],mean_dN=means[5])
    return stats,best


def rerun_best(row,best):
    g=Grid(row['wb'],row['wcb'],refine=row['refine'])
    obs=Observations(g.late,g.wb,g.wcb)
    p=g.run(best,row['kappa'],all_knots=True)
    r=p.residual(obs,direct=True)[0]
    np.testing.assert_allclose(obs.log_norm-.5*r@r,row['max_cond_logL'],rtol=0.,atol=1.e-7)
    return dict(H0=float(p.h0[0]),age_Gyr=float(p.age[0]/GYR),q0=float(p.q0[0]),
                dN=float(p.dn[0]),rs_Mpc=float(p.rs[0]*2997.92458),rd_Mpc=float(p.rd[0]*2997.92458),
                theta100=float(100.*p.rs[0]/p.chi_star[0]),
                chi2_terms=[float(t@t) for t in (r[:3],r[3:16],r[16:18],r[18:])])


class Innovations:
    """Expose the Gaussian driver of the deterministic importance transport."""
    def __init__(self,x):
        self.x=x
        self.i=0

    def normal(self,size):
        self.i+=1
        z=self.x[:,:-1] if self.i==1 else self.x[:,-1]
        if z.shape!=np.empty(size,dtype=np.int8).shape or self.i>2:
            raise ValueError('Check bridge input')
        return z


def potential(bridge,x):
    return bridge.draw(Innovations(x),len(x))[0]


def anneal(bridge,seed,schedule,N=768):
    """Fixed-schedule SMC in independent Gaussian coordinates.

    Intermediate density phi(x)*exp(beta*potential(x)). The normalizer
    estimate multiplies pre-resampling mean weights. Independent random
    offsets make stratified resampling unbiased. A reversible Gaussian AR
    proposal followed by Metropolis preserves each tempered distribution.
    """
    g=np.random.default_rng(seed)
    x=g.normal(size=(N,1+len(bridge.mode)))
    l=potential(bridge,x)
    loghat=0.
    previous=0.
    info=[]
    labels=np.arange(N)
    for beta in schedule:
        assert previous<beta<=1.
        a=(beta-previous)*l
        c=logsumexp(a)
        if not np.isfinite(c):
            raise ArithmeticError('No live particles')
        w=np.exp(a-c)
        loghat+=c-np.log(N)
        ess=1./(w@w)
        acceptance=[]
        if beta<1.:
            cumulative=w.cumsum()
            cumulative[-1]=1.
            idx=np.searchsorted(cumulative,(np.arange(N)+g.random(N))/N,side='right')
            labels=labels[idx]
            x,l=x[idx],l[idx]
            # Dimensions and schedule are fixed before the production draws.
            scale=(.65 if bridge.k<2.e-20 else .33)
            rho=min(.98,scale*(.2/(.02+beta))**.45)
            for _ in range(1+int(beta>=.5)):
                trial=sqrt_one_minus(rho)*x+rho*g.normal(size=x.shape)
                val=potential(bridge,trial)
                take=np.log(g.random(N))<beta*(val-l)
                x[take]=trial[take]
                l[take]=val[take]
                acceptance.append(float(take.mean()))
        info.append([beta,float(ess),int(len(np.unique(labels))),acceptance])
        previous=beta
    assert previous==1.
    return float(loghat),info


def sqrt_one_minus(x):
    return np.sqrt((1.-x)*(1.+x))


if __name__=='__main__':
    from .zero_scan import main
    main()
