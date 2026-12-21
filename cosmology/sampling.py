"""Low-dimensional inference on explicit normalized physical priors.

Pilot importance draws adapt a defensive Student-t mixture in unit-box
coordinates. Freeze it before both the randomized Sobol evidence runs
and four independent independence-Metropolis chains. All proposals outside
the prior contribute zero to Z and count towards the integration denominator.
"""
import numpy as np
from scipy.special import gammaincinv, gammaln, logsumexp, ndtri
from scipy.stats import rankdata, qmc


def prior_fraction(lower, upper, model):
    """Fraction retained by w0 + wa < -0.5, by the area of a clipped rectangle."""
    if model != "w0waCDM":
        return 1.
    a,b = (np.asarray(upper)-np.asarray(lower))[-2:]
    t = -.5 - np.sum(lower[-2:])
    if t >= a+b:
        return 1.
    if t <= 0.:
        raise ValueError("Empty CPL prior")
    return (t*t-max(0.,t-a)**2-max(0.,t-b)**2)/(2*a*b)


class _Mixture:
    """Continuous density in the unit coordinates. Component zero is the box."""
    df = 7.

    def __init__(self, parts):
        self.parts = []
        self.prob = np.array([p for p,_,_ in parts],float)
        self.prob /= self.prob.sum()
        self.dim = d = len(parts[1][1])
        nu = self.df
        for prob,(_,mu,cov) in zip(self.prob[1:],parts[1:]):
            L = np.linalg.cholesky(cov+1.e-16*np.eye(d))
            lognorm = (np.log(prob)+gammaln(.5*(nu+d))-gammaln(.5*nu)
                       -.5*d*np.log(nu*np.pi)-np.log(L.diagonal()).sum())
            self.parts.append((mu,L.T,np.linalg.inv(L.T),lognorm))

    def draw(self,u):
        # The first variate selects the component. Remaining variates
        # are independent Gaussian and chi-square quantiles for Student-t.
        k = np.searchsorted(np.cumsum(self.prob)[:-1],u[:,0])
        x = u[:,1:-1].copy()
        for j,(mu,root,_,_) in enumerate(self.parts,1):
            ix = k == j
            v = u[ix]
            scale = np.sqrt(.5*self.df/gammaincinv(.5*self.df,v[:,-1:]))
            x[ix] = mu + (ndtri(v[:,1:-1]) @ root)*scale
        return x

    def logpdf_inside(self,x):
        logq = np.full(len(x),np.log(self.prob[0]))
        for mu,_,invroot,constant in self.parts:
            r2 = (((x-mu) @ invroot)**2).sum(1)
            logq = np.logaddexp(logq,constant-.5*(self.df+self.dim)*np.log1p(r2/self.df))
        return logq


def _fit(x,lw,axis):
    """Flatten excessively concentrated pilot weights only while adapting.

    A global component covers the cloud. Four local ellipsoids follow
    nonlinear ridges and skew in the variance or equation-of-state coordinate.
    """
    ok = np.isfinite(lw)
    x,lw = x[ok],lw[ok]
    if len(x)<32:
        raise ArithmeticError("Too few finite draws for proposal fitting")
    lw = lw-lw.max()
    def weights(beta):
        p = np.exp(lw*beta)
        return p/p.sum()
    w = weights(1.)
    ess = 1/(w@w)
    if ess < 80:
        lo,hi = 0.,1.
        for _ in range(32):
            mid = .5*(lo+hi)
            w = weights(mid)
            if w@w > 1/80:
                hi = mid
            else:
                lo = mid
        w = weights(lo)

    def moments(v):
        v = v/v.sum()
        m = v@x
        c = ((x-m).T*v) @ (x-m)
        return m,(c+c.T)/2
    m,c = moments(w)
    parts = [(.025,None,None),(.45,m,c)]
    order = np.argsort(x[:,axis])
    position = np.empty_like(w)
    position[order] = np.cumsum(w[order])-.5*w[order]
    for j in range(4):
        v = w*((position>=j/4)&(position<(j+1)/4))
        if v.sum() > 0.:
            loc,cov = moments(v)
            parts.append((.525*v.sum(),loc,1.1*cov+.02*c))
    return _Mixture(parts),ess


def _diagnostics(values):
    """Rank-normalized split and folded split R-hat, bulk ESS via paired lags."""
    n = values.shape[1]//2
    s = np.concatenate((values[:,:n,:],values[:,-n:,:]),axis=0)
    total = len(s)*n
    def ranks(y):
        r = rankdata(y.reshape(total,-1),axis=0).reshape(y.shape)
        return ndtri((r-.375)/(total+.25))

    def summaries(y):
        means = y.mean(1)
        w = y.var(axis=1,ddof=1).mean(0)
        var = (1-1/n)*w+means.var(axis=0,ddof=1)
        rhat = np.sqrt(np.divide(var,w,out=np.full_like(w,np.inf),where=w>0))
        return rhat,var,w
    z = ranks(s)
    r,var,w = summaries(z)
    folded = summaries(ranks(abs(s-np.median(s,axis=(0,1)))))[0]
    spec = np.fft.rfft(z-z.mean(axis=1,keepdims=True),n=2*n,axis=1)
    ac = np.fft.irfft(abs(spec)**2,n=2*n,axis=1)[:,:n].mean(0)/n
    rho = 1+np.divide(ac-w,var,out=np.zeros_like(ac),where=var>0)
    rho[0] = 1.
    pairs = rho[:n//2*2].reshape(-1,2,s.shape[-1]).sum(1)
    tau = -1+2*np.maximum(np.minimum.accumulate(pairs,axis=0),0).sum(0)
    return np.maximum(r,folded),total/np.maximum(tau,1.)


def sample(loglike, lower, upper, model, start=None, scales=None, seed=0,
           max_rounds=3, pilot_rounds=8, pilot_power=11, power=12, reps=8,
           steps=2048, burn=512, batch=512):
    """Vectorized physical log likelihood. Return weighted IS draws and MH chains.

    Physical ordering: h, omega_b, omega_cb, then sigma or (w0,wa).
    The uniform prior is normalized over the box or its triangular CPL cut.
    The evidence standard error uses independent randomized Sobol replicates.
    MH convergence checks include log likelihood as well as coordinates.
    """
    low,high = np.asarray(lower,float),np.asarray(upper,float)
    span = high-low
    d = len(low)
    if (np.any(span<=0) or not np.isfinite(span).all() or reps<2 or steps<32
            or max_rounds<1 or batch<1 or pilot_rounds<1 or burn<0):
        raise ValueError("Invalid bounds or simulation controls")
    frac = prior_fraction(low,high,model)
    seeds = np.random.SeedSequence(seed).spawn(pilot_rounds+reps+4)
    if start is None:
        start = (low+high)*.5
    centers = (np.atleast_2d(start)-low)/span
    spread = .12*np.ones(d) if scales is None else np.asarray(scales)/span
    proposal = _Mixture([(.25,None,None)]+[(.75/len(centers),m,np.diag(spread**2))
                                          for m in centers])
    neval = 0
    def evaluate(u):
        nonlocal neval
        x = proposal.draw(np.clip(u,1.e-15,1-1.e-15))
        valid = np.all((x>=0.)&(x<=1.),axis=1)
        p = low+x*span
        if model=="w0waCDM":
            valid &= p[:,-2]+p[:,-1]<-.5
        p,x = p[valid],x[valid]
        ll = np.empty(len(x))
        for i in range(0,len(x),batch):
            block = p[i:i+batch]
            a = np.asarray(loglike(block))
            if a.shape != (len(block),) or np.any(np.isnan(a)) or np.any(np.isposinf(a)):
                raise ArithmeticError("Invalid log likelihood output")
            ll[i:i+batch] = a
        neval += len(x)
        return x,p,ll,ll-proposal.logpdf_inside(x)-np.log(frac)

    def sobol(i,power):
        sampler = qmc.Sobol(d+2,scramble=True,seed=int(seeds[i].generate_state(1)[0]))
        return evaluate(sampler.random_base2(power))
    history = []
    for i in range(pilot_rounds):
        x,_,_,lw = sobol(i,pilot_power)
        proposal,ess = _fit(x,lw,d-1 if d>3 else 0)
        history.append(ess)

    # Freeze proposal here. No tuning on the evidence or chain streams.
    blocks = [sobol(i+pilot_rounds,power) for i in range(reps)]
    rz = np.array([logsumexp(b[3])-power*np.log(2.) for b in blocks])
    logz = logsumexp(rz)-np.log(reps)
    if not np.isfinite(logz):
        raise ArithmeticError("Zero total evidence weight")
    err = np.exp(rz-logz).std(ddof=1)/np.sqrt(reps)
    points,ll,lw = (np.concatenate([b[i] for b in blocks]) for i in [1,2,3])
    weights = np.exp(lw-logsumexp(lw))
    ess = 1/(weights@weights)

    # Discard out-of-domain proposals before the independence MH update.
    # This conditions q on the prior domain. Its normalization cancels in
    # the ratio. Proposal streams and uniforms differ for all four chains.
    rng = [np.random.default_rng(s) for s in seeds[-4:]]
    chains = np.empty((4,0,d+1))
    accepted = np.zeros(4)
    states = [None]*4
    for i in range(max_rounds):
        count = steps if not i else chains.shape[1]
        chunk = np.empty((4,count,d+1))
        for j,g in enumerate(rng):
            warm = burn if not i else 0
            todo = count+warm
            idx = -warm
            while todo:
                _,p,f,l = evaluate(g.random((min(todo+32,batch),d+2)))
                for a,b,v,logu in zip(p,f,l,np.log(1.-g.random(len(l)))):
                    if states[j] is None and not np.isfinite(v):
                        continue
                    if states[j] is None or logu < v-states[j][0]:
                        states[j] = v,np.r_[a,b]
                        accepted[j] += idx>=0
                    if idx>=0:
                        chunk[j,idx] = states[j][1]
                    idx += 1
                    todo -= 1
                    if todo==0:
                        break
        chains = np.concatenate((chains,chunk),axis=1)
        rh,bulk = _diagnostics(chains)
        if np.max(rh)<1.01 and np.min(bulk)>400:
            break

    return dict(points=points,loglike=ll,weights=weights,chains=chains[:,:,:d],
                chain_loglike=chains[:,:,-1],rhat=rh[:d],rhat_loglike=rh[-1],
                bulk_ess=bulk,ess=ess,logz=logz,logz_se=err,logz_reps=rz,
                acceptance=accepted/chains.shape[1],evaluations=neval,
                prior_fraction=frac,pilot_ess=np.array(history),
                converged=bool(np.max(rh)<1.01 and np.min(bulk)>400))


def analytic_check():
    """End-to-end checks with known finite-prior evidence and posterior means."""
    from scipy.special import ndtr
    from scipy.integrate import quad

    def check(label, result, truth):
        err = result["logz_se"]
        print(label, "logZ", result["logz"], "SE", err, "exact", truth,
              "ESS", result["ess"], "Rhat max",
              max(*result["rhat"],result["rhat_loglike"]))
        if abs(result["logz"]-truth)>max(6*err,.005) or not result["converged"]:
            raise AssertionError("Analytic sampling check failed")

    low = np.array([.56,.020,.126,0.])
    high = np.array([.8,.0245,.158,.002])
    m = np.array([.68,.02233,.1423,0.])
    sd = np.array([.006,.0001,.001,4.e-6])
    corr = -.989
    def gaussian(x):
        a,b,c,d = ((x-m)/sd).T
        return -.5*(a*a+b*b+(c-corr*a)**2/(1-corr**2)+d*d)
    result = sample(gaussian,low,high,"WESH-C",m,[.01,.0002,.0012,5.e-5])
    lo,hi = (low-m)/sd,(high-m)/sd
    def density(a):
        lower,upper = (np.array([lo[2],hi[2]])-corr*a)/np.sqrt(1-corr**2)
        return np.exp(-.5*a*a)*(ndtr(upper)-ndtr(lower))/np.sqrt(2*np.pi)
    mass = quad(density,lo[0],hi[0],epsabs=1.e-13)[0]
    mass *= np.prod((ndtr(hi)-ndtr(lo))[[1,3]])
    truth = (2*np.log(2*np.pi)+np.log(sd/(high-low)).sum()
             +.5*np.log(1-corr**2)+np.log(mass))
    check("Correlated Gaussian on boundary",result,truth)

    def bimodal(x):
        a,b = [np.sum(((x-c)/.1)**2,axis=1) for c in [.2,.8]]
        return np.logaddexp(-.5*a,-.5*b)
    result = sample(bimodal,np.zeros(3),np.ones(3),"LCDM",[[.2]*3,[.8]*3],[.08]*3)
    truth = np.log(2)+3*(np.log(.1)+.5*np.log(2*np.pi)+np.log(ndtr(8.)-ndtr(-2.)))
    check("Separated mixture",result,truth)
    np.testing.assert_allclose(result["weights"] @ result["points"],.5,atol=.01)
    # The excluded triangle has legs 1.5 in the 1.3 by 3.8 rectangle,
    # minus a triangle with legs 0.2 beyond its left boundary.
    fraction = prior_fraction([-1.6,-2.5],[-.3,1.3],"w0waCDM")
    np.testing.assert_allclose(fraction,1-(1.5**2-.2**2)/(2*1.3*3.8),atol=1.e-14)
    print("PASS normalized priors, bounded evidences, rank and folded diagnostics")


if __name__ == "__main__":
    analytic_check()
