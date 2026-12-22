"""Independent bridge checks in the space of the final proposed innovations.

Only the returned z enters the inverse. The orthogonal complement is
recovered with a dense Cholesky factor of I + J_rest.T @ J_rest.
"""
import numpy as np
from scipy.special import log_ndtr, logsumexp

from cosmology.coupled_zero_lambda import Grid
from cosmology.smc_zero_lambda import Bridge, diagnostic, seed_for


def inverse(b,z):
    """Reconstruct log p(z)/q(z) without access to the forward random draws."""
    d=len(b.mode)
    A=np.eye(d)+b.J[1:].T@b.J[1:]
    L=np.linalg.cholesky(A)
    axes=b.D@L
    gram=axes@axes.T
    gram_error=np.max(np.abs(gram-np.eye(len(axes))))
    assert gram_error<1.e-8
    # In Cholesky coordinates split the realized sample into orthogonal
    # residual, informative coordinates and the one angular coordinate.
    dwhite=(z-b.mode)@L
    coord=dwhite@axes.T
    orth=dwhite-coord@axes
    base=z-coord@b.D

    # The deterministic shifts depend only on base. Re-run them using
    # projected normal equations rather than the cached proposal factors.
    Jd=b.J@b.D.T
    scale=1./((b.D*b.D).sum(1)+(Jd*Jd).sum(0))
    a=np.zeros_like(coord)
    steps=3 if b.k<1.6e-21 else (5 if b.k<5.e-21 else 9)
    for _ in range(steps):
        x=base+a@b.D
        residual,ok=b.evaluate(x)
        grad=(x[ok]+residual@b.J)@b.D.T
        a[ok]-=(1. if steps==3 else .85)*np.clip(grad*scale,-10.,10.)
        a[~ok]*=.5
    # The angle proposal is conditional on all other coordinates and
    # therefore contributes only its scalar width to the Jacobian.
    center,width=b.center(z+(a[:,-1]-coord[:,-1])[:,None]*b.D[-1])
    standard=coord-a
    standard[:,-1]=(standard[:,-1]-center)/width
    norm2=(orth*orth).sum(1)+(standard*standard).sum(1)
    log_ratio=(.5*(norm2-(z*z).sum(1))
               -np.log(L.diagonal()).sum()+np.log(width))
    return log_ratio,gram_error


def test_inverse():
    g=Grid()
    for k in (.03,.6,3.):
        b=Bridge(g,k*1.e-21).train()
        z,r=b.propose(np.random.default_rng(seed_for(f'inverse {k}')),48)
        recovered,gram=inverse(b,z)
        print('kappa',b.k,'draws',len(z),'max |Gram-I|',gram,
              'max abs log-density error',np.max(abs(r-recovered)),flush=True)
        np.testing.assert_allclose(r,recovered,rtol=0.,atol=2.e-6)


class LinearBridge(Bridge):
    """Analytic model with both informative and unresolved directions."""
    def __init__(self):
        rng=np.random.default_rng(seed_for('linear design'))
        self.J=rng.standard_normal((6,12))*np.array([6.,2.,.8,.4,.08,.02])[:,None]
        self.data=rng.standard_normal(6)
        self.mode=np.zeros(12)
        self.k=1.e-21
        self.prepare()

    def evaluate(self,z):
        return z@self.J.T-self.data,np.ones(len(z),bool)

    def angle(self,z):
        return z@self.J[0]-self.data[0]


def test_normalization():
    # z ~ N(0,I), data|z ~ N(Jz,I). Drop only the common (2pi)^(-m/2)
    # factor. Absorption is a half-space cut on the latent state.
    b=LinearBridge()
    J,y=b.J,b.data
    V=np.eye(len(y))+J@J.T
    full=-.5*(np.linalg.slogdet(V)[1]+y@np.linalg.solve(V,y))
    post=np.linalg.inv(np.eye(J.shape[1])+J.T@J)
    mu=post@J.T@y
    h=np.linspace(-.5,.4,len(mu))
    bound=.15
    killed=full+log_ndtr((bound-mu@h)/np.sqrt(h@post@h))
    rng=np.random.default_rng(seed_for('linear check'))
    logs=[]
    for _ in range(32):
        z,r=b.propose(rng,2048)
        f=r-.5*np.square(b.evaluate(z)[0]).sum(1)
        logs.append(np.column_stack([f,np.where(z@h<=bound,f,-np.inf)]))
    for label,a,exact in zip(('full','absorbing'),np.vstack(logs).T,(full,killed)):
        info=diagnostic(a)
        np.testing.assert_allclose(info['logL'],logsumexp(a)-np.log(len(a)),atol=1.e-12)
        print(label,'N',len(a),'positive',info['finite'],'logL',info['logL'],
              'analytic',exact,'block SE',info['se_jack'],'ESS',info['ess'])
        assert abs(info['logL']-exact)<6.*info['se_jack']+1.e-6


if __name__=='__main__':
    test_normalization()
    test_inverse()
    print('PASS analytic full and absorbed likelihoods and inverse bridge densities')
