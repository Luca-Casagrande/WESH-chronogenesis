"""Signal detectability and activity-law discrimination for Gaussian forecasts.

Simple hypotheses use exact characteristic-function inversion with numerical
quadrature. Composite tests are calibrated separately under simulated nulls.
Natural logarithms throughout. No fitted history, measured residual or extra
sample variance enters the forecast.
"""
from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import ndtr, roots_legendre

ALPHA = np.array([.05, ndtr(-3.)])  # one-sided rejection of the stated null
BBN_ERROR = .092                     # G.4 reduced signed Gaussian comparison
_GL_X, _GL_W = roots_legendre(20)


def _upper_positive(x, w):
    """Imhof inversion for positive x, plus the limit at x=0.

    On t < 1/x use log t with Gauss panels. In the remaining tail put
    u=x*t and integrate the sine and cosine transforms separately.
    """
    top = 70. if x == 0 else -np.log(x)
    edges = np.linspace(-40., top, max(2, int(np.ceil((top+40)/2))+1))
    half = np.diff(edges)/2
    t = np.exp(edges[:-1, None]+half[:, None]*(1+_GL_X))
    u = 2*t[..., None]*w
    phase = .5*np.arctan(u).sum(axis=-1)-x*t
    mod = np.exp(-.25*np.log1p(u*u).sum(axis=-1))
    integral = half @ ((mod*np.sin(phase)) @ _GL_W)
    if x > 0:
        coeff = (-2j/x)*w

        def phi(v):
            return np.exp(-.5*np.log(1+v*coeff).sum())/v

        def oscillatory(part, weight):
            return quad(lambda v: part(phi(v)), 1., np.inf, weight=weight,
                        wvar=1., epsabs=2e-10, limlst=180, limit=200)[0]

        integral += oscillatory(np.imag, "cos")-oscillatory(np.real, "sin")
    return .5+integral/pi


def quadratic_sf(x, weights):
    """P(sum_i w_i G_i^2 > x) for independent standard normal G_i."""
    w = np.asarray(weights, float)
    w = w[w != 0.]
    if not len(w):
        return float(x < 0.)
    if x < 0:
        return 1.-quadratic_sf(-x, -w)
    if np.max(w) <= 0:
        return 0.
    if len(w) == 1:
        return 2*ndtr(-np.sqrt(x/w[0]))
    scale = np.max(abs(w))
    result = _upper_positive(x/scale, w/scale)
    if not -1e-8 < result < 1+1e-8:
        raise ArithmeticError("Imhof inversion failed.")
    return float(np.clip(result, 0, 1))


def spectrum(null, alternative):
    """Columns are contrasts normalized to unit variance under the null."""
    lam, modes = eigh(alternative, null)
    if np.min(lam) <= 0:
        raise ValueError("Nonpositive forecast eigenvalue.")
    # log cosh(log(lambda)/2)/2, stable for lambda close to 1.
    terms = .25*np.log1p((lam-1)**2/(4*lam))
    return lam, modes, terms


def kl(weights):
    """Half the sum of delta-log(1+delta), delta=eigenvalue-1."""
    d = np.asarray(weights)
    small = abs(d) < 1e-4
    s = d[small]
    approx = s**2*(.5+s*(-1/3+s*(.25-s/5)))
    return .5*(approx.sum()+(d[~small]-np.log1p(d[~small])).sum())


@dataclass
class Simple:
    db: float
    kl10: float
    kl01: float
    accuracy: float
    critical: np.ndarray
    power: np.ndarray


def simple(null, alternative):
    """Equal means. Critical values refer to twice log(L_alt/L_null)."""
    if np.array_equal(null, alternative):
        # Randomize ties under identical laws.
        return Simple(0., 0., 0., .5, np.zeros(2), ALPHA.copy())
    lam, _, terms = spectrum(null, alternative)
    w1 = lam-1
    w0 = w1/lam
    offset = np.log(lam).sum()
    accuracy = .5*(1+quadratic_sf(offset, w1)-quadratic_sf(offset, w0))
    scale = np.max(abs(w0))
    scaled = w0/scale
    mu, sd = scaled.sum(), np.sqrt(2*scaled@scaled)
    critical, power = [], []
    for alpha in ALPHA:
        # Cantelli brackets remain valid for indefinite quadratic forms.
        root = brentq(lambda x: quadratic_sf(x, scaled)-alpha, mu-2*sd,
                      mu+sd/np.sqrt(alpha), xtol=2e-12, rtol=1e-12)
        critical.append(scale*root-offset)
        power.append(quadratic_sf(scale*root, w1))
    return Simple(terms.sum(), kl(w1), kl(-w0), accuracy,
                  np.array(critical), np.array(power))


def mc_check(null, alternative, result, draws, rng):
    """Independent Cholesky draws and likelihoods in the original coordinates.

    Return empirical accuracy, type I error and power at both analytic cuts.
    """
    if np.array_equal(null, alternative):
        raise ValueError("Identical laws require random tie resolution.")
    factors = [np.linalg.cholesky(c) for c in (null, alternative)]
    inv = [np.linalg.inv(l) for l in factors]
    offset = 2*sum(np.log(np.diag(factors[1]))-np.log(np.diag(factors[0])))
    counts = np.zeros((2, 3))
    for j in range(2):
        for i in range(0, draws, 8192):
            x = rng.normal(size=(min(8192, draws-i), len(null))) @ factors[j].T
            llr = ((x @ inv[0].T)**2-(x @ inv[1].T)**2).sum(axis=1)-offset
            counts[j] += (llr[:, None] > np.r_[0., result.critical]).sum(axis=0)
    reject = counts/draws
    return np.r_[.5*(1+reject[1, 0]-reject[0, 0]), reject[0, 1:], reject[1, 1:]]


def bbn_domain(width):
    """G.4 curvature check. D/H units are 1e-5. A diagnostic, not a network fit.

    Require the absolute nonlinear-minus-linear abundance shift at BOTH
    endpoints of +/-3 widths to be smaller than one observational error.
    Return the larger error in observational units and the invalid tail mass.
    """
    if width == 0:
        return 0., 0.
    bad = ndtr(-3/width)
    if width >= 1:
        return np.inf, bad
    x = np.array([-width, width])  # Delta N/3 at +/-3 widths
    errors = [value*np.max(abs(np.expm1(p*np.log1p(x))-p*x))/uncertainty
              for value, p, uncertainty in ((.24672, .163, .0013), (2.493, .405, .028))]
    return max(errors), bad


def contrast_power(null, alternative):
    """Lower-tail power of (b_I-b_J)b_K. The known noise offset cancels.

    This statistic tests the R=1 moment condition directly. Its sampling
    variance still depends on the specified amplitudes and measurement noise.
    """
    diff, late = np.array([1., -1., 0.]), np.array([0., 0., 1.])
    op = -(np.outer(diff, late)+np.outer(late, diff))/2
    def weights(cov):
        l = np.linalg.cholesky(cov)
        return np.linalg.eigvalsh(l.T @ op @ l)[[0, -1]]
    w0, w1 = weights(null), weights(alternative)
    return np.array([quadratic_sf(brentq(lambda x: quadratic_sf(x, w0)-a,
                                         0., 30*w0[-1], xtol=1e-14), w1) for a in ALPHA])


# Composite tests. Model banks contain the full nonlinear mean and the
# re-integrated transfer at each Omega_m. q = fiducial ruler / trial ruler.
# At fixed t=q*sigma the BAO covariance is N+t^2 S and the mean q*m.
# Thus the scale can be profiled analytically across the full BAO bank.
QMIN, QMAX = .85, 1.15
BBN_CAP = .25  # slightly inside the three-width helium and D/H curvature screen


@dataclass
class Bank:
    om: np.ndarray
    amplitude: np.ndarray  # t, in units of the model's sigma
    mean: np.ndarray
    signal: np.ndarray    # per t^2, last component scaled by q when BBN is present
    noise: np.ndarray
    bbn: bool = False

    def shape(self, target_mean, target_cov):
        """Min D_B between the Z prediction and the null family, including means.

        Search (Omega_m,t) mesh and refine t. For BAO the scale term is quadratic.
        With BBN included minimize the full distance in q on every mesh row.
        """
        from scipy.optimize import minimize_scalar

        def profile(k, t):
            mu = self.mean[k]
            sig = self.signal[k]*t**2
            qlo = QMIN
            if self.bbn:
                qlo = max(qlo, np.sqrt(sig[-1, -1])/BBN_CAP)
            if qlo > QMAX:
                return np.inf, self.om[k], qlo, t/qlo

            def distance(q):
                mult = np.ones(len(mu))
                if self.bbn:
                    mult[-1] = 1/q
                null = self.noise + sig*np.outer(mult, mult)
                avg = (target_cov+null)/2
                diff = target_mean-q*mu
                return spectrum(null, target_cov)[2].sum()+diff @ np.linalg.solve(avg, diff)/8

            if self.bbn and t:
                guess = minimize_scalar(distance, bounds=(qlo, QMAX), method="bounded",
                                        options={"xatol": 1e-10}).x
                q = min((qlo, guess, QMAX), key=distance)
            else:
                pm = np.linalg.solve(target_cov+self.noise+sig, mu)
                q = np.clip(pm @ target_mean/(pm @ mu), qlo, QMAX)
            return distance(q), self.om[k], q, t/q

        # Refine t continuously on the winning matter slice, retaining
        # the grid value and the boundary t=0 if either is better.
        grid = [profile(i, t) for i, t in enumerate(self.amplitude)]
        k = int(np.argmin([row[0] for row in grid]))
        tmax = np.max(self.amplitude[self.om == self.om[k]])
        fit = minimize_scalar(lambda t: profile(k, t)[0], bounds=(0, tmax),
                              method="bounded", options={"xatol": 1e-13})
        if not fit.success:
            raise ArithmeticError("Shape minimization failed.")
        return min(grid[k], profile(k, fit.x))


def _features(x):
    """Contract a symmetric matrix via its upper triangle, including both cross terms."""
    i, j = np.triu_indices(x.shape[1])
    return (x[:, i]*x[:, j])*np.where(i == j, 1., 2.)


class Profiler:
    """Gaussian profile cost including log determinants and both boundaries."""

    def __init__(self, bank):
        signal = bank.signal*bank.amplitude[:, None, None]**2
        n = len(bank.noise)-int(bank.bbn)
        cov = bank.noise[:n, :n]+signal[:, :n, :n]
        precision = np.linalg.inv(cov)
        self.logdet = np.linalg.slogdet(cov)[1]
        m = bank.mean[:, :n]
        pm = (precision @ m[:, :, None])[:, :, 0]
        self.curve = (m*pm).sum(axis=1)
        self.slope = (pm/self.curve[:, None]).T.copy()
        residual = precision - pm[:, :, None]*self.slope.T[:, None, :]
        i, j = np.triu_indices(n)
        self.quad = residual[:, i, j].T.copy()
        self.zero = bank.amplitude == 0.
        self.bbn = bank.bbn
        self.qlo = np.full(len(m), QMIN)
        if self.bbn:
            # Conditional law of q*y_B given BAO, including its shared mode.
            cross = signal[:, :n, n]
            beta = (precision @ cross[:, :, None])[:, :, 0]
            self.beta = beta.T.copy()
            self.bias = (beta*m).sum(axis=1)
            self.v = signal[:, n, n] - (beta*cross).sum(axis=1)
            self.e2 = bank.noise[n, n]
            self.qlo = np.maximum(self.qlo, np.sqrt(signal[:, n, n])/BBN_CAP)
            if np.any(self.v < 0) or np.any(self.qlo > QMAX):
                raise ValueError("Invalid BBN bank.")

    def _conditional(self, cost, qhat, x, y):
        # BAO minimum + minimum conditional log variance is a lower bound.
        # The conditional cost at the BAO solution of the best lower-bound
        # row supplies an upper bound. Only contenders need a scale solve.
        lower = cost + np.log(self.e2+self.v/QMAX**2)
        ix = lower.argmin(axis=1)
        row = np.arange(len(x))
        q0 = np.clip(qhat[row, ix], self.qlo[ix], QMAX)
        b0 = np.einsum("ij,ij->i", x, self.beta[:, ix].T)
        vv = self.e2+self.v[ix]/q0**2
        upper = cost[row, ix]+np.log(vv)+(y+self.bias[ix]-b0/q0)**2/vv
        # Improve the bound for noisy BBN measurements with a second
        # positive term, minimizing the residual and precision separately.
        b = x @ self.beta
        f = y[:, None]+self.bias
        lo = f-b/self.qlo
        hi = f-b/QMAX
        lower += np.where(lo*hi > 0, np.minimum(lo**2, hi**2), 0.)/(
            self.e2+self.v/self.qlo**2)
        ii, jj = np.nonzero(lower <= upper[:, None]+1.e-9)
        v, h, qmin = self.v[jj], self.curve[jj], self.qlo[jj]
        f, b = f[ii, jj], b[ii, jj]
        center = qhat[ii, jj]
        initial = np.clip(center, qmin, QMAX)
        q = initial.copy()
        # Convexity is checked via a lower bound on the second derivative
        # of log(var)+(f*q-b)^2/(v+q^2 e^2). Halve all derivatives.
        e = self.e2
        radius = np.maximum(abs(f*qmin-b), abs(f*QMAX-b))
        low = v+e*qmin**2
        bound = e*radius**2/low**2  # remaining terms form a square plus nonnegative terms
        if np.any(h <= bound):
            raise ArithmeticError("Conditional convexity certificate failed.")
        for _ in range(10):
            den = v+e*q*q
            r = q*f-b
            grad = h*(q-center)+(f*r+q*e)/den-q*e*(r/den)**2-1/q
            hess = (h+(f*f+e)/den + 1/q**2
                    -(4*e*q*f*r+e*r*r+2*(q*e)**2)/den**2
                    +4*(q*e*r)**2/den**3)
            nxt = np.clip(q-grad/hess, qmin, QMAX)
            if np.max(abs(nxt-q)) < 1e-11:
                q = nxt
                break
            q = nxt
        else:
            raise ArithmeticError("Conditional scale search did not converge.")
        var = e+v/q**2
        refined = (cost[ii, jj]+h*(q-initial)*(q+initial-2*center)
                   +np.log(var)+(f-b/q)**2/var)
        np.minimum.at(upper, ii, refined)
        return upper

    def minimum(self, samples):
        """Return fitted costs and costs under the nested zero-signal model."""
        values, zeros = [], []
        for i in range(0, len(samples), 768):
            rows = samples[i:i+768]
            x = rows[:, :-1] if self.bbn else rows
            qhat = x @ self.slope
            cost = _features(x) @ self.quad
            cost += self.logdet
            cost += self.curve*(np.clip(qhat, self.qlo, QMAX)-qhat)**2
            zero = np.min(cost[:, self.zero], axis=1)
            if self.bbn:
                zero += np.log(self.e2)+rows[:, -1]**2/self.e2
                value = self._conditional(cost, qhat, x, rows[:, -1])
            else:
                value = np.min(cost, axis=1)
            values.append(value)
            zeros.append(zero)
        return np.concatenate(values), np.concatenate(zeros)


def calibrated_cut(scores):
    """Upper order statistic. Reject strictly above it, conservatively at ties."""
    n = len(scores)
    k = np.ceil((1-ALPHA)*(n+1)).astype(int)
    if np.any(k > n):
        raise ValueError("Too few calibration draws.")
    return np.sort(scores)[k-1]


def make_bank(templates, law, noise, t_grid, bbn=False, project=None):
    """templates[Omega_m][law] = (mean, signal) with BBN in the last slot."""
    rows = []
    for om, pair in templates.items():
        d, S = pair[law]
        if not bbn:
            d, S = d[:-1], S[:-1, :-1]
        if project is not None:
            d, S = project @ d, project @ S @ project.T
        for t in t_grid:
            if bbn and t*np.sqrt(S[-1, -1]) > QMAX*BBN_CAP:
                continue
            rows.append((om, t, d, S))
    return Bank(*(np.array(col) for col in zip(*rows)), noise, bbn)

def tie_probability(null_sets, cuts):
    """Expected randomized fraction on the boundary, controlled on all mocks."""
    out = np.ones(len(cuts))
    for sample in null_sets:
        tail = (sample[:, None] > cuts).mean(axis=0)
        ties = (sample[:, None] == cuts).mean(axis=0)
        out = np.minimum(out, np.divide(ALPHA-tail, ties, out=np.ones_like(ties),
                                       where=ties > 0))
    return np.clip(out, 0., 1.)
