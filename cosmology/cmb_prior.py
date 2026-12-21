"""DESI DR2 acoustic CMB compression and CAMB background interpolation.

DESI Collaboration, arXiv:2503.14738v3, Appendix A, equations (35)-(36).
CamSpec compression marginalizes late ISW and lensing. Its use with WESH is
a background approximation. Do not combine with another CMB prior on these
parameters extracted from the same data. The ordinary thermal history is
fixed when perturbing the sound horizons.

Regenerate both text tables from the repo root with
    OMP_NUM_THREADS=1 python -B -m cosmology.cmb_prior --regenerate
Run without --regenerate for off-grid comparisons against CAMB 2.0.5.
For inference the tables only require NumPy and SciPy.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

# In the likelihood use 100 theta_* (not the CosmoMC angular proxy).
_SCALE = np.array([100., 1., 1.])
MEAN = _SCALE * np.array([.01041, .02223, .14208])
COV = 1.e-9 * np.outer(_SCALE, _SCALE) * np.array([
    [.006621, .12444, -1.1929],
    [.12444, 21.344, -94.001],
    [-1.1929, -94.001, 1488.4]])
MEAN.setflags(write=False)
COV.setflags(write=False)

_DIR = Path(__file__).resolve().parent / "data"
_RULERS = _DIR / "camb_2_0_5_rulers.txt"
_RAD = _DIR / "camb_2_0_5_radiation.txt"
OMEGA_NU = .0006448993754203254   # physical density omega of massive species today
OMEGA_GAMMA = 2.47297533e-5       # physical photon density at 2.7255 K
WB = np.linspace(.020, .0245, 11)
WCB = np.linspace(.126, .158, 13)
KEYS = ("rstar", "rdrag", "zstar", "zdrag")
HREF = .675
C100 = 299792.458/100.


def _camb(wb, wcb, h=HREF, w0=-1., wa=0.):
    import camb
    if camb.__version__ != "2.0.5":
        raise RuntimeError("The reference tables use CAMB 2.0.5.")
    p = camb.CAMBparams()
    p.set_cosmology(H0=100*h, ombh2=wb, omch2=wcb-wb, mnu=.06,
                    nnu=3.044, num_massive_neutrinos=1, TCMB=2.7255)
    p.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    return camb.get_background(p)


def _radiation(camb_bg, a):
    """CAMB returns 8 pi G a^4 rho_i in inverse square Mpc."""
    density = camb_bg.get_background_densities(a, vars=["photon","neutrino","nu"],
                                               format="array")
    return density*C100**2/3


def regenerate():
    rows = []
    for wb in WB:
        for wcb in WCB:
            d = _camb(wb,wcb).get_derived_params()
            rows.append([wb,wcb,*[d[key] for key in KEYS]])
    a = np.r_[0., np.geomspace(1.e-9,1.,257)]
    bg = _camb(.02237,.14237)
    densities = _radiation(bg,np.maximum(a,1.e-12))
    np.savetxt(_RULERS, rows, fmt="%.16e",
               header="CAMB 2.0.5 wb wcb rstar_Mpc rdrag_Mpc zstar zdrag")
    np.savetxt(_RAD, np.column_stack([a,densities]), fmt="%.16e",
               header="CAMB 2.0.5 a then photon massless_nu massive_nu in (a^4 H^2/100^2)")
    _surfaces.cache_clear()
    _spline.cache_clear()


@lru_cache(maxsize=1)
def _surfaces():
    table = np.loadtxt(_RULERS).reshape(len(WB),len(WCB),6)
    if not (np.allclose(table[:,:,0],WB[:,None],rtol=0,atol=1.e-14)
            and np.allclose(table[:,:,1],WCB[None,:],rtol=0,atol=1.e-14)):
        raise ValueError("Check CAMB grid ordering")
    return tuple(RectBivariateSpline(WB,WCB,q,s=0) for q in table.T[2:].transpose(0,2,1))


def rulers(wb, wcb):
    """Return r_s(z_*), r_d (Mpc), z_*, z_d. No extrapolation.

    Interpolation assumes standard pre-drag expansion. Evaluate any additional
    early dark energy against this approximation before applying to CPL.
    """
    wb,wcb = np.broadcast_arrays(wb,wcb)
    if not (np.all((WB[0]<=wb)&(wb<=WB[-1])) and np.all((WCB[0]<=wcb)&(wcb<=WCB[-1]))):
        raise ValueError("Outside calibrated CAMB grid")
    values = tuple(s.ev(wb,wcb) for s in _surfaces())
    return tuple(map(float,values)) if wb.ndim == 0 else values


@lru_cache(maxsize=1)
def _spline():
    table = np.loadtxt(_RAD)
    return CubicSpline(table[:,0],table[:,1:].sum(axis=1),extrapolate=False)


def rad(a):
    """Photon + massless + massive neutrinos in a^4 (H/100)^2 over 0<=a<=1."""
    return _spline()(a)


def rad_prime(a):
    """d rad / da, not the derivative with respect to ln a."""
    return _spline()(a,1)


def validate():
    """Compare interpolation and physical distances on independent CAMB calls."""
    from scipy.integrate import quad
    np.linalg.cholesky(COV)
    print("CAMB 2.0.5 | fixed 0.06 eV | means and covariance (100 theta*,wb,wcb)")
    print(MEAN)
    print(COV)
    bg = _camb(.02237,.14237)
    a = np.geomspace(1.e-10,1.,503)
    fields = _radiation(bg,a)
    np.testing.assert_allclose(fields[-1,2],OMEGA_NU,rtol=1.e-10)
    np.testing.assert_allclose(fields[-1,0],OMEGA_GAMMA,rtol=1.e-8)
    er = np.max(abs(rad(a)/fields.sum(axis=1)-1))
    print("max relative radiation interpolation error",er)
    if er>2.e-6:
        raise AssertionError("radiation interpolation")
    ib,im = np.indices((len(WB)-1,len(WCB)-1))
    wb = WB[ib]+.5*np.diff(WB)[ib]
    wm = WCB[im]+.5*np.diff(WCB)[im]
    targets = [_camb(b,m).get_derived_params() for b,m in zip(wb.ravel(),wm.ravel())]
    exact = np.array([[d[key] for key in KEYS] for d in targets])
    pred = np.column_stack(rulers(wb.ravel(),wm.ravel()))
    error = np.max(abs(pred/exact-1),axis=0)
    print("off-grid cell centres",len(targets),"max relative rs rd zstar zd errors",error)
    if np.max(error)>1.e-5:
        raise AssertionError("ruler interpolation")
    print("wb wcb h w0 wa : CAMB rs rd zstar zd DMstar 100theta* | fractional errors rs rd zstar zd DMstar 100theta*")
    cases = [(.02237,.14237,.6736,-1.,0.),(.02223,.14208,.50,-1.,0.),
             (.02223,.14208,.90,-1.,0.),(.0223,.141,.682,-.8,-.7),
             (.02245,.143,.65,-.8,.3),(.02201,.1435,.70,-1.5,1.2)]
    for b,m,h,w,wa in cases:
        d = _camb(b,m,h,w,wa).get_derived_params()
        ref = np.array([*[d[k] for k in KEYS],d["DAstar"]*1000,d["thetastar"]])
        rs,rd,zs,zd = rulers(b,m)
        de = h*h-m-rad(1.)
        def kernel(a):
            f = rad(a)+m*a+de*a**(1-3*(w+wa))*np.exp(3*wa*(a-1))
            return C100/np.sqrt(f)
        dm = quad(kernel,1/(1+zs),1.,epsabs=1.e-7,epsrel=1.e-9)[0]
        delta = np.array([rs,rd,zs,zd,dm,100*rs/dm])/ref-1
        print(b,m,h,w,wa,":",*(f"{v:.12g}" for v in ref),"|",*(f"{v:.5g}" for v in delta))
        if max(abs(delta))>5.e-5:
            raise AssertionError("Late-geometry sensitivity outside validation tolerance")
    print("PASS CAMB ruler, density and angular-scale tests on stated cases")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate",action="store_true")
    if parser.parse_args().regenerate:
        regenerate()
    validate()
