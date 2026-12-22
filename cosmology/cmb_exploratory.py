"""Low-multipole sensitivity to the perturbation prescription on one history.

This calculation supplies no likelihood. The reference fluid uses c_s^2 = 1
(cf. Zwane, Afshordi & Sorkin, arXiv:1703.06265, Sec. 2.3). If the history
touches or crosses w = -1, CAMB's PPF prescription applies on the whole
trajectory (Fang, Hu & Lewis, arXiv:0808.3125). PPF is phenomenological.
For the comparison we suppress direct DE perturbations in CAMB's synchronous
gauge (cf. Das et al., arXiv:2307.13743, Sec. 5). This deliberately unphysical,
gauge-dependent control retains the metric response of all other species.
Neither closure derives perturbations from microscopic WESH.

Run with OMP_NUM_THREADS=1 python -B -m cosmology.cmb_exploratory for
a Lambda control and an analytic crossing test. Uses CAMB 2.0.5.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline
from scipy.special import spherical_jn

from .cmb_prior import rad

ELL = np.arange(2,31)
TCMB = 2.7255
AS,NS,TAU = 2.1e-9,.965,.054
K = np.geomspace(1.e-6,.05,257)  # 1/Mpc
NCHI = 513


def _reference(h,wcb,z):
    a = 1./(1.+z)
    vacuum = h*h-wcb-rad(1.)
    return vacuum, vacuum+(a*wcb+rad(a))/a**4


def _table(h,wcb,z,Y,X):
    if (z.ndim != 1 or len(z)<4 or z.shape!=Y.shape or z.shape!=X.shape
            or not np.isfinite([z,Y,X]).all() or np.any(np.diff(z)<=0)
            or z[0]!=0 or abs(z[-1]-4)>1.e-10):
        raise ValueError("Supply finite aligned histories from z=0 to 4, increasing")
    vacuum, ref = _reference(h,wcb,z)
    rho = vacuum+ref*Y
    if np.any(rho<=0) or np.any(1.+Y<=0):
        raise ValueError("Require strictly positive dark energy and total density")
    # rho_DE in units of today's critical density at H=100. Interpolate
    # ln rho and enforce its derivative d ln rho / d ln a at every knot.
    n = -np.log1p(z[::-1])
    slope = (4.*(X-Y)*ref/rho)[::-1]
    history = CubicHermiteSpline(n,np.log(rho[::-1]),slope)
    late = np.linspace(n[0],0.,max(1025,16*len(n)+1))
    g = history(late,1)
    if np.all(Y==0.) and np.all(X==0.):
        return None,None,"Lambda",100*np.sqrt(ref)
    # Choose the closure for the entire history. Beyond the last sample
    # taper the derivative smoothly over 0.25 e-folds. A fluid that stays
    # on one side of -1 keeps a tiny same-sign slope to avoid a singular
    # fluid rest frame. The PPF tail is constant in density.
    one_side = g.min()>1.e-6 or g.max()<-1.e-6
    model = "fluid" if one_side else "ppf"
    tail = np.sign(g[0])*1.e-6 if one_side else 0.
    early = np.linspace(-18.,n[0]-.25,100,endpoint=False)
    s = np.linspace(0.,1.,128,endpoint=False)
    bridge = n[0]+.25*(s-1.)
    slope = np.r_[np.full(len(early),tail),tail+(g[0]-tail)*s**2*(3.-2.*s),g]
    a = np.exp(np.r_[early,bridge,late])
    return a,-1.-slope/3.,model,100*np.sqrt(ref*(1.+Y))


def _isw(k,chi,weyl,opacity):
    """Late ISW auto D_ell [microK^2], limited to 0<=z<=4 and stated k band.

    In terms of the Weyl potential W=(Phi+Psi)/2, the transfer integrates
    -2 exp(-optical_depth) j_ell(k chi) dW along increasing distance chi.
    The initial curvature power is dimensionless with pivot 0.05 per Mpc.
    This auto term excludes all cross terms with primary anisotropies.
    """
    depth = cumulative_trapezoid(opacity,chi,initial=0.)
    source = -2.*np.diff(weyl,axis=1)*np.exp(-.5*(depth[1:]+depth[:-1]))
    x = k[:,None]*(.5*(chi[1:]+chi[:-1]))
    primordial = AS*(k/.05)**(NS-1.)
    spectra = []
    for ell in ELL:
        transfer = np.sum(source*spherical_jn(ell,x),axis=1)
        power = np.trapezoid(primordial*transfer**2,np.log(k))
        spectra.append(2.*ell*(ell+1)*(TCMB*1.e6)**2*power)
    return np.array(spectra)


def _branch(wb,wcb,z,table,suppress):
    import camb
    if camb.__version__!="2.0.5":
        raise RuntimeError("The direct DE switch was validated with CAMB 2.0.5")
    a,w,model,target_H = table
    p = camb.CAMBparams()
    p.set_cosmology(H0=target_H[0],ombh2=wb,omch2=wcb-wb,tau=TAU,mnu=.06,
                    nnu=3.044,num_massive_neutrinos=1,TCMB=TCMB)
    p.InitPower.set_params(As=AS,ns=NS,pivot_scalar=.05)
    if model=="Lambda":
        p.set_dark_energy(w=-1.)
    else:
        p.set_dark_energy_w_a(a,w,dark_energy_model=model)
    # This private switch explicitly removes direct DE perturbations.
    # A missing switch must fail loudly rather than create a Python field.
    flag = "__no_perturbations"
    if not hasattr(p.DarkEnergy,flag) or p.DarkEnergy.cs2 != 1.:
        raise RuntimeError("Check CAMB dark energy implementation")
    setattr(p.DarkEnergy,flag,suppress)
    p.DoLensing = False
    p.set_for_lmax(60,max_eta_k=750)
    results = camb.get_results(p)
    if getattr(results.Params.DarkEnergy,flag)!=suppress:
        raise RuntimeError("CAMB did not retain the requested DE switch")
    H = results.hubble_parameter(z)
    err = float(np.max(abs(H/target_H-1.)))
    if err>5.e-5:
        raise RuntimeError(f"History and CAMB disagree in H(z) by {err}")
    tt = results.get_unlensed_scalar_cls(lmax=30,CMB_unit="muK")[2:31,0]
    chi = np.linspace(0.,results.tau0-results.conformal_time(4.),NCHI)
    eta = results.tau0-chi
    # CAMB returns k^2 times the dimensionless Weyl transfer.
    weyl = results.get_time_evolution(K,eta,vars=["Weyl"],lAccuracyBoost=1)[:,:,0]/K[:,None]**2
    opacity = results.get_background_time_evolution(eta,["opacity"])["opacity"]
    auto = _isw(K,chi,weyl,opacity)
    coarse = _isw(K[::2],chi[::2],weyl[::2,::2],opacity[::2])
    if not np.isfinite([tt,auto,coarse]).all() or np.any(auto<=0) or np.any(tt<=0):
        raise RuntimeError("Nonphysical spectra")
    return H,tt,auto,err,float(np.max(abs(coarse/auto-1.))),coarse


def run(h,wb,wcb,z,Y,X):
    """Use h=H_*/100, Y=U/(3 H_ref^2), X=zeta/(3 H_ref^2), z ascending from 0 to 4."""
    z,Y,X = (np.array(x,dtype=float) for x in (z,Y,X))
    table = _table(h,wcb,z,Y,X)
    a,w,model,target = table
    on = _branch(wb,wcb,z,table,False)
    off = _branch(wb,wcb,z,table,True)
    np.testing.assert_allclose(on[0],off[0],rtol=1.e-10,atol=0.)
    # Check the observable difference on the same pair of nested grids.
    # Use a fractional contrast to avoid dividing by a vanishing difference.
    convergence = float(np.max(abs(off[2]/on[2]-off[5]/on[5])))
    def pair(j):
        return dict(reference=on[j].tolist(),suppressed=off[j].tolist(),
                    reference_minus_suppressed=(on[j]-off[j]).tolist(),
                    max_abs_fractional_difference=float(np.max(abs(off[j]/on[j]-1.))))
    return dict(camb="2.0.5",ell=ELL.tolist(),h_star=float(h),H0=float(target[0]),
                wb=float(wb),wcb=float(wcb),A_s=AS,n_s=NS,tau=TAU,
                closure=model,w_range=[float(w.min()),float(w.max())] if w is not None else [-1.,-1.],
                control="Direct DE perturbations disabled in synchronous gauge",
                max_rel_H_error=max(on[3],off[3]),max_rel_H_between=float(np.max(abs(on[0]/off[0]-1.))),
                TT_unlensed_Dl_uK2=pair(1),ISW_auto_Dl_uK2=pair(2),
                ISW_z=[0.,4.],ISW_k_Mpc_inverse=[float(K[0]),float(K[-1])],
                ISW_Nk=len(K),ISW_Nchi=NCHI,ISW_max_rel_coarse_change=max(on[4],off[4]),
                ISW_max_abs_change_in_fractional_contrast=convergence)


def validate():
    import json
    h,wb,wcb = .675,.02237,.14237
    z = np.linspace(0.,4.,65)
    n = -np.log1p(z)
    _,ref = _reference(h,wcb,z)
    for amplitude in [0.,.006]:
        u = amplitude*(1.+.5*np.cos(4.*n))
        up = -2.*amplitude*np.sin(4.*n)
        r = run(h,wb,wcb,z,u/ref,(u+up/4.)/ref)
        json.dumps(r,allow_nan=False)
        print("input amplitude",amplitude)
        for k in ("closure","H0","w_range","max_rel_H_error","max_rel_H_between",
                  "ISW_max_rel_coarse_change","ISW_max_abs_change_in_fractional_contrast"):
            print(k,r[k])
        if r["ISW_max_rel_coarse_change"]>.01:
            raise AssertionError("ISW quadrature changed by more than 1% on control")
        for k in ("TT_unlensed_Dl_uK2","ISW_auto_Dl_uK2"):
            diff = r[k]["max_abs_fractional_difference"]
            print(k,"ell=2 reference suppressed",r[k]["reference"][0],r[k]["suppressed"][0],
                  "max relative change",diff)
            if (amplitude==0. and diff>1.e-10) or (amplitude>0. and diff<1.e-6):
                raise AssertionError("Unexpected sensitivity")
    print("PASS Lambda and analytic crossing controls")


if __name__=="__main__":
    validate()
