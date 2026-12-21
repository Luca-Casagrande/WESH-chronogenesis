"""Model-conditional Wiener means and pointwise posterior w_DE intervals."""
import json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from .likelihood_joint import Joint
from .history import Material, ZPATH, MPC_KM
from .cmb_prior import rad
from .mcmc_fit import summary
from . import cmb_exploratory


def reconstruct(model,root,out,count=16384):
    with np.load(out/(model+'.npz')) as file:
        x,w=file['points'],file['weights']
    # Integrate over cosmological parameters by systematic resampling.
    h,b,wm=w@x[:,:3]
    p=x[np.searchsorted(np.cumsum(w),(np.arange(count)+.5)/count)]
    fit=Joint(model,root)
    rng=np.random.default_rng(126363 if model=='WESH-Z' else 747023)
    means,vars_,samples=[],[],[]
    for q in np.array_split(p,count//256):
        _,mu,v,*_=fit(q,history=True)
        means.append(mu)
        vars_.append(v)
        _,mu,v,yx,*_=fit(q,history=True,uniform=rng.random(len(q)))
        y,xs=np.hsplit(mu,2)
        vy,vx=np.hsplit(v,2)
        extra=vx-yx**2/vy
        if min(vy.min(),extra.min()) < 0:
            raise ArithmeticError('Conditional history covariance')
        # Pointwise joint draws sharing Delta N. Do not treat independent
        # redshift innovations here as coherent sample histories.
        u,v=rng.normal(size=(2,*y.shape))
        samples.append((y+np.sqrt(vy)*u,xs+yx/np.sqrt(vy)*u+np.sqrt(extra)*v))
    mean=np.vstack(means)
    Y,X=np.split(mean.mean(axis=0),2)
    sd=np.sqrt(np.vstack(vars_).mean(axis=0)+mean.var(axis=0))
    sy,sx=np.split(sd,2)
    y,xs=[np.vstack(t) for t in zip(*samples)]
    a=1./(1.+ZPATH)
    vac=p[:,0,None]**2-p[:,2,None]-rad(1.)
    frac=vac/(vac+(p[:,2,None]*a+rad(a))/a**4)
    rho=frac+y
    ww=-1.+(4./3)*(y-xs)/rho
    prob=(rho>0).mean(0)
    bg=Material(h,wm)
    central=-1.+(4./3)*(Y-X)/(bg.vac/h**2/bg.E2(a)+Y)
    data=np.c_[ZPATH,Y,sy,X,sx,central,np.quantile(ww,[.16,.5,.84],axis=0).T,prob]
    np.savetxt(out/(model+'_path.csv'),data,delimiter=',',fmt='%.12g',comments='',
               header='z,Y_mean,Y_sd,X_mean,X_sd,w_at_mean_path,w_q16,w_q50,w_q84,p_positive_DE')
    print(model,'posterior mean H*/100, wb, wcb',h,b,wm)
    print('z, Y +/- sd, X +/- sd, w_at_mean_path, w_16, w_50, w_84, p(rhoDE>0)')
    print(data[[0,10,20,30,40]])
    if model=='WESH-Z':
        u,t=roots_legendre(128)
        a=(u+1)/2.
        ages=np.concatenate([(a/np.sqrt(rad(a)+q[:,2,None]*a+
               (q[:,0,None]**2-q[:,2,None]-rad(1.))*a**4)) @ t/2*MPC_KM/100
               for q in np.array_split(x,50)])
        rec=dict(kappa_per_second=summary(x[:,3]**2/ages,w),
                 age_Gyr=summary(ages/31557600e9,w))
        (out/'WESH-Z_rate.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
        print(rec)
        res=cmb_exploratory.run(h,b,wm,ZPATH,Y,X)
        (out/'WESH-Z_ISW.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
        for key in ['closure','max_rel_H_error','w_range','ISW_max_abs_change_in_fractional_contrast']:
            print(key,res[key])
        for key in ['TT_unlensed_Dl_uK2','ISW_auto_Dl_uK2']:
            print(key,'max abs fractional difference',res[key]['max_abs_fractional_difference'])


if __name__=='__main__':
    import sys
    for m in ['WESH-C','WESH-Z']:
        reconstruct(m,sys.argv[1],Path(sys.argv[2]))
